<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# PAIR Routing Stage 0+1: Alias Substrate and Capacity Truth — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every PAIR node publish, and every other node see, the structural capacity of each engine process and each model it serves — slot ceilings, slot usage, queue depth, context allocation, residency — while changing no routing decision.

**Architecture:** engine-manager becomes the only reader of engine capacity surfaces and serves them on a new loopback-and-pinned-peer HTTP endpoint. The scanner pulls that endpoint from every pinned peer on its existing 2 s loop and folds the result into `DirectoryNode` as structured per-engine records. The broker publishes those records on the directory projection it already sends, so the proxy gets them over the existing directory channel and the scheduler gets them on the `discovery:nodes-changed` feed it already subscribes to — no new notification, no new fan-out. Ranking is untouched: this stage's only output is truth, plus a log line and two read-only RPCs for reading it back.

**Tech Stack:** Go 1.25+ (twelve module binaries under `services/`, shared packages under `services/shared/`), Go's standard `net/http` for engine surfaces, newline-delimited JSON-RPC 2.0 over stdio between broker and workers, TypeScript with React for the desktop bridge and UI, Bubble Tea for the TUI.

**Spec:** `docs/superpowers/specs/2026-12-13-pair-routing-capability-and-capacity-design.md` — read §6.2 (three scopes), §6.2.1 (model identity), §6.3 (producers, and why launch args are not a source), §6.4 (Class A inventory vs Class B counters), §8.1 (stage-1 instruments), §8.2 (what is provable), §12.2 (why the alias substrate is cherry-picked rather than based on). Spec line numbers were audited before `feat/strata-engine-support` merged into `develop`; where a line number here disagrees with the spec, this plan is current.

## Global Constraints

- Go 1.25 or newer. Build with `./build.sh` from `services/`; staged binaries land in `services/build/bin/`.
- `gofmt` every Go file you touch, including tests. Run `go test ./...` from the component directory you changed.
- Every new file carries the two-line SPDX header:
  `// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`
  `// SPDX-License-Identifier: Apache-2.0`
  Verify with `node scripts/spdx-headers.mjs` from the repo root, add missing ones with `--fix`.
- TypeScript: no type casting, no `any`, no `unknown` in signatures. If a cast looks necessary, the types are wrong.
- Desktop imports: `@/...` for anything that would need `../`; no renderer imports from `src/electron/`; static imports only, never `await import()`.
- User-facing copy and new code say **engine**, never **backend**. Existing wire names, payload fields and Go symbols keep their spelling.
- **One canonical path at pull-request tip.** Two representations of the same fact may exist *between commits inside* this PR while consumers migrate; the PR must not merge with a compatibility branch behind it. Task 13 is what makes that true.
- Never log prompts, messages, response bodies, stream chunks, pairing PINs or key material. Capacity numbers, engine names, node IDs, model names and counts are operational metadata and are fine.
- Routing detail stays below `info` in logs (`services/nvpair-proxy/spec.md:707-710`).
- Cross-process tests must live in the harnesses that allocate a **private port block**; a test that binds a default facade port (`11434`, `11435`, `1234`) silently self-skips on a busy machine (`services/tests/model_routing_interop_test.go:51-53`).
- Tests follow `.agents/skills/pair-test-style/SKILL.md`: `Test<Subject>_<ExpectedBehavior>`, descriptive subtest names, one behavior per top-level test.
- Sign off every commit: `git commit -s`. Never hand-edit `desktop/docs/services-api.md` — it is generated, so run `npm run service-contracts:write` and commit the regenerated file when a method surface changes (Task 11). Never touch `services/versions.json` or `CHANGELOG.md` at all: automation writes them and CI rejects a PR that does.
- Declare a bump in the pull request's `pair-release-intent:v1` block for every binary whose compiled output changes: `nvpair-engine-manager`, `nvpair-node-scanner`, `nvpair-ui-broker`, `nvpair-proxy`, `nvpair-tui`, and the desktop.
- Gates before any commit is offered for review: `make check` and `npm run dead-code:check` from the repo root, `npm run service-contracts:check` from `desktop/`, and `go test ./...` in each changed module.

## Review Focus

Failure modes no task's tests fully exercise, most likely first. Each line gets a pinned test in the task that owns the code.

1. **A capacity number that is absent must never be read as zero.** `omitempty` on an `int` makes "not reported" and "reported zero" the same bytes, and a fabricated zero has already made one node look like the freest in the cluster and take 94% of traffic. Expect: a frame from an older node, or from an engine with no surface, decodes to *no opinion*, never to a bound. Pinned in Tasks 6, 7 and 11.
2. **An engine PAIR did not start must not be silently trusted or silently throttled.** Adopted engines have no `st.proc`, command-mode engines have none either, and macOS has no `/proc`; for an adopted Ollama there is no concurrency surface at all. Expect: unknown ceiling, no constraint, and a log line that says which source was tried. Pinned in Tasks 3 and 4.
3. **A peer's capacity must never override the local node's own answer.** Two producers write capacity — the local loopback fetch and the peer mTLS fetch. Expect: the local answer always wins for the local node, and a capacity frame cannot re-attribute a model to a node whose engine port or pin changed. Pinned in Tasks 7 and 8.
4. **Change detection must fire for config facts and stay silent for counters.** `DirectoryNode.Equals` deliberately ignores utilization-class measurements so load never causes directory churn; the same care must not accidentally exclude `slots_total`, which is a config fact a routing decision depends on. Pinned in Tasks 6, 7 and 8, and again scheduler-side in Task 10, where a counter-only change must not even trigger a recompute.
5. **Deleting the four name inventories must not silently disable the inference owner gate.** If the proxy's owner gate ends up reading an empty structured record for a node that does own the model, every request to that model becomes a local `502` with zero upstream dials — the worst regression available here. Pinned in Tasks 9 and 13 with an explicit "no owner ⇒ 502, owner present ⇒ dispatched" pair.

---

## File Structure

New files, one responsibility each:

| File | Responsibility |
|---|---|
| `services/nvpair-engine-manager/enginestate.go` | Reading capacity from one engine process and sweeping all installed engines; the cache written by the watcher and read by the handler |
| `services/nvpair-engine-manager/enginestate_llamacpp.go` | llama.cpp `/slots`, `/props` and `/metrics` decoding |
| `services/nvpair-engine-manager/enginestate_vllm.go` | vLLM `/metrics` decoding |
| `services/nvpair-engine-manager/enginestate_test.go` | Reader behavior with an in-memory transport |
| `services/shared/noderec/capacity.go` | `EngineCapacity` and `ModelEntry` wire types, presence semantics, and comparison helpers |
| `services/shared/noderec/capacity_test.go` | Unknown-vs-zero decoding, `Equals` inclusion rules |
| `services/nvpair-node-scanner/enginestate.go` | The 2 s per-peer fetch, its own retry gate and address memory, and folding into the directory |
| `services/nvpair-node-scanner/enginestate_test.go` | Freshness, last-good retention, no-plaintext-fallback |
| `services/nvpair-engine-manager/fakeengine_state_test.go` | Pins the fake engine's new capacity surfaces (Task 2) |
| `services/nvpair-proxy/routingdiagnostics_test.go` | The diagnostic RPC's shape and its no-content rule (Task 11) |
| `services/tests/capacity_http_test.go` | Cross-process proof that engine-manager and the scanner agree on the endpoint path (Task 7) |
| `desktop/tests/modular/capacity-by-engine.test.ts` | The bridge's precedence ladder and order-insensitive comparison (Task 12) |

Files modified (all existing): `services/shared/noderec/noderec.go`; `services/nvpair-engine-manager/{manager.go,loadedwatch.go,httpserver.go,executor.go,manifests/llamacpp.json}`; `services/nvpair-engine-manager/testdata/fakeengine/main.go`; `services/nvpair-node-scanner/{daemon.go,directory.go,enrich_hosts.go}`; `services/nvpair-ui-broker/{discovery.go,broker.go}` and `services/nvpair-ui-broker/relay/relay.go`; `services/nvpair-proxy/{proxy.go,facade.go,discovery.go}`; `services/nvpair-job-scheduler/{state.go,manager.go,schedule.go}`; `services/nvpair-tui/ui/{nodeswire.go,nodesmodel.go,nodedetail.go}`; `desktop/src/electron/service-bridge/{modular-state.ts,modular-supervisor.ts}`; `desktop/docs/{services-api.md,service-contract-exceptions.json}`; plus the test files each task names.

Deliberate non-changes: `services/shared/schedulerwire/schedulerwire.go` keeps its node-wide `Priority` shape (per-key snapshots are stage 2), and `services/nvpair-job-scheduler/` gains only a capacity *input* — no ranking change ships in this stage.

## Pull-Request Boundaries

Three pull requests, not one. Task 1 is already separate; the rest splits where the risk changes kind.

| PR | Tasks | Why this is the seam |
|---|---|---|
| A — alias substrate | 1 | ~763 lines, backend-only, already written by three commits; it is reviewable on its own and unblocks the rest. |
| B — capacity, additive | 2-11 | Every task adds a field, an endpoint, or a reader; nothing is deleted and no placement decision changes. A regression here is a wrong number in a log line, which is the cheapest failure this stage can have. |
| C — migrate and delete | 12-13 | This is where the wire shape changes for real consumers and the four name inventories disappear. Splitting it means PR B can be reviewed without PR C's blast radius, and PR C's diff is mostly mechanical. |

PR C must not open before PR B is merged, since it deletes fields B introduces readers for. Task 14's measurement belongs to PR B's branch and can be committed while C is in review.

Execution order inside PR B differs from the numbering once: **Task 6 precedes Task 5**, because Task 5 marshals the shared `noderec.EngineCapacity` rather than a second private wire struct. Everything else runs in numeric order.

## Two Decisions the Implementer Must Not Make Alone

1. **Task 3 Step 6 (`--metrics` on PAIR-started llama.cpp)** changes what PAIR launches and what a LAN peer can read. Implement only on an explicit yes.
2. **Task 13's mixed-version fallback.** `EngineModels` keeps a nil-map fallback for peers that predate capacity. Where the cluster is fully upgraded, that fallback is dead code; where a peer is older, deleting it stops that peer's models from routing. The requester decides whether mixed-version clusters are supported at this point in the release, and the answer goes in PR C's description.

---

## Task 1: Prerequisite Branch and the Alias Substrate

**Files:**
- Create: branch `feat/routing-capacity-truth` off `origin/develop`
- Modify (by cherry-pick, contents unchanged): `services/shared/noderec/noderec.go`, `services/nvpair-node-settings/manager.go`, `services/nvpair-engine-manager/{executor.go,httpserver.go,manager.go,spec.md,README.md}`, `services/nvpair-node-scanner/{daemon.go,directory.go,enrich_hosts.go}` and their tests

**Interfaces:**
- Consumes: nothing.
- Produces: `noderec.ModelAlias{Name, Model string}` (`json:"name"`, `json:"model"`) and `DirectoryNode.Aliases []ModelAlias` (`json:"aliases"`, no `omitempty`, so an older peer decodes `nil`); `node-settings` persistence for the node's own aliases; `ServiceEngineManager` announcing them; the scanner tracking a peer's aliases into `DirectoryNode.Aliases`. Later tasks read `Aliases` only through a resolver helper they define themselves.

- [ ] **Step 1: Record the prerequisite's state, then create the branch**

```bash
git fetch origin
git log --oneline -1 origin/develop
git rev-list --count origin/develop..origin/fix/gpu-reading-provenance   # 8 today; the number is not the point — merged or not is
git checkout -b feat/routing-capacity-truth origin/develop
```

Expected: a new branch at `origin/develop`. If `fix/gpu-reading-provenance` (adds `services/shared/noderec/gpuutilization.go`) has **not** merged into `origin/develop`, this stage's "unknown never zero" discipline still lands here unchanged; do not cherry-pick it, and note in the PR description that the two branches both touch `NodeTelemetry` ranking tests.

- [ ] **Step 2: Cherry-pick the alias substrate in dependency order**

```bash
git cherry-pick -x 35f8bcf   # feat(shared): carry cluster model aliases on the node record
git cherry-pick -x 6bab249   # feat(node-settings): persist the node's model aliases
git cherry-pick -x a39edf9   # feat(engine-manager,node-scanner): announce and track model aliases
```

Expected: all three apply with no conflicts. Verified precondition: `develop` has modified none of the 16 files these commits touch since their merge base. If one conflicts, **stop** — that means `develop` moved, and the re-plan is a decision for the requester, not the implementer.

- [ ] **Step 3: Verify the substrate is green on its own**

```bash
cd services/shared/noderec && go test ./...
cd services/nvpair-node-settings && go test ./...
cd services/nvpair-engine-manager && go test ./...
cd services/nvpair-node-scanner && go test ./...
cd ../../ && make check && npm run dead-code:check
```

Expected: every package `ok`. `make check` will be **red on `contracts` until you add three entries to `desktop/docs/service-contract-exceptions.json`** (`connection/cluster-model-aliases`, `settings/get-cluster-model-aliases`, `settings/set-cluster-model-aliases`) and regenerate the doc with `npm run service-contracts:write`: `6bab249` adds those node-settings methods, and their callers — the broker's alias courier that forwards the document to engine-manager (`node/model-aliases`) and the cluster router, plus the desktop control that saves a list — are **not in this plan at all**: they belong to the alias-control work this plan deliberately excluded. The entries must say that plainly, naming the follow-up instead of pretending a later task here wires it. Put that in its **own commit** — the three cherry-picks stay byte-identical to their sources, which is what makes the eventual rebase mechanical. Each entry needs a current technical reason in the file's house style (see `schedule:priority`), naming the real consumer when it lands.

Then `make check` is clean. These three commits are a separate pull request — say so in the PR description, and declare `nvpair-engine-manager`, `nvpair-node-settings` and `nvpair-node-scanner` bumps in its `pair-release-intent:v1` block.

- [ ] **Step 4: Confirm the alias field landed as specified**

Run: `grep -nE "Aliases +\[\]ModelAlias" services/shared/noderec/noderec.go` (whitespace-tolerant: gofmt aligns the field and its tag, so a single-space pattern finds nothing)
Expected: one hit, with `json:"aliases"` and no `omitempty`. Also confirm `DirectoryNode.Equals` compares it with `equalSlice`, which is what keeps "peer said nothing" distinct from "peer has none".

- [ ] **Step 5: Record that later tasks depend on it**

Append to this plan's task list, in the PR description of the substrate PR: "Blocks `feat/routing-capacity-truth`: the owner count in §6.2.1 needs `Aliases`, and Task 7's peer fetch shares the scanner enrichment path these commits extend."

---

## Task 2: Make the Fake Engine Report Capacity State

The fake engine's only test-control surface today is `POST /testctl/loaded` (`testdata/fakeengine/main.go:582`). Every capacity reader in this stage is tested against it, so it comes first.

**Files:**
- Modify: `services/nvpair-engine-manager/testdata/fakeengine/main.go`
- Create: `services/nvpair-engine-manager/fakeengine_state_test.go`

**Interfaces:**
- Consumes: nothing.
- Produces, on the fake, three read surfaces and one control surface. The read shapes copy llama.cpp, which is the only engine in scope with all three:
  - `GET /props` → `{"role":"router","busy":true,"n_ctx":M,"kv_unified":false}` — the readiness probe in `manifests/llamacpp.json:34-39` matches `role == "router"`, so keep that field or that manifest's readiness breaks.
  - `GET /slots` → `{"slots":[{"id":0,"state":"idle","model":null}, …]}` with `state` in `{"idle","running","processing"}` and `model` naming the resident model on an occupied slot. **The length of `slots` is the slot ceiling** and the occupied entries are the in-use count, so this one endpoint carries both; `model` on each row is what makes per-model attribution possible without a second source.
  - `GET /metrics` → Prometheus text ending in `llama_deferred_requests_total N` (the counter `/slots` cannot express: a request llama.cpp deferred silently is absent from `/slots`).
  - `POST /testctl/state {"slots_total":N,"running":N,"running_models":["a","b"],"n_ctx":M,"deferred":N,"kv_unified":bool,"known":true|false}` replaces the whole state; `"known": false` makes `/props`, `/slots` and `/metrics` all answer `404`, which is how a test says "this engine has no capacity surface" — the adopted-Ollama case.

  The implemented default is asymmetric and every later test must know it: a POST that omits `known` means `true`, while a freshly launched fake with no POST is `known: false` — so an untouched fake resembles the adopted-Ollama case, and "known, all counters zero" requires an explicit `POST {}`. **Every test from Task 3 onward states `known` explicitly** (ruling R15) rather than relying on either default.
- Mutable state lives beside the existing `modelsMu`-guarded `models`/`loaded` maps (`main.go:38-42`) with accessors `stateSnapshot()` and `setState(...)`; `running` slots are the first N slot ids and their `model` comes from `running_models` in order.

- [ ] **Step 1: Write the failing test for the control surface**

In the new `fakeengine_state_test.go`, following how `setLoaded` drives `/testctl/loaded` (`models_test.go:205-221`), add a `setEngineState(t, url string, body map[string]any)` helper and:

```go
func TestFakeEngineStateSurfaces_ReflectTheConfiguredSlotsUntilReportingIsTurnedOff(t *testing.T)
```

Build the fake with `TestMain`'s `fakeEngineBin` (`main_test.go:36-39`) on a loopback port, then assert in reading order: `POST /testctl/state {"slots_total":8,"running":2,"running_models":["qwen:7b","qwen:7b"],"n_ctx":32768,"deferred":1}` → `GET /slots` has 8 entries, 2 with `state == "running"` and `model == "qwen:7b"`, 6 `state == "idle"` with `model` null; `GET /props` has `n_ctx == 32768` and `kv_unified == false`; `GET /metrics` ends with `llama_deferred_requests_total 1`. Then `POST /testctl/state {"known":false}` → all three answer `404`.

- [ ] **Step 2: Run it to verify it fails**

Run: `cd services/nvpair-engine-manager && go test ./... -run TestFakeEngineStateSurfaces -v`
Expected: FAIL. Note the real mechanism, which is not what this step originally claimed: the fake's `"/"` catch-all answers `200` with an empty body, so `/props` did **not** 404 before this change — the assertion fails reading slot data out of an empty document. After Step 3 the three paths genuinely 404 while `known` is false, which is the state a later test needs.

- [ ] **Step 3: Implement the three read endpoints and the control endpoint**

Register them beside `/testctl/loaded` and `/api/ps` (anchor by name — both files' line numbers move every time a cherry-pick lands). Keep the response shapes exactly as the interfaces block states them; guard the new state with the same mutex the model maps use. `/metrics` output is plain text with `# HELP`/`# TYPE` lines, and `llama_deferred_requests_total` is a **counter**, so declare it `# TYPE ... counter`.

The two slot gauges are **fake-only names**: no llama.cpp build publishes `llama_slots_total` or `llama_slots_busy`. They exist so `/metrics` looks like Prometheus text, and nothing may depend on them — Task 3's decoder takes the ceiling and the in-use count from `/slots` alone (ruling R13). `state: "processing"` has no control knob either; Task 3 adds one if it needs to prove a non-`running` non-idle slot counts as busy, rather than silently dropping the spelling.

- [ ] **Step 4: Run the test to verify it passes**

Run: `cd services/nvpair-engine-manager && go test ./... -run 'TestFakeEngineStateSurfaces|TestModels|TestSweepModels|Readiness|Ready|Llama' -v`
(`TestLlamaCpp` matched nothing — the real families are `TestCheckLlamaCppUpdate_*` and `TestLlamaUpdateRelease_*`; the filter above catches them.)
Expected: PASS, and no existing residency or llama.cpp readiness test changed behavior — the fake's `/props` must keep `role: "router"` or the readiness probe in `manifests/llamacpp.json:34-39` stops matching, which shows up here rather than in a device test.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-engine-manager/testdata/fakeengine/main.go services/nvpair-engine-manager/fakeengine_state_test.go
git commit -s -m "test(engine-manager): let the fake engine report slot and queue state"
```

---

## Task 3: Read Capacity From One Engine Process

**Files:**
- Create: `services/nvpair-engine-manager/enginestate.go`, `services/nvpair-engine-manager/enginestate_llamacpp.go`, `services/nvpair-engine-manager/enginestate_vllm.go`, `services/nvpair-engine-manager/enginestate_test.go`
- Modify: `services/nvpair-engine-manager/executor.go` (cache fields on `Executor`, `:129-209`)

**Interfaces:**
- Consumes: `readRunningEngineVersion`'s fetch pattern (`engine_update_check.go:114-124`), including the `engineIdentityProbeHeader` set on the request (`lifecycle.go:31`); `e.state(name)` for `running`/`port`/`adopted` (`executor.go:293-335`); `st.proc.cmd.Args` corroborated through `launchFlagValue` (`launchauto.go:155-178`) **only** when `st.proc != nil`.
- Produces:
  - `type engineCapacitySample struct { SlotsTotal, SlotsInUse, QueueLength, ContextPool, ContextPerSlot *int; SlotsTotalArgs *int; Models map[string]modelCapacity; ObservedAt time.Time }` where `modelCapacity{Loaded bool; SlotsShare, ContextPerSlot, InFlightEngine *int}` — every counter a pointer, so nil means *not reported* and never means 0.
  - `func (e *Executor) readEngineCapacity(ctx context.Context, engine string, port int, adopted bool) (engineCapacitySample, error)`
  - `func (e *Executor) engineCapacity(ctx context.Context) (map[string]engineCapacitySample, error)` — one entry per installed engine, in registry order; returns an error when the sweep is canceled so the handler can answer 503 rather than an authoritative empty (`modelsResult`'s contract, `models.go:217-225`, `httpserver.go:87-93`).
  - `func (e *Executor) capacitySnapshot() map[string]engineCapacitySample` — the cached copy, never live-fetching, nil-safe.
- Source assignment, one job per endpoint: **`/slots` is the slot authority** — `len(slots)` is `SlotsTotal`, occupied slots are `SlotsInUse`, and each occupied row's `model` gives per-model `InFlightEngine` — because a llama.cpp request that was deferred silently appears in neither `/slots` nor the response headers; **`/props` is the context authority** (`n_ctx`, and whether the KV pool is unified); **`/metrics` is optional** and the only source of the deferred count. A decode that yields no usable key produces `nil`, not `0`, so a wrong key spelling shows up as "engine reports nothing" in Task 14's table rather than as a plausible capacity.
- Cache: `capacityMu sync.Mutex` + `capacity map[string]engineCapacitySample` on `Executor`. Lock order stays `opMu → mu` (`executor.go:69-74`); `capacityMu` is a leaf and is never taken while holding either.

- [ ] **Step 1: Confirm the real key spellings before writing decoders**

`MANIFEST.md:676` is the only in-repo description of `/slots` and `/metrics` and it is prose; the pinned build is `b11146` (`manifests/llamacpp.json:33`). Against a llama.cpp PAIR started, or against that tag's server source, record in the commit message of this task: the exact JSON keys of `/props` (context pool, and the key that says whether the KV pool is shared), the envelope of `/slots` (object with a `slots` array vs a bare array, and the `state` value spellings), and the metric names `/metrics` emits when `--metrics` is set. Then make Task 2's fake and these decoders agree with what was recorded, not with what this plan guessed. If the two disagree, the engine wins and Task 2's fake is corrected in the same commit.

- [ ] **Step 2: Write the failing tests**

In `enginestate_test.go`, reusing `newTestExecutor` (`executor_test.go:59-64`) and the in-memory `healthProbeTransport` seam (`httpserver_test.go:109-118`):

```go
func TestReadEngineCapacity_TakesTheSlotCeilingAndUsageFromSlots(t *testing.T)
func TestReadEngineCapacity_AttributesOccupiedSlotsToTheirModel(t *testing.T)
func TestReadEngineCapacity_KeepsDeferredCountersSeparateFromSlotUsage(t *testing.T)   // /metrics 404 ⇒ QueueLength nil, SlotsTotal and SlotsInUse still set
func TestReadEngineCapacity_LeavesAllCapacityUnknownForAnAdoptedOllama(t *testing.T)
func TestReadEngineCapacity_CorrobatesTheSlotCeilingFromLaunchArgsWhenTheProcessIsOurs(t *testing.T)
func TestEngineCapacity_DoesNotReportZeroWhenAnEngineReadFails(t *testing.T)
```

First test: `/slots` with 8 entries, 2 occupied ⇒ `SlotsTotal == 8`, `SlotsInUse == 2`; `/props` `n_ctx: 32768` with the KV pool not unified ⇒ `ContextPool == 32768`, `ContextPerSlot == 4096`; with the pool reported unified ⇒ `ContextPerSlot == nil` and `ContextPool` still 32768. Second: two occupied rows naming `qwen:7b` ⇒ `Models["qwen:7b"].InFlightEngine == 2`. Third: `/props` and `/slots` fine, `/metrics` 404 ⇒ `QueueLength == nil`, everything else set. Fourth: `adopted == true`, engine `ollama` ⇒ every pointer nil, `error == nil` (unknown is a valid answer, not a failure). Fifth: `/slots` says 8, remembered argv says `--parallel 4` ⇒ **argv** in `SlotsTotalArgs`, `/slots` in `SlotsTotal`, plus one `slog.Debug` naming both; they are never merged silently, and nothing downstream may read `SlotsTotalArgs`. Sixth: every read 404 ⇒ map entry present, all pointers nil, and **no** `*int` pointing at 0.

- [ ] **Step 3: Run them to verify they fail**

Run: `cd services/nvpair-engine-manager && go test ./... -run 'TestReadEngineCapacity|TestEngineCapacity' -v`
Expected: compile failure on `engineCapacitySample` — that is the failing state.

- [ ] **Step 4: Implement the reader**

`readEngineState(ctx context.Context, port int, path string, out any) error` is the shared fetch: `GET http://127.0.0.1:<port><path>`, the identity-probe header, `io.LimitReader` at 1 MiB (capacity bodies are tiny; do not reuse the 8 MiB action limit at `actions.go:167`), `json.Unmarshal` into `out`. `/metrics` is not JSON: scan lines for the recorded gauge names and parse the trailing float; an unparsed line is ignored, and no match at all leaves `QueueLength` nil rather than 0. `ContextPerSlot` is computed **only** when the engine reports a per-slot split; otherwise the shared pool is reported and the per-slot figure stays unknown. Ollama, LM Studio and Strata return the empty sample with no error and one `slog.Debug` naming the engine and the reason (`no capacity surface`). Never set an engine flag from this path, and never call a path the engine's manifest has not recorded in Step 1.

vLLM has no `/slots`, so its counters come from `enginestate_vllm.go` decoding `/metrics` (`vllm:num_requests_running` → `SlotsInUse`, `vllm:num_requests_waiting` → `QueueLength`) while `SlotsTotal` comes from argv via `launchFlagValue(args, "max_num_seqs")` — and only when `st.proc != nil`, which is exactly the case where PAIR wrote the flag itself (`planMaxNumSeqs`, `launchauto.go:129-140`). That is the honest asymmetry to write down in the commit message: for vLLM the ceiling is PAIR's own claim and the usage is the engine's; for llama.cpp both are the engine's. Read `vllm:gpu_cache_usage_perc` in this sweep **only if** it is already needed for nothing; per the spec, VRAM occupancy never ranks, so leave it out rather than storing a number nothing may use (`dead-code:check` will otherwise object, and it should).

Add one test per engine so the asymmetry is pinned rather than implied. These two use the in-memory transport (as `httpserver_test.go:109-118` does), not the fake binary, so no `testdata/fakeengine` change is needed for vLLM:

```go
func TestReadEngineCapacity_TakesVLLMUsageFromMetricsAndTheCeilingFromLaunchArgs(t *testing.T)
func TestReadEngineCapacity_LeavesVLLMCeilingUnknownWhenTheProcessIsNotOurs(t *testing.T)
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `cd services/nvpair-engine-manager && go test ./... -run 'TestReadEngineCapacity|TestEngineCapacity|TestModelsResult' -v && gofmt -l enginestate.go enginestate_llamacpp.go enginestate_vllm.go enginestate_test.go`
Expected: all PASS; `gofmt -l` prints nothing.

- [ ] **Step 6: Opt PAIR-started llama.cpp into its metrics surface — decision required first**

`/metrics` is the only source for a deferred-request count, and llama.cpp only serves it behind a `--metrics` flag PAIR does not set: `runtime.args` in `manifests/llamacpp.json:18` fixes `--sleep-idle-seconds 300 --host --port --cors-origins`, and `editable_launch.fixed_args` (`:11`) is what makes those non-editable. Adding `--metrics` to both lists makes it non-removable by the operator and makes `/metrics` visible on whatever `--host` the network-access setting selects, which exposes model names in metric labels to the LAN.

**Do not implement this step without the requester's explicit yes.** If declined, skip it, and write "llama.cpp deferred-request depth: not observable, no metrics flag" into Task 14's table instead — the design does not depend on it, since the unknown-ceiling and unknown-queue policy already treats it as no opinion.

If approved:

```go
func TestLlamaCppLaunchArgs_IncludeTheMetricsFlagPAIRCannotAskTheUserToRemove(t *testing.T)
func TestReadEngineCapacity_TreatsAMissingMetricsEndpointAsNoOpinion(t *testing.T)
```

The first asserts the assembled args for a managed llama.cpp contain `--metrics` and that `formatLaunchParts` (`launch.go:99-102`) still strips it from the operator-visible editable text, so the launch box does not show a flag they cannot remove. The second is already covered by Step 2's third test if the fake 404s `/metrics` by default — confirm rather than duplicate. Then run `go test ./... -run 'TestLlamaCppLaunch|TestLaunch'` in the module and check no existing launch-text round-trip test (`launchtext.go`, `launchmodel_test.go`) pins the old argument list.

### Recorded engine reality (Task 3 Step 1) — binding on every later task

The pinned build forced one structural correction, verified against `b11146` source and independently re-checked by the controller. Tasks 2 and 3 above describe the **guessed** shapes; where they disagree with this list, this list wins (ruling R4). Full citations: `task-3-report.md` §1-§2 and the commit message of `882b4ea`.

- PAIR-managed llama.cpp is a **router**: model-less `/slots` and `/metrics` answer `400`. The reader fans out — `GET /models`, then `/slots?model=X` for loaded models and cached `/props?model=X` for sleeping ones, plus `/metrics?model=X`. Request count per sweep is `1 + 2·models` per engine.
- `/slots?model=X` is a **bare array**; rows carry `id`, `n_ctx`, `speculative`, `is_processing` and no `state`, no `model`. "In use" is `is_processing == true`, which is the engine's own non-idle rule. Task 2's `running_state` knob was deleted whole — there is no state vocabulary left to vary.
- Per-model ceiling comes from the child's `total_slots`; engine-level `SlotsTotal` and `ContextPerSlot` are **unanimous-or-nil** across children with a `slog.Debug` when they disagree. There is no process-wide context pool and no `kv_unified` in any JSON document at this tag, so `ContextPool` is always nil for llama.cpp and must never be derived.
- `SlotsInUse` and `QueueLength` are **all-or-nothing** across running models: one undecodable child makes the counter nil rather than a partial sum posing as the whole truth.
- **Never read `/slots` on a sleeping model** — it queues until the model wakes, defeating `--sleep-idle-seconds 300`. Sleeping ⇒ cached surfaces only, `InFlightEngine = 0`.
- Queue fact is `llamacpp:requests_deferred` (Task 2's `llama_deferred_requests_total` was fiction). `llamacpp:requests_processing` is real and **not** used for usage; a fixture sets it to 99 while `/slots` says 2 so a reader that grabbed the gauge fails.
- `--metrics` is now in `runtime.args` and `fixed_args` and propagates to every model child; two pre-existing tests pinned the old argument list and were updated (`TestResolvedLaunch_MatchesBundledEngines`, `TestBundledManifests_DeclareReviewedNetworkingControls`) — neither is matched by this task's `-run` filter, so use the full module run to catch that class of breakage.
- vLLM's argv spelling is `--max-num-seqs`; the plan's earlier `max_num_seqs` never matched because the flag normalizer does not add the dashes.

**Consequence for Task 4 (ruling R18):** the capacity sweep now issues `1 + 2·models` HTTP requests per engine inside a tick that also performs the pre-existing residency sweep, and `readEngineCapacity` sets **no timeout of its own** — it honours the caller's context. Task 4 must give the capacity sweep its own bounded context sized for the fan-out, and a capacity timeout must never abort or delay the residency sweep, which is load-bearing today and must stay that way.

- [ ] **Step 7: Commit**

```bash
git add services/nvpair-engine-manager/enginestate*.go services/nvpair-engine-manager/executor.go services/nvpair-engine-manager/fakeengine_state_test.go services/nvpair-engine-manager/testdata/fakeengine/main.go
git commit -s -m "feat(engine-manager): read slot, queue and context facts from each engine"
```

---

## Task 4: Cache Capacity on the Existing Watch and Say Which Source Was Used

**Files:**
- Modify: `services/nvpair-engine-manager/loadedwatch.go` (`:16`, `:27-30`, `:37-41`, `:51-78`, `:99-140`), `services/nvpair-engine-manager/executor.go`
- Test: `services/nvpair-engine-manager/enginestate_test.go`, `services/nvpair-engine-manager/models_test.go`

**Interfaces:**
- Consumes: `Executor.engineCapacity(ctx)` (Task 3), `pokeLoaded()` (`loadedwatch.go:145-150`), the last-good retention discipline of `sweepModels`/`changedEngines` (`loadedwatch.go:99-172`).
- Produces: the existing `watchLoaded` tick (`loadedwatch.go:51-78`) gains a capacity sweep beside the model sweep, keeping `e.loadedPollInterval` (5 s default) and the single `loadedPoke` channel — **no second ticker and no second poke** — published through `capacitySnapshot()`. **No new notification:** every consumer pulls (the scanner's loopback fetch for the local node, its mTLS fetch for peers), so a push would be dead wire plus a contract-exception entry for nothing. A transient capacity failure **retains the previous sample**, exactly as `loadedwatch.go:154-162` refuses to treat a vanished key as a change.

- [ ] **Step 1: Write the failing tests**

```go
func TestWatchTick_SeedsQuietlyThenEmitsCapacityOnlyOnAChangedSample(t *testing.T)
func TestWatchTick_RetainsTheLastCapacitySampleWhenAnEngineStopsReporting(t *testing.T)
func TestWatchTick_EmitsCapacityWhenTheCeilingChangesEvenThoughSlotsStayIdle(t *testing.T)
func TestWatchTick_AFailedCapacitySweepStillEmitsResidency(t *testing.T)
```

Read the result through `capacitySnapshot()`, not through a notification — this task publishes no notification. Build the executor with a capturing `emit` (`newTestExecutor` passes a no-op, `executor_test.go:59-64`, so construct `NewExecutor(reg, NewReporter(nil), capture, t.TempDir())` locally) only where a test needs to see the **residency** notification. First test: after the first tick the snapshot reports `slotsTotal == 8`; `POST /testctl/state` changes `slots_total` to 4; after the next tick it reports 4. Second: turn reporting off (`{"known":false}`) ⇒ the snapshot still returns the previous tick's pointers, unchanged. Third: only `SlotsTotal` moves while slots stay idle ⇒ the snapshot reflects the new ceiling (config facts are never ignorable). Fourth: capacity reads fail while residency reads succeed ⇒ `engine:models-changed` still fires and the model sweep still advances — two sweeps on one tick must not share a failure.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/nvpair-engine-manager && go test ./... -run 'TestWatchTick|TestSweepModels' -v`
Expected: FAIL — the tick emits no capacity notification, and `capacitySnapshot()` does not exist.

- [ ] **Step 3: Implement the watcher as one tick with two independent sweeps**

**Two lifetimes, not one tick (ruling R22 — this supersedes the plan’s earlier “one ticker driving both sweeps… in sequence” wording).** After Task 3 a single capacity sweep is `1 + 2·models` sequential round-trips bounded only by `engineResponseHeaderTimeout` (30 s, `executor.go:31`); running it inline after `sweepModels` would delay the residency sweep that already works, and the old rationale for one ticker — avoiding duplicate *residency* calls — does not apply, because only the capacity goroutine calls `engineCapacity`. So: `sweepModels` keeps its loop and its `engine:models-changed` path exactly as today, and capacity runs on its own goroutine and its own ticker. Requirements, each with a test:

1. **Bounded** — its own `context.WithTimeout`, `capacitySweepTimeout` = 4 seconds, under the 5 s    default cadence (`defaultLoadedPollSeconds`, `loadedwatch.go:21`), so one sweep cannot overrun the    next.
2. **Single-flight** — one capacity sweep at a time; a trigger arriving mid-sweep is skipped with    one `slog.Debug`, never queued. Overlapping fan-outs double the requests and interleave    publication.
3. **Isolated** — a hung or failing capacity sweep must not delay, abort or suppress a residency    sweep, and `engine:models-changed` must fire exactly as it does today.
4. **Not coupled to the residency flag** — `watchLoaded` returns immediately when `loadedPollInterval <= 0` (`loadedwatch.go:53-55`; `--loaded-poll-sec 0` disables the watcher, `main.go:108-112`). Capacity must still refresh in that case, or a residency tuning flag silently switches the whole capacity feature off and every consumer reads “no engine reports capacity” (ruling R23).
5. **Poke-refreshed** (ruling R21) — capacity also refreshes on `pokeLoaded`, subject to    single-flight. Reuse `pokeLoaded`’s two call sites (`manager.go:587`, `modelrequest.go:157`)    rather than adding new ones, and extend `residencyNeutralActions` (`loadedwatch.go:37-41`) so    pure-read actions still skip it. Without this, from Task 9 a freshly loaded model would be    unroutable for up to ~7 s (capacity tick → scanner 2 s → directory) where it is    near-instant today.

Do **not** feed the residency sweep’s per-engine loaded list into the capacity sample. That was written before Task 3, whose router reader already derives `Loaded` from `GET /models` — a second producer would create exactly the merge problem the one-writer-per-field rule exists to prevent, and the engine’s own answer is the one routing will read from Task 9 onward.

**The retention contract has two modes, and they are different on purpose (ruling R25).** (a) A **failed or timed-out** sweep publishes nothing, so the previous sample survives — we have no new information, and a stale number beats a false reset. (b) A **successful** sweep in which the engine reports nothing publishes an all-unknown sample, **discarding** the previous numbers — the engine is answering, and its answer is that it has no capacity surface, which is a fact worth replacing a stale one with. An earlier draft of this task asked for a test that conflated the two (`{"known": false}` → "keep the previous pointers"); that request was wrong and is withdrawn. Tasks 5 and 9 must read the cache knowing both modes exist: an absent counter means "trust the old value" only in case (a), which is why a timestamp travels with every sample (`engineCapacitySample.ObservedAt`, wire field `EngineCapacity.ObservedAtUnix`) — a consumer that needs freshness compares it and never assumes a present counter is current.

**Ruled after Task 4's review (binding on Tasks 5 and 9).** (i) `capacityPollInterval` gets **no operator flag**: a flag that accepts `0` recreates the blackout the separation exists to prevent, and a cadence knob answers no demonstrated need; if one ever appears it must be cadence-only, with a floor that can never mean "off", and it must not read `loadedPollInterval`. The cadence is read **once** at watch start, so it is start-time only — do not imply otherwise in any UI or doc. (ii) The 4 s bound is per *sweep*, so it caps the model count the fan-out can serve: an engine that is slow-but-alive with several loaded children can exceed it and then **never publishes**, which looks identical to "no capacity surface". A sweep failure that follows a successful publish must therefore be visible above Debug. (iii) The cache carries no error state and no blackout duration — `ObservedAt` is the only staleness signal, so a consumer that cares about age computes it from the timestamp. (iv) **The retention asymmetry between the two watchers is deliberate and must not be "fixed"**: residency keeps last-good across a transient miss (`loadedwatch.go:224-234`) while capacity publishes unknowns — routing must never see a stale ceiling as fresh, and residency must not emit churn on a blip.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd services/nvpair-engine-manager && go test ./... -run 'TestWatchTick|TestSweepModels' -v`
Expected: PASS, with the residency watcher's six existing `TestSweepModels_*` tests unchanged.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-engine-manager/loadedwatch.go services/nvpair-engine-manager/enginestate_test.go
git commit -s -m "feat(engine-manager): keep a per-engine capacity sample beside the residency watch"
```

---

## Task 5: Serve Capacity to the Local Node and to Pinned Peers

**Files:**
- Modify: `services/nvpair-engine-manager/httpserver.go` (`:24`, `:50-79`, `:81-101`)
- Test: `services/nvpair-engine-manager/httpserver_test.go`, `services/nvpair-engine-manager/models_gate_test.go`

**Interfaces:**
- Consumes: `e.capacitySnapshot()` (Task 3/4), `noderec.EngineCapacity` (**Task 6 — do it first**), `loopbackOnly` (`httpserver.go:114-124`), `requirePinnedPeer(mesh, h)` (`:155-159`).
- Produces: `const engineCapacityPath = "/v1/engine-state"`; `engineCapacityHandler(exec)` registered on **both** muxes exactly as `modelsPath` is (`:55` plain+loopback, `:57` TLS+pinned). Wire shape is the exported view of the sample, marshalled as `{"engines": map[string]noderec.EngineCapacity}` with every absent pointer **omitted**, never `0`. Per the merged type (`services/shared/noderec/capacity.go`) an engine record carries `engine`, `slotsTotal?`, `slotsInUse?`, `queueLength?`, `contextPool?`, `observedAtUnix` and `models` — there is **no** engine-level `contextPerSlot`; the per-slot window lives on each `models[]` row (ruling R31, correcting the shape this step previously showed, which was written before Task 6 merged).

- [ ] **Step 1: Write the failing tests**

```go
func TestEngineCapacityHandler_ReportsTheCachedSampleWithoutSweepingTheEngine(t *testing.T)
func TestEngineCapacityHandler_AnswersServiceUnavailableWhenNoSampleHasBeenTaken(t *testing.T)
func TestEngineCapacityHandler_OmitsUnreportedCountersInsteadOfSendingZero(t *testing.T)
```

and in `models_gate_test.go`, beside `TestModelSurface_RestrictsPlaintextToLoopback` (`:96`) and `TestModelSurface_RequiresPinnedPeerForEveryClusterRequest` (`:117`):

```go
func TestCapacitySurface_RestrictsPlaintextToLoopback(t *testing.T)
func TestCapacitySurface_RequiresPinnedPeerForEveryClusterRequest(t *testing.T)
```

First test asserts the handler serves what was seeded and that the fake engine received **no** `/props` request during the HTTP call (count requests on the transport). Second asserts `503` and a body that is not `{"engines":{}}`. Third decodes the raw JSON and asserts `"slotsInUse"` is absent from the bytes when unreported.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/nvpair-engine-manager && go test ./... -run 'TestEngineCapacityHandler|TestCapacitySurface' -v`
Expected: FAIL — 404 from the mux.

- [ ] **Step 3: Implement the handler and register it twice**

One `GET`-only handler over the cached snapshot; `503 engine capacity unavailable` when the snapshot is nil, mirroring the "must not look like an authoritative empty list" comment at `httpserver.go:89-91`. Marshal **`{"engines": map[string]noderec.EngineCapacity}`** — the shared type from Task 6, which engine-manager already imports (`manager.go:20`) — converting each internal sample with one `toWire()` method in `enginestate.go`. No private `wireCapacity` struct: the scanner decodes the same type, so the JSON tags exist once. Internal-only corroboration (`SlotsTotalArgs`) has no counterpart on the shared type and therefore never leaks. Note this makes Task 6 a prerequisite of Task 5 — see the execution-order note under Pull-Request Boundaries.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd services/nvpair-engine-manager && go test ./... -run 'TestEngineCapacity|TestCapacitySurface|TestModelsHandler|TestModelSurface' -v`
Expected: PASS, including the pre-existing `/v1/models` gating pair.

- [ ] **Step 5: Document the new surface and commit**

Add the endpoint to `services/nvpair-engine-manager/README.md` and `spec.md` next to the `/v1/models` description, and correct `MANIFEST.md:676`'s prose, which promises `/slots` and `/metrics` no code used to read.

```bash
git add services/nvpair-engine-manager/httpserver.go services/nvpair-engine-manager/enginestate.go services/nvpair-engine-manager/httpserver_test.go services/nvpair-engine-manager/models_gate_test.go services/nvpair-engine-manager/README.md services/nvpair-engine-manager/spec.md services/nvpair-engine-manager/MANIFEST.md
git commit -s -m "feat(engine-manager): expose per-engine capacity to the local node and pinned peers"
```

---

## Task 6: Put Capacity on the Wire Where Routing Can See It

**Files:**
- Create: `services/shared/noderec/capacity.go`, `services/shared/noderec/capacity_test.go`
- Modify: `services/shared/noderec/noderec.go` (`DirectoryNode` `:613-673`, `Equals` `:678-704`, `EngineModels` `:750-765`)

**Interfaces:**
- Consumes: nothing outside `noderec`.
- Produces:
  ```go
  type ModelEntry struct {
      Name           string `json:"name"`
      Loaded         bool   `json:"loaded"`
      Downloaded     bool   `json:"downloaded"`
      SlotsShare     *int   `json:"slotsShare,omitempty"`
      ContextPerSlot *int   `json:"contextPerSlot,omitempty"`
      InFlightEngine *int   `json:"inFlightEngine,omitempty"`
  }
  type EngineCapacity struct {
      Engine         string        `json:"engine"`
      SlotsTotal     *int          `json:"slotsTotal,omitempty"`
      SlotsInUse     *int          `json:"slotsInUse,omitempty"`
      QueueLength    *int          `json:"queueLength,omitempty"`
      ContextPool    *int          `json:"contextPool,omitempty"`
      ObservedAtUnix int64         `json:"observedAtUnix,omitempty"`
      Models         []ModelEntry  `json:"models"`   // NOT omitempty: see the presence rule
  }
  func (n DirectoryNode) EngineCapacity(engine string) (EngineCapacity, bool)
  func (a EngineCapacity) EqualConfig(b EngineCapacity) bool   // config facts only
  func (a EngineCapacity) Equal(b EngineCapacity) bool         // everything, for tests
  ```
  plus `DirectoryNode.CapacityByEngine map[string]EngineCapacity `json:"capacityByEngine,omitempty"``.
- Presence rule, copied in behavior from the fields this eventually replaces (`noderec.go:651-671`): **an engine key present in the map means the record was read**; an absent key means it was not read or the engine is not queryable. Within a present record, `Models: []` means "read, serves nothing", and a nil pointer means "not reported", never zero.

`Models` carries **no `omitempty`**, which is why it is spelled out above rather than following its siblings. Go's `omitempty` drops an empty non-nil slice, so `Models: []` would marshal as an absent key and a peer would decode `nil` — after exactly one hop, "inventory read, engine serves nothing" would be indistinguishable from "inventory not read", and the state this field exists to express would exist only in local memory. The sibling inventories avoid this because their `omitempty` sits on the *map*, not on a list inside a record. `nil` marshals to `null` and decodes to `nil`; `[]` marshals to `[]` and decodes to `[]`; the absent key still means unread. Task 12's TypeScript parse must mirror the same three states: absent key  → unknown, `null` → unknown, `[]` → serves nothing.

`ModelEntry.SlotsShare` also needs a field comment stating it is an **allocation** — how many slots the model *may* use, never a count of its busy slots — because Task 3 fills it from engine output beside the `SlotsInUse` counter, and the confusion republishes the directory every sweep (ruling R9).
- One writer per field, and no merge helpers. The scanner's 2 s capacity fetch replaces **the whole record** for one engine; nothing else writes `CapacityByEngine`, so there is no partial-update problem to solve and no `WithXFrom` pair to get wrong. During Tasks 9-13 the legacy `modelsByEngine` / `loadedByEngine` / `downloadedByEngine` fields keep traveling beside it on their own 15 s cadence as their own fields — separate fields, not two producers of one record. Task 13 deletes the old fields; it does not create a second writer.
- Migration note for Tasks 9-13: `EngineCapacity` is the eventual home of what those three maps say today, so `ModelEntry` deliberately carries `Loaded` and `Downloaded` now, before anything reads them.

- [ ] **Step 1: Write the failing tests**

In `capacity_test.go`:

```go
func TestEngineCapacity_DecodesAnAbsentCounterAsUnknownRatherThanZero(t *testing.T)
func TestEngineCapacity_DecodesAReportedZeroAsZero(t *testing.T)
func TestEngineCapacity_DistinguishesAnUnreadEngineFromAnEngineServingNothing(t *testing.T)
func TestEngineCapacity_EqualConfigIgnoresSlotUsageAndQueueDepthButNotTheCeiling(t *testing.T)
```

and in `noderec_test.go`, extending the existing `Equals` case family (`:259-262`) and the nil-vs-empty family (`:298-304`):

```go
func TestDirectoryNodeEquals_FiresWhenTheSlotCeilingChanges(t *testing.T)
func TestDirectoryNodeEquals_IgnoresQueueDepthAndSlotUsage(t *testing.T)
func TestDirectoryNodeEquals_FiresWhenAModelBecomesResident(t *testing.T)
func TestDirectoryNodeEquals_DistinguishesNilCapacityMapFromAnEmptyOne(t *testing.T)
```

and one that travels the wire rather than comparing structs in memory — the in-memory family cannot catch a tag that collapses a state during marshaling, which is precisely the defect the previous paragraph prevents:

```go
func TestDirectoryNode_CapacitySurvivesAJSONRoundTripWithAnEmptyModelList(t *testing.T)
```

Marshal a `DirectoryNode` whose `CapacityByEngine` holds one record with `Models: []ModelEntry{}` and an unread second engine, unmarshal, and assert the first record is present with a non-nil empty `Models`, the second key is still absent, and a nil-pointer counter stayed nil.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/shared/noderec && go test ./... -run 'TestEngineCapacity|TestDirectoryNodeEquals' -v`
Expected: compile failure on `EngineCapacity`.

- [ ] **Step 3: Implement the types and the comparison rules**

`EqualConfig` compares `Engine`, `SlotsTotal`, `ContextPool`, and per-model `Name`/`Loaded`/`Downloaded`/`SlotsShare`/`ContextPerSlot`, in that order, treating nil and a pointer-to-zero as different; it ignores `SlotsInUse`, `QueueLength`, `InFlightEngine` and `ObservedAtUnix`. That split is the whole reason the type is not compared wholesale: `DirectoryNode.Equals` triggers a directory republish, and a queue depth must never cause one (`noderec.go:675-677`, "ignores utilization and used-memory measurements"). `Loaded` counts as config, not as a counter, because residency already republishes today through `LoadedByEngine` (`noderec.go:699-700`) and routing reads it. In `Equals`, add `maps.EqualFunc(n.CapacityByEngine, other.CapacityByEngine, EngineCapacity.EqualConfig)` guarded by the `(a == nil) == (b == nil)` idiom the sibling fields use.

`ModelEntry` rows are compared by `Name` in a stable order (sort by name inside `EqualConfig`) so a peer that reorders its list does not look like a change — this is the rule Task 12 mirrors in TypeScript.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd services/shared/noderec && go test ./... && gofmt -l capacity.go capacity_test.go noderec.go`
Expected: PASS and clean formatting.

- [ ] **Step 5: Commit**

```bash
git add services/shared/noderec/capacity.go services/shared/noderec/capacity_test.go services/shared/noderec/noderec.go services/shared/noderec/noderec_test.go
git commit -s -m "feat(shared): carry per-engine capacity on the directory node"
```

(Step 5 originally omitted `noderec_test.go`, which the four `TestDirectoryNodeEquals_*` cases in Step 1 live in; leaving it untracked commits a suite that does not exist for anyone checking out the commit.)

---

## Task 7: Fetch a Peer's Capacity on the Scanner's Two-Second Loop

**Two defects found by the controller reading `cc250186` (rulings R36 and R37) — both from mirroring
`applyModels`/`dispatchTelemetry`'s *shape* while their *meaning* differs. Both bind this task's fix round.**

`applyModels` may skip the store when nothing changed, because every field it writes is a config fact — if
nothing differs there is nothing to store. Capacity is different: its counters are the payload. Gating the
**store** on `DirectoryNode.Equals` (which delegates capacity to the config-only `EqualConfig`) therefore
discards every counter-only update: `slotsInUse`, `queueLength`, `inFlightEngine` and `observedAtUnix` freeze
at the last config change. Publication silence and storage are two different decisions, and only one comparator
is qualified to make each.

**Ruling R36 — store always; publish on any capacity difference including `observedAtUnix`; leave
`DirectoryNode.Equals` counter-blind.** `applyCapacity` writes the fetched map on every valid sweep and
returns `changed` for the publication decision only, computed from a comparison that includes the counters and
the sample's timestamp. `DirectoryNode.Equals` keeps ignoring utilization-class values, because it also serves
announcement dedup, `promote`, and change detection where load must not churn. Two comparisons, two names, two
purposes — deliberate, like R27's opposite retention modes. The timestamp is *not* noise: there is no periodic
directory resync (the broker pushes `discovery:nodes-changed` only on events, `broker.go:1281`, `:2511`), so
publication cadence is the only freshness mechanism, and a consumer's 10 s window is checked against
`observedAtUnix`. Publishing it every sweep is what makes a frozen producer **detectable** at the consumer —
which is exactly the failure mode this defect created. Excluding it would remove the one signal that catches a
stalled capacity path.

**Ruling R37 — the retry gate's `ok` means "the fetch worked", never "the directory changed".**
`refreshNodeTelemetryCandidates` returns true on a successful read; `refreshNodeCapacityOnce` returned
`changed`. Since `finish(ok=false)` increments `consecutiveFailures` and sets `retryAt = now +
telemetryRetryDelay(n)`, a healthy busy node whose only movement is counters was scored a failure and driven
into exponential backoff **because the cluster was working** — fetches back off to the maximum delay and
effectively stop. Return validity, not change.

Reviewer sharpening, accepted: this is not confined to busy nodes. With R36 also open, `changed` was false for
EVERY sweep unless a config fact moved, so a healthy steady cluster scored every fetch as a failure and all
nodes decayed to the 30 s backoff ceiling. Combined cost: counters never move AND are fetched 15x less often
than designed. Note the models path also returns `changed`, but `refreshModelsOnce` discards it because there
is no models retry gate — that is why copying it produced no symptom.

Two more Task 7 fix-round requirements from the same review: the existing drift test
(`...StaysSilentForQueueDrift`) pins the pre-R36 behavior and must be INVERTED, not deleted; and
`dispatchCapacity`'s trust filter (Local/Pinned only) had zero coverage because every unit test used
`seedEMNode`, whose identity is the zero value production never dispatches — an unverified-announcement test
is required (a filter that inverted would have shipped green).

Cost of R36, accepted and measured later: every capacity-bearing node republishes every 2 s while its
engine answers, so the broker fans a full snapshot out on that cadence. Task 14 must report directory
notification volume; Task 12's desktop merge must treat a capacity-only update as non-rendering churn.

**`promote()` will silently destroy everything this task writes (ruling R33, found by reading `directory.go`
before dispatch).** `directory.promote` replaces the stored record wholesale and preserves the fetched
inventories by naming them **one at a time**, gated on `sameModelSource(old, n)`:

```go
if sameModelSource(old, n) {
	n.Models, n.ModelsByEngine, n.LoadedByEngine = old.Models, old.ModelsByEngine, old.LoadedByEngine
	n.DownloadedByEngine = old.DownloadedByEngine
	n.Aliases = old.Aliases
}
```

`CapacityByEngine` is not in that list, and `promote()` runs on **every verified peer-info sample**
(`daemon.go:759`), so without a deliberate change the capacity a 2 s fetch just wrote is wiped by the next
peer-info arrival — capacity appears, vanishes, appears, and the scheduler sees an engine that reports
capacity and then does not. That is strictly worse than never fetching it, and no test of the fetch path will
catch it: it needs a test of the *promote* path. Three requirements follow, each needing its own test:

1. `promote()` preserves `CapacityByEngine` from the stored record exactly like the inventories, with the
   same reasoning written down.
2. It is **dropped** when `sameModelSource` says the engine-manager endpoint changed — carrying capacity
   across to a different port would attribute one endpoint's answer to another, which is the reason the
   inventories are gated there and not preserved unconditionally.
3. A test that drives the real sequence — capacity applied, then a peer-info `promote` for the same node —
   and asserts the capacity survives, and a second one asserting it is gone after an endpoint change.

**Files:**
- Create: `services/nvpair-node-scanner/enginestate.go`, `services/nvpair-node-scanner/enginestate_test.go`, `services/tests/capacity_http_test.go`
- Modify: `services/nvpair-node-scanner/daemon.go` (`:87-94`, `:162-165`, `:181-231`, `:1266-1330`, `:1361-1446`), `services/nvpair-node-scanner/directory.go` (`:119-148`, `:235-263`), `services/nvpair-node-scanner/enrich_hosts.go` (`:17-31`)

**Interfaces:**
- Consumes: `clustertrust.NewPeerClientPool(mesh, timeout)` pattern (`daemon.go:388`), `telemetryRetryGate` (`daemon.go:243-326`), `hostMemory` + `askRemembered` (`enrich_hosts.go:48-146`), `mesh.VerifyPeerCertificate` re-check (`daemon.go:1302-1308`), `noderec.ServiceEngineManager` as the service key whose port is fetched, and `DirectoryNode.EngineCapacity` (Task 6).
- Produces: `const capacityFetchTimeout = 1500 * time.Millisecond` (must stay under the 2 s tick it rides); `func (d *Daemon) fetchEngineCapacity(ctx context.Context, ip string, port int, clusterUUID string) (map[string]noderec.EngineCapacity, bool)`, unmarshalling engine-manager's `{"engines":{...}}` document **straight into the shared type** — no local decode struct — and setting each record's `Engine` from its map key, since the wire value carries no `engine` field; `func (d *Directory) applyCapacity(hostUUID, ip string, emPort int, samples map[string]noderec.EngineCapacity) (noderec.DirectoryNode, bool)`; a dedicated `capacityRetries telemetryRetryGate` and `capacityHosts hostMemory`, independent of the telemetry and models gates for exactly the reason the existing pair is independent (`daemon.go:159-165`). No new timer: the fetch is dispatched from the existing per-node telemetry loop, which is already jittered ±250 ms per node (`telemetryIntervalForNode`, `daemon.go:1369-1381`), so peers cannot synchronize onto a peer's port.
- Deliberate: this does **not** replace the 15 s `/v1/models` sweep. The scanner replaces the **whole** per-engine capacity record on the 2 s loop and touches nothing else; `EqualConfig` is what keeps that loop from republishing the directory every two seconds. The three legacy name maps keep traveling on their own sweep as their own fields until Task 13 deletes them, so there is never a second writer of the same record.

- [ ] **Step 1: Write the failing tests**

```go
func TestFetchEngineCapacity_UsesNoPlaintextFallbackForAPeer(t *testing.T)
func TestFetchEngineCapacity_RejectsAPeerCertificateThatNoLongerMatchesThePin(t *testing.T)
func TestApplyCapacity_KeepsThePreviousSampleWhenAPeerFails(t *testing.T)
func TestApplyCapacity_FiresNodeUpdatedForACeilingChangeAndStaysSilentForQueueDrift(t *testing.T)
func TestApplyCapacity_IgnoresCapacityFromADifferentEnginePort(t *testing.T)
```

Use the existing stub-peer HTTP helpers in `refresh_test.go`/`daemon_test.go`. The fourth test is the Review Focus #4 pin: `slotsTotal` 8→4 emits `discovery:node-updated`; `queueLength` 0→7 emits nothing. The fifth is the port-identity guard the models path already uses (`directory.go:242-245`).

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/nvpair-node-scanner && go test ./... -run 'TestFetchEngineCapacity|TestApplyCapacity' -v`
Expected: compile failure on `fetchEngineCapacity`.

- [ ] **Step 3: Implement the fetch and the fold**

Mirror `fetchModels` (`daemon.go:1271-1310`) including the `io.LimitReader` bound (use 256 KiB — a capacity body is a few hundred bytes) and the post-read certificate verification. Add `refreshNodeCapacityOnce` beside `refreshNodeModels` in the **2 s** loop (`dispatchTelemetry`, `daemon.go:1406-1446`), claimed through `capacityRetries` so a slow peer backs off on its own schedule rather than through the telemetry gate. Stamp each incoming sample with local receipt time and set `ObservedAtUnix` from it, so a peer's clock cannot make capacity look fresher than it is.

The request path is a string in one module and a const in another (`engineCapacityPath` in engine-manager, Task 5), so nothing at compile time ties them together. Pin it with a cross-process test rather than a comment: create `services/tests/capacity_http_test.go` on the model of `services/tests/models_http_test.go:28-52`, which already stands up a stub engine-manager over loopback HTTP and asserts the inventory arrives through the real scanner and broker. Serve the capacity document there and assert the scanner lands it in `DirectoryNode.CapacityByEngine`; a renamed path on either side fails that test instead of silently reporting nothing forever.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd services/nvpair-node-scanner && go test ./... && gofmt -l enginestate.go enginestate_test.go daemon.go directory.go enrich_hosts.go`
Expected: all packages PASS; `gofmt -l` prints nothing.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-node-scanner/enginestate*.go services/nvpair-node-scanner/daemon.go services/nvpair-node-scanner/directory.go services/nvpair-node-scanner/enrich_hosts.go
git commit -s -m "feat(node-scanner): pull peer engine capacity on the two-second telemetry loop"
```

---

## Task 8: Let the Local Node's Own Capacity Win, and Keep It Out of the Proxy's Cluster View
**Two things the controller verified before dispatch, so this task does not repeat Task 7's mistake.**
`relay.Directory.Apply` (`relay/relay.go:176-195`) stores the incoming node **unconditionally** — no equality
check — so there is no R36 hazard at the broker boundary today. Do not "optimize" that with a comparison: a
`DirectoryNode.Equals` guard added here would freeze capacity for the third time in this plan. The task's
capacity work is the two projections plus the local-wins rule; the fan-out path is not the problem.

**Ruling R39 — the scanner must drop `localCapacity` when the local engine-manager service disappears.**
`publishSelfLocked` folds the cached local capacity into the rebuilt local record, and the cache is never
cleared, so if the engine-manager unregisters (or re-registers on another port) the fold restores capacity
belonging to the previous endpoint — attributed to a service that is no longer there, and the R36 fix means it
is then republished every sweep instead of sitting quietly. `localModels` has the same gap and is NOT the
precedent to copy here: a models list is a name inventory that the next fetch replaces wholesale within one
models sweep (15 s), whereas capacity now publishes every 2 s, so a stale fold is actively propagated. The
rule: fold the cache only while the local record still advertises the engine-manager service; drop capacity
(the whole map, not individual keys) the moment it is gone, so the record reads as "not read" — R35's
first row, which every consumer already treats as no opinion. Needs its own test: local capacity present,
engine-manager service removed from the local record, rebuild ⇒ capacity absent, not the stale map.

**Files:**
- Modify: `services/nvpair-node-scanner/daemon.go` (`:1558-1568` local caching), `services/nvpair-ui-broker/discovery.go` (`:63-80`, `:112-115`, `:457-460`, `:750-858`), `services/nvpair-ui-broker/relay/relay.go` (`:82-158`)
- Test: `services/nvpair-ui-broker/discovery_test.go`, `services/nvpair-node-scanner/daemon_test.go`

**Interfaces:**
- Consumes: `DirectoryNode.CapacityByEngine` (Task 6), the scanner's local-models cache precedent `d.localModels` (`daemon.go:1562-1564`), `relay.Directory.Apply` (`relay/relay.go:176`), `toAvailable` (`discovery.go:457-460`).
- Produces: `EnrichedNode.CapacityByEngine map[string]noderec.EngineCapacity` and `AvailableNode.CapacityByEngine map[string]noderec.EngineCapacity` (`json:"capacityByEngine,omitempty"`) — the broker reuses the `noderec` type directly here, exactly as it already does for `IdentityVerification` (`broker.go:76`) and `Info *noderec.NodeInfo` (`:131`), so there is no second wire struct to keep in step. Local capacity is written by the scanner from the **loopback** fetch only, and `handleNotify`'s fold (`discovery.go:782-794`) refuses a peer-sourced capacity entry for the local `hostUuid`.
- Constraint that must survive: the broker fans `NodeTelemetry` to the scheduler and to nothing else, and capacity does **not** gain a new fan-out here. The proxy receives capacity solely because `discovery:nodes` already carries whole `DirectoryNode`s (`facade.go:330-346`), which is exactly the §6.4 Class A route; nothing adds capacity to a telemetry frame. The scheduler needs no new frame either: its feed is `schedulingSnapshot()` (`broker.go:2518-2533` → `discoveryStore.SchedulingSnapshot()`, `discovery.go:384-390`), and that mode filters **nodes**, not fields — the same `AvailableNode` projection Task 8 widens, which is what lets Task 10 read capacity off the notification the scheduler already subscribes to.

- [ ] **Step 1: Write the failing tests**

```go
func TestHandleNotify_KeepsLocalCapacityWhenAPeerReportsTheSameHostUUID(t *testing.T)
func TestToAvailable_ProjectsCapacityWithoutCopyingTelemetryToAClient(t *testing.T)
func TestRelayDirectory_PreservesCapacityThroughAFullSnapshot(t *testing.T)
```

First is Review Focus #3: seed the local node with `slotsTotal=8`, apply a peer-sourced node claiming the same `hostUuid` with `slotsTotal=1`, assert the directory keeps 8 and logs at debug. Second asserts an `AvailableNode` carries `capacityByEngine` but the telemetry cache is untouched. Third round-trips `GetNodesResult` and compares.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/nvpair-ui-broker && go test ./... -run 'TestHandleNotify_KeepsLocalCapacity|TestToAvailable_ProjectsCapacity|TestRelayDirectory_PreservesCapacity' -v`
Expected: FAIL — the field does not exist on the projections.

- [ ] **Step 3: Implement the projections and the local-wins rule**

Thread the field through `directoryToEnriched` and `toAvailable` the way `DownloadedByEngine` already is, keeping the `omitempty` and nil-vs-empty semantics those fields document. In the scanner, populate local capacity from the loopback read (a `d.localCapacity` beside `d.localModels`) and never route it through the peer path, so the ordering rule is enforced at the producer and re-asserted at the fold.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd services/nvpair-ui-broker && go test ./... && cd ../nvpair-node-scanner && go test ./...`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-ui-broker/discovery.go services/nvpair-ui-broker/discovery_test.go services/nvpair-ui-broker/relay/relay.go services/nvpair-node-scanner/daemon.go services/nvpair-node-scanner/daemon_test.go
git commit -s -m "feat(ui-broker): carry engine capacity to clients while local answers win"
```

---

## Task 9: Point the Proxy's Owner Gate at Capacity Records

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (`subscribedToNode` `:2749-2792`, `nodeAdvertisesModel` `:2456-2474`, `resolveCandidates` `:2165-2175`), `services/nvpair-proxy/discovery.go` (`:33-62`, `:167-171`, `:198-213`), `services/nvpair-proxy/facade.go` (`:330-346`)
- Test: `services/nvpair-proxy/subscribed_test.go`, `services/nvpair-proxy/engines_test.go`, `services/nvpair-proxy/priority_test.go`, `services/nvpair-proxy/failover_test.go`

**Interfaces:**
- Consumes: `DirectoryNode.EngineCapacity(engine)` (Task 6) alongside `DirectoryNode.EngineModels` (unchanged in this task, so dual-engine attribution and its documented nil-map fallback keep working — Review Focus #5).

**The gate's decision table is binding (ruling R35), because the worst regression in this plan lives in one
of its cells.** Only two engines have a capacity reader — `readEngineCapacity` dispatches on `llamacpp` and
`vllm` (`enginestate.go:108-111`), and **only the llama.cpp reader ever writes per-model rows**
(`enginestate_llamacpp.go:188`). So for Ollama and LM Studio — the common case on real clusters — a capacity
record carries no rows at all, permanently, not just during a migration. The gate therefore reads:

| Capacity state for that engine | Meaning | Gate |
|---|---|---|
| record absent | engine not read / not installed here | defer to `EngineModels` |
| record present, `Models` nil | inventory **not read** | defer to `EngineModels` |
| record present, `Models: []` | inventory read, engine serves **nothing** | **not an owner** |
| `Models` non-empty | authoritative inventory | owner iff the model is listed |

`[]` and `nil` are the whole difference between "authoritative empty" and "no opinion", and the proxy cannot
tell them apart from a decoded slice — so the producer must keep them distinct (Task 5 round 2 fixes the one
path that conflated them: a `GET /models` transport failure published `[]`, which under this table would make
a transient blip reject a real owner and answer `502` with zero upstream dials). Pin all four cells as named
subtests, and pin the blip case explicitly: a node whose capacity record has `Models: null` must still be
dispatched to on the strength of `EngineModels`.

**Ruling R40 (amended after verification) — capacity must never be attributed to an address that did not
measure it, and the relay is where that bites.** Task 8's review believed a refused clone claim leaves TWO relay
entries for one host. It does not. `discovery.go:846-851` explicitly retires the previous `DiscoveryRecordID`
from the relay whenever an event's record ID differs, so after a cloned peer claim of this host's own UUID the
relay holds exactly **one** entry for that UUID — the **clone's** record, carrying the clone's address and,
because Task 8 carries the local map into both folds, **this host's capacity map**. That is not a dedup problem;
it is a false statement. And it reaches the proxy directly: `relaysub.go` makes `relay.Directory` the source of
the `discovery:nodes` snapshots the proxy consumes, the subscription filter is service-only
(`noderec.SubscribeParams` has no host dimension), the proxy admits `Local` and trusted `Pinned` records
(`proxy.go:2753-2760`), and its overlay keys by `ID: n.HostUUID` with the record's `IP` and `Addresses`
(`proxy.go:2775-2785`). So the moment Task 9 makes the owner gate read capacity, that gate sees this host's own
UUID owning this host's models at an address that never served them.

Required behavior, asymmetric and deliberate:

- **Relay copy** (what routing acts on): a non-`Local` claim of a `HostUUID` this broker remembers as local
  carries **no capacity map at all** — neither ours nor the peer's. `nil` is R35's second row, "no opinion, keep
  what you knew", so the gate defers to `EngineModels` and a contested identity creates no new ownership claim.
  Simply not carrying OUR map is not enough: that would leave the peer's own measurements attributed to our UUID
  instead, which is the same lie in the other direction.
- **Client-store copy** (what the desktop renders): keep carrying the local map. The store is a view of this
  host's identity, the desktop does not route on it, and showing this host's capacity under this host's UUID is
  true.

**Task 8's review praised an assertion that must now be reversed**: `discovery_test.go:1125`, "the relay view of
this host's UUID states only this host's answer". That assertion encodes the wrong behavior and must be inverted
— assert the relay entry states **no** capacity for a contested identity — with the reasoning written at the
assertion. This is the second time in this plan a fix round has had to invert a test that pinned behavior later
ruled wrong (Task 7's queue-drift pin was the first); both were tests faithfully encoding what the code did at
the time, which is exactly why a ruling has to name them.

Not in scope, and reported separately: the address half of this conflict is pre-existing and unrelated to
capacity — after a clone claim, this host's own proxy overlay points at the clone's address for this host's
UUID, and the two records flap as each side republishes. Do not attempt to fix relay slot precedence for
name/IP/telemetry inside this branch; Task 9's job is to make sure capacity does not turn that pre-existing
confusion into routing.

**Ruling R41 (forced by Task 9's own concern, verified before accepting) — the llama.cpp capacity
reader must emit a row for every model the engine itself lists, not only the resident ones, because
R35's row four makes row-absence an exclusion and a downloaded-but-idle GGUF would otherwise 502.**
Task 9 implemented R35 verbatim, and the plan then walked into a defect it had itself documented. The
facts, each verified by reading the code:

- llama.cpp declares no `advertised_models` mode, so its `EngineModels` comes from `list_models`,
  which is `GET /models` result array `data`, field `id`, **unfiltered** (manifest
  `list_models`; `models.go:241` feeds `downloaded` from the same sweep). Statuses the pinned router
  emits: `loading`, `loaded`, `sleeping`, `downloaded`, `downloading`, `unloaded`
  (`enginestate_llamacpp.go:66`).
- The capacity reader keeps only `loaded` and `sleeping` (`enginestate_llamacpp.go:121`) — designed
  that way because a row was conceived as a *slot* record (Task 3's presence ruling).
- Both inventories therefore read the **same** `GET /models`; they differ only by status filter. The
  name inventory is not "slower information" about llama.cpp, it is the same endpoint minus cold rows.
- R35's row four then says: rows non-empty and model unlisted → **not an owner**. So on a llama.cpp
  router — whose entire managed-cache mode exists to cold-load a requested model that is on disk but
  has no child process — every downloaded-but-idle model becomes a local `502` with zero upstream
  dials. On a single-node cluster that is the routine morning state after `--sleep-idle-seconds`
  evicts a child, and it contradicts the spec: the spec lets VRAM **gate cold loads**, which
  presupposes cold loads are routable.
- `noderec`'s own `ModelEntry` comment already states the correct principle: "**Absence is never
  evidence a model is off disk**: `DirectoryNode.DownloadedByEngine` is the disk inventory," and
  describes exactly this producer: "A row for a downloaded-but-not-loaded model is written by a
  producer that read `status.value == "downloaded"` from the engine, and that producer sets
  `Downloaded` from what it read." R30's Task 13 block pre-authorized the fix as its option (a) and
  noted it is representable today because every counter on the row is a pointer.

**Ruled: execute option (a) now, in Task 9's fix round, not at Task 13.** R30 scheduled the choice
against a deletion, but R35 makes the same gap actionable eight tasks earlier; deferring it would
ship a regression through PR B for eight tasks to fix. One row per engine-listed model with facts as
read and no facts invented:

| `status.value` | `Loaded` | `Downloaded` | slot facts | per-model HTTP |
|---|---|---|---|---|
| `loaded` | true | true | as today | as today (`/slots`, `/props`) |
| `sleeping` | true | true | cached props, as today | `/props` only, as today |
| `loading` | false | true | nil | **none** |
| `downloaded`, `unloaded` | false | true | nil | **none** |
| `downloading` | false | false | nil | **none** |
| unrecognized | — | — | — | unchanged: excluded, sweep marked unrecognized |

`Loaded` stays "resident in memory" (sleeping counts, as today — the wire comment already says so).
`Downloaded:false` for `downloading` is the honest statement: the engine says the file is incomplete.
Cold rows are **listed**, so R35's row four owns them — which keeps today's routability (the name
list included them) while the row itself now says cold, which is exactly the residency fact Task 10's
scheduler must rank on and the fact §VRAM-gating needs. R35's table is **unchanged**; its "Models
non-empty" row simply now means what the engine said, not what the slot reader kept.

**Hard rule: the sweep must never wake a model.** A non-resident row may not cause any
`/slots?model=` or `/props?model=` request — those are child-scoped and a query through the router
can start a child. Cold rows come only from the `GET /models` data the sweep already performed. This
is load-bearing, not hygiene: the scanner fetches every ~2 s, so a wake-on-read would keep every
downloaded model permanently resident. Pin it (a fake engine that counts per-model queries).

Correct the gate's written rationale while in there: "a union would put requests against an engine
that has already let the model go" is true only of a model **off disk**; a disk-present model is
still served by the engine's own statement, via on-demand load. And update `ModelEntry`'s "written
by no producer yet" note — R29 amended: `Downloaded` now has a producer filling true/false as above.

Rejected alternative (recorded so it doesn't return): have the proxy's gate consult
`DirectoryNode.DownloadedByEngine` as a second authority. It fixes today's bug while making the
split permanent — ownership would need two records forever, which is precisely what Task 13's
"exactly one record describes what this engine serves here" forbids, and both fields are the same
sweep anyway.

Task 13's R30 block is thereby updated: option (a) was executed at Task 9's fix round (R41), so its
remaining decision is only whether `downloadedByEngine` (and the other name inventories) may go once
consumers are moved, with `Downloaded` populated by that same reader.

**Ruling R38 — Task 9's proxy overlay must store every received capacity record and use `EqualConfig` only to
decide whether to *act*, never whether to *keep*.** This is R36 wearing a different hat, and the plan's own
Task 9 interface line invites the bug: "`nodeEqual` compares `Capacity.EqualConfig`". `EqualConfig` ignores
`SlotsInUse`, `QueueLength`, `InFlightEngine` and `ObservedAtUnix`, so if the overlay's update path skips the
store when `EqualConfig` says "unchanged", the proxy's counters freeze exactly as the scanner's did — and the
saturation gate that motivated this stage reads a statue for the third time. Pin it the way Task 7 now pins it:
a counter-only update must leave the stored record showing the new counters, while whatever action `nodeEqual`
gates (re-subscribe, overlay rebuild) stays silent. Note both current `DirectoryNode.Equals` call sites
(`directory.go:144` promote, `:223` local node-info) carry capacity through unchanged, so counter-blindness is
not load-bearing there today — Task 9 is where this comparator next decides something real.
- Produces: proxy `Node` gains `Capacity noderec.EngineCapacity` (`json:"capacity,omitempty"`) and `nodeEqual` compares `Capacity.EqualConfig`; `func (p *proxy) nodeAdvertisesModel(profile engineProfile, node Node, model string) bool` keeps its signature and now consults the structured entries first, falling back to `Node.Models` **only** for a node whose `capacityByEngine` is absent (a pre-capacity peer); and a new `func (p *proxy) nodeSlotCeiling(profile engineProfile, node Node, model string) (int, bool)` returning `false` when the engine reports no ceiling. Task 13 deletes `Node.Models` and the fallback branch.

- [ ] **Step 1: Write the failing tests**

```go
func TestNodeAdvertisesModel_AcceptsAOwnerNamedOnlyInCapacityRecords(t *testing.T)
func TestNodeAdvertisesModel_RejectsANodeWhoseCapacityRecordsDoNotListTheModel(t *testing.T)
func TestNodeSlotCeiling_ReturnsNotKnownWhenTheEngineReportsNoCeiling(t *testing.T)
func TestNodeSlotCeiling_ReturnsThePerModelShareCappedByTheProcessPool(t *testing.T)
func TestResolveCandidates_StillDispatchesToASoleOwnerInsteadOfReturningNoOwner(t *testing.T)
```

Second test is the sharp edge: a node with a **non-empty** capacity map that does not name the model must be ineligible (that is the new authority), while a node with **no** capacity map at all keeps today's behavior. Fourth pins the two-scope rule from the spec's §6.2: engine `slotsTotal: 4` with model `slotsShare: 8` yields 4. Fifth asserts one owner present ⇒ one dispatch attempted, no local 502.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/nvpair-proxy && go test ./... -run 'TestNodeAdvertisesModel_|TestNodeSlotCeiling|TestResolveCandidates_StillDispatches' -v`
Expected: FAIL — no `Capacity` field on `Node`.

- [ ] **Step 3: Implement the projection and the gate**

Project capacity in `subscribedToNode` from the same `DirectoryNode` the `EngineModels` call already reads (`proxy.go:2790`). Keep `nodeAdvertisesModel`'s name-normalization step (`normalizeModel`, `engines.go:307-337`) exactly where it is, applied to both the legacy list and the new entries, so identity behavior is unchanged here and stage 3 can replace it deliberately. Add the ceiling helper with the min-of-two-scopes rule and no other logic; **do not** add any filtering, ordering or exclusion to `resolveCandidates` in this task.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd services/nvpair-proxy && go test ./... -run 'TestNodeAdvertisesModel|TestNodeSlotCeiling|TestResolveCandidates|TestSubscribed|TestPriority|TestReserveCandidate' -v`
Expected: all PASS, including `TestResolveCandidates_FiltersBeforeSelectionAndPriority` (`priority_test.go:84`) and the whole reservation suite unchanged.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-proxy/proxy.go services/nvpair-proxy/discovery.go services/nvpair-proxy/facade.go services/nvpair-proxy/subscribed_test.go services/nvpair-proxy/engines_test.go services/nvpair-proxy/priority_test.go
git commit -s -m "feat(proxy): read model ownership and slot ceilings from engine capacity"
```

---

## Task 10: Give the Scheduler a Capacity Input, Without Letting It Rank on It

**Files:**
- Modify: `services/nvpair-job-scheduler/state.go` (`availableNode` mirror `:38-41`, `applyNodesChanged` `:63-90`), `services/nvpair-job-scheduler/manager.go` (a `capacity` field beside `telemetry`, plus the accessor), `services/nvpair-job-scheduler/schedule.go` (`status`/`statusResult` `:153-173`)
- Test: `services/nvpair-job-scheduler/state_test.go`, `services/nvpair-job-scheduler/schedule_test.go`, `services/tests/scheduler_interop_test.go`

**Interfaces:**
- Consumes: `AvailableNode.CapacityByEngine` (Task 8) arriving on the notification the scheduler **already subscribes to**. `Manager.handleMessage` already has `case "discovery:nodes-changed"` (`manager.go:133`) and `applyNodesChanged` already decodes a bare array of `availableNode`; that mirror struct is deliberately minimal today (`ID`, `HostUUID` only), so this task widens the mirror rather than adding a method. **No broker change and no new wire method here** — inventing a `scheduler:engine-capacity` frame would be a second path to a fact the scheduler is already being handed.
- Freshness: `capacityFreshness = 10 * time.Second`, the same window as `gpuTelemetryFreshness` (`telemetry.go:15`), because both are refreshed by the scanner's 2 s loop and 10 s is that existing code's judgment about how many missed polls to tolerate.
- Produces: `Manager.capacity map[string]map[string]noderec.EngineCapacity` guarded by the manager's existing `mu` (the same lock `applyTelemetryAt` takes, `telemetry.go:49`); `func (m *Manager) engineCapacityFor(hostUUID string) map[string]noderec.EngineCapacity`, returning `nil` for an absent **or stale** host; and a `capacity` section on `scheduler:get-status` mirroring how `emitted` is surfaced, so stage-1 measurement can read what the scheduler believes. **`rank()` must produce byte-identical output to before this task** — that is the test.
- Deliberate: `applyNodesChanged`'s `changed` return must keep meaning "the node universe changed". A capacity-only change must **not** set it, or every 2 s peer refresh triggers `recomputeAll` and the scheduler emits churn for a fact nothing ranks on.

- [ ] **Step 1: Write the failing tests**

`services/nvpair-job-scheduler/schedule_test.go` and `state_test.go`, reusing `mgrWith` and `capRW` (`schedule_test.go:28-83`, `:112`) and the existing keying test `TestApplyNodesChanged_KeysByHostUUID` (`schedule_test.go:132`):

```go
func TestRank_OrderIsUnchangedByCapacityFactsAlone(t *testing.T)
func TestApplyNodesChanged_StoresCapacityKeyedByHostUUIDAndReplacesTheWholeEngineSet(t *testing.T)
func TestApplyNodesChanged_DoesNotAskForARecomputeForACapacityOnlyChange(t *testing.T)
func TestEngineCapacityFor_TreatsAStaleSampleAsAbsentRatherThanUnbounded(t *testing.T)
```

First: build the same three-node fixture as `TestRank_CombinesPendingAndGPUPressure` (`:176`), feed capacity, and assert the emitted `NodeRank` structs are identical to the same fixture without capacity. Second: two snapshots for one host, the second omitting an engine entirely ⇒ that engine is gone from the accessor, not merged with the previous sample. Third: the second snapshot differs only in `slotsInUse` ⇒ `applyNodesChanged` returns `false`. Fourth: `observedAtUnix` older than `capacityFreshness` ⇒ accessor returns `nil`, and `nil` must be indistinguishable from "host absent" at every call site.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/nvpair-job-scheduler && go test ./... -run 'TestRank_OrderIsUnchanged|TestApplyNodesChanged_|TestEngineCapacityFor' -v`
Expected: FAIL — `availableNode` has no capacity field and `engineCapacityFor` does not exist.

- [ ] **Step 3: Implement the input path**

Add `CapacityByEngine map[string]noderec.EngineCapacity `json:"capacityByEngine,omitempty"`` to the `availableNode` mirror and store it inside the loop `applyNodesChanged` already runs, under the same `m.mu` section that swaps `m.nodes` (`state.go:74-90`) so the capacity map and the node set can never disagree. Keep the `changed` computation on the node-set comparison only. Stamp receipt time when storing and compare against it later, exactly as `applyTelemetryAt` normalizes age at receipt (`telemetry.go:45-46`) — a peer's clock is never the reference. Add the `capacity` section to `statusResult` beside `emitted`.

- [ ] **Step 4: Run the tests, including across processes**

```bash
cd services/nvpair-job-scheduler && go test ./...
cd ../tests && go test ./... -run TestRank -v
```
Expected: all PASS; the interop burst test `TestProxy_DistributesConcurrentRequestsAcrossNodes` (`scheduler_interop_test.go:274`) still passes, which is the proof placement did not move. Confirm with `-v` that the interop test ran rather than skipping on a port collision.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-job-scheduler/ services/tests/scheduler_interop_test.go
git commit -s -m "feat(scheduler): record engine capacity from the discovery feed without ranking on it"
```

---

## Task 11: Make the Proxy's Own Decisions Readable

These four are stage 1's measurement instruments (§8.1). They ship together because none of them is useful alone: the model field makes per-`(node, model)` splits possible, the peak ledger turns "we never saw more than one at a time" into a number, the dump makes the proxy's decisions readable from a log bundle, and the RPCs make the same numbers callable.

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (`RequestEvent` `:138-148`, `bufferBodyAndModel` `:232-255`, the coalesced `nodeactivity.Reporter` as the interval precedent `:384`/`:442`, the `resolveCandidates resolved` debug line `:2200`, the reservation ledger and `coolUntil` around `:2307`-`:2332`, the addressed-method switch whose cases run `:2884-3096`), `services/nvpair-ui-broker/engineproxy.go` (`:568-586`, where the broker answers `get-status` itself), `services/nvpair-ui-broker/broker.go` (`cachePrioritySnapshot` `:1935-1947` for the generation the dump must name), `services/nvpair-job-scheduler/schedule.go` (`status`/`statusResult` `:153-173`)
- Test: `services/nvpair-proxy/proxy_test.go`, `services/nvpair-proxy/routingdiagnostics_test.go` (create), `services/nvpair-ui-broker/scheduler_test.go`, `desktop/docs/service-contract-exceptions.json`

**Interfaces:**
- Consumes: `nodeactivity.Reporter`'s coalesced-interval pattern (`proxy.go:442`), the generation counter `cachePrioritySnapshot` maintains, and each proxy's existing reservations/`coolUntil` state.
- Produces:
  - `RequestEvent.Model string `json:"model,omitempty"`` — the model the request named, taken from the `model` already returned by `bufferBodyAndModel` (`proxy.go:232`). No path beyond the existing one, no body, no messages.
  - A per-`(nodeID, model)` **observed-concurrency peak**: the highest simultaneous in-flight count PAIR itself has sent, kept in the proxy's existing ledger and reset only by a proxy restart. This is a measurement, not a ceiling: it is a floor on what an engine demonstrably handled, and it is the number stage 2 uses when an engine reports no ceiling at all.
  - `routing/diagnostics`, a read-only method on the proxy's addressed switch returning `{generation, appliedAt, engines: [{engine, order: [nodeId], reservations: [{nodeId, count}], cooling: [{nodeId, untilUnix}], capacity: [engineCapacity], observedPeak: [{nodeId, model, peak}]}]`. The broker needs **no new relay code**: any `<component>:<method>` it does not own is forwarded verbatim to that engine's proxy (`broker.go:3558-3570`), so `llamacpp-proxy:routing/diagnostics` works the moment the proxy handles it. The broker answers `get-status` locally with readiness and port only (`engineproxy.go:578-586`), which is why this is a separate method and not an extension of that one.
  - `scheduler:get-status` relayed by the broker — genuinely new code, since the broker has no `scheduler:` case at all today — so the scheduler's per-engine rankings and the new capacity section become callable.
  - One `slog.Debug` line per 30 s tick, `proxy routing snapshot`, carrying generation, engine → ordered node IDs, reservation counts, cooling node IDs, and the observed peaks. **The log is the primary read path in stage 1**: the desktop owns the live broker's stdio, so pipe-stdio calls (`docs/building.mdx:203-215`) only reach a standalone broker with no traffic. Everything Task 14 tabulates must therefore be in this line.

- [ ] **Step 1: Write the failing tests**

```go
func TestRequestEvent_CarriesTheRequestedModelForEveryRoutedRequest(t *testing.T)
func TestRequestEvent_OmitsModelForAModellessRouteInsteadOfGuessing(t *testing.T)
func TestInFlightLedger_RecordsTheHighestConcurrencyItHasSeenPerNodeAndModel(t *testing.T)
func TestRoutingDiagnostics_ReportsTheAppliedGenerationReservationsAndCooling(t *testing.T)
func TestRoutingDiagnostics_NeverIncludesPromptMessageOrBodyContent(t *testing.T)
```

Third test: hold three requests in flight at once against one fake upstream and assert the peak for that `(node, model)` is 3 while a model that only ever ran one at a time reads 1 — a peak that never rises above 1 on a busy node is the bug this catches. Fifth test is the logging rule as a test: run a request with a distinctive marker in the message content, call `routing/diagnostics`, and assert the marker appears nowhere in the marshalled response.

and in `services/nvpair-ui-broker/scheduler_test.go`, beside `TestRepushPriority_DeliversCompleteSnapshotToReplacementProxy` (`:260`):

```go
func TestRelaySchedulerGetStatus_ReturnsTheSchedulersPerEngineRankings(t *testing.T)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/nvpair-proxy && go test ./... -run 'TestRequestEvent_|TestInFlightLedger|TestRoutingDiagnostics' -v`
Expected: FAIL — no `Model` field, no peak accessor, unknown method for `routing/diagnostics`.

- [ ] **Step 3: Implement the four instruments**

Populate `RequestEvent.Model` where `Duration`/`TTFB` are stamped, not at ingress, so a request that fails before candidate resolution still reports its model. Extend the existing `resolveCandidates resolved` line (`proxy.go:2200`) to include the request's model and the **ordered candidate IDs**, which today prints only counts. Add the peak as a counter beside the existing reservation increment/decrement pair so it cannot drift from what was actually dispatched. Add `routing/diagnostics` as a `case` in the addressed-method switch — it reads only the proxy's own state and performs no fetch. In the broker, add the `scheduler:` relay case next to the other worker relays.

- [ ] **Step 4: Run the tests, register the new methods, and refresh the generated doc**

Both `routing/diagnostics` and the `scheduler:get-status` relay are handled-but-not-rendered, so each needs a one-sentence `ignoredMethods` entry in `desktop/docs/service-contract-exceptions.json` (see `proxy/request` and `schedule:priority` for the house style). Then:

```bash
cd services/nvpair-proxy && go test ./...
cd ../nvpair-ui-broker && go test ./...
cd ../../desktop && npm run service-contracts:write && npm run service-contracts:check
```
Expected: PASS, and `service-contracts:write` regenerates `desktop/docs/services-api.md` to list both methods — commit that regenerated file; it is generated, never hand-edited.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-proxy/ services/nvpair-ui-broker/ services/nvpair-job-scheduler/ desktop/docs/services-api.md desktop/docs/service-contract-exceptions.json
git commit -s -m "feat(proxy,ui-broker): make routing decisions and capacity readable"
```

---

## Task 12: Migrate the TUI and the Desktop Bridge to the Structured Records

**Files:**
- Modify: `services/nvpair-tui/ui/nodeswire.go` (`:18-64`), `services/nvpair-tui/ui/nodesmodel.go` (`:128-131`, `:166-186`), `services/nvpair-tui/ui/nodedetail.go` (`:290-302`, `:433-449`, `:2016-2084`, `:2310-2327`, `:2385-2426`), `services/nvpair-tui/ui/nodes.go` (`:1461-1477`); `desktop/src/electron/service-bridge/modular-state.ts` (`:157-190`, `:301-309`, `:467-474`, `:863-880`, `:911-955`, `:2039-2072`, `:2128-2224`, `:2717-2755`, `:2866-2872`), `desktop/src/electron/service-bridge/modular-supervisor.ts` (only if the local-node self-stamp needs it — capacity arrives on the discovery snapshot, so usually no change here)
- Test: `services/nvpair-tui/ui/nodesmodel_test.go`, `services/nvpair-tui/ui/nodedetail_test.go`, `services/nvpair-tui/ui/nodes_test.go`, `desktop/tests/modular/proxy-engine-identity.test.ts`, `desktop/tests/modular/remote-vllm-models.test.ts`, `desktop/tests/modular/local-vllm-inventory.test.ts`, `desktop/tests/modular/strata-peer-loaded-row.test.ts`, `desktop/tests/modular/lmstudio-stale-model.test.ts`

**Interfaces:**
- Consumes: `AvailableNode.capacityByEngine` (Task 8).
- Produces: TUI `nodeRow` and `availableNode` gain `capacityByEngine map[string]noderec.EngineCapacity`; `nodedetail`'s residency and inventory views read `ModelEntry.Loaded`/`Downloaded`; TS `ModularNode` gains `capacityByEngine: Record<string, EngineCapacity>` with a `parseCapacityByEngine` tolerant of absence; `sameNode` compares it **order-insensitively for model lists and presence-sensitively for pointers**. The UI-level `EngineModels` type keeps its shape, so no component outside the bridge changes.
- Deliberate limit: no new columns or panels. Slot counts are not displayed until stage 4, per the spec; this task only moves the source of truth.

- [ ] **Step 1: Write the failing tests**

```go
func TestNodeRow_ModelCountCountsDistinctModelsFromCapacityRecords(t *testing.T)
func TestNodeDetail_ResidencyComesFromCapacityEntriesNotTheNameLists(t *testing.T)
```
and, in `desktop/tests/modular/`, new `it(...)` cases with these exact titles — two in the existing `remote-vllm-models.test.ts` (it already builds all four inventory fields) and one in a new `capacity-by-engine.test.ts`:

```
capacity by engine drives loaded rows when the name lists are absent   (remote-vllm-models.test.ts)
a peer that predates capacity keeps showing its name lists             (remote-vllm-models.test.ts)
sameNode ignores model order inside capacity entries                   (capacity-by-engine.test.ts)
```

Each builds an `AvailableNode`-shaped payload through `parseBrokerNode`'s public path, the way `local-vllm-inventory.test.ts:33-40` builds its maps today.

- [ ] **Step 2: Run them to verify they fail**

```bash
cd services/nvpair-tui && go test ./ui/... -run 'TestNodeRow_ModelCount|TestNodeDetail_Residency' -v
cd ../../desktop && npx vitest run --project unit tests/modular/remote-vllm-models.test.ts tests/modular/capacity-by-engine.test.ts
```
Expected: FAIL — the field is not parsed on either side.

- [ ] **Step 3: Implement both migrations**

TUI: mirror the Go structs in `ui/nodeswire.go` as `nodeswire.go:55-58` mirrors the other three, carry them in `nodeRow` (`nodesmodel.go:128-131`) and `mergeNodes` (`:166-186`), and re-point the residency/inventory views — `refreshModels` (`nodedetail.go:2016-2084`), `managedModels` (`:2310-2327`), `advertisedEngines` (`:2385-2401`), `emptyModelsHint` (`:2403-2426`) — at `ModelEntry.Loaded` / `.Downloaded`, keeping the "present with an empty list means read and empty; missing means not read" rule those functions already document.

Desktop: declare `EngineCapacity` and `ModelEntry` interfaces in `modular-state.ts` beside `ModularNode` and parse with the helpers that file already has — `objectValue` (`:256`), `stringArrayValue` (`:290`), and **`nullableNumberValue` (`:327`)** for every `*int`, because TS represents unknown as `null`, which is the same distinction as Go's nil pointer and needs no new parsing code. Do not reach for `unknown`: `modular-state.ts` parses `JsonValue | undefined` throughout, and the repo bans `unknown` in signatures. Add `parseCapacityByEngine(value: JsonValue | undefined): Record<string, EngineCapacity>` beside `parseModelsByEngine` (`:301-309`).

Two rules that must match the Go side exactly:

- `modelsForEngine`'s ladder (`:2128-2164`) becomes capacity entries → `modelsByEngine` → flat list for exactly-one-engine nodes, the same precedence `DirectoryNode.EngineModels` documents (`noderec.go:750-765`), so TS and Go cannot disagree about which source wins. The ladder is **exclusive**: a node with capacity entries is read entirely from them. Blending is the failure to avoid — capacity residency is ~2 s fresh and `modelsByEngine` is ~15 s fresh, so a blended answer can report the same node as both serving and not serving one model inside one render.
- `sameNode` (`:911-937`) must compare capacity model lists with the existing `sameStringSet` (`:489`), **not** `sameStringList` (`:476`). Today's Go side is already split — order-insensitive in `applyModels`, order-sensitive in `Equals` — and `sameModelsByEngine` (`:945-955`) reuses the order-sensitive one, so a server that reorders entries causes a spurious self-node re-pull (`:2717-2755`). Do not carry that into the new comparison.

Keep `EnginesListingModelsWhenStopped` (`desktop/src/shared/constants/engines.ts:26`) meaningful by mapping it onto `ModelEntry.Downloaded`. The UI-level `EngineModels` type keeps its shape, so no component outside the bridge changes; `inventoryKnown` (`modular-state.ts:2166-2182`) becomes "the engine has a capacity entry" rather than "the engine has a downloaded key".

- [ ] **Step 4: Run the checks**

```bash
cd services/nvpair-tui && go test ./...
cd ../../desktop && npm run test:unit && npm run typecheck && npm run lint
```
Expected: all PASS. `npm run typecheck`, not `tsc` directly — the project splits Node and web targets.

- [ ] **Step 5: Commit**

```bash
git add services/nvpair-tui/ desktop/src/electron/service-bridge/ desktop/tests/modular/
git commit -s -m "refactor(tui,desktop): read model state from engine capacity records"
```

---

## Task 13: Delete the Four Name Inventories

The one-canonical-path gate. After this task, exactly one record describes "what this engine serves here".

**Do not delete `DownloadedByEngine` blind (ruling R30, raised at Task 5).** `noderec`'s own note on
`ModelEntry` calls `EngineCapacity` "the eventual home" of the three per-engine inventories, and that is what
makes this deletion look safe. It is not, as stage 1 stands: the capacity reader deliberately publishes **no
row** for a model that is downloaded but not loaded (there are no slot facts to report — Task 3's presence
ruling), so `capacity.models[]` cannot currently express the one state `downloadedByEngine` uniquely carries,
"on disk, not resident". Deleting the field before that state has a home loses a fact the routing plan needs
(a cold load is cheap for an on-disk model and expensive for one that must be pulled, and the spec lets VRAM
gate exactly that decision). **Update at Task 9's fix round: option (a) below has already been executed
(ruling R41) — the llama.cpp reader now emits rows for every engine-listed status with `Downloaded` populated.**
Before deleting anything here, either (a) emit a row for downloaded-but-not-loaded
models — representable today, since every counter on the row is a pointer, so it carries `loaded: false` with
nil slot facts — or (b) keep `downloadedByEngine` and delete only the other three. Decide by checking
consumers, and record the choice: `ModelEntry.Downloaded` is a `*bool` that this stage's producer always
leaves nil (R29, amended) — so re-adding a *populated* download fact belongs here, together with the rows
that would make it mean something.

**Files:**
- Modify: `services/shared/noderec/noderec.go` (delete `Models`, `ModelsByEngine`, `LoadedByEngine`, `DownloadedByEngine` and rewrite `Equals`, `EngineModels`), `services/nvpair-engine-manager/models.go` + `loadedwatch.go` (emit capacity instead of the maps), `services/nvpair-node-scanner/{directory.go,enrich_hosts.go,daemon.go}`, `services/nvpair-ui-broker/{discovery.go,manualnodes.go,modelrequest.go}`, `services/nvpair-proxy/{proxy.go,discovery.go,modelrequest.go}`, `services/nvpair-manual-nodes/manager.go`, `services/nvpair-tui/ui/{nodeswire.go,nodesmodel.go,nodedetail.go}`, `desktop/src/electron/service-bridge/modular-state.ts`, and every test file named in the inventories.
- Test: existing suites; plus new pins named below.

**Interfaces:**
- Consumes: everything from Tasks 6-12.
- Produces: `DirectoryNode.CapacityByEngine` as the only inventory; `EngineModels(engine)` reimplemented over `CapacityByEngine` **with its documented nil-map fallback preserved** — a peer that predates capacity must keep routing, so the fallback there is compatibility for a mixed-version cluster, not a legacy path. `node/add-manual` gains `capacity` in its payload, populated with `ModelEntry{Name: …}` rows so manual nodes keep working.

- [ ] **Step 1: Write the two pins that must survive deletion**

```go
func TestResolveCandidates_AManualNodeStillOwnsItsModelsWithoutTheNameLists(t *testing.T)
func TestResolveCandidates_ReturnsNoOwnerForAModelNoCapacityRecordNames(t *testing.T)
```
plus, in `services/tests/`, a skip-free interop test in the private-port-block family of `runBlockedProxyBurst` (`scheduler_interop_test.go:274`):
```go
func TestProxy_RoutesToTheEngineWhoseCapacityRecordsAdvertiseTheModel(t *testing.T)
```
Assert both nodes advertise through capacity only, one 502s and one 200s, and the request lands on the healthy one.

- [ ] **Step 2: Run them to verify they fail**

Run: `cd services/tests && go test ./... -run TestProxy_RoutesToTheEngineWhoseCapacityRecords -v`
Expected: FAIL or skip-verify it runs: confirm with `-v` that it is not skipping on port collision.

- [ ] **Step 3: Delete and re-point, one component at a time**

Work producer → carrier → consumer: engine-manager (`ModelsResult` keeps its json surface for peers that still fetch `/v1/models`, gains `capacity`; the four Go fields are deleted once no Go consumer remains), scanner, broker, proxy, manual nodes, TUI, desktop. Delete each field the moment its last reader is gone rather than at the end, so `dead-code:check` reports progress instead of a pile. If a peer-compatibility test pins a deleted field's wire shape, that test is retired **only** where the field it pins is genuinely absent from all supported peers; a mixed-version pin is kept and re-pointed at `capacityByEngine`.

- [ ] **Step 4: Run every gate**

```bash
cd services && ./build.sh
cd <each changed module> && go test ./...     # engine-manager, node-scanner, ui-broker, proxy, manual-nodes, tui, shared/noderec, shared/modelrequest
cd ../tests && go test ./...
cd ../.. && make check
cd desktop && npm run test:unit && npm run typecheck && npm run lint && npm run dead-code:check && npm run service-contracts:check
```
Expected: every gate green. A `skip` in any test named here counts as untested: report it, do not count it.

- [ ] **Step 5: Verify no legacy path remains, then commit**

```bash
grep -rn "ModelsByEngine\|LoadedByEngine\|DownloadedByEngine" services/ desktop/src --include='*.go' --include='*.ts' --include='*.tsx' | grep -v _test.go | grep -v capacity
```
Expected: no output outside comments explaining the migration. If anything remains, it is the fallback this task exists to delete.

```bash
git add -A && git commit -s -m "refactor!: replace name-only model inventories with engine capacity"
```
Say in the commit body and the `pair-release-intent:v1` block that this changes the directory wire shape for `modelsByEngine`, `loadedByEngine` and `downloadedByEngine`.

---

## Task 14: Capture the Stage-1 Baseline on a Real Cluster

The stage's deliverable is a measurement, not only a build (§7 stage 1: "Ship, and *measure the cluster* before any policy change").

**One observation to make deliberately (ruling R28, the only stage-2 item this task can settle):** the
capacity reader decides whether a model may be probed from a `GET /models` **snapshot**, so a model whose
`--sleep-idle-seconds` elapses between that snapshot and its `/slots?model=X` gets woken by the observation
itself. The window is one round-trip wide, so it is rare — and Task 4's Warn escalation makes the aggregate
case visible, since a router that is woken repeatedly shows up as slow-but-failing sweeps. During the
baseline run, with `--sleep-idle-seconds 300` at its shipped value, watch for models that never appear to
sleep: pick a quiet engine, load one model, let it idle past the sleep interval, and confirm `GET /models`
still reports `status.value == "sleeping"` after several sweeps (OBL-6). If it does not, that is the race
firing at a rate that matters, and the stage-2 fix is a bounded **per-request** timeout on the proxied
`/slots` read — not a second status check, which only narrows the same window. Record the answer either way;
a clean negative is a result too, and it is the only evidence stage 2 will have that the race is theoretical.

**Files:**
- Create: `docs/superpowers/plans/2026-12-15-stage1-cluster-baseline.md` (the filled-in record, not a template)

**Interfaces:**
- Consumes: the 30 s `proxy routing snapshot` debug line and the extended `resolveCandidates resolved` line (Task 11), the `model` field on `proxy/request` params (Task 11), `routing/diagnostics` and `scheduler:get-status` for spot checks (Task 11), and `nvpair.jsonl` (`desktop/src/shared/utils/log.ts:15`), which already records every notification's params.
- Produces: the numbers stage 2's plan must be written against — per engine whether a slot ceiling was reported or unknown, dispatch share per owner of each multi-owner model, observed queue depth against the observed concurrency peak, and the count of requests whose model no owner advertised.

- [ ] **Step 1: Set logging and drive real traffic**

Settings → Service → log level `debug` (`desktop/src/ui/components/ServiceSettings/ServiceSettings.tsx:160-209`), then send real multi-node traffic through the facades — including at least one model with two owners and one burst against a single-owner model, so the peak counter is exercised rather than idle. Collect with `scripts/collect-logs.sh` once the run is long enough to contain several snapshot lines per engine.

**Read the logs, not the RPCs, for the tables.** The desktop owns the live broker's stdio, so `routing/diagnostics` and `scheduler:get-status` are only reachable by pipe-stdio against a standalone broker with no traffic (`docs/building.mdx:203-215`). Use them for a two-minute spot check that the RPC answers and matches the log line; the log is the measurement source.

- [ ] **Step 2: Record ceiling coverage per engine**

From the snapshot lines, tabulate engine → `slotsTotal` value or `unknown`, `slotsInUse` reported or not, queue depth reported or not, and `observedPeak`. Expected findings to confirm or refute rather than assume: llama.cpp reports slots from `/slots`; vLLM reports only where PAIR wrote `--max-num-seqs`; an adopted Ollama and Strata report nothing; and if Task 3's Step 6 was declined, llama.cpp queue depth is absent by design. **An engine that should report and reads `unknown` is a key-spelling bug from Task 3's Step 1, not a finding** — fix it and re-measure before recording it.

- [ ] **Step 3: Compute the dispatch metrics the spec names**

From `nvpair.jsonl` (`proxy/request` params now carry `model`), compute per-`(node, model)`: request share across owners, mean `ttfb_ms`, and 429/502/504 counts, plus the count of `no node advertising the requested model` rejections. Then compare each engine's `observedPeak` against its reported `slotsTotal`: a peak **above** the reported ceiling means the ceiling read is wrong and is a stage 1 bug; a peak far below a reported ceiling says the constraint would never have fired and stage 2 should not be sized around it.

- [ ] **Step 4: Compare capacity truth to the machine's own view**

For each node, compare reported `slotsTotal` against what the operator sees in the engine's own tooling, and write down every disagreement with the source that was tried. Disagreements here are stage 1 bugs; they must be fixed before stage 2 sizes a constraint on them.

- [ ] **Step 5: Write the record, then decide stage 2's scope from it**

Fill in the baseline document with the tables above and a plain sentence per engine: reportable or not. Commit it signed. If the majority of real traffic sits behind engines that report nothing, that is the finding that reorders stage 2 — take it back to the spec's §9 risk row rather than tuning a constraint nobody can observe.

```bash
git add docs/superpowers/plans/2026-12-15-stage1-cluster-baseline.md
git commit -s -m "docs: record the stage 1 cluster capacity baseline"
```
