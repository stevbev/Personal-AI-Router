<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage 3 (block one) — Capacity Coverage and Availability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** All four upstream engines state capacity (llama.cpp already does; Ollama gets a new reader with a typed provenance ladder, LM Studio's shipped reader is fleshed out to the live-captured shape, vLLM is validated), and the proxy serves the §6.12 availability endpoint from state it already holds.

**Architecture:** Facts keep the shipped path: engine-manager readers → `toWire` → `/v1/engine-state` → scanner fold → directory → proxy/scheduler, all on the existing channels (resolution 4.3). One new typed field (`slotsSource`) rides the existing `noderec.ModelEntry` — the only wire change in this block; every consumer decodes the shared struct, so the fan-out is one struct plus a TypeScript bridge mirror. The availability endpoint is a pure projection of the proxy's already-held state (`Discovery.subscribedNodes`, per-`dispatchPair` ledgers) served locally on each engine's facade port — a new route role because proxy route tables are classifiers, not allowlists, and an unlisted path would be forwarded upstream.

**Tech Stack:** Go 1.25+ (`services/`, `gopsutil/v4` already required by engine-manager), Node ESM for repo tooling, vitest where the desktop bridge file is touched. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-25-pair-routing-stage3-coverage-and-availability-design.md` (Parts 1, 2, 4's launch field, 5's recorder) read with the addendum (§6.12, R-B/R-C/R-D, resolutions 4.1/4.3) and the addendum's binding §6.5–6.7 estimator scope — **the spec-mandated connection-close spike, the estimator subsystem, placement extras (Part 6), token infra, and Checkpoint 2 are a second plan** (`stage3-block-two`), written after this block lands, exactly as stage 3 was planned after checkpoint 1. Ground truth for stage 1–2 behavior: `docs/superpowers/plans/2026-12-15-stage1-cluster-baseline.md` and `docs/superpowers/plans/2026-12-19-pair-routing-stage2-constraint.md`.

## Global Constraints

- Sign every commit (`git commit -s`). Never edit `services/versions.json`, `CHANGELOG.md`, or `desktop/docs/services-api.md` (automation-owned/generated).
- Every changed Go file goes through `gofmt`, tests included. Run `go test ./...` from each changed component. `npm run service-contracts:check` from `desktop/` at the end — this block adds **no RPC method**, only a payload field, so `service-contracts:write` should show no doc diff (R66); run `:check` anyway.
- TypeScript: no casts, no `any`, no `unknown` in signatures. Say "engine", not "backend", in new prose. `npm run dead-code:check` must stay green (the capacity interfaces in `modular-state.ts` are deliberately unexported — keep them so).
- Never log prompts, messages, response bodies, PINs, or env *values*; log engine, model, node, job IDs, and source tags.
- No capacity inference without a falsifier (R41-class): the derived rung (§R65) is the only non-stated number this block emits, and it is the only rung the endpoint is allowed to demote.
- Absent ≠ zero, always: `nil`/absent means "not reported". `slotsSource` absent means "no statement", never a class.
- Reads never wake engines: the Ollama reader touches only `/api/tags`, `/api/ps`, and the supervised child table — never `/api/generate`, never a load. Child enumeration reads process tables, not engine ports.
- `observedPeak` stays advisory and proxy-local (resolution 4.1): it may only *demote* what the availability endpoint publishes; nothing new feeds it to the scheduler.
- Line-number anchors drift; anchor by function name.
- The eventual PR's release-intent block (rewritten at ship time) must bump, at minimum: `nvpair-engine-manager`, `nvpair-node-scanner`, `nvpair-ui-broker`, `nvpair-job-scheduler`, `nvpair-proxy` — all recompile against the changed shared type.

## Rulings made while planning (this block)

- **R60 — `slotsSource` is a plain string on the wire, not a pointer** (`ModelEntry.SlotsSource string \`json:"slotsSource,omitempty"\``). Absent/empty = no statement; consumers map three known constants and pass any other value through unlabeled (the endpoint answers `unknown` for them). Chosen over `*string` because a string already has the absent state, and the repo keeps pointer types for numbers where zero is meaningful. Constants live in `noderec`: `SlotsSourceRunnerArgv = "runner-argv"`, `SlotsSourceLaunchEnv = "launch-env"`, `SlotsSourceDerivedDefault = "derived-default"`.
- **R61 — `slotsSource` is CONFIG, not a counter.** It joins `equalModelEntryConfig` (so `EngineCapacity.EqualConfig` and `DirectoryNode.Equals` see it) and `Equal` (which compares everything), and the bridge's `sameCapacityModelConfig` must compare it. It is stable per row, so it never causes publish churn.
- **R62 — The endpoint's per-node free-slot math** is `free = max(0, *SlotsTotal − *SlotsInUse − pairInFlight[dispatchPair{engine,node,model}])`, requiring both pointers stated (staleness flags the row, never vetoes the number); own in-flight is subtracted even though it may already appear in the engine's counter — the bias is toward under-reporting free, which is safe for an `atLeast` figure. `queueLength` rides the record verbatim (nil stays absent).
- **R63 — Endpoint provenance map:** llama.cpp row with `slotsShare` → `engine-stated`; vLLM → `operator-declared`; LM Studio → `engine-stated`; Ollama → by tag: `runner-argv` → `engine-stated`, `launch-env` → `operator-declared`, `derived-default` → `derived` (falsifier first: if the proxy's `observedPeakPair` for that pair is ≥ 2, the node row's slots become absent and its provenance `unknown`); any other tag or empty → `unknown`. Slots `unknown` ⇒ the node contributes only to `unknownOwners`, never to `freeSlotsAtLeast`.
- **R64 — LM Studio decode:** slots stated only when exactly one `loaded_instances[]` entry states `config.parallel` (multiple instances → slots absent — never sum engine facts); context is the **first** instance's `config.context_length` when any instance states one, else the row's static `max_context_length`; queue never stated.
- **R65 — Ollama ladder rules:** runner agreement is all-or-nothing (every enumerated runner states the same `-np`, else no statement); recorded env ≤ 0 or unparseable = unset (the vendor FAQ's own rule), invalid values log one debug line naming the engine, never the value; derived-1 applies only to rows the engine *last stated* `runner == "llamacpp"` while loaded (in-memory cache, pruned to listed models, unknown after restart until one load states it); MLX/unknown runners ⇒ never derived.
- **R66 — No RPC method is added or renamed**, so `services-api.md` regenerates identically. If a task changes that, the contract rule (Go service, relay, consumers, bridge, tests, docs, `:check`) applies in the same commit.
- **R67 — Recorder cadence/store:** hourly; one NDJSON file per UTC day named `<kind>-YYYY-MM-DD.ndjson` (`capacity`, `baseline`, `snapshot`) under `--out` (required); idempotent per hour via a state file storing the last run's end time.
- **R68 — The endpoint answers from stored state only** — zero fan-out to engines or nodes, safe to poll; it introduces the repo's first served cursor (`cursor` = last model name, name-sorted, exclusive restart; `limit` default 50, clamped to [1,200]).

## Review Focus

1. **Loaded model whose runner child cannot be attributed** (no supervised `st.proc`, enumeration error, PID reused by a non-runner, flag absent from argv): the row keeps slots **absent**, never 0 or 1 — owned by Task 3's pure-decode and enumeration tests.
2. **Mixed-build peers** (old scanner/broker without the tag forwarding records to a new proxy and vice versa): `slotsSource` absent decodes to "no statement" everywhere; llama.cpp/vLLM/LM Studio provenance at the endpoint stays derivable *without* the tag; an old proxy simply never serves `/v1/capacity` (404 from its classifier-forwarding — never a crash) — owned by Task 1's wire tests and Task 6's classifier note.
3. **Empty or fully-unknown fleet at the endpoint**: `models[]` lists entries with `unknownOwners ≥ 1` and *no* `freeSlotsAtLeast` key at all; a single stale-but-known owner shows `staleOwners: 1` and still counts toward the sum with its age visible — never silently dropped, never read as zero (Task 6 projector tests).
4. **An operator value that must fail loudly**: `OLLAMA_NUM_PARALLEL` of `0`, `-2`, or `four` through the launch-settings path must never launch the engine with that value, and must never surface as a stated slot count — the save path rejects what it can, the reader treats the rest as unset (Tasks 4 and 7 tests).
5. **The derived rung facing contradicting reality**: a pair that peaks at 2 flips the endpoint's Ollama `derived-default` rows to unknown *slots absent* while the scheduler still sees `slotsShare: 1` (conservative floor, resolution 4.1 keeps peaks out of scheduling); a proxy restart resets peaks and the row re-appears as `derived` — pinned by Task 6's falsifier test and noted in Task 9's runbook.

---

### Task 1: Typed `slotsSource` on the capacity row, end to end

**Files:**
- Modify: `services/shared/noderec/capacity.go` (`ModelEntry`, `equalModelEntryConfig`, `Equal`, new constants)
- Modify: `services/nvpair-engine-manager/enginestate.go` (`modelCapacity`, `toWire` row construction)
- Modify: `desktop/src/electron/service-bridge/modular-state.ts` (`ModelEntry` interface, `parseCapacityModel`, `sameCapacityModelConfig`)
- Test: `services/shared/noderec/capacity_test.go` (extend), `services/nvpair-engine-manager/enginestate_test.go` (extend), `desktop/tests/modular/capacity-by-engine.test.ts` (extend), `services/tests/capacity_http_test.go` (extend)

**Interfaces:**
- Consumes: nothing.
- Produces: `noderec.SlotsSourceRunnerArgv/SlotsSourceLaunchEnv/SlotsSourceDerivedDefault` (string constants) and `ModelEntry.SlotsSource string` (json `slotsSource,omitempty`); `modelCapacity.SlotsSource string`; `toWire` copies the field verbatim; bridge `ModelEntry.slotsSource?: string` parsed only when a JSON string, compared in `sameCapacityModelConfig`. Tasks 3–4 emit values; Task 6 reads them.

- [ ] **Step 1: Write the failing tests** — in `capacity_test.go`: round-trip a `ModelEntry` with `SlotsSource: SlotsSourceRunnerArgv` through JSON and back; assert the key is absent when empty; assert `EqualConfig` (and therefore `Equal`) reports inequality when two rows differ only in `SlotsSource`, and equality when both are empty. In `enginestate_test.go`: a sample row carrying `SlotsSource` reaches `toWire`'s output unchanged. In `capacity-by-engine.test.ts`: `parseCapacityModel` keeps `slotsSource` when a string, drops it when a number or null; `sameCapacityModelConfig` is false when one entry states it and the other omits it.
- [ ] **Step 2: Run, verify they fail** (`go test ./...` in `services/shared/noderec` and `services/nvpair-engine-manager`; `npx vitest run tests/modular/capacity-by-engine.test.ts` from `desktop/`).
- [ ] **Step 3: Implement** — the field + three constants in `capacity.go` (doc comment: config-class, absent means no statement, unrecognized values pass through and mean unknown downstream); include it in `equalModelEntryConfig`; carry it in `toWire`'s row construction. No engine reader sets it yet — say so in the `modelCapacity` field comment. Bridge: add `slotsSource?: string` to the interface; in `parseCapacityModel` accept it only when `typeof value === 'string'` (the file already narrows `JsonValue` this way); add the equality line to `sameCapacityModelConfig`. No `unknown`, no cast, keep unexported.
- [ ] **Step 4: Run all touched-component tests, verify pass**, then `npm run dead-code:check` and `npm run service-contracts:check` from `desktop/` (expect no doc diff, R66).
- [ ] **Step 5: Cross-process check** — run `go test ./...` in `services/tests`; `TestScanner_FoldsEngineManagerCapacityIntoTheLocalRecord` must pass untouched (the scanner decodes the shared type; old-record compatibility is the empty-string default).
- [ ] **Step 6: Commit** `git commit -s -m "feat(services): carry a typed slots-source tag on capacity model rows"`

---

### Task 2: Ollama capacity reader — inventory, residency, context

**Files:**
- Create: `services/nvpair-engine-manager/enginestate_ollama.go`
- Modify: `services/nvpair-engine-manager/enginestate.go` (`readEngineCapacity`: add `case "ollama":` before `default`)
- Modify: `services/nvpair-engine-manager/testdata/fakeengine/main.go` (serve the live-captured `/api/tags` and `/api/ps` shapes)
- Test: `services/nvpair-engine-manager/enginestate_test.go` (extend), `services/nvpair-engine-manager/loadedwatch_test.go` (if the fake engine's ollama residency needs the harness)

**Interfaces:**
- Consumes: `readEngineState(ctx, port, path, out)`; `llamaTestExecutor`/`capacityTransport`/`requireReported`/`requireUnknown` fixtures.
- Produces: `func (e *Executor) readOllamaCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error)`; rows keyed by native model name; `Loaded` from `/api/ps`, `Downloaded *true` from `/api/tags` listing, `ContextPerSlot` from `/api/ps` `context_length` when loaded else the tags static; `SlotsShare`/`InFlightEngine`/queue nil (Task 3+ fill). Task 3 consumes the row map shape.

- [ ] **Step 1: Capture the live shapes first (no code).** On the hub's PAIR-managed Ollama port, with one model loaded (`ollama run` a tiny model, `ollama stop` after): save `GET /api/tags` and `GET /api/ps` JSON to `/tmp/ollama-live-{tags,ps}.json`. These files are the decode's normative truth (the LM Studio lesson: recorded shapes lie; live captures don't). If the loaded `/api/ps` entry's context field or the tags row's name/context fields differ from the 2026-12-25 recon capture, record the difference in the ledger before coding.
- [ ] **Step 2: Extend the fake engine** — make `/api/tags` and `/api/ps` render the captured shapes (literal captured bodies are fine behind the existing `/testctl/state` residency switch pattern).
- [ ] **Step 3: Write the failing tests** — `TestReadOllamaCapacity_ListsModelsAsDownloadedNotLoaded` (tags only: every listed model a row, `Loaded=false`, `Downloaded` reported true, `ContextPerSlot` from the tags static where stated, slots nil); `TestReadOllamaCapacity_PsRowWinsLoadedAndActualContext` (a loaded row reports `Loaded=true`, loaded `context_length` over the tags static); `TestReadOllamaCapacity_UnreadableEngineIsUnknownNotEmpty` (`/api/tags` refused → zero rows and `Models == nil`, no error); `TestReadOllamaCapacity_LoadedRowMissingFromTagsStillCounts` (a `/api/ps` model absent from tags appears with `Downloaded` nil); `TestReadOllamaCapacity_MalformedRowsAreDroppedNotFatal` (one row missing `name`/`model` per the capture's spelling drops just that row).
- [ ] **Step 4: Run, verify they fail** (`Cannot find symbol readOllamaCapacity`).
- [ ] **Step 5: Implement** `enginestate_ollama.go` — a file comment in the house style (HTTP-only, kill-safe, never wakes engines: tags+ps only; decode pinned to the live capture; what stays nil and why). Structurally: decode `/api/tags` (name + any static context per capture) into rows, then `/api/ps` to mark residency and stamp actual context; per-row hostility: a row that cannot be named is dropped, the rest publish; a whole-surface failure follows the LM Studio doctrine (unreadable → `Models` nil, ctx-cancel returns error). Add the dispatch `case "ollama":`.
- [ ] **Step 6: Run tests, verify pass; `go test ./...` in engine-manager.**
- [ ] **Step 7: Commit** `git commit -s -m "feat(engine-manager): read Ollama inventory, residency, and context from the engine itself"`

---

### Task 3: Runner-child enumeration — engine-stated slots for loaded Ollama models

**Files:**
- Create: `services/nvpair-engine-manager/runnerprocs.go`
- Modify: `services/nvpair-engine-manager/enginestate_ollama.go` (apply rung 1 + ladder note)
- Modify: `services/nvpair-engine-manager/enginestate_test.go` (fake children hook)
- Test: `services/nvpair-engine-manager/runnerprocs_test.go` (new)

**Interfaces:**
- Consumes: `st.proc` under `st.mu` (the `launchArgsIfOurs` guarded-read pattern); gopsutil `process.NewProcessWithContext(pid).ChildrenWithContext(ctx)` and `CmdlineSliceWithContext()` (v4 already in `go.mod`, no new require); `modelCapacity.SlotsSource` + `noderec.SlotsSourceRunnerArgv` (Task 1).
- Produces: `func ollamaRunnerSlots(runnerArgvs [][]string) (slots int, stated bool)` — pure decode + agreement; `func (e *Executor) supervisedRunnerArgv(engine string) ([][]string, bool)` — enumeration only (returns `false` unless `st.proc != nil`); the ollama reader optionally decodes a `parallel` int from a `/api/ps` row (forward-compat rung 4) and it beats everything else, tagged `SlotsSourceRunnerArgv` semantics (engine-stated; label `engine-stated` — same as argv, Task 6's map keys off `runner-argv` for both).

- [ ] **Step 1: Write the failing pure-decode tests** — `TestOllamaRunnerSlots_AgreementIsEngineStated` (two runners `[".../llama-server","--model","x","-np","4","-c","4096"]` → `(4,true)`); `TestOllamaRunnerSlots_DisagreementIsUnknown` (4 and 2 → `(0,false)`); `TestOllamaRunnerSlots_MissingFlagOnAnyRunnerIsUnknown` (one `-np 4`, one without → `(0,false)`); `TestOllamaRunnerSlots_NoRunnersIsUnknown` (empty input → `(0,false)`); `TestOllamaRunnerSlots_ParsesLongFormAndBadValues` (`--parallel 3` accepted; `-np zero`/`-np` last token → that runner counts as unflagged).
- [ ] **Step 2: Run, verify fail; implement `ollamaRunnerSlots`** (token scan per argv: `-np` followed by int, `--parallel`/`--parallel=` value form, last occurrence per argv wins; non-positive or unparseable → runner unflagged; agreement across ≥1 stated runner else unknown).
- [ ] **Step 3: Write the failing application tests** — extend `enginestate_test.go`: `TestReadOllamaCapacity_LoadedRowsCarryRunnerArgvSlotsAndTag` (executor seeded with a stub returning two agreeing runner argvs; every `Loaded` row gets `SlotsShare=4`, `SlotsSource=runner-argv`; unloaded rows stay nil); `TestReadOllamaCapacity_PsStatedParallelBeatsRunnerArgv` (a `/api/ps` entry carrying `"parallel": 2` yields slots 2 for that row — forward-compat rung); `TestReadOllamaCapacity_EnumerationFailureKeepsSlotsAbsent` (stub `false` → slots nil on every row).
- [ ] **Step 4: Implement the enumeration** — `runnerprocs.go`: `supervisedRunnerArgv` reads `st.proc.cmd.Process.Pid` under `st.mu` (nil proc or nil Process → `false`), lists children via gopsutil with the sweep ctx, keeps only children whose same-real-uid and argv[0] basename is `llama-server` or `ollama` (PID-reuse guard), returns their `CmdlineSliceWithContext` results (an errored child → treated as unflagged, which forces unknown). The ollama reader calls it through a package-level function variable that tests override, so the decode/application tests never spawn processes. Apply per the ladder: `/api/ps` stated `parallel` wins per row; else agreeing runners set every loaded row; log one debug line with engine, runner count, slots — never argv contents.
- [ ] **Step 5: `go test ./...` in engine-manager; commit** `git commit -s -m "feat(engine-manager): read effective Ollama slots from supervised runner argv (engine-stated)"`

---

### Task 4: The declared and derived rungs (unloaded Ollama models)

**Files:**
- Modify: `services/nvpair-engine-manager/launchauto.go` or beside `launchArgsIfOurs` in `enginestate.go` (new guarded env read)
- Modify: `services/nvpair-engine-manager/executor.go` (runner-kind cache field)
- Modify: `services/nvpair-engine-manager/enginestate_ollama.go`
- Test: `services/nvpair-engine-manager/enginestate_test.go` (extend)

**Interfaces:**
- Consumes: `st.proc.cmd.Env` (`"K=V"` strings) under `st.mu`; Task 3's slots application; `noderec.SlotsSourceLaunchEnv/DerivedDefault`.
- Produces: `func (e *Executor) launchEnvIfOurs(engine, key string) (string, bool)`; `Executor.ollamaRunners map[string]string` (model → last engine-stated `runner`, mutex-guarded, pruned to the tags listing each sweep); per-row ladder: rung1 (Task 3) → rung2 launch-env → rung3 derived → nil. Task 7 guarantees operators a declared value; Task 6 only reads the tags.

- [ ] **Step 1: Write the failing tests** — `TestReadOllamaCapacity_DeclaredEnvStatesUnloadedSlots` (env `OLLAMA_NUM_PARALLEL=3` on the fake supervised proc: unloaded rows get slots 3 + tag `launch-env`; loaded rows keep `runner-argv`); `TestReadOllamaCapacity_DeclaredEnvZeroOrGarbageIsUnset` (each of `"0"`, `"-2"`, `"four"` behaves exactly like unset — one table test, and the garbage case emits no value in any log — assert via the test's slog buffer); `TestReadOllamaCapacity_DerivedDefaultOnlyForStatedLlamaCppRunner` (a model whose `/api/ps` row stated `runner: "llamacpp"` in an earlier sweep, now unloaded, gets slots 1 + tag `derived-default`; a model that never appeared loaded states nothing; a model last seen with `runner: "mlx"` states nothing); `TestReadOllamaCapacity_RunnerCachePrunedToListing` (a model absent from `/api/tags` loses its cache entry); `TestLaunchEnvIfOurs_NilProcIsFalse` and a positive round-trip mirroring the `launchArgsIfOurs` tests.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement** — `launchEnvIfOurs` exactly mirroring `launchArgsIfOurs`'s lock/nil discipline (return the raw value; parse at the call site); the runner cache updated inside the reader from every `/api/ps` row's `runner` field (pruned to the tags set under its mutex); the ladder applied in row order with rung precedence, ladder rules per R65. Extend `enginestate_ollama.go`'s file comment: the four rungs, the falsifier pointer ("demotion of `derived-default` happens in the proxy's endpoint projection, resolution 4.1 — this file only states the class"), and why 0/unparseable ⇒ unset (the vendor FAQ's own semantics).
- [ ] **Step 4: `go test ./...` in engine-manager; commit** `git commit -s -m "feat(engine-manager): Ollama declared-env and falsifiable derived-default slot rungs"`

---

### Task 5: LM Studio reader fleshed out to the live-captured shape

**Files:**
- Modify: `services/nvpair-engine-manager/enginestate_lmstudio.go`
- Modify: `services/nvpair-engine-manager/testdata/fakeengine/main.go` (`/api/v1/models` rows gain the captured fields)
- Test: `services/nvpair-engine-manager/enginestate_test.go` (extend; existing `TestReadLMStudioCapacity_*` stay green with updated fixtures)

**Interfaces:**
- Consumes: `readEngineState`; the live capture recorded in the ledger 2026-12-25 (`{key, loaded_instances[].{engine, config.context_length, config.parallel}, max_context_length}`; queue absent from the build — decode pins it as unknown, R64).
- Produces: LM Studio rows with `ContextPerSlot` = instance `config.context_length` when loaded else `max_context_length`; `SlotsShare` = that single instance's `config.parallel` (nil when instances ≠ 1 or the field is absent); `Loaded` still means nonempty `loaded_instances`. No tag needed — Task 6 derives LM Studio provenance from engine kind.

- [ ] **Step 1: Update the fake engine's `/api/v1/models` rows** to the captured shape (keep the old fields; add `max_context_length` and instance `engine`/`config`), and write the failing tests first: `TestReadLMStudioCapacity_LoadedInstanceStatesSlotsAndContext` (the captured MLX row: slots 4, context 8192, loaded); `TestReadLMStudioCapacity_UnloadedRowCarriesStaticContext` (`max_context_length: 2048`, slots nil, loaded false); `TestReadLMStudioCapacity_MultipleInstancesStateNoSlots` (two instances → slots nil, context from the first instance per R64's context rule, still loaded); `TestReadLMStudioCapacity_MissingOrWrongTypedConfigDropsJustTheFacts` (instance without `config` → row loaded, slots nil; row without `max_context_length` → context nil); existing three-state tests must pass with the new fixtures untouched.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement** — extend `lmStudioModelRow`/`modelCapacity` decode defensively (`config` and `max_context_length` optional; wrong-typed is absent, per the file's existing per-row doctrine). Rewrite the file comment: the 2026-12-25 live capture supersedes the recorded-shape reasoning; state the multi-instance rule (R64), the queue-unknown truth ("the real build states no queue field; unknown never constrains"), and that provenance needs no tag because LM Studio's only slot source is the engine.
- [ ] **Step 4: `go test ./...` in engine-manager; commit** `git commit -s -m "feat(engine-manager): LM Studio slots and context from the live-captured native shape"`

---

### Task 6: The availability endpoint (`GET /v1/capacity`, per engine, loopback)

**Files:**
- Modify: `services/nvpair-proxy/engines.go` (new `roleCapacityGET`, route entry in all four `*BaseRoutes`, `isCapacity()` beside `isModelList()`)
- Modify: `services/nvpair-proxy/proxy.go` (`handleHTTP`: local-answer branch **before** `resolveCandidates`)
- Create: `services/nvpair-proxy/capacityhttp.go`
- Test: `services/nvpair-proxy/capacityhttp_test.go` (new); `services/tests/capacity_endpoint_test.go` (new, cross-process smoke)

**Interfaces:**
- Consumes: `engineProfile.routeFor`; `f.discovery.Nodes()` (each `Node.Capacity *noderec.EngineCapacity`); `p.pairInFlight`, `p.observedPeakPair`, `p.priorityMu`; `capacityFreshness`; Task 1's tag + R60 constants.
- Produces: JSON document `{engine, observedAt, nextCursor, models:[{model, cluster:{freeSlotsAtLeast?, staleOwners?, unknownOwners, owners}, nodes:[{nodeId, slotsFree?, slotsTotal?, queueLength?, slotsProvenance, contextPerSlot?, sampleAgeMs, stale}]}]}` (pointers + `omitempty` carry the absent≠zero rule); `func (f *facade) capacitySnapshotDoc(now time.Time, limit int, cursor, model string) capacityDoc` — a facade method (its nodes come from `f.discovery.Nodes()`; the pair ledgers are reached through the facade's proxy back-reference, the same accessor `handleClusterIngress` uses for `mesh`) pure over stored state; `func (f *facade) serveCapacity(w http.ResponseWriter, r *http.Request)`; `capacityProvenance(engine string, row noderec.ModelEntry, peak int) string` per R63. Nothing else consumes these types.

- [ ] **Step 1: Write the failing projector tests** — against a fixture-built facade+Proxy pair (the construction style of the existing reservation/subscribed tests): unknown-never-summed (one known owner free 2 + one nil-slots owner → `freeSlotsAtLeast: 2, unknownOwners: 1, owners: 2`); R62 math (slots 4/in-use 1/two own in-flight → free 1; floor at 0); freshness (sample age > `capacityFreshness` → `stale: true`, counted in `staleOwners`, still summed); provenance map (R63 each class incl. llama.cpp-derived-without-tag, ollama by tag, unrecognized tag → `unknown`); **falsifier** (ollama `derived-default` row + peak 2 → that node's slots fields absent, provenance `unknown`, counted in `unknownOwners`; peak 1 leaves it `derived`); cursor/limit (five models sorted by name, `limit: 2` walks pages with `nextCursor` exclusive, `nextCursor: null` at the end, `limit` clamped, unknown cursor starts from the top); empty store (`models: []`, valid document, HTTP-level test proves 200).
- [ ] **Step 2: Run, verify fail; implement `capacityhttp.go`** — the doc types above (json tags exactly as the sample), `capacitySnapshotDoc` walking `f.discovery.Nodes()` for the facade's engine (rows via `capacityRows`-style row lookup for the requested model filter `?model=`), `capacityProvenance` per R63 reading `observedPeakPair` under `priorityMu` (demotion is projection-local — nothing writes to the ledgers), age from `ObservedAtUnix`.
- [ ] **Step 3: Wire the route** — `roleCapacityGET` in `engines.go` + `{Path: "/v1/capacity", Role: roleCapacityGET}` in `ollamaBaseRoutes`, `lmStudioBaseRoutes`, `llamaCPPBaseRoutes`, `vllmBaseRoutes`; in `handleHTTP`, immediately after the identity-probe path and before `resolveCandidates`, branch on `matchedRoute.Role.isCapacity()` → `f.serveCapacity(w, r)` and return (must answer with zero candidates). Loopback-only comes free from `handlePlain`; add a test that the *route classification* cannot be reached by the mTLS forward path (a comment pin + classifier test that `routeFor("GET","/v1/capacity")` hits the new role on all four profiles).
- [ ] **Step 4: `go test ./...` in nvpair-proxy.**
- [ ] **Step 5: Cross-process smoke** — in `services/tests`, following `TestMain` staging and `facade/enable` + `engines.AddressMethod(engine, "set-port")` usage: start the real proxy binary, enable the ollama facade, `GET http://127.0.0.1:<port>/v1/capacity` → 200, `application/json`, `engine == "ollama"`, `models` present (empty is fine); `GET /v1/capacity` with `?limit=0` → clamped (never an error body); guard with the same `-short` skip the sibling tests use.
- [ ] **Step 6: Commit** `git commit -s -m "feat(proxy): serve loopback per-engine capacity availability at GET /v1/capacity"`

---

### Task 7: Operators can declare `OLLAMA_NUM_PARALLEL` through launch settings

**Files:**
- Modify: as discovered, minimally `services/nvpair-engine-manager/settings.go` (literal-env acceptance for launch text), `manifests/ollama.json`, `manifest.schema.json` only if the literal path proves insufficient
- Test: `services/nvpair-engine-manager/settings_test.go` (extend), `desktop/tests/modular/engine-settings.test.ts` (or nearest sibling covering `launchText` round-trip)

**Interfaces:**
- Consumes: the existing settings path that parses `rt.LaunchEnv` (`applyLiteralLaunch` → `literalEnvironment`), `validateEffectiveLaunch`, and the desktop's `launchText` round-trip (`engine-settings.ts` → `LaunchText`).
- Produces: an operator-set `OLLAMA_NUM_PARALLEL` that survives save → restart into `st.proc.cmd.Env` (Task 4 rung 2 reads it); no new UI component; rung 2 needs nothing further from this task once `launchEnvIfOurs` sees the value.

- [ ] **Step 1: Pin today's behavior with a test** (this decides one of two one-line paths, and must be written before choosing): via the settings-update RPC the existing tests use, attempt a saved launch state carrying literal env `OLLAMA_NUM_PARALLEL=4` for ollama and assert (a) acceptance, (b) it reaches the launched env (a `lifecycle`/`launch` test that starts the fake engine and reads back `st.proc.cmd.Env` — reuse the harness that proves `--parallel` argv corroboration), and (c) `launchText` renders it back. If (a) fails because literal *env* is only reachable via `rt.LaunchEnv` (not through `LaunchText`), the fix is exactly one control: add `{ "env": ["OLLAMA_NUM_PARALLEL"], "value": "{ollama.numParallel}" }` **only if** a matching policy field already exists — it does not — so in that case instead extend the literal-env acceptance in `applyLiteralLaunch` to permit operator env keys outside the managed set (the key grammar already validates names; value validation lands in Step 3). Decide by the test, record the choice in the commit message.
- [ ] **Step 2: Write the failing validation tests** — save-time rejection (typed error keyed like `launchText` errors) of `OLLAMA_NUM_PARALLEL` values `0`, `-2`, `four`, `999999`; acceptance of `1`–`4096`; rejection that leaves the stored settings byte-identical (a follow-up read returns the previous value).
- [ ] **Step 3: Implement the validator** — one small range check applied where literal env values are accepted for this key (`literalEnvironment` gains an optional per-key validator hook or the ollama-specific check sits in `applyLiteralLaunch`; pick whichever the existing hooks make smaller); the bound 4096 is [MY CALL] (generously above any real GPU build; anything beyond is a typo).
- [ ] **Step 4: Desktop round-trip test** — in the desktop settings test sibling, set `launchText` (or the settings payload path pinned in Step 1) with the env assignment, assert the bridge's settings round-trip preserves it and the preview/validate error map surfaces the Step-2 rejections verbatim. `typecheck`, `dead-code:check`.
- [ ] **Step 5: `go test ./...` in engine-manager; commit** `git commit -s -m "feat(engine-manager): operators may declare OLLAMA_NUM_PARALLEL through launch settings with validation"`

---

### Task 8: Soak recorder (`scripts/capacity-soak.mjs`)

**Files:**
- Create: `scripts/capacity-soak.mjs`
- Create: `scripts/capacity-soak.test.mjs`

**Interfaces:**
- Consumes: `GET /v1/capacity` on given facade ports (Task 6); `scripts/routing-baseline.mjs` exports `parseLogLines`/`tabulate` and its `--log --since --json` CLI contract; the proxy's periodic `"proxy routing snapshot"` debug line (a `slog` record with `sublevel`/`message` per the desktop log format `routing-baseline` already reads — capacity is stripped from that line; peaks/reservations remain).
- Produces: `node scripts/capacity-soak.mjs --log <path> --out <dir> --port <p> [--port <p> ...] [--state <path>]`; one NDJSON file per UTC day per kind (`capacity-YYYY-MM-DD.ndjson` rows `{capturedAt, port, doc}`, `baseline-YYYY-MM-DD.ndjson` rows from `tabulate` per window, `snapshot-YYYY-MM-DD.ndjson` rows `{capturedAt, generation, engines}`); state file `{lastRunUtc}` so re-runs don't double-count (R67). Task 9 and the weekly report read these; nothing in `services/` consumes them.

- [ ] **Step 1: Write the failing tests** (`node --test scripts/capacity-soak.test.mjs`): with a stub HTTP server on `127.0.0.1` answering `/v1/capacity` and a temp log containing one `proxy/request` row and one `"proxy routing snapshot"` line — one run writes all three kinds with correct shapes; a second run with unchanged state writes **nothing new**; advancing the state re-reads the window; a dead `--port` records a `{capturedAt, port, error: "unreachable"}` capacity row without failing the run (soak must survive an engine-less hour); unknown args exit 2 like `routing-baseline`.
- [ ] **Step 2: Run, verify fail (`Cannot find module`); implement** — reuse `parseLogLines`/`tabulate` by import (do not re-parse the log a second way); plain `fetch` for the endpoint; `--since` from the state file, capped at 25 h to survive a hub that slept; write rows atomically (write-then-rename per run is enough).
- [ ] **Step 3: Run, verify pass.**
- [ ] **Step 4: Document the hourly entry** — usage block in the script header plus a runnable line here in the plan and in the ledger: macOS `launchd` `StartCalendarInterval` (Hour: * / Minute: 7) plist example and a cron fallback line. No plist committed to the repo tree; the operator installs from the documented block during Task 9.
- [ ] **Step 5: Commit** `git commit -s -m "feat(scripts): hourly soak recorder for capacity, baseline, and routing snapshots"`

---

### Task 9: Coverage verification pass (live, arcturus — runbook)

Not TDD; a runbook whose recorded evidence is the deliverable, following the Checkpoint 1 style (append the run record under a "Coverage verification pass" section at the bottom of this file, plus the ledger). Prerequisites: the branch build running on the hub's **desktop instance** with all four engines registered there — Step 0 reconciles the `~/.nvpair` vLLM launch lineage with the desktop instance first (the R-D stand-up residue; LM Studio live shape already captured 2026-12-25).

- [ ] **Step 0: Same-instance reconciliation.** All four engines installed/running and *registered in the one PAIR instance under test*; record engine ports and PIDs; `pgrep` proves the supervised `ollama serve` parent owns the runner children seen earlier.
- [ ] **Step 1: Rows visible end-to-end.** For each engine: `routing/diagnostics` (`<engine>-proxy:routing/diagnostics` over the hub's RPC path) shows capacity rows with the expected engine's fields: llama.cpp unchanged (regression pin); vLLM `slotsTotal=32` (its live `--max-num-seqs`) + stated queue; LM Studio loaded MLX row slots 4 / context 8192, unloaded row static context; Ollama `/api/tags` rows with static context and nil slots (models unloaded).
- [ ] **Step 2: The Ollama ladder in the live fleet.** (a) Load a model: runner child `-np` appears, loaded row flips to `runner-argv` within one sweep (≤5 s + 2 s), `-np 1` recorded as this fleet's observed default (FAQ corroboration). (b) Declare `OLLAMA_NUM_PARALLEL=2` via Task 7's path, restart ollama, reload: argv `-np 2`, engine-stated wins the display; unload → unloaded row now `launch-env`. (c) Remove the declaration, restart: unloaded row `derived-default` **only** for models the runner cache stated (fresh proxy = none until first load — record this honestly). (d) Fire 3 concurrent generations against a 2-slot run → peak ≥2 → the endpoint's derived rows demote to `unknown` while the scheduler table still shows slots 1 (R28-style cross-check via `routing/diagnostics`).
- [ ] **Step 3: Ceiling behavior per engine.** Burst each engine past its stated ceiling (vLLM 32, LM Studio 4, Ollama per its stated run, llama.cpp 4) → the stage-2 known-ceiling 429 path fires for each owner kind with `Retry-After` from real queue depth where stated (vLLM) and the default service-time table where not (ollama/lmstudio); zero 502s; demotions stay zero.
- [ ] **Step 4: The endpoint against live truth.** `curl http://127.0.0.1:<each-port>/v1/capacity` for all four engines: cross-check `freeSlotsAtLeast` against the diagnostics table at the same instant; confirm the falsifier's effect is endpoint-only (Step 2d pair); confirm `?limit=2` pagination walks and `?model=` filters; non-loopback refusal documented from the ingress log line (no remote client attempted).
- [ ] **Step 5: Recorder soak-in.** Install the hourly entry (Task 8 Step 4); run ≥4 hours (or fake the state file forward); one `capacity-soak report` sanity read of each NDJSON kind; append weekly-report commands (routing-baseline + a jq one-liner per design metric (a)–(d)) to the ledger.
- [ ] **Step 6: Record.** Append results, exact SHAs, and any recorded unknowns (e.g., an engine that could not be stood up that hour) to this plan's record section; commit `docs(plan): coverage verification pass record`.

---

## Coverage verification pass — run record

### Run 1 — 2026-12-26/27, arcturus (headless branch-build hub)

**Topology.** Headless `nvpair-ui-broker` (branch build @ `15628fbb`+`3163f5c6`)
over stdio FIFOs with `--log-level debug`, all ten workers, all four engines
live: llama.cpp :8081 (facade 8080), Ollama :11435 (facade rebound to **11436**
via settings `proxyPort`), LM Studio facade 1234, vLLM :8001 (facade 8000).
Ollama re-adopted then cleanly re-launched PAIR-managed through the ladder's
settings cycle. Fleet: six nodes discovered (arcturus, amd64-worker-1, canopus,
sirius, bellatrix, sagittarius).

**Step 0 — reconciliation.** Single-instance discipline recorded; ports, PIDs,
supervision lineage (broker→engine-manager→{ollama serve, llama-server, vllm})
pinned. Ops lessons banked: after any restart verify sole broker via
`pgrep -fl nvpair-ui-broker` (relative-path cmdlines defeat path greps — two
hub stacks raced briefly, killed); the proxy ignores SIGTERM — respawn needs
SIGKILL and the supervisor re-spawns.

**Step 1 — rows per engine.** All four engines carry live capacity rows at
every seam (engine-manager `/v1/engine-state`, relay record, proxy table via
`routing/diagnostics`, `/v1/capacity`), including vLLM
`slotsTotal 32 / operator-declared` from `--max-num-seqs 32`.

**Finding #1 (fixed, `15628fbb`).** vLLM — the only `LoadOnRequest` engine —
is the only facade receiving `node/set-local-models`; its broker-owned local
projection (`ID = nodeID = HostUUID`) shadowed the capacity-bearing relay twin
at the proxy, so the proxy read "no opinion" for its own vLLM node. The
projection now inherits the shadowed twin's capacity at the read seams
(`Discovery.Get`/`Nodes`). Live-verified: `slotsTotal 32`, endpoint row
`freeSlotsAtLeast 32`.

**Finding #2 (fixed, `3163f5c6`).** The endpoint's free-slot gate required
engine-level pool counters, which Ollama's reader deliberately never states —
its ladder figures live on model rows. The projection now falls through to the
model row's `SlotsShare` (pool total = share, free = share − own in-flight,
floored 0; engine-level math unchanged where stated). Live-verified through
the whole ladder: cold+declared `launch-env 2` → loaded `runner-argv 2`
(precedence flip) → endpoint `slotsFree 2 / freeSlotsAtLeast 2`.

**Step 2 — endpoint vs live truth.** Four-state matrix: llamacpp hub
`unknown/null` vs worker `engine-stated/4`; ollama `engine-stated/2` (post
fix); lmstudio `engine-stated` free-absent (loaded:false); vllm full.
Pagination cursor null on single-page docs; short-form cursor and limit
pinning stay unit-covered.

**Step 3 — Ollama ladder.** As Step 1's ladder record; derived-default rung
and its falsifier were not staged live (needs the declaration removed plus
restart windows; unit-pinned, and the recorder will keep observing). Ollama
`-np` default expectation confirmed (`runner-argv 1` when loaded with no
declaration, observed before the declaration was set).

**Step 4 — ceiling bursts.** vLLM at ceiling: 40×1024–2048-token completions;
at the `free=0, queue=8` sample a probe answered **429 with
`Retry-After: 489`** — engine-stated running(32)/waiting(8) through a fresh
record into the single-owner known-full verdict, queue depth feeding the
hint (≈8 × 61 s service) exactly as designed. Ollama/LM Studio single-owner
models correctly keep stage-1 dispatch (emission gate
`minModelOrderOwners = 2`: a single machine never reports itself saturated),
and the engine's own queue absorbs the over-parallel burst.

**Design-consistent observations (no fix).** Scheduler model frames are
demand-gated (catalog workloads), so raw loopback bursts run frameless and
the dispatch ledger stays empty by design; `/v1/capacity` therefore subtracts
workload-path reservations, not raw-traffic in-flight — the single-owner case
is moot (no other destination), the multi-owner case always carries frames.
Snapshot generations reset per proxy process, so recorder windows must be
grouped by capture time, not by generation alone.

**Step 5 — recorder.** `scripts/capacity-soak.mjs` installed hourly at :07
via `~/Library/LaunchAgents/com.nvidia.pair.capacity-soak.plist`; first run
wrote 4 capacity docs + 80 snapshots, baseline correctly empty (no
model-tagged dispatch rows yet). Weekly-report jq verified against day files
(model × samples × maxFree × unknownEver distribution; ollama reads
`2 / 0` post-fix). Soak-in clock starts 2026-12-27 02:07 UTC; ≥4 h before
Step 6 sign-off.

**Step 6 — open items.** (a) ≥4 h of recorder rows; (b) derived-rung live
staging decision stays with the soak; (c) swap to the GUI dev instance for
the soak's later hours is compatible — same ports except the 11436 note;
(d) fleet-side `vl` advertising: TXT proves `vl=8000`, mixed-fleet vLLM
rows ride the same fixed seams and will show up in fleet snapshots.


**Step 6 — signed off (2026-12-27 06:07 UTC).** The recorder delivered 5 of 5
hourly ticks from the soak-in start (02:07, 03:07, 04:07, 05:07, 06:07 UTC —
a four-hour span, no gaps; `state.json` cadence current). The closing tick
carries the post-fix truths at every seam: llamacpp `4 / 0`, ollama `2 / 0`
(launch-env rung), LM Studio `null / 1` ×2 (honest unknowns), vLLM `32 / 0`;
snapshot volume on cadence. Disclosure: the window overlapped block 2A's
planned connection-close spike at 05:00–05:12 UTC (long generations on three
engines, plus a disclosed ~1700-probe pacing flood on the ollama facade) —
the recorder took real load without missing a tick, which is soak evidence
rather than contamination. Open item (b) resolves: the derived rung is
already live (its falsifier was verified end-to-end in the fix round,
`99d13e4b`), and the soak required no further change. Items (c)/(d) stand as
written. **Block one — stages 1–2 plus the coverage verification pass — is
verification-complete;** the branch's longer soak continues as the PR's
acceptance gate.
