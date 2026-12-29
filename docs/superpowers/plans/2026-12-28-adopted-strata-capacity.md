<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Adopted-engine capacity + Strata reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every running engine — adopted or PAIR-launched — gets its capacity read; a new Strata reader turns `/health`+`/slots`+`/metrics` into engine-stated slot facts that both `/v1/capacity` front doors publish.

**Architecture:** `services/nvpair-engine-manager` owns per-engine capacity readers that publish `noderec.EngineCapacity` records relayed to the hub; `services/nvpair-proxy` projects those records into the facade and cluster availability documents. This plan removes the sweep's `adopted` suppression, adds `readStrataCapacity`, and teaches the proxy's provenance classifier the `strata` class. No wire-type changes; no routing changes.

**Tech Stack:** Go 1.25+, stdlib `net/http` + `encoding/json`, `testify`; repo mock harness `capacityTransport` in `enginestate_test.go`.

**Spec:** `docs/superpowers/specs/2026-12-28-adopted-strata-capacity-design.md` (read it first; this plan argues from it)

## Global Constraints

- Every touched Go file keeps its two-line SPDX header; run `gofmt` on every changed file.
- Test names follow `Test<Subject>_<ExpectedBehavior>`; case names descriptive, comments explain intent.
- Never log response bodies, prompts, or key material — operational metadata only (engine, port, loaded, pool size).
- Absent is never zero: readers state facts or say nothing via nil pointers.
- `services/versions.json` / `CHANGELOG.md` are never edited; bumps are declared upstream at PR time.
- Commits are signed: `git commit -s`.
- The switch in `readEngineCapacity` matches engine registry names as string literals (`"llamacpp"`, `"vllm"`, `"lmstudio"`, `"ollama"`); Strata's registry name is `"strata"`.

## Review Focus

Failure modes no task's own tests exhaust — pin each where noted:

- A **key-gated/refusing Strata** (HTTP 401 on `/health`) must publish exactly today's empty sample — readers must not turn a refusal into `loaded:false` or a zero pool. (Task 2 test `..._PublishesNothingOnARefusedSurface` + Task 3 unknown-row test.)
- A **loaded engine whose `/slots` is momentarily empty** must never state `SlotsTotal: 0` — the router treats a stated zero-free fresh record as at-capacity and would skip a working engine. (Task 2 `..._WithholdsThePoolFromAnEmptySlotList`.)
- An **unloaded (evicted) model** must not look like free capacity: `Loaded: false` row, no counters, and downstream provenance stays `unknown`. (Task 2 `..._ListsAnEvictedModelWithoutCapacityClaims`; Task 3 unknown-provenance assertion.)
- **Elastic pool sizes must never enter `EqualConfig`-compared row fields** (`SlotsShare`, `ServingModel`, `ContextPerSlot` except the stable loaded `n_ctx`): live `len(/slots)` belongs to engine-level counters only. (Task 2 pool-placement assertions.)
- **Adopted non-Strata engines** now flow through their existing readers; a reader's own failure path (not a new gate) must be what keeps a hostile adopted engine unknown, and sweep fan-out must stay bounded by the existing client timeouts. (Task 1 sweep test; Task 2 error-path test.)

---

### Task 1: Remove the `adopted` gate from the capacity sweep (engine-manager)

**Files:**
- Modify: `services/nvpair-engine-manager/enginestate.go` (`readEngineCapacity` ~:138–165; `engineCapacity` ~:183/:191; comments ~:38–42, :85–93, :249–256)
- Modify: all `readEngineCapacity(` test call sites in `services/nvpair-engine-manager/*_test.go` (drop the trailing bool argument)
- Test: `services/nvpair-engine-manager/enginestate_test.go`

**Interfaces:**
- Consumes: nothing new.
- Produces: `func (e *Executor) readEngineCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error)` — the `adopted bool` parameter is **gone**; every existing and future reader keeps its `func(ctx, engine string, port int) (engineCapacitySample, error)` shape. Task 2 registers `readStrataCapacity` into this switch.

- [ ] **Step 1: Write the failing sweep test** in `enginestate_test.go`:

```go
func TestEngineCapacity_ReadsAnAdoptedEngineLikeAnyOther(t *testing.T) {
	// Adoption is no longer a reason to withhold the read: what an engine
	// reports is decided by what its reader can read. An adopted, running
	// llama.cpp with an answering surface must publish a stated pool.
	ex := llamaTestExecutor(t, "llamacpp")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models": ok(modelsDoc(llamaQwen)),
		"/slots" + q(llamaQwen): ok(slotsJSON(8, 2, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(2, 1)),
	}, nil)
	markRunning(t, ex, "llamacpp", nil)
	st, err := ex.state("llamacpp")
	require.NoError(t, err)
	st.mu.Lock()
	st.adopted = true
	st.mu.Unlock()

	samples, err := ex.engineCapacity(context.Background())
	require.NoError(t, err)
	requireReported(t, "SlotsTotal", samples["llamacpp"].SlotsTotal, 8)
}
```

(If `markRunning` already returns/exposes the state or an adopted variant exists, reuse it instead of the lock block — same assertion.)

- [ ] **Step 2: Run it, verify it fails** — `go test -count=1 -run TestEngineCapacity_ReadsAnAdoptedEngineLikeAnyOther ./` fails on `SlotsTotal` being nil (adopted suppression still returns the empty sample).

- [ ] **Step 3: Remove the gate.** In `readEngineCapacity`: delete the `adopted bool` parameter, the `if adopted { … }` block, and rewrite the doc comment to the new rule — *"Every running engine's capacity is read; what an engine reports is decided by what its reader can read, and a reader's failure — including an engine that refuses — lands as the empty sample downstream. Adoption is not a suppression."* Keep the `default:` branch (reader-less engines → empty sample) with its honest log line. In `engineCapacity()`: stop reading `st.adopted` at the `installed, running, adopted, port :=` line and call `e.readEngineCapacity(ctx, name, port)`.

- [ ] **Step 4: Fix the call sites and the stale comments.** Mechanically drop the trailing argument from every test call (`grep -n "readEngineCapacity(" *_test.go`). Then rewrite the three comments that carry the old ruling:
  - `:38–42` (nil-`Downloaded` example): "an adopted engine" is no longer an example of a silent reader — the silent examples are readers whose surface states no download fact (vLLM's does; llama.cpp's does even when adopted).
  - `:85–93` (`Enabled`/`AwaitingModel`): vLLM "runs for installed, running, non-adopted engines" → "installed, running engines"; "the adopted and no-surface paths return an empty sample" → "the no-surface and failed-read paths state nothing at all".
  - `:249–256` (`Models`-nil three-state): the never-read example "(Strata, an adopted process)" becomes "an engine with no reader, or a reader whose read failed".

- [ ] **Step 5: Full module green** — `cd services/nvpair-engine-manager && go test -count=1 ./...` (all green; gofmt/vet clean).

- [ ] **Step 6: Commit** — `git commit -s -m "feat(engine-manager): read engine capacity regardless of adoption"`.

### Task 2: `readStrataCapacity` (engine-manager)

**Files:**
- Create: `services/nvpair-engine-manager/enginestate_strata.go`
- Create: `services/nvpair-engine-manager/enginestate_strata_test.go`
- Modify: `services/nvpair-engine-manager/enginestate.go` (one `case "strata":` line in the `readEngineCapacity` switch)

**Interfaces:**
- Consumes: `fetchEngine`/`readEngineState` (loopback GET with the identity-probe header); `engineCapacitySample`/`modelCapacity` as defined in `enginestate.go`.
- Produces: `func (e *Executor) readStrataCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error)` registered as `case "strata":` in the sweep switch. Record facts set: engine-level `SlotsTotal`, `SlotsInUse`, `QueueLength`; row `Loaded`, `ServingModel` (pointer to `/health.model`), `ContextPerSlot` (loaded only), `InFlightEngine` (pool-present only). Row `SlotsShare` and `Downloaded` stay nil; `SlotsSource` stays `""` (no statement).

- [ ] **Step 1: Write the failing tests** in `enginestate_strata_test.go` following the `capacityTransport` harness (routes `"/health"`, `"/slots"`, `"/metrics"`):

```go
const strataModel = "qwen4-35b-a3b-ud-iq4_xs"

func strataHealth(loaded bool) string // {"status":"ok","model":strataModel,"max_context":65536,"loaded":<loaded>,"api_key":false}
func strataSlots(entries ...string) string // JSON array; entry shapes:
//   idle:  {"id":0,"n_ctx":65536,"is_processing":false,"n_prompt_tokens":23}
//   busy:  {"id":0,"n_ctx":65536,"is_processing":true,"n_prompt_tokens":5}
func strataMetrics(queued *int) string // {"live":{"queued":<n or null>,"state":"idle"}}
```

Five tests, each asserting the design's table row for one state:

1. `TestReadStrataCapacity_StatesPoolAndBusyFromTheEnginesOwnSlotList` — loaded, two entries one `is_processing: true`, `/metrics` queued 3 → `SlotsTotal=2`, `SlotsInUse=1`, `QueueLength=3`, row `Loaded`, row `InFlightEngine=1`, row `ContextPerSlot=65536`, row `ServingModel==strataModel`, and `requireUnknown` for `SlotsShare` (elastic list never enters the config-compared field).
2. `TestReadStrataCapacity_WithholdsThePoolFromAnEmptySlotList` — loaded, `[]` → `SlotsTotal`/`SlotsInUse`/`InFlightEngine` all nil ("a loaded engine never poses pool of 0"), while `QueueLength`, inventory `Loaded`, and `ServingModel` still state.
3. `TestReadStrataCapacity_ListsAnEvictedModelWithoutCapacityClaims` — `loaded:false`, `[]` → row `Loaded=false`, all slot counters nil, queue still stated if `/metrics` answers it.
4. `TestReadStrataCapacity_StatesNothingOnAMissingServedModelName` — `/health` answers with no usable `model` → the reader returns an error (a nameless loaded engine is a shape the fleet must never see; silence is safer than an empty-string row).
5. `TestReadStrataCapacity_PublishesNothingOnARefusedSurface` — `/health` answers 401 → `readEngineCapacity` path yields an error (via `readStrataCapacity` directly: `require.Error`), so the sweep publishes its empty sample; no partial facts leak.

- [ ] **Step 2: Run them, verify all fail** — build failure "undefined: readStrataCapacity" (register nothing yet; call the method in tests directly).

- [ ] **Step 3: Implement** `enginestate_strata.go`: JSON shapes `struct{ Model string; Loaded bool }` (`/health`), `[]struct{ NCtx int \`json:"n_ctx"\`; IsProcessing bool \`json:"is_processing"\` }` (`/slots`), `struct{ Live struct{ Queued *int } }` (`/metrics`). Rule the reads: `/health` or `/slots` failing → return the error (whole read failed); `/metrics` failing → `QueueLength` stays nil and the sample is still published — queue is a garnish fact, the pair `health`+`slots` is the authority (rationale in a doc comment, citing `/status` staleness observation and the design table). On success: build `Models[health.Model]` exactly per the table; set `ObservedAt: time.Now()`; slog `Debug` metadata only (engine, port, loaded, pool length — never bodies). Register `case "strata": return e.readStrataCapacity(ctx, engine, port)`.

- [ ] **Step 4: Run tests, verify green** — `go test -count=1 -run TestReadStrataCapacity ./`; then full module suite green.

- [ ] **Step 5: Commit** — `git commit -s -m "feat(engine-manager): read Strata capacity from its own health, slots, and metrics surfaces"`.

### Task 3: The `strata` provenance class (proxy, both front doors)

**Files:**
- Modify: `services/nvpair-proxy/capacityhttp.go` (`capacityProvenance` ~:139)
- Test: `services/nvpair-proxy/capacityhttp_test.go`, `services/nvpair-proxy/capacitycluster_test.go`

**Interfaces:**
- Consumes: unchanged signature `capacityProvenance(engine string, row noderec.ModelEntry, peak int) string`; `strataCapacityFixture` (capacityhttp_test.go); `routerEngineServes(...).withCapacity(...)` (router_test.go).
- Produces: for `engine == engines.NameStrata` — `capacityProvenanceEngineStated` exactly when `row.InFlightEngine != nil` (the reader stamps it only when the engine stated its pool — a loaded, pool-bearing row); otherwise `capacityProvenanceUnknown` (evicted or pool-unmaterialized rows carry no slot statement, mirroring llama.cpp's "row states nothing ⇒ unknown" shape rather than LM Studio's unconditional rule, because Strata's pool presence varies with load state).

- [ ] **Step 1: Write the failing tests.**
  In `capacityhttp_test.go`: `TestCapacityProvenance_StrataStatesSlotsOnlyWhenThePoolWasStated` — row with `InFlightEngine` set → `capacityProvenanceEngineStated`; rows nil there (both the evicted and empty-pool shapes) → `capacityProvenanceUnknown`.
  Extend the facade path: `TestStrataFacadeServesStatedCapacity` using `strataCapacityFixture` seeded with `EngineCapacity{SlotsTotal: capacityInt(1), SlotsInUse: capacityInt(0), ObservedAtUnix: now.Unix(), Models: [row: Name "qwen4-35b-a3b-ud-iq4_xs", Loaded: true, InFlightEngine: capacityInt(0), ContextPerSlot: capacityInt(65536)]}` → the served `/v1/capacity` document shows `slotsProvenance "engine-stated"`, `slotsFree 1`, cluster `freeSlotsAtLeast 1` — and alongside, the evicted record shape (`Loaded:false`, no counters) still yields `unknown` + nil free (the honest pair, one test).
  In `capacitycluster_test.go`: `TestClusterCapacityDoc_TakesStrataSlotsFromEngineStatedFigures` — `routerEngineServes("strata", "host-x", "qwen4-35b-a3b-ud-iq4_xs").withCapacity(<same stated record>)` merged alongside unknown rows: `freeSlotsAtLeast` counts only the stated row, `unknownOwners` counts the other.

- [ ] **Step 2: Run, verify RED** — provenance assertions fail on `unknown` (the `default:` branch).

- [ ] **Step 3: Implement** the `case engines.NameStrata:` branch with the condition and a comment naming the precedent it borrows from (llama.cpp's nil-share shape) and why the unconditional LM Studio rule would lie for an evicted Strata model.

- [ ] **Step 4: Run, verify GREEN** — named tests pass, then full `nvpair-proxy` suite green (the cluster capacity suite from the previous plan must not flinch: its strata fixtures state no counters and stay unknown).

- [ ] **Step 5: Commit** — `git commit -s -m "feat(proxy): class Strata slot figures as engine-stated when stated"`.

### Task 4: Fleet battery, rebuild, live acceptance

**Files:**
- No product-code changes; append findings to `.superpowers/sdd/2026-12-28-adopted-strata-capacity/progress.md`.

**Interfaces:**
- Consumes: Tasks 1–3 on branch tip.
- Produces: rebuilt `desktop/cli-bin` binaries, a restarted validation hub, and the live `/v1/capacity` evidence record.

- [ ] **Step 1: Cross-module battery** — `go test ./...` in `services/nvpair-engine-manager` and `services/nvpair-proxy` (fresh run each), `gofmt -l` and `go vet ./...` in both; `cd services/tests && go test ./...` (cross-process coverage of the capacity relay — treat skips as untested).
- [ ] **Step 2: Rebuild and redeploy the hub** — `cd desktop && npm run build:modular-binaries` (engine-manager and proxy compile into `cli-bin`; restore `THIRD_PARTY_NOTICES.md` and `desktop/src/ui/lib/kaizen-ui-foundations/` with `git checkout --` afterward — known build-script regression, never commit it). Restart the validation stack (`stack/stop.sh`, `stack/start.sh`).
- [ ] **Step 3: Hub-side acceptance** — `curl 127.0.0.1:9999/v1/capacity`: arcturus's own key-gated Strata must still report `unknown` rows (honest refusal) and the cluster doc shape is intact (`scope:"cluster"`, engine stamps). `curl 127.0.0.1:17830/v1/capacity` (facade): same honesty for the refused local read.
- [ ] **Step 4: Node-side acceptance (user-deployed)** — hand the user the rebuilt binaries; after they deploy to one opened worker, `curl` the hub again and require the worker's row to show `slotsProvenance` stated and `freeSlotsAtLeast` reflecting the engine's own slot list (1 on the 4 GB worker; 0 while busy). Until deployment, record the worker rows as still-unknown — the old node binary publishes the empty sample.
- [ ] **Step 5: Commit** (docs/ledger only) — `git commit -s -m "docs(proxy): record adopted-capacity live acceptance"`.
