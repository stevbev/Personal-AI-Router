<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage 2 — Constraint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make free engine slots a hard constraint on routing: the scheduler emits per-`(engine, model)` constrained orders with honest saturation verdicts, the proxy counts its own dispatches against ceilings, and a known-saturated cluster answers `429 + Retry-After` instead of hanging.

**Architecture:** Facts stay where stage 1 put them (engine-manager readers → scanner → directory → scheduler and proxy, all on the existing 2 s channel; addendum resolution 4.3 makes that channel final). Stage 2 adds per-key snapshot identity (schedulerwire `ModelPriority` frames with per-key generations minted by the broker), moves the constraint into the scheduler's emission, and gives the proxy a `(node, model)` reservation ledger plus ceiling checks so it never dispatches past a stated ceiling.

**Tech Stack:** Go 1.25+ (services/), Node ESM for repo tooling, vitest only where a desktop file is touched (none expected). No TypeScript behavior change this stage.

**Spec:** `docs/superpowers/specs/2026-12-13-pair-routing-capability-and-capacity-design.md` (§6.4, §6.5, §6.5.1, §6.9, §6.11, §8) read together with `docs/superpowers/specs/2026-12-19-pair-routing-stages-234-addendum.md` (resolutions 4.1–4.5, R-A…R-D, amendments 1–5). The addendum wins where the two disagree. Ground truth for stage 1 behavior: `docs/superpowers/plans/2026-12-15-stage1-cluster-baseline.md`.

## Global Constraints

- Sign every commit (`git commit -s`). Never edit `services/versions.json`, `CHANGELOG.md`, or `desktop/docs/services-api.md` (automation-owned/generated).
- Every changed Go file goes through `gofmt`, tests included. Run `go test ./...` from each changed component; wire changes additionally run `npm run service-contracts:check` from `desktop/` after regenerating with `npm run service-contracts:write`.
- TypeScript: no casts, no `any`. Say "engine", not "backend", in new prose.
- Never log prompts, messages, response bodies, PINs, or keys; log engine, model, node, job IDs.
- No PAIR-managed queue (spec §6.9.1 closed). No deletion of the three per-engine name maps (R35 permanent). No capacity inference: read facts or report unknown — and nothing added by this plan may wake an engine (ruling R41 class).
- Absent ≠ zero, always: a nil pointer or absent map key means "not reported"; no task may normalize unknown into zero or into "free".
- `observedPeak` values stay advisory and proxy-local; nothing may feed them to scheduler decisions (resolution 4.1).
- This branch's eventual PR needs one release-intent block describing the FINAL shipped behavior; the 429 status change must be a changelog bullet (spec §6.9). Track it in the ledger, not in versions.json.
- Line-number anchors drift; anchor by function name. `desktop/src/electron/service-bridge/modular-state.ts` and the TUI need no changes this stage (capacity display already ships).

## Rulings made while planning (ledger numbers)

- **R42 — Node-wide ranking is untouched this stage.** Model-keyed lists rank by today's load term (`pending + gpuPressure`) primary, then free slots descending, then `gpuPressure`, then stable UUID (spec §6.5 tie-breaks). Replacing the comparator itself waits for stage 3's predicted seconds, so workload scheduling does not half-migrate.
- **R43 — Exploration discount ships with stage 3**, because its carrier is `predicted_seconds` (addendum stage-2 list wording resolved). Stage 2 ships the constraint-side hysteresis only.
- **R44 — Constants [MY CALL]:** `capacityReadTimeout = 2s` (per proxied engine capacity read); `freeRecheckWindow = 10s` (hysteresis, equal to the scheduler's `capacityFreshness`); `demandWindow = 60s` (how long a key keeps emitting after its last pending sighting); silence bound = `max(45s, 4 × TTFB EMA)` for the model on that node, floor 45s when no samples; `defaultServiceTimeByEngine` = llamacpp 10s, ollama 20s, lmstudio 15s, vllm 15s, strata 30s, unknown 30s; peak-pair and TTFB-EMA idle TTL = 1h, sweep 5min.

## Review Focus

1. **A frame whose key no candidate matches, or no frame at all** (old scheduler, single-owner model, no demand): the proxy routes exactly as stage 1 — absence means unconstrained, never "zero candidates" or zero-free.
2. **A capacity record that goes stale mid-burst** (peer silent, `capacityFreshness` passed): the scheduler treats that owner as unknown-ceiling (unconstrained, and it blocks `saturated=true`); the proxy never skips a candidate on an aged record. A stale value that would have looked saturated must never produce a 429.
3. **A manual entry shadowing a discovered record of the same host:** owner counting collapses them to one provider (resolution 4.5); a "two owners, one machine" fleet must never be reported `saturated` because one GPU was counted twice.
4. **A sleeping or cold model:** bounded capacity reads must not wake it (§6.3), and the inference silence bound must never apply to a row not reported `Loaded` — a load taking minutes is not a silent engine.
5. **A 429 the client can act on:** `Retry-After` always present and ≥ 1, computed from queue depth × service time, never the hardcoded `"1"`; unknown ceilings never 429; the never-empty list still dispatches while any owner is unknown.

---

### Task 1: Log-tabulation tool (OBL-31)

**Files:**
- Create: `scripts/routing-baseline.mjs`
- Create: `scripts/routing-baseline.test.mjs`

**Interfaces:**
- Consumes: nothing. Produces: `node scripts/routing-baseline.mjs --log <path/to/nvpair.jsonl> [--since <ISO>] [--json]` printing, per `(node, model)`: request count, status-code histogram, TTFB median/p95 ms; plus a `--totals` block with 429/502/503 counts and dispatch counts (for §8's wasted-dispatch rate). Checkpoint 1 (Task 17) calls this; it must run on a plain checkout.

- [ ] **Step 1: Write the failing test** — `scripts/routing-baseline.test.mjs`, run with `node --test scripts/routing-baseline.test.mjs`. Fixture: a temp `nvpair.jsonl` with three relayed `proxy/request` log entries carrying `node_id`, `model`, `status`, `ttfb_ms` (shape: the entries `desktop/src/electron/service-bridge/modular-supervisor.ts` writes; use one real line's shape, metadata only, no prompt text). Assert `tabulate(rows)` returns per-`(node, model)` counts, a status histogram with `429` distinct from `502`, and p95 = the 95th-percentile value. One fixture line for a second model proves grouping.
- [ ] **Step 2: Run, verify it fails** (`Cannot find module`).
- [ ] **Step 3: Implement** `scripts/routing-baseline.mjs`: exported `tabulate(rows)` (pure) + CLI wrapper reading JSONL, keeping lines whose `method` is `proxy/request` and whose params carry `node_id` + `model` (ruling R33: only model-tagged requests count), ignoring everything else without erroring.
- [ ] **Step 4: Run, verify it passes.**
- [ ] **Step 5: Commit** `git add scripts/routing-baseline.mjs scripts/routing-baseline.test.mjs && git commit -s -m "feat(scripts): add routing-baseline log tabulation (OBL-31)"`

---

### Task 2: Provider identity — collapse manual/discovered twins in the proxy

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (`resolveCandidates` at ~2098, `nodeCandidates` at ~2752)
- Modify: `services/nvpair-proxy/discovery.go` (only if the routable `Node` lacks a host-UUID field — check first; `SetPriority`'s hostUuid stamping proves it travels)
- Test: `services/nvpair-proxy/candidates_test.go` (extend)

**Interfaces:**
- Produces: `func providerIdentity(n Node) string` (proxy-local, unexported ok) — returns the node's host UUID; empty string falls back to `n.ID` (unknown identity must not merge with anything). Used by Task 6's owner counting and by `resolveCandidates` dedupe.

- [ ] **Step 1: Write the failing test** — `TestResolveCandidates_CollapsesManualAndDiscoveredTwins`: two `Node`s advertising model `"m"` with the same host UUID, one manual-style, one discovered; one candidate survives, and it is the one whose addresses came from the manual record (dispatch preference [MY CALL]: manual over discovered because the operator's address is authoritative; if both are discovered, keep higher ID).
- [ ] **Step 2: Write the pin** — `TestResolveCandidates_KeepsDistinctHostsApart`: two nodes with different host UUIDs advertising `"m"` stay two candidates (this is the dedupe, never a merge).
- [ ] **Step 3: Run, verify failures.**
- [ ] **Step 4: Implement** `providerIdentity` and the collapse in `resolveCandidates` before per-node fan-out; one candidate per identity, order of the surviving set unchanged (stage-1 order preserved after collapse).
- [ ] **Step 5: `gofmt`, `go test ./...` in `services/nvpair-proxy`, commit** `-s -m "fix(proxy): collapse manual/discovered node twins into one provider candidate"`.

---

### Task 3: Wire — `ModelPriority` frames, per-key generation, drop `NodeRank.Rank`

**Files:**
- Modify: `services/shared/schedulerwire/schedulerwire.go`
- Modify: scheduler `status` surfacing (`services/nvpair-job-scheduler/schedule.go`) so `scheduler:get-status` keeps its `rank` field via a local struct, not the wire type
- Modify: `services/nvpair-proxy/proxy.go` (`SetPriority`, `setPriorityLocked`, status line at ~2841) — consumers of `Ranks[].Rank`
- Test: `services/shared/schedulerwire/*_test.go` (extend), scheduler + proxy call-site tests

**Interfaces:**
- Produces (exact):
  ```go
  // ModelPriority is one (engine, model) constrained order. Generation is
  // minted by the broker per key; the scheduler emits without it.
  type ModelPriority struct {
      Engine            string   `json:"engine"`
      Model             string   `json:"model"`   // capacity-row (native) name
      Nodes             []string `json:"nodes"`   // ordered host UUIDs, free-first
      Saturated         bool     `json:"saturated,omitempty"`
      RetryAfterSeconds int      `json:"retryAfterSeconds,omitempty"`
      Generation        uint64   `json:"generation,omitempty"`
  }
  func (p ModelPriority) Key() ModelKey
  func (p ModelPriority) Clone() ModelPriority
  func (p ModelPriority) SameFrame(o ModelPriority) bool // ignores Generation
  type ModelKey struct{ Engine, Model string }
  ```
  and the notification method constant `MethodModelPriority = "schedule:model-priority"`; `NodeRank` loses `Rank` (spec §6.11(4) — order is the contract).

- [ ] **Step 1: Write the failing tests** in the shared package: `TestModelPriority_SameFrameIgnoresGeneration` (differ only in `Generation` → equal; differ in `Nodes`, `Saturated`, or `RetryAfterSeconds` → not), `TestModelPriority_CloneCopiesNodesIndependently`, and a JSON round-trip pinning that a zero `RetryAfterSeconds` is absent from the document while `Saturated=false` may be omitted (consumers treat absent as false).
- [ ] **Step 2: Run, verify compile failure** for `NodeRank.Rank` usages — grep `\.Rank` across `services/` and fix each: proxy `setPriorityLocked` (never read it in production), scheduler `rankAt` (fills `Rank`), scheduler status tests. Scheduler `statusResult` gains a local `EmittedNode{ID string; Pending, GPUPressure, Rank int}` so `scheduler:get-status` output is unchanged on the wire.
- [ ] **Step 3: Implement** the additions above; run `go test ./...` in `shared/schedulerwire`, `nvpair-job-scheduler`, `nvpair-ui-broker`, `nvpair-proxy`, then from `desktop/`: `npm run service-contracts:write && npm run service-contracts:check` (the scheduler status is relayed; regeneration must be a no-op for unchanged names).
- [ ] **Step 4: Commit** `-s -m "feat(wire): per-(engine,model) priority frames; drop unused NodeRank.Rank"`.

---

### Task 4: Broker — per-key cache, dedupe, generation, respawn repush

**Files:**
- Modify: `services/nvpair-ui-broker/broker.go` (`cachePrioritySnapshot` ~1942, `applyPriority`, `sendPriority`, `repushPriority` ~2062, the `schedule:model-priority` relay case near the `schedule:priority` case ~1887)
- Test: `services/nvpair-ui-broker/*_test.go` (extend the priority-relay tests)

**Interfaces:**
- Consumes: `schedulerwire.ModelPriority` from Task 3. Produces: delivery of `model/set-priority` (params = `ModelPriority` with broker-minted `Generation`) to every live proxy; repush replays **every** cached frame (the node-wide frame exactly as today, plus each cached `ModelPriority` at its cached generation) to a respawned proxy, bypassing the generation gate as `repushPriority` already does.

- [ ] **Step 1: Write the failing tests** — `TestBroker_ModelFramesDedupePerKey`: two `schedule:model-priority` notifications for model `"a"` identical → the second delivers nothing new (no generation mint); a frame for model `"b"` with the same `Nodes` is NOT a duplicate and gets its own generation. `TestBroker_ModelGenerationMonotonicPerKey`: successive changes to key A mint A.2, A.3 while key B keeps its own counter. `TestBroker_RepushReplaysEveryKey`: respawned fake proxy receives the node-wide frame plus one call per key at the cached generations.
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Implement:** extend the process-wide cache to `map[schedulerwire.ModelKey]cachedModelFrame` beside the existing node-wide fields (node-wide semantics untouched — its dedupe stays process-wide); mint generations per key from a keyed counter that survives repush; deliver model frames through the same `livePriorityTargets()` (one call per distinct proxy handle, not per engine); repush iterates both caches.
- [ ] **Step 4: `go test ./...` in `nvpair-ui-broker`; commit** `-s -m "feat(broker): per-key priority generations and respawn repush"`.

---

### Task 5: Scheduler — constrained model-keyed orders, hysteresis, saturation verdict, emission

**Files:**
- Modify: `services/nvpair-job-scheduler/schedule.go` (new file preferred: `services/nvpair-job-scheduler/models.go` + `models_test.go`)
- Modify: `services/nvpair-job-scheduler/recomputeAll` (schedule.go) to call the new emitter after the node-wide loop
- Test: `services/nvpair-job-scheduler/models_test.go`

**Interfaces:**
- Consumes: `m.capacity`/`freshCapacityAt` (state.go, 10 s freshness), `m.catalog` pending workloads, `m.nodes` keyed by host UUID; Task 3's `ModelPriority`. Produces: `schedule:model-priority` notifications (Task 4 relays); exported-by-contract decision fn:
  ```go
  // modelOrderAt decides the constrained order for one (engine, model) key at
  // time now. knownSaturated=true only when every fresh owner states a
  // ceiling and has none free; an unknown ceiling, an absent record, or a
  // stale sample forces knownSaturated=false.
  func (m *Manager) modelOrderAt(engine, model string, now time.Time) (order []string, knownSaturated bool, retryAfterSeconds int)
  ```
  Eligibility for the list: fresh record for `engine` on the host with a `Models` row for `model` (name compared by the SAME shared normalization `nodeAdvertisesModel` uses — if it lives in `nvpair-proxy` only, lift it into `nvpair-shared/models` in this task and repoint the proxy). Free = `SlotsTotal`/`SlotsInUse` both non-nil and `*SlotsInUse < *SlotsTotal`; nil ceiling or nil usage ⇒ free-eligible (unknown never constrains) and never counts toward saturation.
  Hysteresis: `m.freeSince map[freeKey]time.Time` with `freeKey{host, engine, model}` — a host observed busy (known and `*SlotsInUse >= *SlotsTotal`) stamps `lastBusyAt`; it re-enters the list only when its first free sample is older than `freeRecheckWindow` (10 s).
  Never-empty: when every owner is known-saturated, emit ALL owners ordered by earliest expected slot release [queueLength asc, then InFlightEngine asc, then host UUID] with `Saturated: true` and `RetryAfterSeconds = max(1, ceil(Σ(fresh owners' QueueLength, unknown counted as 0) × defaultServiceTimeByEngine[engine] / time.Second))`.
  Emission scope: keys with ≥ 2 fresh owners after provider-identity collapse AND demand = (pending catalog workload for that engine+model now) OR (emitted within `demandWindow` 60 s). Re-emit only when `SameFrame` fails, or forced by the existing tick.

- [ ] **Step 1: Write the failing tests** — `TestModelOrderAt_ExcludesKnownFullOwnerKeepsUnknown` (owner A known 2/2 busy absent; owner B nil-ceiling present), `TestModelOrderAt_AllKnownSaturatedNeverEmpty` (A 2/2, B 4/4 → both present, Saturated=true, RetryAfterSeconds = ceil((1+0)×10s/1s)=10 with A queueLength 1), `TestModelOrderAt_UnknownCeilingBlocksSaturatedVerdict` (one nil-ceiling owner → Saturated=false, no RetryAfterSeconds), `TestModelOrderAt_HysteresisHoldsReentryOneWindow` (busy→free flips at t, absent at t+5s, present at t+11s, using the rankAt-style `now` parameter), `TestModelOrderAt_CollapsedTwinCountsOneOwner` (manual+discovered twins of one host with known-full capacity ⇒ single owner known-saturated, and per the never-empty/§6.9 path this is a single-owner key: NOT emitted (Task 5 emits ≥2 only) — this pin proves the false-429 door stays shut), `TestModelOrderAt_StaleRecordIsUnknown` (record older than 10 s ⇒ treated unknown: eligible, no saturation).
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Implement** models.go per the interface; wire `recomputeAll` to loop `schedulerEngines` × live demand keys and notify `MethodModelPriority`; keep `emitted map[string]engineState` for node-wide and add `emittedModels map[ModelKey]modelFrame{frame, at}` for dedupe + demand window. Ranking inside a live list: R42 — `pending+gpuPressure` asc, free slots desc, `gpuPressure` asc, host UUID asc.
- [ ] **Step 4: `go test ./...` in `nvpair-job-scheduler`; commit** `-s -m "feat(scheduler): free-slot constraint, hysteresis, and saturation verdicts per (engine,model)"`.

---

### Task 6: Proxy — apply per-key frames; `(node, model)` reservations; ceiling-checked argmin

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (state struct ~408; `reserveCandidate` ~2300; `releaseReservation` ~2469; `setPriorityLocked` ~2893 and a new `setModelPriorityLocked`; RPC dispatch ~3203; `resolveCandidates` ~2098; `routingdiagnostics.go` dump)
- Test: `services/nvpair-proxy/priority_test.go` (extend)

**Interfaces:**
- Consumes: broker's `model/set-priority` (Task 4), Task 2's `providerIdentity`, Task 3's `ModelPriority`. Produces:
  - `modelPriorities map[schedulerwire.ModelKey]appliedModelFrame{frame ModelPriority, appliedAt time.Time}` under `priorityMu`;
  - `modelReservations map[nodeModelReservation]int` (`{nodeID string; key schedulerwire.ModelKey}`) **alongside** the untouched `priorityReservations` node-total (spec §6.5.1 keeps both);
  - `func (p *Proxy) setModelPriority(priority schedulerwire.ModelPriority) int` — generation rules per key: `0` rejected at the RPC boundary, equal = acknowledged no-op, older ignored, newer applied (clears only that key's `modelReservations`; node-total untouched);
  - frame lookup for a request: `p.modelFrame(f *facade, model string) (schedulerwire.ModelPriority, bool)` matching `Engine == f.engine` and `sameModelName(Model, model)` (same shared normalization Task 5 pinned).

- [ ] **Step 1: Write the failing tests** — `TestSetModelPriority_ClearsOnlyThatKeysReservations` (reserve on key A and key B, apply newer key A generation → key A counts gone, key B intact, node-total intact), `TestSetModelPriority_RejectsZeroGeneration` + equal-generation no-op, `TestReserveCandidate_ScopesArgminToKeyOrder` (frame nodes [B,A], reservations {A:1} on key → picks B even though node-total favors A), `TestReserveCandidate_SkipsCeilingFullNodeWhenKnown` (frame includes C; C's fresh capacity `SlotsTotal=1, SlotsInUse=1` → C skipped, next frame member chosen), `TestReserveCandidate_NeverSkipsWhenCeilingUnknown` (nil SlotsTotal → C eligible), `TestReserveCandidate_NeverEmptyFallsBack` (every frame member ceiling-full → falls back to the unconstrained stage-1 choice; a request must still go out), `TestModelFrame_AbsentMeansStageOne` (no frame for key → behavior identical to HEAD, pinned by asserting node-total argmin path runs).
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Implement.** `reserveCandidate(f, model, cands)`: look up the frame; if present, restrict+order candidates by it (frame members first in frame order — never promote a non-candidate: the frame is a filter, not a source, so a listed-but-gone node is simply absent). Candidate's own `reservation` records its key so `releaseReservation` decrements the right counters. Ceiling check reads the candidate's own `Node.Capacity` (Class A already on it); stale records are treated unknown via the node's existing receipt-aging, and an unknown never skips (Review Focus 2). Extend `routingdiagnostics.go` snapshots to include per-key frames and model reservations (pure reporting — `observedPeak` stays advisory).
- [ ] **Step 4: `go test ./...` in `nvpair-proxy`; commit** `-s -m "feat(proxy): per-key priority, (node,model) reservations, ceiling-checked dispatch"`.

---

### Task 7: Proxy — 429 with computed Retry-After; retire the hardcoded `"1"`

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (dispatch entry after candidate resolve; final-exhaustion block ~2077)
- Test: `services/nvpair-proxy/dispatch_test.go` or the existing final-status tests (extend)

**Interfaces:**
- Consumes: Task 6's `modelFrame`, single-candidate `Node.Capacity`. Produces: `429 Too Many Requests` + `Retry-After` before any attempt when `frame.Saturated` (multi-owner verdict), single-owner known-saturated self-verdict, and `Retry-After: max(1, ceil((queueDepth ?? 1) × ttfbEMA(node,model).Seconds()))` — falling back to `defaultServiceTimeByEngine` — on the exhaustion 502, replacing the hardcoded `"1"` (spec §6.11(2)). `defaultServiceTimeByEngine map[string]time.Duration` per R44 lives in `proxy.go`.

- [ ] **Step 1: Write the failing tests** — `TestSaturatedFrame_Answers429WithEchoedRetryAfter` (frame Saturated=true, RetryAfterSeconds=7 → status 429, header `"7"`, zero dispatch attempts made, no cooldown stamps), `TestUnknownCeiling_Never429s` (owner present with nil SlotsTotal → dispatch proceeds, ends in stage-1 502 path after budget), `TestSingleOwnerKnownSaturated_Answers429` (one candidate, fresh `SlotsTotal=1 SlotsInUse=1` → 429 with computed header, still no cooldown — saturation is not breakage, §6.11(1)), `TestSingleOwnerLoadedNotSaturated_WaitsLikeStage1` (same but SlotsInUse=0 → attempt dispatched), `TestExhaustion502_ComputesRetryAfter` (fake engine queueDepth 2 via capacity record `QueueLength: 2` → header `"20"` with the 10 s llama.cpp default and no samples), `Test429_AbsentFrameNeverFires` (Review Focus 1 pin).
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Implement** at the point where the dispatch loop knows the final candidate set (before attempt 1): frame-saturated check first (covers ≥2 owners), then single-owner self-check (exactly one candidate identity). Single-owner self-check requires fresh `SlotsTotal` and `SlotsInUse` with `*SlotsInUse >= *SlotsTotal` — anything else waits as today. Log `"answered 429 (all owners at stated capacity)"` with engine/model/node IDs only.
- [ ] **Step 4: `go test ./...`; commit** `-s -m "feat(proxy): honest 429 backpressure and computed Retry-After replace the 10-minute hang"`

---

### Task 8: Proxy — bounded in-flight for known-ceiling owners (the bounded fifth of a queue)

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (attempt loop entry; new `acquireInFlightSlot` helper near `reserveCandidate`)
- Test: `services/nvpair-proxy/flight_test.go` (new)

**Interfaces:**
- Consumes: Task 6 reservations + `pairInFlight` (already counts engine/node/model). Produces: `func (p *Proxy) awaitLocalSlot(ctx context.Context, nodeID string, key schedulerwire.ModelKey, ceiling int) error` — returns nil when the current ledger (`modelReservations[key@node] + pairInFlight`, counted BEFORE this request takes its own reservation — counting it would deadlock a ceiling-1 owner against itself), otherwise waits on the existing release points (call `p.slotWaiters.Broadcast()` style signal or R44-blessed 250 ms poll — poll is the sanctioned simple path), aborting on ctx or the dispatch deadline; unknown ceiling never calls it. This is the §6.9.1 final-paragraph primitive: waiting, never rejecting (a full wait ending at deadline proceeds to the normal failover path, and the 429 verdict — Task 7 — fires before any of this).

- [ ] **Step 1: Write the failing test** — `TestAwaitLocalSlot_HoldsThirdDispatchUntilRelease`: fake engine ceiling 1, one slow in-flight request, a second request starts and is held (assert the engine received exactly 1 request while held), releasing the first lets the second through; `TestAwaitLocalSlot_UnknownCeilingNeverHolds` (ceiling ≤ 0 ⇒ immediate nil); `TestAwaitLocalSlot_CtxCancelAbortsWait` (client gone ⇒ error, no dispatch — spec: abandoned requests are not our problem to answer).
- [ ] **Step 2: Run, verify failure.**
- [ ] **Step 3: Implement**; call it at the top of the attempt loop for the chosen candidate — before `reserveCandidate`'s counters increment — for candidates whose fresh `Node.Capacity` ceiling (`SlotsTotal`) is known, counting `modelReservations + pairInFlight`.
- [ ] **Step 4: `go test ./...`; commit** `-s -m "feat(proxy): bound in-flight to stated ceilings for known owners"`

---

### Task 9: Readers — vLLM per-model rows and the LM Studio reader (R-B)

**Files:**
- Modify: `services/nvpair-engine-manager/enginestate_vllm.go` (add rows)
- Create: `services/nvpair-engine-manager/enginestate_lmstudio.go`
- Modify: `services/nvpair-engine-manager/enginestate.go` (switch dispatch for `"lmstudio"`)
- Modify: `services/nvpair-engine-manager/testdata/fakeengine/main.go` (`/api/v1/models` extended fields; vLLM-shaped `/v1/models` support — the fake already answers `/v1/models` and `/metrics`)
- Test: `services/nvpair-engine-manager/enginestate_test.go` (extend)

**Interfaces:**
- Consumes: nothing new. Produces: `ModelEntry` rows for two more engines on the existing wire (consumers unchanged — rows are what the scheduler/proxy already read). vLLM: served model id from `GET /v1/models` (one model per process) → `ModelEntry{Name: id, Loaded: true, Downloaded: nil, SlotsShare: SlotsTotal-or-nil, ContextPerSlot: --max-model-len via launchArgsIfOurs-or-nil, InFlightEngine: vllm:num_requests_running}`; inventory unreadable ⇒ `Models` nil (never an empty list, which would claim "serves nothing"). LM Studio (managed, command-mode, `st.proc` nil — argv is off the table): native HTTP per spec §6.3 table — `GET /api/v1/models` on the engine port decoded leniently into `{id, loaded, parallel, queued, contextLength}` per model → `SlotsTotal = engine-level parallel` when stated (per-model `parallel` values equal ⇒ that value, else leave nil), `ModelEntry{SlotsShare: parallel-or-nil, ContextPerSlot: contextLength-or-nil, InFlightEngine: the model's running count when the build states one, else nil}` with `QueueLength = Σ queued` when stated; anything an older LM Studio build omits stays nil (unknown). CLI exec (`lms ps --json`) is deliberately NOT used from the daemon: [MY CALL] HTTP-only keeps the reader kill-safe and testable against the fake.
- [ ] **Step 1: Write the failing tests** — `TestReadVLLMCapacity_ReportsServedModelRow` (fake `/v1/models` lists `svc/llama-3.1-8b` + `/metrics` running=2 waiting=1, launch args carry `--max-num-seqs 8 --max-model-len 4096` → row exact), `TestReadVLLMCapacity_UnreadableInventoryLeavesRowsNil` (rows nil, counters survive), `TestReadLMStudioCapacity_BuildsRowsFromNativeAPI` (fake `/api/v1/models` with parallel=4, two models loaded/unloaded, queued=1 → `SlotsTotal=4`, rows with Loaded flags, QueueLength=1), `TestReadLMStudioCapacity_OlderBuildStaysUnknown` (bare OpenAI-shaped list → rows carry Name+Loaded only, everything else nil — never zero).
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Implement** the two readers + fakeengine additions beside existing handlers (anchor by route name, the stage-1 convention). `readEngineCapacity`'s switch gains `"lmstudio"`; update its doc comment — the "no capacity surface" default now covers only Ollama and Strata.
- [ ] **Step 4: `go test ./...` in `nvpair-engine-manager`; commit** `-s -m "feat(engine-manager): vLLM model rows and an LM Studio capacity reader"`

---

### Task 10: Bounded capacity reads with row-granular staleness (amendment 1(i), closes §6.3 gap)

**Files:**
- Modify: `services/nvpair-engine-manager/enginestate_llamacpp.go` (per-model `/slots?model=` reads), `services/nvpair-engine-manager/loadedwatch.go` (sweep bookkeeping), `executor.go` if the fetch helper needs the timeout plumbed
- Modify: `testdata/fakeengine/main.go` (`/testctl/state` gains `"slots_delay_ms"` honored by `/slots`)
- Test: `services/nvpair-engine-manager/enginestate_test.go` (extend)

**Interfaces:**
- Produces: `capacityReadTimeout = 2 * time.Second` (R44) applied per proxied engine read inside llama.cpp sweeps; on a single model's read timeout: that model's `InFlightEngine` keeps its previous value with its own age, and the sweep publishes with `SlotsInUse` nil for the sweep (a busy-row sum with a hung model is an undercount — unknown beats wrong), while healthy models' rows and `/props`-derived fields update normally. Connection-level failure keeps the stage-1 contract: the whole sweep publishes nothing.

- [ ] **Step 1: Write the failing tests** — `TestLlamaCppSweep_HungModelRowAgesWithoutPoisoningSiblings` (fake: model A `/slots?model=A` honors `slots_delay_ms=5000`, model B answers; assert sweep returns within budget, B's row fresh, A's InFlight unchanged, `SlotsInUse` nil, `SlotsTotal` from props intact), `TestLlamaCppSweep_AllReadsBoundedIndividually` (assert the per-read context deadline is 2 s, not the whole 4 s sweep budget), `TestLlamaCppSweep_ConnectionDownStillPublishesNothing` (stage-1 pin, must survive unchanged).
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: `go test ./...`; commit** `-s -m "feat(engine-manager): per-read bounds and row-granular staleness in capacity sweeps"`

---

### Task 11: Silence bound on inference attempts for known-free loaded models (amendment 1(ii))

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (first-content timeout application near `firstBodyTimeout` ~831 and the attempt loop), new small file `silencebound.go` + `silencebound_test.go` for the TTFB EMA
- Test: as above

**Interfaces:**
- Produces: `type ttfbEma struct{ meanMs float64; samples int }` kept `map[dispatchPair]ttfbEma` under the ledger lock, updated at each successful first-content (reuse the `notePairDispatchLocked` site); `func (p *Proxy) silenceBound(engine, nodeID, model string, row noderec.ModelEntry, cap *noderec.EngineCapacity) (time.Duration, bool)` — `(max(45s, 4 × EMA), true)` ONLY when: fresh record, `SlotsTotal` known, free slots > 0, and `row.Loaded == true`; otherwise `(0, false)` (unchanged 180 s path). On tripping: the attempt fails over like any transport failure AND stamps `candidateCooldown` — a node stating free slots is not "known saturated", so §6.11(1)'s no-stamp rule does not apply (addendum 4.2).
- [ ] **Step 1: Write the failing tests** — `TestSilenceBound_AppliesOnlyToLoadedKnownFree` (table: loaded+free+known → bound; loaded but full → false; loaded but nil ceiling → false; not loaded → false (cold load is not silence — Review Focus 4); stale record → false), `TestSilenceBound_ScalesWithEmaSamples` (EMA 10 s → bound 40 s floor-clamped to 45 s; EMA 30 s → 120 s), `TestAttempt_SilenceBoundTripsFailsOverAndDemotes` (fake engine, loaded row, free slots, zero bytes past the bound → attempt fails, cooldown set, next attempt on second owner succeeds; shorten the bound in-test by setting `silenceBoundFloor` — an exported-to-package `var`, mirroring the `candidateCooldown` var precedent in the same file).
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: `go test ./nvpair-proxy ./...` from `services/`; commit** `-s -m "feat(proxy): bounded silence on loaded free owners, 180s preserved everywhere else"`

---

### Task 12: Cooldown trigger respects stated saturation (§6.11(1))

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (the site that calls into cooling after a first-content timeout — near `coolUntil` set ~2394)
- Test: `services/nvpair-proxy/cooling_test.go` (extend)

**Interfaces:**
- Consumes: candidate `Node.Capacity` freshness. Produces: `func (p *Proxy) knownSaturated(n Node) bool` — fresh record, `SlotsTotal`/`SlotsInUse` non-nil, `*SlotsInUse >= *SlotsTotal`; the demotion setter skips stamping when true and logs at debug (`"saturation is a capacity fact, not a broken node"` with IDs). Unknown ⇒ stamp as today.

- [ ] **Step 1: Write the failing tests** — `TestFirstContentTimeout_KnownSaturatedSkipsDemotion` (busy-but-healthy owner stays in the next request's candidate set), `TestFirstContentTimeout_UnknownCeilingStillDemotes` (stage-1 behavior pinned unchanged), `TestStaleSaturatedRecord_StillDemotes` (aged record ⇒ unknown ⇒ stamp — Review Focus 2's mirror).
- [ ] **Step 2: Run, verify failure.**
- [ ] **Step 3: Implement** `knownSaturated` and the skip at the cooling site.
- [ ] **Step 4: `go test ./...`; commit** `-s -m "fix(proxy): never cool a node just for being honestly full"`.

---

### Task 13: Health-probe cache and ledger TTLs (amendments 4–5)

**Files:**
- Modify: `services/nvpair-proxy/facade.go` or `ingress.go` (engine-bound `/health` serving), `services/nvpair-proxy/proxy.go` (idle-TTL sweeper for `pairInFlight`/`observedPeakPair`/TTFB EMA)
- Modify: `services/nvpair-ui-broker/engineproxy.go` (managed llamacpp/vllm probe policy while an engine is already running — see Step 3)
- Test: `services/nvpair-proxy/healthcache_test.go` (new), `services/nvpair-ui-broker/engineproxy_test.go` (extend)

**Interfaces:**
- Produces: proxy serves forwarded `GET /health` from a cached verdict (`healthCache{verdict int, at time.Time}`, fresh window 15 s [MY CALL]): first probe forwards and caches; probes within 15 s answer the cache without touching the engine — peer keepalives stop re-waking engines (R28/T14-M6). `func (p *Proxy) reapLedgers(now time.Time)` — every 5 min, drop `pairInFlight` entries at zero, `observedPeakPair` and TTFB-EMA entries untouched for 1 h (R44); a live peak never rotates out (resolution 4.1's bound).
- [ ] **Step 1: Write the failing tests** — `TestHealth_CachedWithinWindowDoesNotTouchEngine` (fake engine call counter: two probes 1 s apart ⇒ one engine hit, both 200s), `TestHealth_ExpiredWindowRefetches`, `TestReapLedgers_DropsIdlePeaksKeepsLive` (entry touched now survives, touched 2 h ago gone, in-flight entry untouched).
- [ ] **Step 2: Run, verify failures.**
- [ ] **Step 3: Broker probe policy [MY CALL]:** for managed llamacpp/vllm, stop the periodic `/health` probe once the engine is in the running state (readiness is still probed through startup and driven by lifecycle transitions + proxy evidence; the existing startup readiness loop is untouched). Rationale: a 30 s local poller defeats `--sleep-idle-seconds` exactly like the peer keepalives, and stage 3's residency logic needs honest sleep. If the existing prober also gates restart decisions, keep those transitions event-driven off the same source it already reads — the pin test says what must still work: `TestEngineProxy_RunningEngineHealthProbeStopsButFailureTransitionStillSurfaces` (fake engine answers then dies; the failure path the prober already uses must still fire).
- [ ] **Step 4: `go test ./...` in both components; commit** `-s -m "perf: cached /health and probe quiescence restore sleep; bound the proxy ledgers"`

---

### Task 14: Event-wake residency propagation (Class A event wake)

**Files:**
- Modify: `services/nvpair-engine-manager/loadedwatch.go` (a models-changed nudge coalesces an immediate capacity sweep instead of waiting for the 5 s tick)
- Test: `services/nvpair-engine-manager/loadedwatch_test.go` + (if a relay gap shows) `services/nvpair-ui-broker/broker_test.go`

**Interfaces:**
- Consumes: the existing `engine:models-changed` producer (manager.go watch) and broker relay (`publishLocalModelInventory`). Produces: residency changes (`loaded` flipping in `Models` rows) reach subscribers inside one sweep trigger rather than the 5 s cadence.

- [ ] **Step 1: Read the path cold** (modelsWatch → loadedwatch tick, broker relay, scanner `modelsWake`) and write the gap test: `TestLoadedWatch_ModelsChangedCoalescesImmediateSweep` (fake engine flips a model's loaded status via `/testctl/loaded`; assert a capacity sweep runs and the published sample changes in well under `defaultCapacityPollSeconds`). If the read shows the path already fires, the deliverable is the pin test plus a one-paragraph comment recording that Class A event-wake is complete — do NOT build machinery that exists.
- [ ] **Step 2: Run, verify failure (or pass-and-document).**
- [ ] **Step 3: Implement** the nudge only if Step 1 found a gap.
- [ ] **Step 4: `go test ./...`; commit** `-s -m "feat(engine-manager): load transitions trigger the capacity sweep immediately"` (or `test(engine-manager): pin Class A event-wake propagation` if it was already honest).

---

### Task 15: Scanner publication off `peerMu` (OBL-20)

**Files:**
- Modify: `services/nvpair-node-scanner/daemon.go` (`publishPeerInfo` ~772, `publishCandidate` ~871 — the synchronous stdio publication performed while holding `peerMu`)
- Test: `services/nvpair-node-scanner/daemon_test.go` (extend)

**Interfaces:**
- Consumes/Produces: unchanged public behavior; publication (the stdio write that fans a changed directory out) moves to a serialized queue goroutine so `peerMu` never spans a child write. Ordering per publication source must survive (the queue is FIFO per source, coalescing identical pending publishes like `modelsWake` already does).

- [ ] **Step 1: Write the characterization test** — `TestCapacityPublishDoesNotHoldPeerMu` (run a publish; from a second goroutine, `peerMu.TryLock()` (or a probe method) must succeed within 50 ms while a publication is queued behind a slow fake consumer). If the harness cannot inject a slow consumer, deliver the weaker-but-real pin: `TestPublicationsCoalesceWhileBlocked`.
- [ ] **Step 2: Run, verify failure.**
- [ ] **Step 3: Implement** the queue (buffered chan + drain goroutine, publish-if-not-pending set); all call sites switch to enqueuing.
- [ ] **Step 4: `go test ./...`; commit** `-s -m "fix(scanner): queue directory publication instead of stdio writes under peerMu"`

---

### Task 16: Cross-version interop + docs (spec §8 interop bullets)

**Files:**
- Modify: `services/tests/` cross-process suite (extend the existing priority-relay test)
- Modify: `services/nvpair-proxy/spec.md`, `services/nvpair-ui-broker/README.md`, `services/nvpair-job-scheduler` README — document `model/set-priority`, the 429 behavior, per-key generations
- Modify: `desktop/docs/services-api.md` via `npm run service-contracts:write` only

**Interfaces:** none new — this task proves the mixed-fleet behavior and updates the contracts docs the release-intent block will cite.

- [ ] **Step 1: Write the interop tests** in `services/tests`: `TestInterop_OldSchedulerFramesStillRoute` (legacy node-wide `schedule:priority` only → proxy routes stage-1 style; no model frames ever required — Review Focus 1 end-to-end), `TestInterop_ModelFramesToLegacyProxyAreHarmless` (a proxy build lacking the method answers method-not-found; broker logs at info-level-once and routing via node-wide frames continues), `TestInterop_PerKeyGenerationRedeliveryIsIdempotent` (broker redelivers the same generation → reservations unchanged, per §6.5.1's undercount guard).
- [ ] **Step 2: Run the suite** (`go test ./...` from `services/tests`; note its ~164 s cost and skip semantics — a self-skip is NOT a pass; record skips in the ledger).
- [ ] **Step 3: Update the three component docs**, regenerate contracts, `npm run service-contracts:check && npm run dead-code:check`.
- [ ] **Step 4: Commit** `-s -m "test(services): cross-version priority interop; document stage-2 routing surface"`.

---

### Task 17: Checkpoint 1 — live measurement gate (addendum §1.2, §8 metrics)

**Files:**
- Modify: `docs/superpowers/plans/2026-12-15-stage1-cluster-baseline.md` (append a "Stage 2 — Constraint checkpoint" section)

**Interfaces:**
- Consumes: `scripts/routing-baseline.mjs` (Task 1). Produces: the recorded checkpoint that gates stage 3 (an unrunnable metric is a recorded unknown, a failing one stops the next stage group).

- [ ] **Step 1: Fleet prep (amendment 7):** rebuild + start the hub dev instance from the branch; update **canopus** (and one more peer if practical) to a branch build — operator-driven; verify each updated peer reports capacity rows (`routing/diagnostics` or directory rows) and runs the test model `mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M`. Record cluster state (builds, facades, `--parallel` values) in the checkpoint section FIRST, before any numbers.
- [ ] **Step 2: Dispatch-distribution run:** two-owner burst (4–8 concurrent) against a model resident on hub+canopus while hub is loaded-but-free; tabulate with `routing-baseline.mjs`. Expect (per §8 + M8's fix): the previously-overloaded owner's share falls versus the stage-1 T14-M8 baseline (was 1:3 skewed to the no-capacity peer); no node blackholed.
- [ ] **Step 3: Saturation run:** drive a single-owner llama.cpp ceiling-1 model with N=3 concurrent clients → expect 429s with sane `Retry-After` (not 502, not a 10-minute tail) and zero cooldown-demotions of the saturated owner; then repeat with a stale capacity record (kill the peer's scanner briefly) → expect NO 429s, waits resume (Review Focus 2 on real hardware).
- [ ] **Step 4: Sleep observation (R28 completion):** leave the cluster idle 15 min with keepalives flowing; confirm `--sleep-idle-seconds` now matures on a joined node (engine log or `/props` sleeping state).
- [ ] **Step 5: Write the checkpoint record** (each §8 metric: value + method + unknowns) into the baseline doc, `make check` + `dead-code:check` final gates, commit `-s -m "docs: record stage-2 checkpoint 1 (dispatch distribution, 429 behavior, sleep maturity)"`. **Checkpoint failure or recorded-unknown must be surfaced to the requester before any stage-3 task starts.**

---

## Deliberate non-changes

- No PAIR-managed queue; no queue-position hints (§6.9.1).
- No deletion or bypass of `loadedByEngine`/`modelsByEngine`/`downloadedByEngine` (R35); they remain the deferral carriers.
- No scheduler consumption of `observedPeak` (resolution 4.1) and no proxy opinion about peer ceilings (6.11(3): the proxy counts its own dispatches).
- Node-wide comparator untouched (R42); exploration discount and predicted seconds wait for stage 3 (R43).
- No TypeScript, no TUI, no desktop UI changes.
