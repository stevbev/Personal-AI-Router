<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Routing Stage 3 Block 2A — Estimator Subsystem and Checkpoint 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the scheduler's `pending + gpuPressure` comparator with §6.5 predicted-seconds ranking driven by observed rate estimates (proxy→broker→scheduler observation flow, streaming usage injection, EMA buckets + contention fit, C1–C4 load terms, §6.7 external-load detection), gated by a live Checkpoint 2 against the four-engine cluster.

**Architecture:** The proxy measures and reports; the scheduler fits and decides. A new `scheduler:observation` notification rides the existing broker stdio link (resolution 4.3 — no new channel). The proxy stays byte-transparent except for one injected, one stripped usage tail. The scheduler gains a per-`(engine,node,model,concurrency-bucket)` estimate store with freshness expiry, and both ranking scopes become one predicted-seconds function at two scopes. `observedPeak` stays proxy-local (resolution 4.1).

**Tech stack:** Go (services: nvpair-proxy, nvpair-job-scheduler, nvpair-ui-broker, nvpair-engine-manager, shared/schedulerwire, shared/noderec); cross-process tests in services/tests; live validation on the arcturus hub (four engines live as of the coverage pass).

**Spec:** `docs/superpowers/specs/2026-12-25-pair-routing-stage3-coverage-and-availability-design.md` (Part 3, Part 5's Checkpoint 2) — which adopts as written `docs/superpowers/specs/2026-12-13-pair-routing-capability-and-capacity-design.md` §§6.5–6.7 and the load-term rules §6.5.2 C1–C4, amended by `docs/superpowers/specs/2026-12-19-pair-routing-stages-234-addendum.md` (resolutions 4.1, 4.3; R-D; Checkpoint 2 definition). Block one's landed state is the base: `docs/superpowers/plans/2026-12-26-pair-routing-stage3-coverage-availability.md` + its run record.

## Global Constraints

- Absent ≠ zero, everywhere: unknown never constrains, never counts toward saturation or a free-slot total, and never excludes a candidate from a gate (design lines 82–84).
- Resolution 4.1: `observedPeak` is advisory, proxy-local, never a scheduler input, never a ceiling for the 429 gate.
- Resolution 4.3: no new channel — the observation notification reuses the broker stdio link.
- No capacity inference without a falsifier (R41-class).
- Reads must never wake or perturb engines.
- No PAIR-managed queue, reservations, or admission control (non-goal).
- One canonical path; no legacy fallbacks: the `pending + gpuPressure` comparator is **deleted**, not kept alongside (spec §6.5).
- R66 contract rule: any task that changes RPC/payload surface updates Go service, broker relay, consumers, desktop bridge (where a consumer exists), tests, and docs in the same change, then `npm run service-contracts:check` from `desktop/`.
- No logging of prompts, messages, response bodies, stream chunks, or full responses; observations carry integers and keying tuples only.
- TypeScript: no casts/`any`; absolute `@/...` imports; engine not backend in copy. Go: `any` allowed; gofmt every touched file; SPDX headers on every file.
- Commits signed (`git commit -s`); `services/versions.json`/`CHANGELOG.md`/`desktop/docs/services-api.md` are automation-owned — never edit.
- Every Go test change: `gofmt -l .` clean; module suite green before commit; `make check` + `dead-code:check` at the end of the block.
- Work continues on branch `feat/routing-capacity-truth`; the PR stays held for soak.

## Plan-Decided Constants (the specs' [OPEN] values — these ARE the rulings)

- **P-B1 Observation keying/buckets:** concurrency buckets 1,2,3,4,5+ (bucket = observed mean concurrency clipped to 5). EMA `alpha = 0.35` (matches GPU telemetry). An estimate for `(engine,node,model,bucket)` is *usable* at ≥3 samples; `(engine,node,model)` solo rate (bucket 1) is the required anchor — no solo rate ⇒ no estimate ⇒ unknown.
- **P-B2 Contention fit:** one parameter `c_fit ≥ 0`, least-squares of `decode_solo/observed_rate − 1` over `(concurrency − 1)` for bucketed samples with ≥8 samples spread across ≥2 buckets with ≥3 each; below that, rate tables report solo rate only and `predicted_seconds` uses bucket-1 rate for every concurrency (conservative: never predicts better-than-solo from thin data). `samples` is published with every estimate.
- **P-B3 Estimate freshness:** 10 min (`estimateFreshness`), read as unknown past it (mirrors `capacityFreshness = 10s` discipline, scaled for the estimate's own cadence). Idle eviction TTL 1 h, swept on the existing `recomputeAll` pass (P-B8).
- **P-B4 Exploration/staleness (R43 valve):** known-but-stale estimates degrade linearly toward the unknown band between 5 and 10 min of no samples: `predicted *= 1 + 0.25 × (age − 5min)/(5min)`, capped at 25%; at 10 min the owner is unknown. Unknown owners rank **after every estimated owner at comparable load** (comparable = the node-wide load term, i.e. pending, equal), then by prior seconds from `defaultServiceTimeByEngine` (the reachability valve: still ordered, never blackholed). Single-owner models never enter frames (unchanged `minModelOrderOwners = 2`); the never-empty saturated ordering keeps today's queue-release rule (no estimates exist at saturation by construction).
- **P-B5 Token estimate (`prompt_est`):** `estimateTokens(b []byte) = (len(b)+3)/4` over the serialized messages text the proxy already has in hand (the buffered body). Never a tokenizer dependency (design line 328). At frame-emission the scheduler cannot see any single request (frames are per `(engine, model)`), so its `prompt_est`/`output_est` are the **per-model EMAs of the observed token counts** the store already receives in P-B9 (`promptTokens`/`outputTokens`), falling back to `output_est = 256` when no observation exists yet; a body-derived `max_tokens` refinement belongs to the proxy's own dispatch-time ranking, not to the frame. `cache_est = 0` for all of block 2A — affinity keys arrive in plan 2B (the spec's `max(prompt_est − cache_est, 0)` floor makes zero safe).
- **P-B6 Observation exclusions (proxy applies BEFORE emit — sample dropped, not discounted, verbatim spec §6.6):** `load_duration` above threshold or a model swap during the request; the attempt spanned a failover, reservation move, or retry; output shorter than 8 tokens or the request errored/truncated; `in_flight_engine` disagreed with `in_flight_pair` by more than one; the node's telemetry was invalid or stale at receipt.
- **P-B7 Injection switch:** `--no-usage-injection` flag on the proxy (default: injection ON); one function, one call site per streaming path.
- **P-B8 F2 eviction:** scheduler `freeSince` and the new estimate store: idle TTL 1 h swept in `emitModelPriorities` (same pattern as `liveDemandKeysAt` pruning `emittedModels`). Broker `modelFrames`: drop a cached frame after 1 h with no emission for its key AND no delivery within that hour; the snapshot repush (`repushPriority`) still replays everything else — a proxy missing one frame is a data-plane no-op (it keeps routing stage-1-style until the next emit).
- **P-B9 Observation notification shape (`scheduler:observation`):** `{engine, model, hostUuid, bucket int, wallMs, ttfbMs, promptTokens, outputTokens, cachedTokens? , coldLoad bool}` — integers + keying tuple only; no prompt, no content, no request ID, no identifiers beyond hostUuid/engine/model.

## Review Focus

1. **Strip-back fidelity:** a streaming client that never asked for usage must receive byte-identical SSE/NDJSON as before injection — a surviving or reordered usage chunk breaks real clients; pinned by the cross-process streaming interop test (Task 3).
2. **Concurrency mislabeling:** a sample recorded with the wrong mean concurrency poisons a bucket and mispredicts at every higher concurrency; pinned by the overlap-ledger test (Task 4).
3. **Unknown-band ordering:** an unmeasured owner must never outrank a measured one at comparable load, yet must stay reachable (never blackholed); pinned in Task 6.
4. **Injection dialect honesty:** never inject into Ollama-native or Anthropic streams, never override client `stream_options`, never corrupt `Content-Length`; pinned in Task 3.
5. **Capacity-only changes must not churn frames:** the estimator must not mint generations on estimate refreshes alone (spec's anti-oscillation rule); pinned in Task 5/6.

---

### Task 1: Connection-close spike (spec-mandated, live, throwaway)

**Files:**
- Create: `scripts/spike-connection-close.mjs` (throwaway; labeled header, SPDX)
- Modify: `docs/superpowers/plans/2026-12-27-pair-routing-stage3-block2a-estimator.md` (append a "Spike record" section — this file)

**Interfaces:**
- Consumes: the live hub (facades 8080/1234/11436/8000; re-check `facade enabled` lines in the hub log before firing).
- Produces: a recorded per-engine verdict (stops-on-close / keeps-generating / indeterminate) used by no code — the spike informs stage-4 cancellation work and the record's honesty is the deliverable.

- [ ] **Step 1: Write the spike script.** For each engine facade: fire one non-streaming long generation (count-to-2000 prompt, `max_tokens: 1024`), abort the client connection at 40% elapsed (`curl --max-time` or `AbortController`), then poll the engine's own metrics surface (`/metrics` for vLLM/llama.cpp; ollama `/api/ps` + GPU utilization from `nvidia-smi`/`powermetrics` as available) for 120 s recording whether generation continued (output-token count kept growing / GPU busy) or stopped.
- [ ] **Step 2: Run it once per engine on arcturus** (models: `kjarni-ai/Qwen2.5-0.5B-Instruct`, `qwen2.5-coder:0.5b`, `mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M`, LM Studio row). Record raw series in the append.
- [ ] **Step 3: Append the "Spike record" section** with one line per engine: verdict, evidence, and `UNKNOWN` where indeterminate. Commit `docs,scripts: connection-close spike record (stage-4 cancellation input)` with sign-off.

### Task 2: Observation wire type and scheduler store (intake only, no ranking change)

**Files:**
- Modify: `services/shared/schedulerwire/schedulerwire.go` (add `MethodObservation = "scheduler:observation"`, `type Observation struct` per P-B9 with json tags)
- Create: `services/nvpair-job-scheduler/observations.go` + `observations_test.go`
- Modify: `services/nvpair-job-scheduler/manager.go` (struct field + intake case), `services/nvpair-ui-broker/` (relay case — see steps)

**Interfaces:**
- Consumes: broker relay precedent `fanTelemetryToScheduler` (`nvpair-ui-broker/telemetry.go:163-180`) and route table `routeProcessScopedProxyNotification` (`engineproxy.go:567-589`); scheduler intake switch (`manager.go:185-204`).
- Produces: `Manager.applyObservation(params json.RawMessage) bool` + `Manager.observationEstimates(engine, model string, now time.Time) map[string]modelEstimate` (per host: `{rateTps, soloRate, contention float64, samples int, bucketCounts [5]int, lastSeen time.Time, usable bool}`) — Task 5 fills the fit, Task 6 consumes the read. The store also accumulates the per-`(engine, model)` EMAs of `promptTokens`/`outputTokens` (P-B5's frame-time priors; folded in Task 5).

- [ ] **Step 1: Write failing tests in `observations_test.go`:** `TestApplyObservation_StoresBucketSamplesForTheKey` (fold 3 observations, assert stored counts); `TestApplyObservation_IgnoresOutOfRangeBucket` (bucket 0 or 7 ⇒ `changed=false`, nothing stored); `TestObservationEstimates_StaleAfterTenMinutesReadsAbsent` (P-B3); `TestObservationIdleTTLDropsUnseenKeys` (P-B8 sweep via `emitModelPriorities`); and an intake-routing test mirroring `TestHandleMessage_AppliesTelemetryNotification` (`telemetry_test.go:142`): a `scheduler:observation` notification stores and triggers `recomputeAll(false)` (assert the recompute happens without letting an emit churn: reuse the delivery-recording harness in `delivery_test.go`).
- [ ] **Step 2:** Run `go test -count=1 -run 'TestApplyObservation|TestObservation|TestObservationIdle' ./...` in the scheduler module — expect FAIL (types missing).
- [ ] **Step 3:** Implement: `Observation` in schedulerwire (exact P-B9 fields; `CachedTokens *int` omitempty); `observations.go` following `telemetry.go`'s `applyX/applyXAt(now)` shape, store `map[obsKey]obsBuckets` on Manager under `m.mu` (`obsKey{engine,host,model}` → per-bucket count/sum/ema + `lastSeen`); freshness read helper (P-B3); sweep called from `emitModelPriorities` alongside the `liveDemandKeysAt` prune; intake case added to the switch at `manager.go:188`.
- [ ] **Step 4: Broker relay:** add `case schedulerwire.MethodObservation:` to `routeProcessScopedProxyNotification` (engine from payload) forwarding to `b.scheduler.Call`-equivalent used by `fanTelemetryToScheduler`; a replay-to-respawned-scheduler baseline is **not** added (fresh start = unknowns is the shipped doctrine; note it in the relay comment). Add a broker unit test mirroring the telemetry-relay tests: an observation from a proxy reaches the scheduler transport once per emission.
- [ ] **Step 5:** `go test -count=1 ./...` in scheduler, broker, and `services/shared`; `npm run service-contracts:check` from `desktop/` (new method — regenerate if the doc covers it); commit `feat(services): carry proxy observations to the scheduler`.

### Task 3: Streaming usage injection, strip-back, and the missing streaming interop test

**Files:**
- Modify: `services/nvpair-proxy/engines.go` (per-profile flag: `profile.usageInjectable bool` + which route kinds), `services/nvpair-proxy/proxy.go` (`bufferBodyAndModel` post-probe re-encode; a `usageTailReader` wrapper attached at `ModifyResponse` ~2067), `services/nvpair-proxy/main.go` (`--no-usage-injection`), `services/nvpair-proxy/streamusage.go` (new: injection + tail-parse + strip helpers)
- Test: `services/nvpair-proxy/streamusage_test.go`; `services/tests/streaming_usage_interop_test.go` (new)

**Interfaces:**
- Produces: `injectUsageOptions(body []byte) (out []byte, injected bool)` (sets `stream_options.include_usage=true` only when body parses as JSON, `stream:true`, no client `stream_options`, and the profile is usage-injectable); `func (p *Proxy) usageObserver(engine, nodeID, model string) func(chunk []byte)` — a stateful tail parser fed every response byte at the copy site, calling `p.noteRequestUsage(engine,node,model,usage)` exactly once with `{promptTokens, completionTokens, cachedTokens *int}` (first two required); `type usageTail struct{…}` strip-filter used by BOTH copy paths: local facade (`statusCapture.Write`, `proxy.go:308`) and peer path (`ingress.go:183/193` — attach the same wrapper in `newLocalReverseProxy`'s `ModifyResponse`).
- Consumes: nothing from Tasks 1–2; Task 4 consumes `noteRequestUsage`.

- [ ] **Step 1 (test-first, unit):** `streamusage_test.go` — `TestInjectUsageOptions_AddsOnlyWhenAbsentAndStreamTrue` (three subtests: adds; never overrides; non-stream untouched); `TestInjectUsageOptions_KeepsJSONSemanticsAndFixesContentLength` (re-encode round-trip; assert the caller-side `Content-Length` contract — document that `attemptReq.ContentLength` is recomputed at the attempt loop `proxy.go:1986`); `TestUsageTailParser_TakesNumbersAndStripsTheUsageChunkByteExactly` (OpenAI SSE: final `data: {...,"choices":[],"usage":{...}}` removed from forwarded bytes, preceding bytes forwarded unchanged, observer called once); `TestUsageTailParser_OllamaNativeNeverStripsOnlyObserves` (NDJSON `done:true` record passes through untouched, numbers parsed from `prompt_eval_count`/`eval_count`); `TestUsageTailParser_AntropicNeverParses` (dialect marked non-observable; observer never called — Anthropic carries usage in `message_delta` but is out of scope this task, recorded).
- [ ] **Step 2:** Run — expect FAIL. Implement `streamusage.go`; wire: re-encode between `proxy.go:1333` and the attempt loop (update `attemptReq.Body` AND `attemptReq.ContentLength`); attach the tail reader at the local `ModifyResponse` (`resp.Body = peeked` site, wrapping INSIDE `modelResponseBody` if present — comment the wrapper order) and at the peer-path `ModifyResponse` (`ingress.go:241-254`); per-engine profile flag: injectable = OpenAI-compat routes on llamacpp/vLLM/ollama; observe-only = ollama-native; none = lmstudio (its support unvalidated — record as unknown in the profile comment) and Anthropic routes; switch P-B7.
- [ ] **Step 3 (test-first, cross-process):** `services/tests/streaming_usage_interop_test.go` — extend the fake engine (`testdata/fakeproxy`-style or the existing streaming-stub harness) to emit a multi-chunk SSE response ending in a usage chunk; drive the real proxy binary (harness pattern: `capacity_endpoint_test.go:26-58`); assert (a) client received exactly the chunks minus the usage chunk, byte-for-byte; (b) with `--no-usage-injection` the forwarded bytes are identical to today's behavior and the request carried no `stream_options`; (c) a client-set `stream_options` is forwarded verbatim and no strip occurs. This closes the flagged zero-coverage gap for multi-chunk streaming through the facade.
- [ ] **Step 4:** Full `go test -count=1 ./...` in nvpair-proxy and services/tests; commit `feat(proxy): grow a usage tail on OpenAI streams and take it back before the client sees it`.

### Task 4: Proxy emits observations (exclusions verbatim)

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (per-request observation accumulator: start at dispatch commit, mean-concurrency ledger over request life, emit on completion), `services/nvpair-proxy/observation.go` (new: accumulator + `noteRequestUsage`), test `observation_test.go`

**Interfaces:**
- Consumes: `noteRequestUsage` (Task 3); commit point `proxy.go:2078-2080` (`notePairTtfb` site); per-node `pairInFlight` (`notePairDispatchLocked`); ledger `in_flight_engine` via capacity rows; telemetry validity via the proxy's node records.
- Produces: one `codec.Notify(schedulerwire.MethodObservation, obs)` per clean completed request, on the proxy's broker link; `obs` per P-B9.

- [ ] **Step 1 (test-first):** `observation_test.go` — `TestObservationAccumulator_ReportsMeanConcurrencyOverRequestLife` (dispatches overlap the request at 1 then 3; the emitted bucket is from mean ≈2.0 ⇒ bucket 2 — this is the Review-Focus-2 pin); `TestObservationExclusions_DropWithoutDiscounting` (one subtest per P-B6 exclusion, each asserting zero notifications: failover-flagged, errored, short-output floor `completionTokens < 8`, `in_flight_engine` disagreement > 1, stale telemetry); `TestObservationCarriesNoContent` (reflect over the marshalled payload keys: exactly the P-B9 set — the privacy pin).
- [ ] **Step 2:** Run — expect FAIL. Implement: accumulator keyed by the existing attempt span (the same span that knows failover/retry); overlap ledger = a per-node counter incremented/decremented at `notePairDispatchLocked`/`clearPairDispatchLocked` with sample-weighted accumulation at each change (`Σ concurrent × Δt / wall`); cold-load flag from the preparation span the proxy already tracks (`modelrequest.go` path); emit only when all exclusions pass; `estimateTokens(r.Body)` for `prompt_est` is NOT sent (observation carries counts, not estimates).
- [ ] **Step 3:** `go test -count=1 ./...` in nvpair-proxy; cross-process: extend `scheduler_interop_test.go` (or a new `observation_flow_interop_test.go`) with a real-proxy→real-scheduler test: one completed fake request ⇒ scheduler status shows one stored sample. Commit `feat(proxy): report clean completion observations upstream`.

### Task 5: The scheduler fits rates (EMA buckets + contention + published samples)

**Files:**
- Modify: `services/nvpair-job-scheduler/observations.go` (fit functions), `observations_test.go`; scheduler status surface (wherever the existing status handler is — extend with an `estimates` section)

**Interfaces:**
- Produces: `modelEstimate` filled (P-B1/P-B2): `soloRate`, `contention`, `usable` per gates; `modelTokenPriors(engine, model string) (promptEMA, outputEMA float64, ok bool)` (P-B5's frame-time request-size priors, folded from P-B9 token counts); `predictedSeconds(engine, model string, host string, expectedConcurrency int, promptEst, cacheEst, outputEst int) (secs float64, ok bool)` implementing §6.5's decode math with the fit (P-B4 staleness handled here: returns degraded-but-ordered values, never negative).
- Consumes: Task 2's store.

- [ ] **Step 1 (test-first):** `TestEstimateSoloRate_NeedsThreeBucketOneSamples`; `TestEstimateContention_FitAppliesOnlyAfterEightSamplesTwoBuckets` (synthetic series at c=1,2,4: fit ≈ known coefficient; pre-threshold ⇒ `contention=0`, solo-only); `TestPredictedSeconds_MatchesTheSpecFormula` (hand-computed fixture: solo 100 t/s, contention 0.3, c=3 ⇒ decode 100/(1+0.3×2); prompt (1000−400)/prefill(200) + output terms; exact expected seconds to 3 decimals); `TestPredictedSeconds_StaleEstimateDegradesTowardUnknown` (P-B4 curve endpoints 5 min / 7.5 min / 10 min); `TestPredictedSeconds_ThinDataNeverPredictsBetterThanSolo`.
- [ ] **Step 2:** Run — expect FAIL. Implement fits with plain float64 math (no external libs); the EMA fold on ingest; status section shows per-key `{samples-per-bucket, soloRate, contention, usable, lastSeen}` (the Checkpoint 2 measurement surface).
- [ ] **Step 3:** Full scheduler suite; commit `feat(scheduler): fit per-concurrency rate estimates from observations`.

### Task 6: Predicted-seconds comparator replaces `pending + gpuPressure` (both scopes)

**Files:**
- Modify: `services/nvpair-job-scheduler/models.go` (`rankModelOwnersLocked` becomes the §6.5 comparator), `services/nvpair-job-scheduler/schedule.go` (node-wide: model terms absent, P-B4 unknown band applies with the prior), the blocked pins listed in Step 1.

**Interfaces:**
- Consumes: Task 5's `predictedSeconds`; existing `pendingByHostLocked` (stays — it feeds the comparison-load band and node-wide `NodeRank.Pending`), `freeRecheckWindow` hysteresis (untouched), `orderSaturatedOwnersLocked` (untouched — never-empty path unchanged), `retryAfterFor` (untouched this task; §6.7 is T8).
- Produces: frames whose `Nodes` order is §6.5-ranked; the frame wire itself is unchanged.

- [ ] **Step 1 (rewrite the pins first, expected-red):** In `models_test.go`: rename/replace `TestModelOrderAt_HysteresisHoldsReentryOneWindow`'s ranking expectations with a predicted-seconds fixture; replace `models_test.go:295-296` ("uuid-b leads on load and free slots") with "…on predicted seconds"; ADD `TestModelOrderAt_UnknownRanksAfterEstimatedAtComparableLoad` (Review-Focus 3, both directions: never-before AND still-present); ADD `TestModelOrderAt_FastIdleBeatsBusySlow` — the soak-failure case: equal slots, owner A measured fast/idle, owner B measured slow/busy ⇒ A first, and the same fixture under `pending+gpuPressure` would have tied or flipped (the pin that proves the point of the block); ADD `TestModelOrderAt_ColdLoadPenaltyOrdering` (C1 shape: resident owner before cold-and-empty before ON-but-serving-elsewhere — full C4 in Task 7). In `schedule_test.go`: REPLACE `TestRank_OrderIsUnchangedByCapacityFactsAlone` (`:223`) with `TestRank_CapacityWithoutEstimatesLeavesOrderUnchanged` (capacity rows alone still must not reorder — estimates, not capacity presence, drive order) and UPDATE the `TestRank_CombinesPendingAndGPUPressure` fixture to carry estimates; REPLACE the interop pin `TestScheduler_StoresCapacityFromTheDiscoveryFeedWithoutRankingOnIt` (`services/tests/scheduler_interop_test.go:280`) with a byte-identical-without-estimates version (unknown band ⇒ deterministic prior ordering: same input, same order) — the replacement's argument: unknowns rank by the same deterministic rule, so the old determinism assertion survives in its honest form.
- [ ] **Step 2:** Run the named tests — expect FAIL (new comparator absent).
- [ ] **Step 3:** Implement in `rankModelOwnersLocked`: sort key `(knownBand, predictedSeconds, freeSlots-desc, pressure, host)`, the `predictedSeconds` call receiving `modelTokenPriors` for the key's model (P-B5: per-model observed EMAs, fallback `output_est = 256`; `cache_est = 0` this block); node-wide (`schedule.go`): `predictedSeconds` with model terms absent degenerates to the load term + pressure exactly as today (state that equivalence in the comment; keep `NodeRank` payload fields — the proxy consumes them unchanged). DELETE the old comparator (global constraint). Keep determinism: stable host-UUID final tie-break everywhere.
- [ ] **Step 4:** Scheduler + interop suites green (`go test ./...` in scheduler and services/tests — the hand-derived `rankSyntheticDepths` in `scheduler_interop_test.go:257` must be re-derived against the new comparator with estimate-bearing fixtures). Run `dead-code:check`-adjacent Go hygiene (gofmt, vet except the known pre-existing `lostcancel` on develop). Commit `feat(scheduler): rank by predicted seconds, retire pending+gpuPressure`.

### Task 7: Class-B facts on the wire and C1–C4 load terms

**Files:**
- Modify: `services/shared/noderec/capacity.go` (ModelEntry/EngineCapacity additions below), `services/nvpair-engine-manager/enginestate.go` + the four `enginestate_*.go` readers (state the facts where the engine states them; absent elsewhere), `services/nvpair-node-scanner/` (fold passthrough), `services/nvpair-job-scheduler/observations.go` + `models.go` (`load_penalty`), desktop bridge/docs if `service-contracts` surfaces the fields.

**Interfaces:**
- Produces: `EngineCapacity.Enabled *bool`, `EngineCapacity.AwaitingModel *bool`, `ModelEntry.ServingModel *string` (or engine-level — pick the row the engine's own surface states it on; document per engine), `ModelEntry.KVCachePct *int` (vLLM's `gpu_cache_usage` × 100 where stated; absent elsewhere — the KV carriage requirement, resolution 4.3). `load_penalty(engine, model, host)` per C1–C4: `0` when loaded; `rate.load_seconds` when `Downloaded && !Loaded && Enabled && !AwaitingModel && ServingModel ∈ {nil, model}`; **strict penalty** `penaltyServingElsewhere` (constant: 5 × the key's slowest estimated decode time — must exceed any in-model term, comment the intent) when Enabled + ServingModel set and ≠ model; `+Starting/AwaitingModel treated as unpenalized-unknown` (C3: never discount, and the eligibility gate C2 `nodeAdvertisesModel` — untouched — is the hard boundary).
- Consumes: scanner→scheduler directory channel (unchanged transport).

- [ ] **Step 1 (test-first, per surface):** noderec: round-trip test with the new fields (nil ⇒ key absent, never false/zero). engine-manager: vLLM reader sets `Enabled` from its managed/adopted state and `KVCachePct` from `/metrics` `gpu_cache_usage` (fixture: the live-captured metrics shape); ollama reader states NONE of the new fields (its engines report no such facts — absent, pinned); scheduler: `TestLoadPenalty_ResidentBeatsColdBeatsServingElsewhere` (C4 order + strictness: the elsewhere-penalized owner cannot be beaten by halving a load term), `TestLoadPenalty_StartingIsUnknownNotCheap` (C3), `TestLoadPenalty_NoPenaltyWithoutFacts` (absent fields ⇒ zero ⇒ today's behavior — absent ≠ zero through the gate).
- [ ] **Step 2:** Run — expect FAIL. Implement readers → wire → scanner fold → scheduler consumption. R66 sweep in the same commit: `npm run service-contracts:check`, `service-contracts:write` if the capacity rows appear in the doc; mixed-version interop pin: old peers ignore added optional fields (`crossversion_interop_test.go` pattern — add `TestInterop_OldConsumersTolerateClassBFields`).
- [ ] **Step 3:** Scheduler + engine-manager + services/tests suites green. Commit `feat(services): carry engine-state facts and penalize cold loads honestly`.

### Task 8: §6.7 external-load detection (aggregate only)

**Files:**
- Modify: `services/nvpair-proxy/proxy.go` (per-`(engine,node)` counters: sum of `in_flight_engine − pairInFlight(own)` samples over a window; rolling PAIR-request TTFB per `(node,model)` already exists as `ttfbEmas`), `services/nvpair-proxy/routing/diagnostics` payload (add `externalLoad` section), new small file `externalload.go` + test

**Interfaces:**
- Produces: diagnostics `externalLoad: {"<engine>/<node>": {divergenceTtfbPct, inFlightGapMean, verdict: "likely-external" | "clean" | "unknown"}}` — verdict `likely-external` requires BOTH signals agreeing (gap mean ≥ 1 sustained ≥ 60 s AND PAIR-TTFB on that node rising ≥ 50% over its 1 h EMA while own count is low); `unknown` when either input absent. Advisory only: this number feeds NO dispatch decision in this block (recorded: the design's "lower the effective ceiling" consequence is deferred with a comment — a falsifier for ceiling lowering is not in scope).
- Consumes: capacity rows' `in_flight_engine`, `pairInFlight`, `ttfbEmas`.

- [ ] **Step 1 (test-first):** `TestExternalLoad_BothSignalsAgreeFlagLikely` / `TestExternalLoad_SingleSignalStaysUnknown` (each signal alone ⇒ never flags) / `TestExternalLoad_AbsentEngineCounterStaysUnknown` (absent ≠ zero through the detector) / `TestExternalLoad_AggregatesNeverCarryRequestIdentity` (payload-shape privacy pin).
- [ ] **Step 2:** Run — expect FAIL. Implement the windowed detector (sweep on the existing ledger reap tick, `proxy.go:3352`).
- [ ] **Step 3:** Full proxy suite; commit `feat(proxy): measure traffic that bypasses PAIR, in aggregate`.

### Task 9: F2 eviction pass (bounded per-key state)

**Files:**
- Modify: `services/nvpair-job-scheduler/models.go` (`freeSince` sweep), `services/nvpair-job-scheduler/observations.go` (already swept from T2 — verify, don't duplicate), `services/nvpair-ui-broker/broker.go` (`modelFrames` eviction per P-B8) + tests in both modules

**Interfaces:** Consumes existing state. Produces: bounded growth; no behavioral change to frames within the TTL.

- [ ] **Step 1 (test-first):** scheduler `TestFreeSinceSweep_DropsHoldsForVanishedModelRows` (row gone from capacity for > TTL ⇒ entry gone); broker `TestModelFramesEviction_IdleKeyDroppedFreshKeyKept` (a fresh key's replay on proxy respawn still works; an idle key's absence is invisible to the proxy).
- [ ] **Step 2:** Run — expect FAIL. Implement sweeps (broker: piggyback the existing model-priority maintenance, not a new goroutine).
- [ ] **Step 3:** Both suites; commit `fix(services): bound per-key scheduler and broker state with idle TTLs`.

### Task 10: Checkpoint 2 — live gate on the four-engine cluster

**Files:**
- Modify: this plan file ("Checkpoint 2 record" section appended)
- Create: `scripts/checkpoint2.mjs` (benchmark driver, SPDX)

**Interfaces:** Consumes: live hub (branch build — the hub at this HEAD; re-verify single-broker hygiene per the block-one run record before firing), scheduler status estimates section (T5), `routing/diagnostics`, `/v1/capacity`.

- [ ] **Step 1:** Extend the block-one recorder contract by ONE kind or a documented sibling: capture, hourly during the benchmark, the scheduler status `estimates` section (new `estimates-YYYY-MM-DD.ndjson`) so estimate drift is part of the long store.
- [ ] **Step 2:** Run per engine with ≥ 2 owners where the fleet provides them (arcturus + one peer with the build at rollout; single-owner engines record their metrics as **explicit unknowns** per R-D, never guessed): drive concurrency ladders (1,2,4,8) per model; capture per-node aggregate tokens/s vs solo rate, per-decision predicted-vs-actual error distribution (from the benchmark's own timing + the estimates store), and the fraction of decisions with unknown estimates.
- [ ] **Step 3:** Append the "Checkpoint 2 record" with the three addendum metrics per engine, the pass/fail verdict against the invariant (per-node aggregate throughput closer to solo rate on busy nodes than per-request TPS; fast-idle beats busy-slow in every observed pair), and `UNKNOWN` where not measurable. **Failure at Checkpoint 2 stops block two** (no further tasks; report to the requester). Commit `docs(plan): checkpoint 2 run record`.
- [ ] **Step 4:** Whole-block gates: `make check`, `dead-code:check`, `make test` (all Go modules), `service-contracts:check`; append the block-two ledger lines to the running progress ledger.

---

## Deferred to plan 2B (interfaces exist only after this block lands)

Availability bearer token (Part 4 — proxy token store + add/rotate/revoke RPCs + Settings → Service card); Ollama parallel editable control (`launch_fields.go` schema extension; note `settings.go:37-44` already range-checks 1–4096); §6.10 context gate soft→hard on P-B5's `estimateTokens`; VRAM cold-load gate (needs the hardware-record VRAM carry the proxy doesn't read yet); federated `/v1/models` enrichment (dedupe preserved); §6.8 session affinity (plumbing affinity keys through `resolveCandidates`/`reserveCandidate`; ranks inside the new comparator). Strata-layered soak (routing over strata) remains scheduled after these land.

---

## Spike record

Task 1 (connection-close spike) ran live on the arcturus hub 2026-12-27
04:58–05:11 UTC via `scripts/spike-connection-close.mjs` (throwaway). Question:
when a client hangs up mid-generation, does the engine stop or keep burning
the GPU? Each firing: non-streaming count-to-2000 generation, `max_tokens 1024`,
client connection aborted at ~40% of decode (token-counter-gated where the
engine exposes counters, wall-timed at 40% of a calibrated duration otherwise),
then 120 s watching the engine's own progress surface. Measured client-side
through each engine's PAIR facade, so verdicts describe the deployed
facade+engine stack — the surface stage-4 cancellation work faces. Tracked
evidence lives in `docs/superpowers/plans/2026-12-27-spike-evidence/`:
`task-1-evidence-run1.ndjson` + `task-1-evidence-run2.ndjson` (raw NDJSON
series, mechanically sanitized of response bodies — ledger (6)) and
`ollama-control-test.md` (control-test transcript). The verdict-bearing
counter rows are also condensed at the end of this record; a fuller working
report exists only in the run's scratch tree (`.superpowers/`, untracked).

| Engine | Verdict | Evidence | Timestamp (UTC) |
|---|---|---|---|
| vLLM `kjarni-ai/Qwen2.5-0.5B-Instruct` (127.0.0.1:8000) | stops-on-close | Closed at exactly 410/1024 decoded tokens; `vllm:generation_tokens_total` grew 0 tokens for 120 s after close (67407→67407) and `vllm:num_requests_running` went 1→0 within ~0.6 s. Run 1 agrees (+0 tokens). | 2026-12-27T05:07:23Z |
| llama.cpp `mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M` (127.0.0.1:8080) | keeps-generating | Closed mid-generation at 1548 ms (`llamacpp:requests_processing`=1 at close); after close the engine finished the request to the **full 1024-token cap** — `llamacpp:tokens_predicted_total` +1024 (2236→3260) — freeing the slot ≈0.5–2 s post-close. Run 1 (04:58:01Z) identical (+1024 recorded post-close, still processing at +2 s). Counter batches at completion, so the growth shape is coarse but the completed-to-cap request post-close is unambiguous. | 2026-12-27T05:05:18Z |
| ollama `qwen2.5-coder:0.5b` (127.0.0.1:11436) | UNKNOWN | Closed at 1581 ms of an ≈3.9 s calibrated generation (~312 t/s), in flight. No token counter through the facade; the 1-token probe method was disqualified by control test — a probe returned in 13 ms while a 1024-token generation was verifiably still running, so this hub's ollama serves concurrently and probe timing is blind to in-flight work. Fast probes post-close (9–39 ms in-window vs 8.5 ms baseline; see condensed series below) therefore distinguish nothing; no GPU telemetry authorized (powermetrics needs sudo; no nvidia-smi on macOS). | 2026-12-27T05:11:27Z |
| LM Studio `qwen2.5-coder-0.5b-instruct-mlx` (127.0.0.1:1234) | UNKNOWN | Not fired: preflight native `/api/v0/models` reports `state="not-loaded"`; hub rule — fire at loaded rows only, never provoke a cold load. Independently no `/metrics`/progress surface through the facade, so even loaded the observation would be probe-timing-only (see ollama control test). | 2026-12-27T05:00:02Z |

Method notes and honesty ledger: (1) hub log `facade enabled` lines confirmed
for all four engines before firing (ollama line reads `port=11434`; at run time
the ollama facade answered on 11436 from `nvpair-proxy`, matching the task's
facade map — all spike traffic used 8080/1234/11436/8000). (2) The llama.cpp
row read `unloaded` at first check and `loaded` after the prescribed
`/metrics?model=` reconnaissance — the facade's own relay prepared the model;
the row honestly read `loaded` when the spike fired, which is what the
loaded-rows rule gates on. (3) First prompt shape let small models stop early
(answer with code and quit); the seeded (`1..80`), greedy variant was used from
run 2 (vLLM pilot: finish_reason `length` at exactly 1024). (4) The run-2 ollama
observation loop paced 2 s apart for 108 s, then a pacing bug fired ~1700 unpaced
1-token probes in the final 12 s (all values after the verdict window; small
load, disclosed; the tracked run-2 NDJSON carries these rows unaltered —
1757 ollama observation rows); the committed script ends the window cleanly.
(5) The spike cannot separate facade from engine for llama.cpp: whether the
proxy held the upstream open or llama-server ignored the close, the GPU kept
burning — either way stage 4 needs explicit upstream cancellation for engines
that never observe the hang-up. (6) The tracked evidence NDJSONs were produced
with `jq -c 'del(.responseText, .responseTail)'` from the run files, because
the pre-fix script emitted truncated chat response bodies in `responseText`
(run-1 attempt rows); the committed script now emits only `responseBytes` /
`responseEvalCount` counts, never body text. (7) ollama also entered VRAM as a
measurement side-effect: run-1 preflight `/api/ps` through the facade answered
`{"models":[]}` and run-1's calibration request took 7907 ms (model load
included) against 878 ms warm for the same request in run 2 — the spike's own
calibration woke `qwen2.5-coder:0.5b`; disclosed alongside (2). (8) The ollama
post-close probe range in the verdict window (t ≤ 17.4 s) was 9–39 ms against
the 8.5 ms baseline; values above 40 ms appear only in post-window rows.

Verdict-bearing condensed series (t from connection close; counter engines as
`+Ns:token-counter/running-gauge`, ollama as `+Ns:probe-ms/resident-models`;
every 2 s sample, full rows including timing metadata in the tracked NDJSONs):

- vLLM run 2 (primary; closed at 4222 ms request time when the counter crossed
  410/1024 decoded; gen@close 67407, running 1 at close, 0 by close+0.6 s):

  ```text
  +2s:67407/0, +4s:67407/0, +6s:67407/0, +8s:67407/0, +10s:67407/0, +12s:67407/0,
  +14s:67407/0, +16s:67407/0, +18s:67407/0, +20s:67407/0, +22s:67407/0, +24s:67407/0,
  +26s:67407/0, +28s:67407/0, +30s:67407/0, +32s:67407/0, +34s:67407/0, +36s:67407/0,
  +38s:67407/0, +40s:67407/0, +42s:67407/0, +44s:67407/0, +46s:67407/0, +48s:67407/0,
  +50s:67407/0, +52s:67407/0, +54s:67407/0, +56s:67407/0, +58s:67407/0, +60s:67407/0,
  +62s:67407/0, +65s:67407/0, +67s:67407/0, +69s:67407/0, +71s:67407/0, +73s:67407/0,
  +75s:67407/0, +77s:67407/0, +79s:67407/0, +81s:67407/0, +83s:67407/0, +85s:67407/0,
  +87s:67407/0, +89s:67407/0, +91s:67407/0, +93s:67407/0, +95s:67407/0, +97s:67407/0,
  +99s:67407/0, +101s:67407/0, +103s:67407/0, +105s:67407/0, +107s:67407/0, +109s:67407/0,
  +111s:67407/0, +113s:67407/0, +115s:67407/0, +117s:67407/0, +119s:67407/0, +121s:67407/0
  ```

- vLLM run 1 (short-answer generation, closed at 137 ms; gen@close 65973):

  ```text
  +2s:65973/0, +4s:65973/0, +6s:65973/0, +8s:65973/0, +10s:65973/0, +12s:65973/0,
  +14s:65973/0, +16s:65973/0, +18s:65973/0, +20s:65973/0, +22s:65973/0, +24s:65973/0,
  +26s:65973/0, +28s:65973/0, +30s:65973/0, +32s:65973/0, +34s:65973/0, +36s:65973/0,
  +38s:65973/0, +40s:65973/0, +42s:65973/0, +44s:65973/0, +46s:65973/0, +48s:65973/0,
  +50s:65973/0, +52s:65973/0, +54s:65973/0, +56s:65973/0, +58s:65973/0, +60s:65973/0,
  +62s:65973/0, +64s:65973/0, +66s:65973/0, +69s:65973/0, +71s:65973/0, +73s:65973/0,
  +75s:65973/0, +77s:65973/0, +79s:65973/0, +81s:65973/0, +83s:65973/0, +85s:65973/0,
  +87s:65973/0, +89s:65973/0, +91s:65973/0, +93s:65973/0, +95s:65973/0, +97s:65973/0,
  +99s:65973/0, +101s:65973/0, +103s:65973/0, +105s:65973/0, +107s:65973/0, +109s:65973/0,
  +111s:65973/0, +113s:65973/0, +115s:65973/0, +117s:65973/0, +119s:65973/0, +121s:65973/0
  ```

- llama.cpp run 2 (closed at 1548 ms; gen@close 2236, running 1 at close and
  at close+0.6 s — the rest of the request generated after the hang-up):

  ```text
  +2s:3260/0, +4s:3260/0, +6s:3260/0, +8s:3260/0, +10s:3260/0, +12s:3260/0, +14s:3260/0,
  +16s:3260/0, +18s:3260/0, +20s:3260/0, +22s:3260/0, +24s:3260/0, +26s:3260/0, +28s:3260/0,
  +30s:3260/0, +32s:3260/0, +34s:3260/0, +36s:3260/0, +38s:3260/0, +40s:3260/0, +42s:3260/0,
  +44s:3260/0, +46s:3260/0, +48s:3260/0, +50s:3260/0, +52s:3260/0, +54s:3260/0, +56s:3260/0,
  +58s:3260/0, +60s:3260/0, +62s:3260/0, +64s:3260/0, +66s:3260/0, +68s:3260/0, +70s:3260/0,
  +72s:3260/0, +74s:3260/0, +76s:3260/0, +78s:3260/0, +80s:3260/0, +82s:3260/0, +84s:3260/0,
  +86s:3260/0, +88s:3260/0, +90s:3260/0, +92s:3260/0, +94s:3260/0, +96s:3260/0, +98s:3260/0,
  +100s:3260/0, +102s:3260/0, +104s:3260/0, +106s:3260/0, +108s:3260/0, +110s:3260/0,
  +112s:3260/0, +114s:3260/0, +116s:3260/0, +118s:3260/0, +120s:3260/0
  ```

- llama.cpp run 1 (closed at 289 ms; gen@close 188; still `running=1` at +2 s,
  +1024 recorded by +4 s):

  ```text
  +2s:188/1, +4s:1212/0, +6s:1212/0, +8s:1212/0, +10s:1212/0, +12s:1212/0, +14s:1212/0,
  +16s:1212/0, +18s:1212/0, +20s:1212/0, +22s:1212/0, +24s:1212/0, +26s:1212/0, +28s:1212/0,
  +30s:1212/0, +32s:1212/0, +34s:1212/0, +36s:1212/0, +38s:1212/0, +40s:1212/0, +42s:1212/0,
  +44s:1212/0, +46s:1212/0, +48s:1212/0, +50s:1212/0, +52s:1212/0, +54s:1212/0, +56s:1212/0,
  +58s:1212/0, +60s:1212/0, +62s:1212/0, +64s:1212/0, +66s:1212/0, +68s:1212/0, +70s:1212/0,
  +72s:1212/0, +74s:1212/0, +76s:1212/0, +78s:1212/0, +80s:1212/0, +82s:1212/0, +84s:1212/0,
  +86s:1212/0, +88s:1212/0, +90s:1212/0, +92s:1212/0, +94s:1212/0, +96s:1212/0, +98s:1212/0,
  +100s:1212/0, +102s:1212/0, +104s:1212/0, +106s:1212/0, +108s:1212/0, +110s:1212/0,
  +112s:1212/0, +114s:1212/0, +116s:1212/0, +118s:1212/0, +120s:1212/0
  ```

- ollama run 2 (closed at 1581 ms of an ≈3952 ms calibrated generation; probe
  baseline 8.5 ms; model resident throughout — every row's second field is 1;
  ~1700 unpaced post-window rows per ledger (4) are omitted here, present in
  the NDJSON):

  ```text
  +0s:9ms/1, +2s:28ms/1, +4s:38ms/1, +6s:39ms/1, +8s:23ms/1, +10s:35ms/1, +12s:16ms/1,
  +14s:39ms/1, +16s:37ms/1, +18s:24ms/1, +20s:16ms/1, +22s:22ms/1, +24s:33ms/1, +26s:41ms/1,
  +29s:39ms/1, +31s:31ms/1, +33s:35ms/1, +35s:45ms/1, +37s:43ms/1, +39s:38ms/1, +41s:40ms/1,
  +43s:36ms/1, +45s:31ms/1, +47s:35ms/1, +49s:34ms/1, +51s:26ms/1, +53s:28ms/1, +55s:42ms/1,
  +57s:35ms/1, +59s:29ms/1, +61s:26ms/1, +63s:29ms/1, +65s:42ms/1, +67s:22ms/1, +69s:41ms/1,
  +71s:42ms/1, +73s:35ms/1, +75s:36ms/1, +78s:41ms/1, +80s:25ms/1, +82s:21ms/1, +84s:34ms/1,
  +86s:43ms/1, +88s:47ms/1, +90s:33ms/1, +92s:37ms/1, +94s:33ms/1, +96s:38ms/1, +98s:42ms/1,
  +100s:41ms/1, +102s:41ms/1, +104s:35ms/1, +106s:29ms/1, +108s:23ms/1
  ```

---

## Checkpoint 2 record

Task 10 ran live on the arcturus hub 2026-12-27 08:18–08:22 UTC. The hub was
swapped onto the HEAD build first (the live `desktop/cli-bin` predated every
block-2A commit), then `scripts/checkpoint2.mjs` (commit `fcaa1ddf`) drove
per-engine concurrency ladders over the facades. Full evidence — swap pids,
raw ladder NDJSON, drop logs, per-request tables:
`.superpowers/sdd/2026-12-27-pair-routing-stage3-block2a-estimator/task-10-report.md`;
raw driver feed (counts/timings/ids only): `…/cp2-raw.ndjson`.

**Verdict: FAIL — block two stops here per the plan's rule; requester
disposition needed.** The aggregate-vs-solo invariant fails as literally
measured on every engine at c≥4 (including a genuinely saturated llama.cpp
level); the ranking invariant is UNKNOWN (single-owner engines, zero
observed pairs, zero decisions — R-D). The run also surfaced two real
defects in live behavior (findings A and B below): the observation
pipeline's concurrency labeling is structurally blind on the facade
selected-node path, and the mislabeled deep samples drag the solo anchor
downward. No metric was green-washed into a pass.

### Step 1 — hub swap (evidence in the report)

Old broker 86685 (binaries 2026-12-26 17:56 MST, pre-block-2A) stopped via
SIGTERM; all ten workers and all three supervised engines exited cleanly
(`shutdown complete` 01:18:35 MST, no survivors, no SIGKILL needed). Binaries
rebuilt from the clean tree at HEAD `fcaa1ddf` (13 binaries + manifest,
01:18 MST). New broker 67963 (wrapper 67959) up 01:18:59 MST on the
established FIFO wiring, generation files `broker-out5`/`broker-err5`.
Verified: exactly ONE broker; 4 `facade enabled` lines (ollama 11436,
lmstudio 1234, llamacpp 8080, vllm 8000); `/v1/models` ×4;
`scheduler:get-status` over the FIFO (estimates `{}` — honest fresh
scheduler); `/v1/capacity` ×4 (ollama slotsTotal 2 operator-declared, vllm
32/32 operator-declared); llama-server 67972 / ollama 67975 / vllm 68046 all
children of the NEW engine-manager 67967 — managed, not adopted. The LM
Studio runtime was stopped with the old stack and re-launched fresh by the
new engine-manager (llmster 67985); its models remained not-loaded and were
never force-loaded. Recorder extension (commit `dd3a1006`): hourly
`estimates-YYYY-MM-DD.ndjson` capture via `--status-in`/`--status-out`,
11/11 tests green; launchd plist updated and reloaded (lint OK); scratch
verification wrote `{"capturedAt":"2026-12-27T08:19:57Z","estimates":{}}`
against the live hub without touching the production soak state.

### Step 2 — the ladders

Method pinned in the driver header: stream:true + client-set
`stream_options.include_usage` (the proxy neither injects nor strips; exact
token counts to the driver, observations to the estimator — non-streaming
would feed nothing, R2A-6), fixed seeded-greedy prompt, max_tokens 256,
temperature 0, warmup (2/engine) excluded, held concurrency via semaphore.
84 ladder + 6 warmup requests, all HTTP 200, zero failures, zero 429s, zero
timeouts. Run window 83.7 s (08:20:23–08:21:47 UTC).

llama.cpp `mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M` (facade 8080; solo pooled
296.3 t/s; capacity-end: **slotsFree 0/4, queue 4, engine-stated — the c≥4
levels ran at the engine's stated ceiling**):

| c | ok | 429 | wall | tokens | agg t/s | mean t/s | held | TTFB p50 |
|---|----|-----|------|--------|---------|----------|------|----------|
| 1 | 6/6 | 0 | 5.2 s | 1536 | 293.2 | 296.4 | 1.00 | 9 ms |
| 2 | 6/6 | 0 | 3.5 s | 1536 | 442.5 | 250.5 | 1.86 | 13 ms |
| 4 | 8/8 | 0 | 3.1 s | 2048 | 657.9 | 184.3 | 4.00 | 254 ms |
| 8 | 8/8 | 0 | 3.4 s | 2048 | 600.1 | 179.9 | 5.26 | 1534 ms |

ollama `qwen2.5-coder:0.5b` (facade 11436; solo 317.0 t/s; 2-slot ceiling;
capacity-end 2/2 free, engine-stated after the warmup load):

| c | ok | 429 | wall | tokens | agg t/s | mean t/s | held | TTFB p50 |
|---|----|-----|------|--------|---------|----------|------|----------|
| 1 | 6/6 | 0 | 4.9 s | 1536 | 313.8 | 317.0 | 1.00 | 8 ms |
| 2 | 6/6 | 0 | 3.0 s | 1536 | 505.9 | 257.5 | 2.00 | 9 ms |
| 4 | 8/8 | 0 | 4.2 s | 2048 | 485.4 | 248.2 | 3.54 | 992 ms |
| 8 | 8/8 | 0 | 3.9 s | 2048 | 521.8 | 263.8 | 4.99 | 1965 ms |

vLLM `kjarni-ai/Qwen2.5-0.5B-Instruct` (facade 8000; solo 121.4 t/s;
capacity-end 24/32 free, operator-declared, queue 0):

| c | ok | 429 | wall | tokens | agg t/s | mean t/s | held | TTFB p50 |
|---|----|-----|------|--------|---------|----------|------|----------|
| 1 | 6/6 | 0 | 12.8 s | 1536 | 119.9 | 121.4 | 1.00 | 27 ms |
| 2 | 6/6 | 0 | 10.8 s | 1536 | 142.9 | 72.4 | 2.00 | 50 ms |
| 4 | 8/8 | 0 | 7.4 s | 2048 | 275.5 | 70.1 | 4.00 | 62 ms |
| 8 | 8/8 | 0 | 3.9 s | 2048 | 522.4 | 66.3 | 8.00 | 62 ms |

LM Studio: preflighted (both models `state="not-loaded"` through the native
`/api/v0/models`), never fired — hub rule, fire at loaded rows only. Every
LM Studio Checkpoint 2 row is **UNKNOWN**.

### The three addendum metrics

1. **Per-node aggregate vs solo** — tables above. Aggregate RISES with
   concurrency on all three engines (llama.cpp 293→658, ollama 314→522, vLLM
   120→522 t/s): no engine is bandwidth-saturated at c=1 for a 0.5B model,
   so parallelism raises total throughput instead of merely splitting it.
2. **Predicted-vs-actual seconds** — 16 priced requests per engine (levels
   4+8, out-of-sample for the midpoint fit), zero unknown predictions.
   Error ratio (predicted−actual)/actual, all negative (predictions
   optimistic): llama.cpp p50 −0.31 (min −0.70, max −0.31); ollama p50 −0.53
   (min −0.76, max −0.05); vLLM p50 −0.36 (min −0.39, max −0.34). Root
   cause: every fit priced at contention 0 — the contention fit never ran
   (finding A). The prefill rate was reconstructed driver-side the
   scheduler's own way (bucket-1 prompt tokens over bucket-1 TTFB, cold
   loads excluded) because the status surface does not publish it;
   promptEst=(len+3)/4, outputEst=256, cacheEst=0, expectedConcurrency=c−1.
3. **Fraction of decisions with unknown estimates** — **UNKNOWN: zero
   decisions were made to sample.** The broker log carries 0 `emitted model
   priority` lines for the whole window (demand-gated emission; raw facade
   bursts run frameless — block-one's finding, re-confirmed). The driver
   reports the full estimates surface and the emission count either way.

### Invariant verdicts

- **Per-node aggregate closer to solo than per-request TPS at c≥4: FAIL on
  all three engines, both levels.** |agg/solo−1| vs |mean/solo−1|:
  llama.cpp c4 1.22 vs 0.38, c8 1.03 vs 0.39; ollama c4 0.53 vs 0.22, c8
  0.65 vs 0.17; vLLM c4 1.27 vs 0.42, c8 3.30 vs 0.45. (c=2: vLLM holds,
  0.18 vs 0.40; llama.cpp and ollama fail.) The narrow reading — "no
  saturated node existed to test" — does NOT rescue the verdict: llama.cpp's
  c≥4 levels ran at its engine-stated ceiling (capacity-end slotsFree 0/4,
  queue 4) and still fail, because a node whose parallelism raises total
  throughput has a saturated aggregate ABOVE its solo rate (llama.cpp ≈
  2.2×). The invariant's premise — a busy node's aggregate stays near its
  solo rate — physically holds only on a node already bandwidth-saturated
  at c=1, which this cluster does not have for 0.5B models. Whether the
  invariant needs restating for such clusters is a requester call; the
  measurement itself is unambiguous.
- **Fast-idle beats busy-slow in every observed pair: UNKNOWN (R-D).** Every
  engine is single-owner (fleet peers run old builds by soak design); zero
  multi-owner pairs existed, and zero scheduler decisions were made during
  the run, so there is no ranking to grade. Recorded as an explicit unknown,
  never guessed.

### Findings (real, live-surfaced; requester disposition)

- **A — the facade path is structurally blind to concurrency labeling.**
  `reserveCandidate` returns early without touching the dispatch ledger when
  the facade has a selected node (`proxy.go:3021`, the single-node hub case)
  or no priority frame is applied (`proxy.go:3041`) — block-one recorded the
  empty ledger on raw bursts as by-design. Consequence for the estimator:
  every observation from facade-driven traffic seeds `sampleCount` at 0, the
  bucket floors to 1, and buckets 2+ never fill. Measured: `samplesPerBucket`
  `[26,0,0,0,0]` (llama.cpp), `[30,0,0,0,0]` (ollama), `[10,0,0,0,0]` (vLLM)
  at run end; contention 0 on every engine; the contention fit (P-B2: ≥8
  samples across ≥2 buckets) can never engage on facade-driven traffic. On
  this hub — single-owner engines, facade-attached clients — the estimator's
  normalization is never exercised, and predicted seconds always price at
  the solo rate (metric 2's optimism is that fact, measured).
- **B — mislabeled deep samples drag the solo anchor down (wrong beliefs).**
  Engines stating an engine-side in-flight counter get the P-B6 gap check:
  24 samples dropped as "engine and PAIR disagree about in-flight requests"
  (20 vLLM, 4 llama.cpp — proxy debug log), honest refusals. ollama states
  no counter, the check is skipped, and its c≥2 samples are STORED labeled
  bucket 1 — 22 mislabeled samples folding into the solo bucket. The anchor
  drifts downward with ladder depth, and lands below the measured truth:
  llama.cpp fit solo 270.5 (midpoint) → 222.7 (end) vs 296.3 measured
  (−25% vs truth, −18% midpoint-to-end); ollama 287.5 → 268.6 vs 317.0
  (−15%); vLLM 107.0 vs 121.4 (−12%). The scheduler now believes solo rates
  lower than truth, and the belief worsens as facade traffic grows. This is
  the estimate-drift the hourly recorder will now keep capturing.
- **C — backpressure arrives as waits, not 429s.** Zero 429s fired on any
  engine at any level. ollama's 2-slot ceiling plus the proxy's bounded slot
  wait absorbed the c=4/c=8 bursts entirely; the cost surfaces as TTFB
  inflation (8→992→1965 ms p50) and a held-concurrency plateau (3.54/4.99 of
  8 fired). Per-request decode TPS stays deceptively near solo (ollama
  0.78–0.83×) because the decode window (wall−TTFB) excludes the wait. The
  task expected 429+Retry-After backpressure data; the observed mechanism is
  the wait path. Recorded as data, not failure — and not as validation of
  the 429 marker either (resolution 4.4's saturated verdict never fired:
  single-owner engines never report themselves saturated).

### Honesty ledger

(1) ollama's `qwen2.5-coder:0.5b` was NOT resident at run time (`/api/ps`
empty before the run — the task premise was stale); warmup request 1 loaded
it (cold TTFB 593 ms, well under the 60 s driver exclusion); warmup excluded
from all metrics, the load disclosed. (2) llama.cpp/vLLM warmup-1 TTFB
(1140/192 ms) reflect the just-restarted hub; also excluded as warmup.
(3) The vLLM c=8 level finished faster in wall (3.9 s) than c=4 (7.4 s) —
continuous batching at 8-deep with 32 slots beats two 4-deep waves; the raw
per-request rows are in the NDJSON, unedited. (4) The driver's predicted
seconds mirror `predictedSecondsLocked` exactly (freshness cut, usable gate,
prefill requirement, decode concurrency, P-B4 staleness — staleness inactive:
all fits <8 s old at pricing) and were priced from the MIDPOINT status, so
levels 4+8 are out-of-sample for the fit by construction. (5) The 24 gap-check
drops are the proxy's own debug log, quoted verbatim above. (6) No prompt or
response content appears in any record; counts, timings, and ids only.

### Stop rule

Per the plan: failure at Checkpoint 2 stops block two — no further tasks,
report to the requester. This record is that report's evidence base. The
gates (Step 4) ran on the recorder/driver commits and are reported in
`task-10-report.md`; they say nothing about the live-behavior findings
above, which are the substance of the failure.

---

## Checkpoint 2 re-run record

The requester dispositioned the Checkpoint 2 FAIL above: a fix loop was
approved and a re-run graded on a restated invariant (R2A-14). The fix
(commit `e787a6b9`, "count pinned and frameless dispatches in the pair
in-flight ledger") landed and passed review; the requester's expectation
was that it subsumes Task 10's findings A and B. This record is that
re-run, executed 2026-12-27 ~15:50–16:11 UTC on the arcturus hub after a
rebuild-and-reswap onto `e787a6b9`. Full evidence — swap pids, raw ladder
NDJSON (`cp2rerun-filler.ndjson`, `cp2rerun-fill2.ndjson`,
`cp2rerun-graded.ndjson`), drop logs, TTFB tables:
`task-10-report.md` §8.

**Verdict: the fix loop did NOT achieve Checkpoint 2. Block two stays
stopped; requester disposition needed.** The PRIMARY metric is
UNKNOWN-with-evidence: P-B2 fit engagement is unreachable on live driver
traffic. The fix counts dispatches correctly and its own burst-labeling
test passes — but only under a test-only upstream barrier that live bursts
do not reproduce. Every live sample, on every engine, on every pass, at
every capture point, still lands in bucket 1 with contention 0. Finding B
is NOT subsumed.

### Setup (evidence in the report)

Rebuilt 13 binaries + manifest at `e787a6b9` (fingerprint `a39fcd4b8d08`).
Old broker 67963 stopped via SIGTERM; all workers and the three supervised
engines exited cleanly (`shutdown complete` 08:51:22 UTC, no survivors).
New broker 33693 up on the established FIFO wiring, generation files
`broker-out6`/`broker-err6`. Verified: exactly ONE broker (re-confirmed at
task end); 4 `facade enabled` lines; `/v1/models` ×4;
`scheduler:get-status` over the FIFO (estimates `{}` — fresh scheduler);
`/v1/capacity` ×4. llama-server / ollama / vllm all children of the NEW
engine-manager 33697 — managed, not adopted. Recorder plist repointed to
`broker-out6`, reloaded, `plutil -lint` OK. LM Studio preflighted
not-loaded, never fired (rows UNKNOWN). ollama's `qwen2.5-coder:0.5b` was
NOT resident at run start (`/api/ps` empty); warmup request 1 loaded it
(disclosed; warmup excluded from all metrics).

### The restated grading (R2A-14), applied

- **PRIMARY:** per loaded engine, at c≥4, predicted-vs-actual seconds error
  `(predicted−actual)/actual` p50 within ±25%, zero unknown predictions,
  AND the pass is VOID without fit-engagement evidence: at grade time the
  estimates surface shows buckets ≥2 populated with ≥8 samples across ≥2
  buckets (P-B2) and the contention term active in the midpoint pricing.
- **SECONDARY:** per-node aggregate throughput non-decreasing in
  concurrency across the ladder.
- **Still UNKNOWN (recorded, never guessed):** fast-idle-vs-busy-slow
  (R-D, single-owner); unknown-estimate fraction while emission stays
  demand-gated/frameless.

Method: a FILLER pass, then a clean back-to-back filler→graded pair (the
graded pass prices out-of-sample at its own midpoint, exactly as the
original run), plus two controlled live bursts (4-way and 6-way held
concurrency at llamacpp) to probe the labeling directly.

### PRIMARY — UNKNOWN-with-evidence (engagement unreachable)

End-of-run `samplesPerBucket`, original CP2 → this re-run (graded status-end):

| engine | original CP2 | re-run | contention |
|---|---|---|---|
| llama.cpp | [26,0,0,0,0] | [55,0,0,0,0] | 0 → 0 |
| ollama | [30,0,0,0,0] | [90,0,0,0,0] | 0 → 0 |
| vLLM | [10,0,0,0,0] | [36,0,0,0,0] | 0 → 0 |

The sample COUNTS grew (the fix counts dispatches that were previously
invisible, and the re-run drove more traffic), but the bucket DISTRIBUTION
is identical: **every sample in bucket 1, zero in buckets ≥2, contention 0
on every engine at every capture point** (status-start, status-mid,
status-end, across filler1, filler2, and graded). P-B2 engagement — the
precondition for a non-VOID pass — is therefore never met. The error p50
below is priced at contention 0 (the solo rate), so it is not a grading of
an engaged predictor; it is recorded to show the optimism is unchanged.

Predicted-vs-actual error ratio `(predicted−actual)/actual`, 16 priced
requests per engine (levels 4+8), zero unknown predictions:

| engine | original p50 | re-run p50 | re-run min…max |
|---|---|---|---|
| llama.cpp | −0.31 | −0.285 | −0.627 … −0.253 |
| ollama | −0.53 | −0.522 | −0.761 … −0.041 |
| vLLM | −0.36 | −0.365 | −0.397 … −0.357 |

All negative (optimistic), all outside ±25%, and statistically unchanged
from the original run — because the contention fit never engages in either.
**PRIMARY verdict: UNKNOWN-with-evidence (VOID — no engagement); the ±25%
bar is not met even on the unengaged pricing.** Per the plan's rule, an
unengaged fit is reported UNKNOWN, never graded, and P-B2 is not relaxed.

### Why engagement is unreachable — the fix's test vs live behavior

The fix is real and correct where it reaches: `notePairDispatchLocked`
runs at all three `reserveCandidate` exits (route pin `proxy.go:3049`,
frameless `:3081`, unlisted `:3145`), and `shiftPairLocked` folds every
live observation on each ±1 ledger move. Its test
`TestHandleHTTP_PinnedBurstLabelsConcurrencyInObservations` was re-run on
this build and **PASSES**: it asserts a 3-deep pinned burst labels
`obs.Bucket ≥ 2`.

But that test holds an **upstream barrier** so "the whole burst has
arrived … the cell holds the burst depth before any [member] commit[s]."
Live driver bursts have no such barrier. Two controlled live bursts at
llamacpp settle it: 4 concurrent requests (all overlapping a 1.44 s window,
TTFB ~75 ms each) and 6 concurrent (req1-4 at 1.48 s, req5-6 held ~1 s at
the 4-slot ceiling) — **every resulting sample labeled bucket 1**
(`[8→12,0,0,0,0]`). Real concurrency, solo label. The gap between the
barrier test and live staggered arrival is the defect: the observation's
concurrency window does not capture the burst depth on live traffic, so
the ledger the estimator reads never rises above ~1 and the contention fit
can never engage. Root-causing the exact seeding/timing mechanism needs
instrumentation (e.g. logging `pairInFlight` at observation seed) that is
beyond this re-run's scope and would modify the code under test; it is
handed to the requester as the next diagnostic step. **Finding B is NOT
subsumed.**

### SECONDARY — aggregate non-decreasing (re-confirmed, with one caveat)

Graded-pass aggregate tokens/s across the ladder:

| engine | c1 | c2 | c4 | c8 | verdict |
|---|---|---|---|---|---|
| llama.cpp | 240 | 498 | 585 | 697 | non-decreasing ✓ |
| ollama | 295 | 449 | 408 | 497 | rises; c2→c4 dip |
| vLLM | 119 | 144 | 275 | 520 | non-decreasing ✓ |

llama.cpp and vLLM are strictly non-decreasing. ollama rises overall but
dips at c=4 (449→408): its 2-slot ceiling plus the fix's §6.9.1 slot-wait
plateau total throughput at ~2 slots instead of over-admitting. The
original run showed the same dip (506→485), so this is the ceiling behavior
surfacing, not a regression.

### Honesty ledger (anything new this run)

1. **Pinned bursts now WAIT at stated ceilings instead of over-admitting**
   — the §6.9.1 behavior the review flagged. Observed mechanism:
   `awaitLocalSlot` holds the attempt while `pairInFlight` carries the
   ceiling's claims (a waiting request drops its own claim and retakes it
   after). The cost surfaces as TTFB inflation, recorded per level:
   llama.cpp c8 TTFB p50 1545 ms (4-slot ceiling); ollama c4 1294 ms / c8
   2067 ms, max 3100 ms (2-slot ceiling); vLLM stays 29→73→61 ms (32 slots,
   no wait). This is correct behavior, recorded honestly.
2. **Intermittent llama.cpp c=8 all-429.** filler1 and filler2 each hit
   llama.cpp c=8 = 0/8 with all eight answering 429 in ~13 ms; the graded
   pass got 8/8 OK @ 697 t/s. This is §6.9 `saturatedVerdict` →
   `nodeKnownFull` (`SlotsInUse ≥ SlotsTotal` on a fresh ≤10 s engine
   record) firing before attempt 1 when the engine's capacity record still
   reads full as c=8 arrives. It is **pre-existing timing-dependent
   behavior, NOT introduced by the fix** — `e787a6b9` touches only the
   `pairInFlight` ledger and `/v1/capacity`'s `in_flight_pair`, not
   `nodeKnownFull`/`saturatedVerdict`/`SlotsInUse`. Recorded as data: the
   4-slot engine intermittently rejects the whole c=8 burst rather than
   holding it.
3. **Gap-check drops rose to 83** (original CP2: 24). The P-B6 gap check
   ("engine and PAIR disagree about in-flight requests") drops deep samples
   whose `pairInFlight` at finish disagrees with the engine's stated counter
   by >1 — the same finding-B mechanism (the ledger does not reflect true
   concurrency), now dropping more samples because more deep traffic ran.
4. **Emissions still 0** (`modelPriorityEmissions: 0` for the whole window)
   — demand-gated emission, frameless raw bursts. The unknown-estimate
   fraction stays UNKNOWN; no decisions were made to sample.
5. ollama's model was not resident at run start; the warmup load is
   disclosed. LM Studio never force-loaded (UNKNOWN). No prompt or response
   content appears in any record — counts, timings, ids only.

### Corroborating hourly capture (16:07 UTC tick, first against the fixed build)

The requester expected the post-swap hourly `estimates-*.ndjson` rows to
show populated buckets. The honest result: the 16:07:05 UTC tick — the
first hourly capture against the `e787a6b9` build, written right after the
clean pair — shows the live surface is still bucket-1-only:

```json
{"capturedAt":"2026-12-27T16:07:05.451Z","estimates":{
  "llamacpp":{"mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M":{"2b6564aa…":{"samplesPerBucket":[55,0,0,0,0],"soloRate":219.3,"contention":0,"usable":true,…}}},
  "ollama":{"qwen2.5-coder:0.5b":{"2b6564aa…":{"samplesPerBucket":[90,0,0,0,0],"soloRate":254.3,"contention":0,"usable":true,…}}},
  "vllm":{"kjarni-ai/Qwen2.5-0.5B-Instruct":{"2b6564aa…":{"samplesPerBucket":[36,0,0,0,0],"soloRate":94.9,"contention":0,"usable":true,…}}}}}
```

`launchd.out` confirms the run (`… capacity=4 … estimates=1`) and
`state.json` advanced to `2026-12-27T16:07:05.451Z`. The hourly store now
records the drift the fix was meant to cure — and it is still there.

### Disposition

The fix loop resolved neither the engagement gap (PRIMARY UNKNOWN —
bucket labeling still floors to 1 on live bursts) nor the prediction
optimism (error p50 unchanged). Checkpoint 2 is not passed. Block two
remains stopped. The next diagnostic step is to instrument the observation
seed (log `pairInFlight` at `startObservation` and at each
`shiftPairLocked` for a live burst) to find why the barrier test labels
bucket ≥2 while live staggered arrival labels bucket 1 — the fix's own test
is the map to that gap.

## Checkpoint 2 re-run record (third drive)

Task 13's R2A-15 ledger-ownership fix (`b849d69a`, review-clean with test round
`4be67b00`) reached its final disposition stage: CP2 DRIVE 3 on the fixed build.
Same arcturus hub, same ladders, same unforgiving R2A-14 bar — but now the
pipeline can measure contention, because the fix stops priority snapshots from
wiping the dispatch ledger and collapsing deep-bucket labels to bucket 1. This
record is that drive, run 2026-12-27 ~17:30–18:07 UTC after a rebuild-and-reswap
onto `4be67b00`. Full evidence — swap pids, raw ladder NDJSON
(`cp2drive3-filler/fill2/graded.ndjson`), capacity rows, drop logs, TTFB table,
the 18:07 UTC tick: `task-10-report.md` §11.

**Verdict: PRIMARY fails again — this is the third data point and triggers the
architecture-conversation per the debugging discipline, not a fourth guess. The
block does not proceed to final review.** But the failure mode changed
fundamentally: drives 1–2 were VOID (engagement unreachable — the fit never left
bucket 1, contention stayed 0, nothing could be graded). Drive 3 proves
engagement on every loaded engine (P-B2 cleared, contention active, multi-bucket
surfaces at every capture point) — the R2A-15 fix achieved its goal. What still
fails is prediction fidelity: the ±25% error bar is met by llama.cpp but missed
by ollama (−0.526, its 2-slot ceiling's slot-wait is not in the model) and vLLM
(+0.432 at c=8, contention extrapolated past the fit's "5+" bucket). The next
architecture-conversation is about the prediction model, not the ledger.

### Setup (evidence in the report)

Rebuilt 13 binaries + manifest at `4be67b00` (sourceFingerprint `92e36e6b3299…`),
`npm run build:modular-binaries`, clean tree. Old broker 33693 (the `e787a6b9`
drive-2 build) stopped via SIGTERM; `broker-err6` shows the orderly shutdown
(`shutdown complete` 10:30:47 MST, all ten workers, no survivors); the three
supervised engines exited with it. New broker 50434 up on the established FIFO
wiring, generation files `broker-out7`/`broker-err7`. Verified: exactly ONE
broker; llama-server / ollama / vllm all children of the NEW engine-manager
50438 (managed, not adopted); `/v1/models` ×4; `scheduler:get-status` over the
FIFO (estimates `{}` — fresh scheduler); `/v1/capacity` ×4. Recorder plist
`com.nvidia.pair.capacity-soak` repointed `broker-out6`→`broker-out7` (it had
been reading the dead broker's RPC file), reloaded, `plutil -lint` OK. LM Studio
preflighted not-loaded, never fired (rows UNKNOWN). llama.cpp's model slept
(idle 300 s) during the pre-run wait and ollama's was keep-alive-evicted; both
were re-warmed by the driver's warmup (disclosed; warmup excluded from all
metrics).

### The restated grading (R2A-14), applied

Unchanged from drive 2. PRIMARY per loaded engine, c≥4: predicted-vs-actual error
p50 within ±25%, zero unknown predictions, VOID without engagement evidence (at
grade time buckets ≥2 populated, ≥8 samples across ≥2 buckets [P-B2], contention
term active in midpoint pricing). SECONDARY: aggregate non-decreasing in
concurrency. UNKNOWN rows recorded, never guessed.

### Before → after, per engine (buckets + error p50 across all three drives)

`samplesPerBucket` at end of run — drive 1 (orig) → drive 2 (`e787a6b9`) →
drive 3 (`4be67b00`):

| engine | drive 1 | drive 2 | drive 3 | contention (drive 3) |
|---|---|---|---|---|
| llama.cpp | [26,0,0,0,0] | [55,0,0,0,0] | [24,19,0,23,0] | 0 → 0 → **0.169** |
| ollama | [30,0,0,0,0] | [90,0,0,0,0] | [24,30,0,24,12] | 0 → 0 → **0.062** |
| vLLM | [10,0,0,0,0] | [36,0,0,0,0] | [24,18,0,13,9] | 0 → 0 → **0.242** |

The headline: drives 1–2 put every sample in bucket 1 (contention 0 — the
snapshot ledger-wipe collapsed deep labels). Drive 3 populates buckets 2, 4, 5
and fits a non-zero contention term on every engine. The estimator surface is
measuring contention for the first time.

Predicted-vs-actual error ratio `(predicted−actual)/actual`, p50 (16 priced per
engine, out-of-sample c4+c8):

| engine | drive 1 p50 | drive 2 p50 | drive 3 p50 | drive 3 ±25% |
|---|---|---|---|---|
| llama.cpp | −0.308 | −0.285 | **−0.065** | PASS |
| ollama | −0.528 | −0.522 | **−0.526** | FAIL |
| vLLM | −0.361 | −0.365 | **+0.432** | FAIL |

### The two graded metrics, with verdicts

**PRIMARY — FAIL (third data point; architecture-conversation triggered).**
Engagement is proven on all three engines — no engine is VOID:

| engine | midpoint surface | samples | buckets ≥2 populated | contention (active?) | p50 | ±25% | verdict |
|---|---|---|---|---|---|---|---|
| llama.cpp | [24,19,0,13,0] | 56 | yes (2,4) | 0.167 ✓ | −0.065 | PASS | **PASS** |
| ollama | [24,26,0,16,8] | 74 | yes (2,4,5) | 0.058 ✓ | −0.526 | FAIL | FAIL |
| vLLM | [24,18,0,8,6] | 56 | yes (2,4,5) | 0.240 ✓ | +0.432 | FAIL | FAIL |

Zero unknown predictions on every engine. llama.cpp clears the bar (−0.065);
ollama (−0.526) and vLLM (+0.432) do not. The failure is no longer engagement —
it is prediction fidelity, and the two misses have opposite, diagnosable causes
(§11.6): ollama under-predicts because its 2-slot ceiling makes most c≥4 requests
wait (TTFB p50 1049 ms at c4, 2085 ms at c8) and the linear contention model has
no slot-wait term; vLLM over-predicts at c=8 because it never waits (32 slots,
TTFB 60 ms) but the contention fit — pooled over buckets whose "5+" samples sit at
x = c−1 = 4 — is extrapolated to x = 7, past the fitted range.

**SECONDARY — aggregate non-decreasing: vLLM PASS, llama.cpp marginal, ollama
FAIL.** Graded-pass aggregate tokens/s:

| engine | c1 | c2 | c4 | c8 | verdict |
|---|---|---|---|---|---|
| llama.cpp | 265 | 492 | 693 | 690 | 693→690 marginal (0.4%, 4-slot plateau) |
| ollama | 292 | 495 | 482 | 493 | c2→c4 dip (2-slot ceiling) |
| vLLM | 121 | 144 | 274 | 521 | non-decreasing ✓ |

llama.cpp's 693→690 is a 0.4 % drop at its 4-slot ceiling plateau (both c4 and
c8 capped ~690) — within run-to-run noise, but strictly decreasing; recorded, not
hidden. ollama's c2→c4 dip is its 2-slot ceiling (same as drive 2). vLLM's 32
slots never plateau in this range.

### New observation points (recorded honestly)

1. **samplesPerBucket per engine** — the headline above: `[N,0,0,0,0]` (drives
   1–2) → `[24,19,0,23,0]` / `[24,30,0,24,12]` / `[24,18,0,13,9]` (drive 3),
   contention active on every engine.
2. **Gap-check drops** — graded window: **14** (vllm 8, llamacpp 6), all P-B6
   "engine and PAIR disagree about in-flight requests"; +5 vllm in the ~48 s
   post-run finalize lag → ≈19 for the pass. Drive 2 had 83. The surviving
   ledger now agrees with engine-stated counts, so the gap check stops firing on
   deep samples. Per-bucket surviving counts are the end surfaces above; every
   engine reached P-B2, so none is UNKNOWN-with-evidence.
3. **Hourly estimates tick (18:07 UTC, first post-swap)** — populated:
   ```json
   {"capturedAt":"2026-12-27T18:07:01.193Z","estimates":{
     "llamacpp":{…:"samplesPerBucket":[24,19,0,23,0],"contention":0.1694,"usable":true…},
     "ollama":{…:"samplesPerBucket":[24,30,0,24,12],"contention":0.0625,"usable":true…},
     "vllm":{…:"samplesPerBucket":[24,18,0,13,9],"contention":0.2419,"usable":true…}}}
   ```
   `state.json` advanced to 18:07:01; the surfaces match the driver's status-end
   exactly (the cumulative surface persisted into the tick's freshness window).
   Drives 1–2's post-run ticks were bucket-1-only.
4. **Capacity rows under load** — 969 `/v1/capacity` samples (323/engine) across
   filler2+graded: `slotsFree` descends smoothly to its floor and holds (llama
   4→0, ollama 2→0, vLLM 32→20) with **zero oscillation transitions** — none of
   the ~2x/s spiking the old ledger-wipe would produce. `in_flight_pair` survives
   priority snapshots; the rows are trustworthy.

### Honesty ledger

1. llama.cpp's model slept (idle 300 s) during the pre-run wait; ollama's was
   keep-alive-evicted; both re-warmed by warmup (disclosed; warmup excluded).
   Solo rate varied 267–294 t/s (llama) across passes.
2. LM Studio never force-loaded (preflight not-loaded; rows UNKNOWN).
3. vLLM's filler1 over-prediction (+2.161) was a noisy two-bucket early-surface
   artifact; the graded pass (full-ladder filler2 surface) gave contention 0.240
   and +0.432 — still outside ±25 %, so the c=8 over-prediction is real, not just
   fit noise.
4. No prompt or response content appears in any record — counts, timings, ids
   only.
5. The capacity sampler, grader, and drop-counter are throwaway T9 tools, not
   shipped.
6. llama.cpp's SECONDARY 693→690 is a 0.4 % ceiling-plateau drop (strictly
   decreasing but within run noise) — reported, not hidden.
7. Five post-run drops (finalize lag, vLLM) are attributed to the graded pass.
8. The first chain launch (17:37) was killed by the 600 s background-timeout cap
   during its sleep; relaunched without an explicit timeout. No data lost.
9. No 429s in the graded pass (drive 2 had intermittent llama.cpp c=8 all-429).

### Disposition

Checkpoint 2 is not passed. The R2A-15 ledger fix did its job — engagement is
reachable and the estimator surface measures contention for the first time — but
the ±25 % prediction bar is missed by ollama and vLLM. This is the third data
point (drive 1 VOID, drive 2 VOID, drive 3 engaged-but-inaccurate), so per the
debugging discipline it triggers the architecture-conversation, not a fourth
guess. The conversation is about the prediction model: the linear single-
coefficient contention term has no slot-wait component (ollama's under-prediction
at its 2-slot ceiling) and is extrapolated past its fitted bucket range (vLLM's
over-prediction at c=8). Block two stays stopped pending that conversation.

## Checkpoint 2 re-run record (drive 4)

Task 14's R2A-16 admission-wait term and R2A-17 no-extrapolation clamped bucket
pricing (`90d1f3bf`) reached the acceptance stage: CP2 DRIVE 4, run 2026-12-27
~19:15–20:07 UTC after a rebuild-and-reswap onto `90d1f3bf`. Same arcturus hub,
same ladders, same R2A-14 bar — but the model changed on both failure axes
drive 3 exposed: waits are now priced (R2A-16) and contention is no longer
extrapolated past the fitted range (R2A-17). This record is that drive. Full
evidence — swap pids, the grader mirror and its fixture verification, the
surface reconstruction and its 42/42 gates, raw ladder NDJSON
(`cp2drive4-filler/fill2/graded.ndjson`), capacity rows, drop logs, per-row
traces, the 20:07 UTC tick: `task-10-report.md` §12.

**Verdict: PRIMARY fails on llama.cpp (+0.662) and ollama (+0.907); vLLM passes
(+0.006). Fourth data point — STOP; requester re-disposition required; no drive
5 exists until they rule.** The failure mode changed again, and this time it is
precisely localized: engagement is proven (the wait term fires on every overflow
row — ollama's error flipped sign from drive 3's −0.526 to +0.907) and the clamp
works (vLLM c8 went from +0.432 to −0.004 purely from the clamped multiplier).
What fails is R2A-16's wait-MAGNITUDE envelope under batched release: the model
prices every overflow request at k = I − F quanta, but the engine releases the
ladder's simultaneous burst in waves — wave 1 waits ZERO quanta and is priced
at k. The next architecture-conversation target is the wait envelope, not the
decode curve.

### Setup (evidence in the report)

Rebuilt 13 binaries + manifest at `90d1f3bf` (sourceFingerprint `075716d9cb9c…`),
`npm run build:modular-binaries`, exit 0, clean tree; backup
`cli-bin-pre-cp2drive4` taken before the build. Old broker 50434 (the
`4be67b00` drive-3 build) stopped via SIGTERM; `broker-err7` shows the orderly
shutdown (12:13:07 MST, all workers, no survivors). New broker 66486 up on the
established FIFO wiring; RPC-out kept at `broker-out7` (pre-swap contents backed
up to `broker-out7.pre-drive4`), stderr → `broker-err8`. Verified: exactly ONE
broker; 10/10 workers; `/v1/models` ×4 → 200; llama-server / ollama / vllm all
children of the NEW engine-manager 66490; `scheduler:get-status` over the FIFO.
Recorder plist needed no repoint (it reads `broker-out7`, which the new broker
keeps). LM Studio preflighted not-loaded, never fired (rows UNKNOWN). llama.cpp's
model slept (idle 300 s) during the ~40-min pre-run wait and ollama's may have
been keep-alive-evicted; both re-warmed by the driver's warmup (disclosed).

### The grader: mirror, reconstruction, validation (the top hazard)

The driver's embedded mirror grades the OLD linear model, so a stale grader
would have voided the drive. Before any grading: `mirror4.mjs` — an exact port
of `observations.go` @ `90d1f3bf` (`fitObservationEstimate`, `estimateSoloRate`,
`estimateContention`, `contentionMultiplier` with the R2A-17 clamp,
`predictedSecondsLocked` with the R2A-16 wait and staleness-last composition) —
was verified against the Go fixtures to 1e-9: **34/34 arms pass** (clamp 6.600
strictly below the linear 7.400; wave quanta 14.0/22.8/30.4/38.0/45.6; no-wait
boundaries 6.7/7.6; gate-off 6.0; spec formula 6.2; staleness 6.200/6.975/7.750/
unknown; both degradation arms). The status surface's `contention` field was
read only as the diagnostic slope, never as the price. The driver itself ran
unchanged for data collection; its old `predicted` column is ignored (disclosed);
grading is post-hoc.

The scheduler's surface was then reconstructed from the raw records, mirroring
`observation.go` (ledger claims at admission, releases at completion; per-record
window [commit, completion); overlap-integral bucketing; intake exclusions in
dropReason order; the non-reconstructible in-flight-disagreement exclusion taken
from the broker's own drop log — 48 drops, all one reason, matched one-to-one,
0 unmatched). Model A's admission-time claims reproduce the recorded surfaces
exactly for ollama and vLLM; for llama.cpp c8 wave 1 they mislabel 2 records per
pass (the true ledger did not count engine-queued wave-2 requests during wave 1's
decode windows — the claim timing for engine-queued requests is not derivable
from client records; disclosed as a mechanism gap). Labels were resolved against
the scheduler's OWN recorded surfaces: unique minimal moves only (4 record moves
across filler+graded; ambiguity = fatal), with the fitted slope as independent
confirmation (resolved llama slope 0.201685 vs recorded 0.201694 — 4.5e-5 rel;
model A's disagreed by 3.25e-3). **42/42 status gates passed**: counts exact,
soloRate within 1.3e-4 rel (client/proxy clock asymmetry), lastSeen ≤1 ms.
Grading convention: dispatch-time surfaces (the live model's own timing),
I = c−1, freeSlots = capacity at rest {4, 2, 32} — live ranking under sustained
load states fewer free slots, making k larger, so the deployed model is MORE
conservative than the price graded here (disclosed).

### The restated grading (R2A-14), applied

Unchanged from drives 2–3. PRIMARY per loaded engine, c≥4: predicted-vs-actual
error p50 within ±25%, zero unknown predictions, VOID without engagement
evidence. SECONDARY: aggregate non-decreasing in concurrency. UNKNOWN rows
recorded, never guessed. New this drive (the named empirical question): per-level
(c4 vs c8) p50 and per-request sign distribution per engine — the deep-row
envelope, answered with numbers below.

### Before → after, per engine (buckets + error p50 across all four drives)

`samplesPerBucket` at end of run — drive 1 (orig) → drive 2 (`e787a6b9`) →
drive 3 (`4be67b00`) → drive 4 (`90d1f3bf`):

| engine | drive 1 | drive 2 | drive 3 | drive 4 | contention (drive 4) |
|---|---|---|---|---|---|
| llama.cpp | [26,0,0,0,0] | [55,0,0,0,0] | [24,19,0,23,0] | [26,16,0,18,0] | 0 → 0 → 0.169 → **0.161** |
| ollama | [30,0,0,0,0] | [90,0,0,0,0] | [24,30,0,24,12] | [24,30,0,24,12] | 0 → 0 → 0.062 → **0.063** |
| vLLM | [10,0,0,0,0] | [36,0,0,0,0] | [24,18,0,13,9] | [24,18,0,14,8] | 0 → 0 → 0.242 → **0.243** |

Predicted-vs-actual error ratio `(predicted−actual)/actual`, p50 (16 priced per
engine, out-of-sample c4+c8):

| engine | drive 1 p50 | drive 2 p50 | drive 3 p50 | drive 4 p50 | drive 4 ±25% |
|---|---|---|---|---|---|
| llama.cpp | −0.308 | −0.285 | −0.065 | **+0.662** | FAIL |
| ollama | −0.528 | −0.522 | −0.526 | **+0.907** | FAIL |
| vLLM | −0.361 | −0.365 | +0.432 | **+0.006** | PASS |

Convention note (disclosed): drives 1–3 graded the old linear model at the
driver's frozen-midpoint fit; drive 4 grades the new model at dispatch-time
surfaces (the live scheduler's own timing). The p50 comparison crosses that
convention change; the per-level table below is the cleaner read.

### The two graded metrics, with verdicts

**PRIMARY — FAIL on llama.cpp and ollama (fourth data point; STOP).** Engagement
is proven on every engine — no engine is VOID, zero unknowns anywhere:

| engine | c4 p50 | c4 signs | c8 p50 | c8 signs | combined p50 | unknowns | verdict |
|---|---|---|---|---|---|---|---|
| llama.cpp | −0.74% | 0+/8− | +298.68% | 8+/0− | **+66.18%** | 0 | **FAIL** |
| ollama | +3.18% | 6+/2− | +205.92% | 8+/0− | **+90.72%** | 0 | **FAIL** |
| vLLM | +0.86% | 8+/0− | −0.38% | 0+/8− | **+0.58%** | 0 | **PASS** |

Per-row ranges — the deep-row envelope, answered: where the wait does not fire
(llama c4 k=0; vLLM both levels k=0) errors stay tight (−1.96% to +1.02%).
Where it fires, the error is BIMODAL BY WAVE POSITION, not smooth in c: llama c8
wave 1 (waited 0) +299%, wave 2 (waited ~1τ) +66 to +95%; ollama c8's four waves
(waited 0/1/2/3τ) +513/+206/+104/+53% against one flat 5τ price; ollama c4's six
waited rows land within ±3.2% (the ×2 price is right for them) while its two
immediate-slot rows land at +90.9%. The envelope spans 0 to +513% within a single
level.

Engagement proofs, all three required: (1) per-row wait traces — k=1 on every
ollama c4 row, k=5 on every ollama c8 row, k=3 on every llama c8 row, wait=true
on all of them, k=0 exactly where capacity covers the load (llama c4, vLLM);
(2) sign flip vs drive 3 — ollama −0.526 → +0.907, llama −0.065 → +0.662 (the
wait term moved prices the predicted direction and crossed zero); (3) clamp
effect vs drive-3 prices — vLLM c8 5.63 s (linear, divisor 2.693) → 3.88 s
(clamped multiplier 1.8432), error +43.2% → −0.38%, with no wait term involved.

**SECONDARY — aggregate non-decreasing: vLLM PASS, ollama marginal, llama.cpp
DIP.** Graded-pass aggregate tokens/s:

| engine | c1 | c2 | c4 | c8 | verdict |
|---|---|---|---|---|---|
| llama.cpp | 264.2 | 403.0 | 699.9 | 590.2 | c8 dip (−15.7%) |
| ollama | 293.0 | 492.9 | 489.8 | 493.5 | c4 marginal dip (−0.6%) |
| vLLM | 122.2 | 144.9 | 279.1 | 525.7 | non-decreasing ✓ |

llama's c8 dip is worse than drive 3's 0.4% plateau: wave-2 walls ran 2.96–3.47 s
this drive (drive 3: ~2.97 s) — engine-side wave-scheduling variance at the
4-slot ceiling, reported not hidden. ollama's −0.6% c4 dip is its 2-slot ceiling
(drive 3: −2.6%, same shape).

### Diagnosis: the wave-release envelope (for re-disposition)

R2A-16 prices every overflow request at k = I − F quanta of its own execution.
Under batched release the engine releases the burst in waves of F: wave w waits
(w−1)·τ — wave 1 waits zero but is priced at k·τ; the last wave waits
(waves−1)·τ < k·τ. This is exactly the risk task-14 §3.1 disclosed ("outside a
±25% wall bar on fully synchronized drains"); drive 4 confirms it and quantifies
it (priced wait exceeds actual by up to 5τ; per-row error spans 0 to +513%
within one level). The decode-side model is NOT the failure: the clamped
interpolation tracks the deep buckets wherever the wait does not fire (vLLM
±1%, llama c4 −0.74%, ollama's waited rows within ±3.2%). Candidate directions
for the requester's ruling (NOT decisions): a position/wave-aware wait (a
queue-depth term instead of I−F), a cap on k (e.g. min(k, waves−1)), or
measuring the wait as a TTFB-side observation quantity instead of deriving it
from I−F.

### New observation points (recorded honestly)

1. **Per-level p50 + sign distribution** — the named empirical question, above:
   the deep-row envelope is bimodal by wave position wherever the wait fires,
   tight wherever it does not.
2. **Gap-check drops** — filler1 16 (llama 8, vllm 8), filler2 14 (vllm 9,
   llama 5), graded 18 (llama 9, vllm 9), post-run 0; total 48, every one
   "engine and PAIR disagree about in-flight requests"; ollama zero in every
   window (it states no in-flight counter). Drive 3 had 47 — same rate, same
   reason.
3. **Hourly estimates tick (20:07 UTC)** — the deployed scheduler holds the
   multi-bucket surfaces inside the freshness window, matching the driver's
   status-end exactly: llama [26,16,0,18,0] cont 0.1611, ollama [24,30,0,24,12]
   cont 0.0634, vLLM [24,18,0,14,8] cont 0.2429, all usable. The 19:07 tick was
   `{}` — expected (new broker started 19:13; drive-3 keys past the 1 h idle
   TTL).
4. **Capacity rows under load** — 996 samples (332/engine): llama free 0–4 mean
   3.37, 0 oscillation transitions; ollama 0–2 mean 1.66, 1 transient; vLLM
   16–32 mean 29.65, 0 transitions. The ledger survives priority snapshots on
   this build (R2A-15 holds).

### Honesty ledger

1. The grader was rebuilt and fixture-verified BEFORE grading (34/34 arms to
   1e-9); the driver's old-linear `predicted` column ignored and disclosed.
2. The reconstruction required 4 surface-forced label moves (llama c8 wave 1,
   filler+graded seq 31,32): unique, minimal, contention-confirmed (4.5e-5
   rel); the true claim timing for engine-queued requests is not derived —
   disclosed as a mechanism gap, bounded by 42/42 gates.
3. freeSlots = capacity at rest {4,2,32}; live ranking states fewer free slots
   under load → k larger → the deployed model would over-predict MORE than
   graded here. Disclosed.
4. Grading uses dispatch-time surfaces (live convention), not the driver's
   frozen-midpoint fit (drives 1–3 convention) — the four-drive p50 comparison
   crosses that change.
5. llama solo varied 297.6 → 245.8 → 266.8 across passes; the c8 aggregate dip
   (−15.7%) traces to wave-2 walls 2.96–3.47 s this run — engine-side variance,
   reported not hidden. One graded row (seq 36) finished ~500 ms early; noted,
   not excluded.
6. LM Studio never force-loaded (preflight not-loaded; rows UNKNOWN).
7. No prompt or response content appears in any record — counts, timings, ids
   only.
8. The capacity sampler, grader, mirror, and drop-counter are throwaway T9
   tools, not shipped.
9. The first full grading run was truncated by a pipe (`head`) before writing
   its outputs; re-ran clean (exit 0). Grading is deterministic off the NDJSON
   files; no data lost.

### Disposition

Checkpoint 2 is not passed. R2A-16/17 moved both failure axes drive 3 exposed —
the wait term fires on every overflow row (ollama's sign flipped from −0.526 to
+0.907) and the clamp removed vLLM's entire over-prediction (+0.432 → −0.004,
vLLM now passes at +0.006) — but the wait's magnitude envelope is wrong under
batched release: pricing every overflow request at k = I − F quanta over-charges
wave-1 requests (which wait zero) by up to +513%, failing llama.cpp (+0.662) and
ollama (+0.907) against the ±25% bar. This is the fourth data point (drive 1
VOID, drive 2 VOID, drive 3 engaged-but-inaccurate, drive 4 engaged-and-clamped-
but-wait-envelope-wrong), so per the debugging discipline: STOP. The requester's
re-disposition is required before any further drive; the conversation target is
now precise — the wait envelope, not the decode curve. Block two stays stopped.

## Checkpoint 2 re-run record (drive 5)

Dated 2026-12-27, build `5b02c132` (task 15/16: R2A-20 expected-joiner wait
shape + mean-error oracle + non-positive-freeSlots guard). Full evidence, per-row
traces, and the gate ledger are in the task-10 report §13; this record is the
append-only summary the plan carries.

### Setup (evidence in the report §13.2)

Rebuilt at `5b02c132` (fingerprint `b178d86c…`, 13 binaries); `cli-bin` backed up
to `cli-bin-pre-cp2drive5` and `broker-out7` to `broker-out7.pre-drive5` before the
swap. Orderly shutdown of the old broker, one new broker (6510) + 10/10 workers,
engines children of the new engine-manager, 4/4 facades 200, scheduler answers the
FIFO. Passes: filler1 (engagement proof), then filler2 + graded back-to-back with
the extended capacity sampler, aligned to the 23:07 UTC hourly tick. filler2's
llama c8 took 8× 429 (filler pass only; excluded from surfaces; the 42/42 gates
confirm).

### The grader mirror (commit + arm count)

`mirror5.mjs` is an exact port of `predictedSecondsLocked` +
`expectedJoinerWaitFactor` @ `5b02c132`: expected-joiner factor
`1 + mean(⌈p/F⌉−1)` for p=1..I+1, task-16 guard `F<1 → 1` INSIDE the factor, R2A-17
clamp unchanged, staleness last. Validated against the estimator's own fixture
arms at this commit — **645 arms PASS (exit 0)**: unit pins (re-pinned wave arms,
boundary, unstated, no-double-count, F=0/F=−1→7.600, clamp arms, gate-off, spec,
staleness), the drive-4 replay oracle (read-back slopes ±5e-4, recorded spreads
<1e-3, combined gates, exec fidelity 1e-9, STOP pins, infeasibility windows), and a
544-state envelope sweep (F∈{0,−1,1..32}×I∈1..16) + the F=1,I=2 equality pin. The
Go suite is green at `5b02c132` (`go test ./...` nvpair-job-scheduler ok 0.268s).
The driver's embedded old-linear `predicted` column is ignored and that ignore is
disclosed.

### The method upgrade: per-request ranking state (no rest capacity)

Drive 4's named defect was rest-capacity pricing (F = the engine's free slots at
rest). Drive 5 prices every graded row at ITS ranking state:

- Surface = records with completion < the row's dispatch time (the live scheduler
  can only have seen completions before dispatch).
- **I = c−1** — the ladder's peers-in-flight convention, the estimator's own
  documented basis (observations.go cites checkpoint2.mjs "expected_concurrency =
  level − 1, the peers in flight") and the R2A-20 replay oracle's convention.
- **F = the nearest-prior 500 ms capacity-sampler row's `slotsFree`** (facade view:
  engine pool − engine inUse − this proxy's in-flight ledger, floored at 0). Task-16
  guard mirrored: F < 1 reads as no statement (factor 1). No rest-capacity constant
  enters the price. 0 rows priced F-unstated (the sampler spans both passes).
- Sampler extension: llama busy via `/slots?model` (wake-safe `/models` gate
  first), vllm running via `/metrics`, ollama null (no declaration surface, by
  design). Disclosed mechanism gaps: the deployed `InFlightEngine` path differs
  from I=c−1 (ollama states nothing → the live ranking path never waits on ollama);
  the facade-vs-ranking freeSlots composition asymmetry; and the 500 ms sampler can
  catch pre-admission (F=full), post-admission (F=0), or admission-lag states at
  dispatch — the shape's trigger is hostage to this.

### Before → after, across all five drives (per engine: mean AND p50 per level)

Error = (predicted − actual)/actual. Drives 1–2 are VOID (no engagement surface;
raw records deleted — per-level unrecoverable, only the combined p50 as recorded,
in fractions). Drive 3 = old-linear @ frozen-midpoint. Drive 4 = R2A-16 wait @
rest-capacity F. Drive 5 = R2A-20 expected-joiner @ per-request state. The
comparison crosses the convention change (disclosed in the drive-4 record); the
per-level table is the cleaner read.

llama.cpp:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.308 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.285 |
| 3 | −7.19% | −6.50% | +1.43% | +36.10% | −2.88% | −6.50% |
| 4 | −1.30% | −0.74% | +186.17% | +298.68% | +92.44% | +66.18% |
| **5** | **+18.45%** | **+44.71%** | **+221.69%** | **+235.23%** | **+120.07%** | **+104.18%** |

ollama:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.528 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.522 |
| 3 | −43.01% | −52.60% | −40.96% | −43.40% | −41.99% | −52.60% |
| 4 | +23.44% | +3.18% | +218.89% | +205.92% | +121.16% | +90.72% |
| **5** | **−8.91%** | **−16.80%** | **−40.66%** | **−43.03%** | **−24.79%** | **−43.03%** |

vLLM:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.361 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.365 |
| 3 | −3.25% | −1.90% | +43.20% | +43.20% | +19.97% | +43.20% |
| 4 | +0.78% | +0.86% | −0.38% | −0.38% | +0.20% | +0.58% |
| **5** | **−3.37%** | **−2.90%** | **−6.33%** | **−6.33%** | **−4.85%** | **−3.93%** |

### The graded metrics, with verdicts (R2A-20)

**PRIMARY — per-engine combined c≥4 MEAN within ±25%, zero unknowns:**

| engine | combined mean | combined p50 | unknowns | verdict |
|---|---|---|---|---|
| llama.cpp | +120.07% | +104.18% | 0 | **FAIL** |
| ollama | −24.79% | −43.03% | 0 | **PASS** (0.21 pp margin — fragile) |
| vLLM | −4.85% | −3.93% | 0 | **PASS** |

**Per-level escalation check (stated either way):** TWO per-level means fall
outside ±25% and are recorded for the requester — **llama c8 (+221.69%)** and
**ollama c8 (−40.66%)**. llama c4 (+18.45%) and both vLLM levels (−3.37%, −6.33%)
are within.

**Gate-scope ratification status (disclosed):** R2A-20's letter says "per engine
per level at c≥4"; the shipped oracle and the drive-5 instruction grade the
per-engine COMBINED mean; per-level means are recorded and any per-level mean
outside ±25% is an escalation. This is a disclosed deviation, PENDING requester
ratification at this record.

**Engagement (the required proofs):** the wait factor fires on 16/48 rows (llama
c4 wave-1 ×1.5 at F=2, llama c8 ×4.5 at F=1, ollama c4 wave-1 ×1.5 at F=2); the
task-16 guard suppresses it on 16 rows (llama c4 wave-2, ollama c4 wave-2, and all
eight ollama c8 rows — F=0 at dispatch); vLLM never triggers (F=24–30 >> I) with
the clamp active (multiplier 1.7349–1.83). **The task's expected ollama-c8 ~2.5×
engagement did NOT fire**: at every c8 dispatch the reconstructed F=0 (facade
ledger full) → guard → factor 1. Recorded honestly, not hidden. P-B2 is populated
(contention slopes 0.1715/0.0723/0.2488, all usable); the 23:07 UTC tick captured
the fresh drive-5 surfaces (multi-bucket, usable, all three engines).

**SECONDARY (aggregate non-decreasing):** llama 256.3/424.9/582.1/631.3 (no c8 dip
this run); ollama 287.3/483.0/470.3/492.5 (DIP at c4); vLLM 120.0/140.0/267.9/
492.8 (pass).

### Diagnosis: the freeSlots the shape needs is not the engine's queue depth

The expected-joiner shape, priced at the corrected per-request state, STILL does
not track the actual wait under batched release, because the facade freeSlots —
the F the shape needs — is not the engine's queue depth. (1) Under the deepest
load (ollama c8) the proxy's dispatch ledger collapses F to 0 → the guard reads
F<1 as "no statement" → the wait is suppressed exactly when most needed → deep
rows underpriced (−40.66%). (2) Where F reads a transient mid value (llama c8 F=1,
admission lag: engine eif=0 but proxy ledger 3), the shape charges ×4.5 for a
queue depth the engine never imposed (llama ran 8 on 4 slots in ~2 waves, max
+1.7 s) → overcharge (+221.69%). (3) ollama's combined "pass" (−24.79%, 0.21 pp)
is fragile: c4 wave-1 overcharge cancels c8 undercharge. Root: no single
wire-observable equals "the wait a joining request will actually experience" —
facade F, engine eif, and actual queue depth are three different things, and the
shape's accuracy is hostage to which one the 500 ms sampler catches at dispatch.
Drive 4's diagnosis was real, but R2A-20's fix moves the error (underfires at
F=0, overfires at transient F) rather than resolving it.

### Honesty ledger

1. Mirror validated BEFORE grading: 645 arms @ `5b02c132`, exit 0; Go suite green;
   the driver's old-linear `predicted` column ignored and disclosed.
2. Grader unit bug: the first run compared percent against the 0.25 fraction and
   re-multiplied prints by 100 (an impossible +1845% aggregate against ±350% row
   bounds); caught by sanity-check before any verdict, fixed; per-row errPct was
   always correct.
3. matchDrops latent bug (inherited from the drive-4 grader: `usedR.has(p.d)`,
   always false) fixed before any drive-5 grading; drive-4 unaffected (its gates
   verified exact counts; completions were spread).
4. I = c−1 convention: the deployed engine-declaration path differs per engine
   (ollama states nothing → the live model never waits on ollama); the grading
   convention is the estimator's documented basis + the replay-oracle convention;
   the mechanism gap is disclosed.
5. F = facade-view slotsFree at dispatch (proxy ledger subtracted); the live
   ranking path reads total−inUse WITHOUT the proxy subtraction; the 500 ms sampler
   can catch pre-admission, post-admission, or admission-lag states. Disclosed.
6. The task's expected ollama-c8 ~2.5× engagement did NOT fire (reconstructed F=0
   → guard). Recorded honestly.
7. 6 forced label resolutions (llama wave-1, filler+graded seq 30/31/32): unique,
   minimal, contention-confirmed; the true claim timing for engine-queued requests
   is not derived — mechanism gap, bounded by 42/42 gates.
8. filler2's llama c8 took 8× 429 (filler pass only; excluded from surfaces; the
   42/42 gates confirm).
9. Drops: 43, all P-B6, matched one-to-one (0 unmatched); broker-log drop timing
   straddles the driver's pass boundary (per-pass split approximate).
10. LM Studio never force-loaded (preflight not-loaded; UNKNOWN rows).
11. No prompt or response content in any record — counts, timings, ids only.
12. Throwaway T9 tools (mirror5, fixture-check5, capacity-sampler5, grade5,
    dropcount, capacity-analyze, drive5-chain) — not shipped.
13. ollama's combined pass (−24.79%) is within 0.21 pp of the bar — fragile,
    cancellation-driven; recorded with the per-level spread, not as a clean pass.

### Disposition

Checkpoint 2 is NOT passed. The expected-joiner wait shape (R2A-20), priced at the
corrected per-request ranking state, passes vLLM (−4.85%) and ollama (−24.79%,
0.21 pp — fragile, cancellation-driven) but FAILS llama.cpp (+120.07%), with a
per-level escalation on ollama c8 (−40.66%). The method upgrade did its job: it
exposed that the facade freeSlots the shape needs is not the engine's queue depth
— it collapses to 0 under the deepest load (the guard suppresses the wait) and
reads admission-lag transients elsewhere (×4.5 overcharge). This is the fifth data
point (drive 1 VOID, drive 2 VOID, drive 3 engaged-but-inaccurate, drive 4
wait-envelope-wrong, drive 5 expected-joiner-still-mispriced-under-batched-
release), so per the debugging discipline: STOP. The requester's re-disposition is
required before any further drive. Block two stays stopped.

---

## Checkpoint 2 re-run record (drive 6)

Dated 2026-12-27/28, build `ca0776ab` (task 17/18: queue-truth wire; the admission
wait prices from DEPLOYED proxy queue state). Full evidence, per-row traces, and
the gate ledger are in the task-10 report §14; this record is the append-only
summary the plan carries.

### Setup (evidence in the report §14.2)

The drive-5 broker (6510) was dead at drive start (machine up three days, no
reboot; all engines down). Rebuilt at `ca0776ab` (fingerprint `2ed2f45d6d00…`,
13 binaries); `cli-bin` backed up to `cli-bin-pre-cp2drive6` (14 files) and
`broker-out7` to `broker-out7.pre-drive6` before the swap. New broker (95695,
wrapper 95692) via the `tail -f -n +1 broker-in |` bridge, cwd `desktop/cli-bin`,
stdout → broker-out7, stderr → broker-err10 (new drop-log generation). Verified:
exactly ONE broker, 10/10 workers, engines children of the NEW engine-manager
(llama 95706 + model server 96524, ollama 95707 + its runner 98176, vllm 95775
max-num-seqs 32), 4/4 facades 200, scheduler answers the FIFO. Capacity surfaces:
llamacpp `slotsTotal 4` ENGINE-STATED (after model load + sweep catch-up), vllm
`32` operator-declared, ollama ceiling STRUCTURALLY NIL (wire gap below). Passes:
filler1 (engagement proof) 05:57:59–05:59:24 UTC, then filler2 + graded
back-to-back 06:03:45–06:05:07 / 06:05:07–06:06:26 UTC, aligned so the hourly
soak tick catches fresh samples; BOTH samplers live across passes (capacity-
sampler5 + the new 500 ms queue-sampler6 over `scheduler:get-status`). The
06:07:04 UTC tick captured fresh USABLE surfaces for all three engines, matching
the grader's reconstruction exactly (llamacpp [24,15,0,17,0] solo 269.67,
ollama [24,30,0,24,12] solo 305.28, vllm [24,18,0,12,7] solo 120.04).

### The grader mirror (commit + arm count)

`mirror6.mjs` is an exact port of `predictedSecondsLocked` +
`expectedJoinerWaitFactor` @ `ca0776ab`: the `freeSlots` param is GONE, the wait
reads a queue statement (`{inFlightPair, ceiling}`), the divisor is the TOTAL-slot
ceiling, `q = max(0, InFlightPair − Ceiling)`, `factor = 1 + mean(⌈p/Ceiling⌉−1)`
over the N = q+1 joiners, nil/below-one ceiling = no statement (guard INSIDE the
factor), staleness composes last. Validated against the estimator's own fixture
arms at this commit — **1,822 arms PASS (exit 0; re-run this session)**: unit pins
(wave quanta 9.3333/11.400/13.680/15.200/17.3714, boundary 6.700 ×2,
unstated/statedZero/stale 7.600, no-double-count 26.600, non-positive-ceiling +
factor guards, degradation ×4, gated ×6, spec 6.200 + staleness, gentle clamp ×8),
the drive-4 replay oracle (read-back slopes 0.1611/0.0634/0.2429, per-level means,
combined pins 0.01978/−0.07594/0.00227, exec fidelity, llama c4 byte-identical,
vllm never-fires), the drive-5 replay columns (anchors 1.518/1.031/3.938625;
A/B/C: llama 2.4168/0.1389/−0.0889, ollama −0.4788/0.3029/+0.1912, vllm 0/0/0),
and the envelope sweep (nil/0/−1 × I 0..48 = 147 invariants; C 1..32 × I 0..48 =
1,536; the 8 exact rationals incl. **f(8,2) = 16/7 — the ollama-c8 proof arm**
and f(3,2) = 1, the q=1 watch boundary). The Go suite is green at `ca0776ab`.
The driver's embedded old-linear `predicted` column is ignored and that ignore is
disclosed.

### The method: per-request QUEUE-STATE pricing

Every graded row is priced at the `inFlightPair`/`ceiling` of the nearest
queueStates sample AT-OR-BEFORE its ranking (dispatch) time — the 500 ms
queue-sampler6's rows, correlated by request id over the broker FIFO. The
scheduler's queue store holds stated rows for `queueStateFreshness` = 15 s
(P-B11), so a sub-second-old sample IS the store row the scheduler read at
ranking time. Queue depth is NEVER reconstructed from walls. `freeSlots` is gone
from the pricing path (mirror6 signature; fixture-pinned) — drive-5's F=0-collapse
and F=1-misfire mechanisms no longer exist in code. `expectedConcurrency` (c−1)
drives ONLY the decode contention curve (R2A-10 untouched); the wait reads the
queue statement alone. `promptEst` = engine-stated promptTokens, `cacheEst` = 0,
`outputEst` = 256. Error = (predicted − actual)/actual; actual = wallMs/1000.
Data quality: 0 rows priced without a preceding statement; sample gaps 253–934 ms
— ZERO notes at the surface's declared 1000 ms interval; 32/36 rows exceed the
sampler's 500 ms poll interval, explained by the sampler's own RPC round-trip (row
ts = request-write time; data = response time) — no missed-poll evidence (0 rpc
failures; seq monotone across polls; 'empty' markers only between bursts).
`waitEmaMs` is recorded for the engagement diagnostic ONLY and never prices
(R2A-24: one canonical source, the formula).

### Before → after, across all six drives (per engine: mean AND p50 per level)

Error = (predicted − actual)/actual. Drives 1–2 are VOID (no engagement surface;
raw records deleted — per-level unrecoverable, only the combined p50 as recorded,
in fractions). Drive 3 = old-linear @ frozen-midpoint. Drive 4 = R2A-16 wait @
rest-capacity F. Drive 5 = R2A-20 expected-joiner @ per-request occupancy state.
Drive 6 = R2A-23 expected-joiner @ per-request DEPLOYED QUEUE STATE.

llama.cpp:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.308 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.285 |
| 3 | −7.19% | −6.50% | +1.43% | +36.10% | −2.88% | −6.50% |
| 4 | −1.30% | −0.74% | +186.17% | +298.68% | +92.44% | +66.18% |
| 5 | +18.45% | +44.71% | +221.69% | +235.23% | +120.07% | +104.18% |
| **6** | **−15.14% (n=4)** | **−2.77%** | **UNGRADEABLE (8× 429 pre-dispatch)** | **—** | **−15.14% (n=4)** | **−2.77%** |

ollama:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.528 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.522 |
| 3 | −43.01% | −52.60% | −40.96% | −43.40% | −41.99% | −52.60% |
| 4 | +23.44% | +3.18% | +218.89% | +205.92% | +121.16% | +90.72% |
| 5 | −8.91% | −16.80% | −40.66% | −43.03% | −24.79% | −43.03% |
| **6** | **−34.41%** | **−46.32%** | **−45.19%** | **−47.41%** | **−39.80%** | **−47.03%** |

vLLM:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.361 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.365 |
| 3 | −3.25% | −1.90% | +43.20% | +43.20% | +19.97% | +43.20% |
| 4 | +0.78% | +0.86% | −0.38% | −0.38% | +0.20% | +0.58% |
| 5 | −3.37% | −2.90% | −6.33% | −6.33% | −4.85% | −3.93% |
| **6** | **−0.27%** | **−0.11%** | **−0.27%** | **−0.27%** | **−0.27%** | **−0.27%** |

### The graded metrics, with verdicts (R2A-20)

**PRIMARY — per-engine combined c≥4 MEAN within ±25%, zero unknowns:**

| engine | combined mean | combined p50 | unknowns | verdict |
|---|---|---|---|---|
| llama.cpp | −15.14% (n=4) | −2.77% | 0 | **UNGRADEABLE at c8** — all 8 c8 requests answered 429 pre-dispatch; the n=4 is c4 wave-1 only, survivor-biased; the gate's quantity (c4+c8) was not faithfully measured |
| ollama | −39.80% | −47.03% | 0 | **FAIL** |
| vLLM | −0.27% | −0.27% | 0 | **PASS** |

**Per-level escalation check (stated either way):** TWO per-level means fall
outside ±25% and are recorded for the requester — **ollama c4 (−34.41%)** and
**ollama c8 (−45.19%)**. llama c4 (−15.14%, n=4) and both vLLM levels (−0.27%)
are within. llama c8 has no level mean (no rows — the level produced no
dispatchable requests).

**Gate-scope ratification facts (both carried, per the drive instruction):**
(1) R2A-20's letter says "per engine per level at c≥4"; the shipped oracle
(`drive4_replay_test.go`/`observations_test.go`) and the drive instructions grade
the per-engine COMBINED mean — a disclosed deviation, PENDING requester
ratification at this record. (2) Per-level means are recorded (mean AND p50 per
level, printed above); ANY per-level mean outside ±25% is printed as an
ESCALATION line — stated either way, transparency, not a pass, not a hide.

**Attribution correction (verified before carrying):** the task text's
"+221.69 ollama c8" is a MISLABEL — +221.69% is drive-5 LIVE **llama.cpp** c8
(the F=1 misfire); drive-5 live ollama c8 was −40.66% (the F=0 collapse). The
verified fixture facts: drive-4 occupancy ollama c8 +32.9% re-derives to
**+21.55%** under queue truth (`drive4_replay_test.go:317-318`); drive-5 replay
column C (new shape @ queue truth): llama c8 **−8.89%** (ceiling 4), ollama c8
**+19.12%** (ceiling 2), vllm 0 (`drive5_replay_test.go:120-134`). The mislabeled
pairing is flagged, not propagated.

### Engagement: the factor could not fire — the mechanisms are mutually exclusive

The requirement: the expected-joiner factor must fire FROM QUEUE TRUTH with
observable values; ollama c8 should apply the ~16/7 ≈ 2.29 class factor (q=6,
C=2); drive-5's F=0-collapses-to-1 case must be visibly impossible; per-row
factors cited from queueStates rows + decision traces at commit time.

**Result: the factor fired on 0 of 36 priced rows.** Per-row citations (IFL,
ceiling, q, factor, trigger, wait, EMA) are in `grade6-final.txt`; the scheduler
logs only priority ordering, so the decision trace is the grader-side mirror6
reconstruction (disclosed). The structural finding, with code citations:

- **Mechanism 1 — admission control caps the ledger at the ceiling.**
  `awaitSlotFor` (proxy.go:1947-1978) DROPS a request's own claim during the
  admission wait and retakes it after ("counting a request's own reservation
  would deadlock a ceiling-1 owner against itself"). Waiting requests are
  invisible to the ledger, so `inFlightPair ≤ Ceiling` structurally → q = 0 →
  factor 1 on every stated-ceiling engine. The real wait exists and is measured:
  llamacpp filler1-c8 carried `waitEmaMs 1501 ms` (seq 34) with walls to 3458 ms
  vs c4 max 1741 ms — invisible to the priced input.
- **Mechanism 2 — backpressure rejects deep-queue requests before they queue.**
  The engine-stated `SlotsTotal` is DOUBLE-DUTY: it feeds both the queue ceiling
  and `nodeKnownFull` (proxy.go), which answers 429 BEFORE attempt 1 when a
  fresh record states `SlotsInUse ≥ SlotsTotal`. This drive it rejected every
  deep-queue request in the graded pass — llamacpp c4 wave-2 ×4 (23:05:25.028)
  and c8 ×8 (23:05:25.540) — plus fill2-c8 ×8 (23:04:06.440-442): 20 rejections,
  all via the single-owner path (ZERO saturated-frame emissions in the log).
  Requests rejected pre-dispatch never join the queue — the very surface the
  wait prices is destroyed by the ceiling that enables it. filler1's identical
  levels passed (a timing race in capacity-record freshness at burst arrival —
  not fully derived, disclosed).
- **Mechanism 3 — the ollama ceiling is structurally nil on the live wire.**
  The engine-manager's ollama reader states no engine-level counters
  (`enginestate_ollama.go:86-88, 352-354`: "InFlightEngine and every engine-
  level counter stay nil … a figure the engine did not state would be PAIR's
  number, not the engine's"); `freshSlotCeiling` reads engine-level SlotsTotal
  ONLY; the scheduler's `applyQueueStateAt` stores what the proxy states and
  never backfills. So the task's 16/7 expectation is UNREACHABLE live at
  `ca0776ab`. The ledger premise was CONFIRMED, though: filler1-c8 reached
  `inFlightPair 8` (05:58:39.258, seq 39) — with no ceiling there is no
  admission control, so the ledger shows the full burst; f(8,2) = 16/7 ≈ 2.29
  is pinned in the fixture arms. Only the ceiling statement is missing. Ollama's
  real waits are engine-internal (np=2 → four waves: walls 1.028/2.056/3.079/
  4.102 s in the graded c8) — invisible to BOTH the formula (ceiling nil →
  guard) and the EMA (null on every ollama row: the proxy never admission-waited,
  stage-1 path).
- **Mutually exclusive:** stated ceiling ⇒ (admission cap ⇒ q=0) + (backpressure
  ⇒ 429 pre-queue); nil ceiling ⇒ ledger visible ⇒ guard ⇒ factor 1. On this
  topology the factor CANNOT fire on any engine. The 16/7 arm is reachable only
  if a ceiling is stated AND admission control does not cap or reject — neither
  holds in the deployed code. This is recorded, not tuned away; the reader was
  not fixed in this drive (out of scope).
- **Drive-5's F=0-collapses-to-1 case is visibly impossible IN CODE** —
  `freeSlots` is gone from the pricing path (mirror6 signature; fixture-pinned).
  The OUTCOME (no wait priced on the deepest load) persists on ollama via the
  nil-ceiling guard and on llamacpp via 429 + admission cap — new root causes,
  disclosed, not hidden.
- vLLM: ceiling 32 stated on 16/16 rows, IFL 1–4 << 32 → q=0 → factor 1 —
  correct (no queue exists); the R2A-17 clamp is active (multipliers 1.7082 /
  1.8040). The q=1 shallow-queue watch is NAMED but UNEXERCISED this drive (no
  q=1 rows occurred: llamacpp q=0, ollama q no-statement, vllm q=0). The
  EMA-vs-formula disagreement is recorded, not reconciled: llamacpp filler1 EMA
  1501 ms vs formula 0; ollama EMA null vs walls to 4.10 s.

### SECONDARY (aggregate non-decreasing)

llama 265.1/492.8/512.5/0.0 — DIP at c8 (the 429 level: zero successful
completions → 0.0 tps; the dip is the rejection, not an engine regression);
ollama 295.8/497.2/498.2/499.3 (pass); vLLM 120.0/144.6/276.5/523.9 (pass).

### Drops, exclusions, and capacity (observation points)

43 drops in the pass window (llamacpp 14 + vllm 29, all in-flight-disagreement),
matched one-to-one by completion time ±250 ms, 0 unmatched. 5 pre-drive smoke
drops (attempt 1-5, "no usage reported", 05:44–05:49 UTC) EXCLUDED by the
pass-window restriction — the driver was not running outside the window; ids +
times printed by the grader, disclosed. The 20 llamacpp "errored or truncated"
exclusions are exactly the 20 429s (fill2-c8 8 + graded-c4 4 + graded-c8 8).
LM Studio never force-loaded (preflight-only; UNKNOWN rows).

### Honesty ledger

1. Mirror validated BEFORE grading: 1,822 arms @ `ca0776ab`, exit 0 (re-run this
   session); Go suite green; the driver's old-linear `predicted` column ignored
   and disclosed.
2. Pre-drive smoke contamination, two surfaces: (a) the observation store — ~4
   solo smoke requests folded into bucket-1 before the chain (bounded, same
   model/engine, <5% shift on the solo anchor; disclosed, not reconciled); (b)
   the drop log — 5 smoke drops excluded by the pass-window restriction (driver
   not running outside the window; an unmatched drop INSIDE the window is still
   FATAL; none occurred).
3. llama.cpp graded coverage hole: c4 wave-2 (×4) + c8 (×8) answered 429 by
   deployed backpressure (`nodeKnownFull`) before dispatch. The R2A-20 gate for
   llama.cpp ran on n=4 (c4 wave-1 only) — survivor-biased, disclosed; the c8
   level is UNGRADEABLE this drive and the combined figure is NOT presented as a
   clean pass. filler1's identical levels passed — a capacity-record-freshness
   race at burst arrival, not fully derived.
4. The factor fired 0/36 rows — engagement NOT proven. The structural mechanism
   (admission cap + backpressure rejection + nil ceiling) is recorded with code
   citations; nothing was tuned to make it fire.
5. The task's ollama-c8 16/7 expectation: ledger premise CONFIRMED (filler1
   IFL=8 observed; f(8,2)=16/7 fixture-pinned); ceiling premise FAILED
   (structural nil — the reader states no engine-level counters). Recorded as a
   wire gap; the reader was not fixed in this drive (out of scope).
6. waitEmaMs disagreement recorded, not reconciled (R2A-24): llamacpp filler1
   EMA 1501 ms vs formula 0; ollama EMA null vs walls to 4.10 s (engine-internal
   waits invisible to the proxy).
7. q=1 watch: named, unexercised this drive (no q=1 rows occurred).
8. Sampler-vs-burst race: ollama graded-c8 rows sampled IFL 0/2/4 mid-ramp — the
   full burst state was never sampled at-or-before a dispatch; disclosed. (The
   ceiling is nil regardless, so the factor is 1 either way.)
9. Data quality: 0 notes at the surface's 1000 ms interval (gaps 253–934 ms);
   32/36 rows exceed the sampler's 500 ms poll interval, explained by the
   sampler's RPC round-trip; 0 rpc failures; 0 rows without a preceding
   statement.
10. Broker recovery context: the drive-5 broker was dead at drive start (machine
    up three days); rebuilt + reswapped at `ca0776ab` with backups taken; ONE
    broker, 10/10 workers, engines managed children of the new engine-manager,
    4/4 facades 200.
11. The 429 mechanism is deployed behavior, disclosed as a FINDING — not a
    grader artifact; the 429'd requests carry no observations (they never
    dispatched), so the surfaces are unaffected.
12. No prompt or response content in any record — counts, timings, ids only.
13. Throwaway T9 tools (mirror6, fixture-check6, queue-sampler6, grade6,
    drive6-chain) — not shipped.
14. The 06:07:04 UTC soak tick independently corroborates the reconstructed
    surfaces: fresh, usable, all three engines, values matching the grader's
    status-end readout exactly.

### Disposition

Checkpoint 2 is NOT passed. The queue-truth wait (R2A-23) could not engage on
this topology: the factor fired on 0 of 36 rows, because a stated ceiling arms
admission control (ledger capped → q=0) and backpressure (deep-queue requests
429'd pre-dispatch — llama.cpp's entire graded c8 level), while the one engine
whose ledger shows the full burst (ollama) states no ceiling at all (guard →
factor 1) and its engine-internal waits (−45.19% c8) go unpriced. vLLM passes
(−0.27%) on execution-only pricing — correct, since no queue exists at 32 slots.
This is the sixth data point (drive 1 VOID, drive 2 VOID, drive 3
engaged-but-inaccurate, drive 4 wait-envelope-wrong, drive 5
expected-joiner-still-mispriced-under-batched-release, drive 6
queue-truth-wait-structurally-cannot-fire-under-admission-control), so per the
debugging discipline: STOP. The requester's re-disposition is required before
any further drive. Block two stays stopped.


## Checkpoint 2 re-grade record (execution scope)

Task 20, 2026-12-28 (MST). The estimator is re-graded against the truth its
scope owns — the measured EXECUTION WINDOW — from the STORED drive-5 and
drive-6 data. No new traffic; no re-drive of the retired client-wall
statistic; the hub stays untouched (stated explicitly below). Estimator at
`3bc47aaa` ("refactor(scheduler): retire the admission wait term to
execution-cost scope"). Committed fixture:
`services/nvpair-job-scheduler/drive56_replay_test.go`.

### The rulings this record executes

**R2A-26** (task 19, shipped at `3bc47aaa`): the estimator is an
EXECUTION-COST predictor. The admission policy (§6.9.1) owns QUEUE cost,
permanently. `expectedJoinerWaitFactor`, the fresh-queue-state read, and the
multiplication in `predictedSecondsLocked` are DELETED — the wait lineage
(R2A-16..20, re-sourced onto queue truth by R2A-23) proved structurally
unable to fire (drive 6: 0 of 36 priced rows; the mechanisms mutually
exclusive) and was retired, not left inert. The queue-state wire, store, and
status surface stay, reclassified as documented diagnostics.

**R2A-27** (binding, task 20 — CP2 acceptance, final scope): per loaded
engine, per level at c≥4, PRIMARY = mean relative error of predicted seconds
vs EXECUTION-WINDOW actual within ±25%, zero unknowns. p50 recorded, never
gates. Escalation line printed either way. Saturation mechanics stay
PROVEN-ENGAGED, not graded as error: clamp firing, ledger/429 admission
behavior, queueStates diagnostic presence. Requests rejected pre-dispatch
(429s) carry no execution window by definition — excluded with disclosed
counts, NEVER imputed. UNKNOWN rows: R-D doctrine unchanged (counted, never
imputed). This replaces the retired client-wall statistic; the six-drive
wall-based records stay as-is (append-only).

### The window: definition and exact field pair

Execution window = `wallMs − ttfbMs`, defined by the NDJSON field pair
(`ttfbMs`, `wallMs`). This is the client-side counterpart of the proxy
observation's `[committedAt, completion)` decode window — the span the fit's
decode rate is learned on. The Go source states the equivalence: "decode time
is wall minus time-to-first-token — the window the intake already folds,
spanning generation exactly" (`observations.go`, estimateSoloRate;
`schedulerwire.go`: committedAt is "the start of the window the concurrency
is measured over"). The FULL wall — what drives 3–6 graded against — IS the
retired client-wall statistic: it folds the engine-internal queueing that
never was the estimator's to price. Drive-6's ollama c8 proves the split on
the stored data: the decode window is constant 1016–1022 ms across all four
waves while TTFB climbs 11 → 1034 → 2062 → 3086 ms — the engine-internal
wave waits live ENTIRELY in TTFB. 429'd rows carry `ttfbMs = null`: NO
execution window by definition — excluded with disclosed counts, never
imputed.

**Prefill residual (disclosed):** the prediction includes prefill
(promptEst/prefillRate) while the execution window excludes it. Measured
residual share of predicted seconds across the re-grade: drive-5 — llama 4.1%,
ollama 5.7–5.8%, vLLM 1.1–1.2%; drive-6 — llama 1.3%, ollama 5.3–5.4%, vLLM
1.3–1.4%. Small on these drives; it is the prediction's prompt-work term,
not a window mismatch to fix.

### Method

- **Data:** stored drive-5/6 NDJSON (filler, fill2, graded passes) and the
  stored per-row states/prices (`grade5-rows.json`, `grade6-rows.json`). No
  new traffic. The hub (broker 95695, engines 95706/95707/95775) was left
  exactly as drive 6 left it — the re-grade needed no run, so no hub
  discipline was exercised and nothing was rebuilt, swapped, or restored.
- **Mirror:** `mirror7.mjs` — an exact port of `predictedSecondsLocked` @
  `3bc47aaa` with the wait term DELETED (contention multiplier + clamp,
  cold-load prefill, and staleness intact; staleness composes last). The
  diff `ca0776ab..3bc47aaa` confirms the execution path is otherwise
  identical. Re-validated against the estimator's OWN fixture arms at
  `3bc47aaa` by `fixture-check7.mjs`: **76/76 arms pass**. The arm count
  shrank from mirror6's 1,822 @ `ca0776ab` — honestly: the envelope sweep,
  the wave-quanta arms, the decomposition arms, and the drive-5 attribution
  columns retired WITH the wait term. What remains covers the full
  production-pricing surface at this commit: the fit-level pins (solo anchor
  gates, P-B2 contention gates), the unit pins (clamp arms, below-gate solo
  pricing, the re-pinned pre-wait ladder 6.700/7.000/7.600×4, spec formula
  6.200, staleness 6.200/6.975/7.750 + unknown boundary, thin-data
  never-better-than-solo, no-anchor and no-prefill-rate unknowns), and the
  drive-4 replay read-back + execution-fidelity arms (1.050/1.060/1.443/
  3.880). The restored evidence tests and the drive-5 attribution test use
  TEST-LOCAL helpers over the retired term — disclosed out of mirror scope
  (task-19 report: they "call no production pricing path"). A stale mirror
  voids the re-grade; no arm mismatched.
- **Arithmetic audit:** every priced term's operation order was verified
  identical between the mirror and `predictedSecondsLocked` (pooled decode
  rate, contention least-squares, clamped piecewise-linear interpolation,
  prefill quotient, staleness composition) — bit-identical prices are the
  expectation, and the identity cross-checks confirm it on the real data:
  drive-6 **36/36 exact string identity** (every drive-6 factor was 1, so
  the execution-only price must equal the stored price to the last digit);
  drive-5 **48/48 within 0.002** (stored predS is 3-decimal, factor
  4-decimal — rounding tolerance only).
- **Per-request predicted state:** the drives-5/6 reconstruction UNCHANGED —
  overlap-integral bucket labels, surface-forced resolution against the
  scheduler's OWN recorded status surfaces, drop-log ground truth matched
  one-to-one, fold at dispatch. The fold/label/match/resolution machinery is
  carried byte-identical from grade6 (mechanics verified identical across
  grade5↔grade6).
- **State that no longer feeds pricing (R2A-26):** the queue state
  (`inFlightPair`/ceiling/wait EMA — drive-6's queue-truth inputs) and the
  capacity `freeSlots` (drive-5's F) are NOT read by the re-grade, and no
  production pricing path reads them at `3bc47aaa`. The queue-states wire,
  store, and status surface ship as documented diagnostics — their presence
  is engagement evidence for the admission side, not an estimator input.
- **State that does feed pricing:** the per-request folded surface at
  dispatch (bucket counts and sums → solo anchor, contention fit, clamped
  multiplier), the request shape (expectedConcurrency I = c−1; promptEst =
  engine-stated promptTokens; cacheEst = 0; outputEst = 256), and the
  dispatch age (staleness — which never exceeds 4.8 s on these drives).
- **Gate reproduction:** every recorded status surface reproduced —
  drive-5 **42/42**, drive-6 **48/48** — counts exact after surface-forced
  resolutions (drive-5: 6 — llamacpp c8 wave-1 rows seq 30–32 of the filler
  AND graded passes, bucket 5 → 4; drive-6: 2 — llamacpp c8 seq 31–32 of the
  filler pass), rates within clock tolerance. ANY gate failure would void
  the grading; none occurred.
- **Committed fixture:** `drive56_replay_test.go` (scheduler tree) embeds
  both drives' foldable intake (surface-forced labels, actual stored
  timings/tokens), folds it through `applyObservationAt` in completion order
  — the production fold, per-request state arising naturally, the drive-4
  honesty standard — and prices every grade row through the FULL estimator
  (`predictedSecondsAt`: fitted gate, contention multiplier + clamp,
  prefill/cold-load, staleness). Three tests: row-for-row identity against
  the re-grade (price, per-request bucket state, multiplier, dispatch age —
  84 rows), the R2A-27 per-level gate (mean ±25%, zero unknowns, p50
  recorded, escalation line either way, combined logged for ratification),
  and the engagement proof (clamp bound on every c8 row; curve flat from
  x=7 to x=47 past the populated range on the drive-end surface; above the
  solo anchor). This closes the task-18 reviewer's mandatory-before-ship
  follow-up (drive-5 surfaces through the full estimator). The surface-import
  method is documented in the file header. Suites green at commit:
  `go test -count=1 -race ./...` (scheduler) and
  `go test -count=1 -run TestScheduler ./...` (services/tests).

### Per-engine per-level results vs execution truth (R2A-27)

Drive 5, re-graded (every level n=8, zero unknowns):

| engine | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 | gate |
|---|---|---|---|---|---|---|---|
| llama.cpp | +0.11% | +2.90% | +6.35% | +9.66% | +3.23% | +4.14% | **PASS** |
| ollama | +12.01% | +13.55% | +15.95% | +16.33% | +13.98% | +15.65% | **PASS** |
| vLLM | −1.89% | −1.47% | −4.94% | −4.89% | −3.42% | −2.92% | **PASS** |

Drive 6, re-graded:

| engine | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 | gate |
|---|---|---|---|---|---|---|---|
| llama.cpp | −10.41% (n=4) | +3.34% | UNGRADEABLE (8× 429 pre-dispatch) | — | −10.41% (n=4) | +3.34% | **PASS at c4**; c8 disclosed, never imputed |
| ollama | +6.93% | +6.51% | +6.22% | +6.32% | +6.57% | +6.32% | **PASS** |
| vLLM | +1.23% | +1.26% | +1.18% | +1.23% | +1.21% | +1.23% | **PASS** |

**Escalation line (printed either way):** no per-level mean falls outside
±25% — stated. **Unknowns: zero** across both drives (R-D doctrine
unchanged). The sign pattern is worth one line: drive-5's llama c8 and ollama
levels price slightly HIGH (+6.35%, +15.95%) and drive-6's ollama/vLLM price
slightly HIGH (+6.22%, +1.18%) — the execution-only predictor errs toward
pessimism on these surfaces, inside the band everywhere.

### Before → after: all six drives + this re-grade

Drives 1–2 are VOID (no engagement surface; raw records deleted — per-level
unrecoverable, only the combined p50 as recorded, in fractions, carried from
the drive-6 record). Drives 3–6 are the WALL-BASED gradings as recorded
(R2A-14 old-linear; R2A-16 wait @ rest-capacity; R2A-20 expected-joiner @
per-request occupancy; R2A-23 expected-joiner @ deployed queue state). The
re-graded rows (5′, 6′) grade the SAME stored data against the EXECUTION
WINDOW under R2A-27. Error = (predicted − actual)/actual.

llama.cpp:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.308 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.285 |
| 3 (wall) | −7.19% | −6.50% | +1.43% | +36.10% | −2.88% | −6.50% |
| 4 (wall) | −1.30% | −0.74% | +186.17% | +298.68% | +92.44% | +66.18% |
| 5 (wall) | +18.45% | +44.71% | +221.69% | +235.23% | +120.07% | +104.18% |
| **5′ (execution truth)** | **+0.11%** | **+2.90%** | **+6.35%** | **+9.66%** | **+3.23%** | **+4.14%** |
| 6 (wall) | −15.14% (n=4) | −2.77% | UNGRADEABLE (8× 429) | — | −15.14% (n=4) | −2.77% |
| **6′ (execution truth)** | **−10.41% (n=4)** | **+3.34%** | **UNGRADEABLE (8× 429)** | **—** | **−10.41% (n=4)** | **+3.34%** |

ollama:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.528 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.522 |
| 3 (wall) | −43.01% | −52.60% | −40.96% | −43.40% | −41.99% | −52.60% |
| 4 (wall) | +23.44% | +3.18% | +218.89% | +205.92% | +121.16% | +90.72% |
| 5 (wall) | −8.91% | −16.80% | −40.66% | −43.03% | −24.79% | −43.03% |
| **5′ (execution truth)** | **+12.01%** | **+13.55%** | **+15.95%** | **+16.33%** | **+13.98%** | **+15.65%** |
| 6 (wall) | −34.41% | −46.32% | −45.19% | −47.41% | −39.80% | −47.03% |
| **6′ (execution truth)** | **+6.93%** | **+6.51%** | **+6.22%** | **+6.32%** | **+6.57%** | **+6.32%** |

vLLM:

| drive | c4 mean | c4 p50 | c8 mean | c8 p50 | combined mean | combined p50 |
|---|---|---|---|---|---|---|
| 1 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.361 |
| 2 (VOID) | n/a | n/a | n/a | n/a | n/a | −0.365 |
| 3 (wall) | −3.25% | −1.90% | +43.20% | +43.20% | +19.97% | +43.20% |
| 4 (wall) | +0.78% | +0.86% | −0.38% | −0.38% | +0.20% | +0.58% |
| 5 (wall) | −3.37% | −2.90% | −6.33% | −6.33% | −4.85% | −3.93% |
| **5′ (execution truth)** | **−1.89%** | **−1.47%** | **−4.94%** | **−4.89%** | **−3.42%** | **−2.92%** |
| 6 (wall) | −0.27% | −0.11% | −0.27% | −0.27% | −0.27% | −0.27% |
| **6′ (execution truth)** | **+1.23%** | **+1.26%** | **+1.18%** | **+1.23%** | **+1.21%** | **+1.23%** |

**Attribution correction (carried from the drive-6 record, verified there
before carrying):** the task text's "+221.69 ollama c8" was a MISLABEL —
+221.69% is drive-5 LIVE **llama.cpp** c8 (the F=1 misfire), an OVERPRICING
against the RETIRED client-wall statistic; drive-5 ollama c8 −40.66% and
drive-6 ollama c8 −45.19% were UNDERPRICINGS against the same retired
statistic — the engine-internal waits they folded went unpriced. Both are
plainly not execution-truth numbers. Execution truth, stated fresh on the
same stored data: drive-5 llama c8 **+6.35%** (n=8), drive-6 ollama c8
**+6.22%** (n=8). The wall-based FAIL verdicts of drives 5 and 6 STAND as
history — this re-grade retires the statistic they measured; it does not
retroactively pass the drives that graded against it.

### 429 exclusion census (disclosed counts, never imputed)

| drive | engine | pass:level | rejections | window? |
|---|---|---|---|---|
| 5 | llama.cpp | fill2:c8 | 8 | none (ttfbMs null) |
| 6 | llama.cpp | fill2:c8 | 8 | none |
| 6 | llama.cpp | graded:c4 | 4 | none |
| 6 | llama.cpp | graded:c8 | 8 | none |
| 5/6 | ollama, vLLM | — | 0 | — |

All rejections rode llamacpp's single-owner admission path (nodeKnownFull,
ledger-capped): pre-dispatch, so no execution window exists by definition.
They shaped nothing — excluded from every fold, counted here, never imputed.

**Dropped-but-graded disclosure (new in this record):** a broker drop
("engine and PAIR disagree about in-flight requests") excludes the row from
the SURFACE; it does not erase the client's request. The re-grade — exactly
as the original drive-5/6 gradings did — still GRADED dropped rows against
their own client-observed execution windows: **27 of 84** (drive-5: llama 5 —
seq 21/25/29/33/36, vLLM 9 — seq 85/86/89/90/93–97; drive-6: llama 2 — seq
22/23, vLLM 11 — seq 85–87/89/90/94–99; ollama saw no drops). The identity
cross-checks covered every one of them. Broker drop census: drive-5 43
in-window (llama 15, vLLM 28); drive-6 43 in-window (llama 14, vLLM 29) plus
5 excluded smoke drops outside the pass window (disclosed by id and time in
the grader output).

### Engagement (proven, not graded — R2A-27)

- **Clamp firing:** the R2A-17 clamp binds on every c8 row that exists —
  x = 7 sits past the deepest populated bucket (x ≤ 4) on every surface these
  drives produced. The committed fixture asserts the bound per row
  (multiplier == the populated curve's running-max multiplier) on drive-5's
  8+8+8 c8 rows and drive-6's ollama/vLLM 8+8; drive-6 llama has no c8 rows
  (all 429). It also proves the curve FLAT past the populated range (price at
  x=7 == price at x=47 on the drive-end surface) and ABOVE the solo anchor.
- **Contention curve live on every priced row:** multiplier > 1 on 84/84
  rows — drive-5: llama 1.4903–1.4936, ollama 1.3240–1.3418, vLLM
  1.7349–1.8300; drive-6: llama 1.5055 constant (one dispatch state),
  ollama 1.2204–1.2261, vLLM 1.7082–1.8040.
- **queueStates diagnostic presence:** proven (the drive-6 record + the
  stored status surfaces carry them); NOT a pricing input at `3bc47aaa` —
  the re-grade reads none, and the fixture reads none.
- **Ledger/429 admission mechanics:** proven via the census above (28
  rejections across the two drives' stored data, all pre-dispatch); NOT
  graded as estimator error — the admission policy owns queue cost.
- **Staleness:** never fires on these drives — max dispatch age 4.8 s
  (drive-5) / 4.0 s (drive-6), against the 5-min growth start. The >5-min
  degradation and the 10-min unknown boundary are unit-pinned
  (`observations_test.go`), not drive-exercised — disclosed.
- **Cold load:** no cold-load-labeled row survives these drives (the 60-s
  ttfb cap excluded no graded row); the warmup rows carry the cold-start
  TTFB into bucket 1, and the prefill path folds real bucket-1
  prompt/TTFB sums on every row.

### Gate-scope ratification (for the requester)

R2A-27's letter is PER LEVEL: "per loaded engine, per level at c≥4". The
pending deviation carried in the drive-6 record (the shipped oracle grades
the per-engine COMBINED mean) is resolved by the ruling itself: per-level is
the acceptance statistic; the combined figure prints beside it, execution
truth in hand — reference, not gate. Side by side, both drives:

| engine | drive | c4 mean (gate) | c8 mean (gate) | combined c≥4 mean (reference) |
|---|---|---|---|---|
| llama.cpp | 5 | +0.11% (PASS) | +6.35% (PASS) | +3.23% |
| llama.cpp | 6 | −10.41% (PASS, n=4) | UNGRADEABLE (8× 429) | −10.41% (n=4) |
| ollama | 5 | +12.01% (PASS) | +15.95% (PASS) | +13.98% |
| ollama | 6 | +6.93% (PASS) | +6.22% (PASS) | +6.57% |
| vLLM | 5 | −1.89% (PASS) | −4.94% (PASS) | −3.42% |
| vLLM | 6 | +1.23% (PASS) | +1.18% (PASS) | +1.21% |

### Thin-coverage decision (deliverable 4): SKIP — hub untouched

The named risk was llama c8 ("n=4 admitted rows post-429"). The re-grade's
own census settles it from the data: drive-5 llama c8 = **8/8 admitted with
derivable windows**; drive-6 llama c8 = 0/8 (all 429). The re-grade-span
execution-window sample for llama c8 is **n=8 — not thin** — and the level
gates on it (PASS, +6.35%, zero unknowns), corroborated by drive-5's c4
(n=8, +0.11%). The brief's "n=4" figure matches drive-6 llama c4
(post-429), which grades on its own (−10.41%, n=4, zero unknowns). No
engine-level is too thin to gate: **no ladder, no new run**. The hub stays
untouched — broker 95695 and engines 95706/95707/95775 left exactly as drive
6 left them; the re-grade used stored data only. This is NOT drive 7 and
does not revive the wall statistic.

### Honesty ledger

1. The re-grade grades the SAME stored data drives 5 and 6 already measured.
   The numbers changed because the STATISTIC changed (execution window
   instead of full wall), not because any data changed.
2. The wall-based FAIL verdicts of drives 5 and 6 stand as history. This
   record retires the statistic; it does not retroactively pass the drives.
3. The attribution correction is carried verified: +221.69 is llama c8
   (overpricing vs the retired wall stat); ollama's −40.66/−45.19 are
   underpricings vs the same stat. The mislabeled pairing is flagged, not
   propagated.
4. Drive-6 llama c8 stays UNGRADEABLE in that drive — disclosed with its
   census, never imputed, never laundered into a pass. The level's R2A-27
   gate rests on drive-5's n=8.
5. The bucket labels are the RECONSTRUCTION's surface-forced labels, not
   proxy-origin labels; they reproduce every recorded status surface exactly
   (42/42, 48/48) and the forced resolutions are disclosed (6 + 2, all
   llamacpp c8 wave-1 rows). The production fold trusts the incoming label
   exactly as it trusts the proxy's.
6. 27 of 84 graded rows are broker-dropped yet graded — disclosed above;
   same behavior as the original gradings, covered by the identity
   cross-checks.
7. The mirror's arm count shrank 1,822 → 76 with the wait lineage —
   disclosed; the remaining arms cover the full production-pricing surface
   at `3bc47aaa`, and the arithmetic audit + 84-row identity cross-check
   carry the rest.
8. Staleness and cold-load paths are NOT drive-exercised (max age 4.8 s; no
   cold-load labels survive) — disclosed; both are unit-pinned.
9. The prefill residual (prediction includes prefill; window excludes it) is
   disclosed with measured figures (1.1–5.8% of predicted seconds).
10. p50 is recorded and never gates; the escalation line is printed either
    way (none needed); unknowns are counted and never imputed (zero this
    re-grade).
11. The combined figures print beside the per-level gates for
    ratification; R2A-27's letter is per-level — the ruling resolved the
    pending deviation.
12. The fixture's expected values come from the re-grade's stored outputs
    (an independent JS implementation), not from the Go estimator — the
    identity test cannot pass by reproducing the implementation's own bugs.

### Disposition

**PASS — Checkpoint 2 is CLOSED.** Every loaded engine, per level, on every
gradeable execution-window sample: mean within ±25% (11 of 11 gradeable
levels across the re-graded drives 5 and 6), zero unknowns; the single level
without a sample (drive-6 llamacpp c8) is disclosed with its census, and the
level as a whole gates on drive-5's n=8 (PASS, +6.35%). Engagement proven
(clamp on every c8 row, curve live on all 84 priced rows, flat past the
populated range, queueStates diagnostic present, admission mechanics proven
not graded). Escalation line printed: none needed. The committed fixture
(`drive56_replay_test.go`) closes the task-18 reviewer's
mandatory-before-ship follow-up. The whole-branch review is the block's
final gate.
