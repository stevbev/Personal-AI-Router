// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// modelFrames returns every schedule:model-priority frame emitted for one
// (engine, model) key, in emission order.
func (r *capRW) modelFrames(t *testing.T, engine, model string) []schedulerwire.ModelPriority {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []schedulerwire.ModelPriority
	for line := range strings.SplitSeq(string(r.b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var msg Message
		require.NoError(t, json.Unmarshal([]byte(line), &msg), "decode scheduler frame")
		if msg.Method != schedulerwire.MethodModelPriority {
			continue
		}
		var p schedulerwire.ModelPriority
		require.NoError(t, json.Unmarshal(msg.Params, &p), "decode model priority")
		if p.Engine != engine || p.Model != model {
			continue
		}
		out = append(out, p)
	}
	return out
}

// observeAt applies a discovery snapshot and pins every receipt stamp to the
// observation time, so a record's freshness is a function of the now parameter
// alone — the rankAt/freshCapacityAt discipline, with no wall-clock sleeps.
// Re-applying at a later time is how a live peer's re-sent sample ages in.
func observeAt(t *testing.T, m *Manager, at time.Time, snapshot string) {
	t.Helper()
	m.applyNodesChanged(json.RawMessage(snapshot))
	m.mu.Lock()
	defer m.mu.Unlock()
	for host := range m.capacityAt {
		m.capacityAt[host] = at
	}
}

// observeSoloSamples folds count clean bucket-1 samples for one host's
// (engine, model) key through the real intake at seenAt — a ranking
// fixture's estimates must come from the store the comparator reads, never
// a conjured modelEstimate. The sample shape is uniform across fixtures:
// 400 output tokens over (wallMs − 1000) decoded ms with 100 prompt tokens
// inside 1000 ms of time-to-first-token, so every host priced with it
// predicts at exactly wallMs/1000 seconds — 1 s of prompt at the shared
// 100 t/s prefill plus the decode at its measured solo rate — and hosts
// differ only in the wall time they measured.
func observeSoloSamples(t *testing.T, m *Manager, host, engine, model string, count int, seenAt time.Time, wallMs int64) {
	t.Helper()
	for range count {
		require.Truef(t, m.applyObservationAt(schedulerwire.Observation{
			Engine: engine, Model: model, HostUUID: host, Bucket: 1,
			WallMs: wallMs, TTFBMs: 1_000, PromptTokens: 100, OutputTokens: 400,
		}, seenAt), "store the %s sample for %s", engine, host)
	}
}

// pendingModelWork seeds one pending catalog workload for a (engine, model)
// key — the demand the emission scope reads.
func pendingModelWork(m *Manager, id, engine, model, scheduledOn string) {
	m.catalog[wlKey{origin: "local", engine: engine, runID: "run", id: id}] = workload{
		ID:             id,
		Model:          model,
		Engine:         engine,
		RunID:          "run",
		State:          "running",
		OriginatedFrom: "local",
		ScheduledOn:    scheduledOn,
	}
}

// TestModelOrderAt_ExcludesKnownFullOwnerKeepsUnknown: an owner that states a
// ceiling and is at it is absent from the constrained order; an owner whose
// ceiling is unknown stays on it — unknown never constrains.
func TestModelOrderAt_ExcludesKnownFullOwnerKeepsUnknown(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","models":[{"name":"big.gguf","loaded":true}]}}}
	]`)

	order, saturated, retryAfter := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.Equal(t, []string{"uuid-b"}, order, "the known-full owner is absent, the unknown-ceiling owner present")
	assert.False(t, saturated, "an unknown ceiling blocks the saturated verdict")
	assert.Zero(t, retryAfter, "no retry hint without a saturated verdict")
}

// TestModelOrderAt_AllKnownSaturatedNeverEmpty: when every owner states a
// ceiling and is at it, the order is never empty — all owners appear with the
// saturated verdict and the queue-derived retry hint. llamacpp's default
// service time is 10 s, so ceil((1 + 0) × 10 s / 1 s) = 10, uuid-b's unstated
// queue depth counting as 0.
func TestModelOrderAt_AllKnownSaturatedNeverEmpty(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,"queueLength":1,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":4,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)

	order, saturated, retryAfter := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.ElementsMatch(t, []string{"uuid-a", "uuid-b"}, order, "the never-empty rule lists every saturated owner")
	assert.True(t, saturated, "every owner states a ceiling and has none free")
	assert.Equal(t, 10, retryAfter, "ceil((1+0) × 10s / 1s) for llamacpp")
}

// TestModelOrderAt_UnknownCeilingBlocksSaturatedVerdict: one owner stating
// usage but no ceiling keeps the cluster's saturation undeclarable even though
// every stated ceiling is full — unknown never implies saturated.
func TestModelOrderAt_UnknownCeilingBlocksSaturatedVerdict(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,"queueLength":1,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsInUse":4,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)

	order, saturated, retryAfter := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.Equal(t, []string{"uuid-b"}, order, "the unknown-ceiling owner stays on the free list")
	assert.False(t, saturated, "an unknown ceiling forces the verdict false")
	assert.Zero(t, retryAfter, "no retry hint without a saturated verdict")
}

// TestModelOrderAt_HysteresisHoldsReentryOneWindow: a host observed busy must
// stay out of the free list for one full freeRecheckWindow after the busy
// observation, even once its samples say free. busy→free flips at t; the host
// is absent at t+5 s and present at t+11 s. The re-entry ranking is the §6.5
// one: both hosts carry measured estimates, so the re-entered host leads on
// predicted seconds despite holding fewer free slots.
func TestModelOrderAt_HysteresisHoldsReentryOneWindow(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	// uuid-a is the host whose state flips; uuid-b is stably free so the list
	// is never empty and uuid-a's absence is unambiguous.
	flappingBusy := `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`
	flappingFree := `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`
	// Measured estimates through the real intake: uuid-a generated 400 tokens
	// in 2 s (3 s predicted), uuid-b needed 8 s (9 s predicted).
	observeSoloSamples(t, m, "uuid-a", "llamacpp", "big.gguf", 3, base, 3_000)
	observeSoloSamples(t, m, "uuid-b", "llamacpp", "big.gguf", 3, base, 9_000)

	observeAt(t, m, base, flappingBusy)
	order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", base)
	assert.Equal(t, []string{"uuid-b"}, order, "a known-busy owner is absent")

	// The flip: uuid-a's sample says free at base+5 s. One window has not
	// passed since the busy observation, so it stays out of the list.
	observeAt(t, m, base.Add(5*time.Second), flappingFree)
	order, _, _ = m.modelOrderAt("llamacpp", "big.gguf", base.Add(5*time.Second))
	assert.NotContains(t, order, "uuid-a", "re-entry is held for one window after the busy observation")
	assert.Equal(t, []string{"uuid-b"}, order)

	// At base+11 s the window has passed: uuid-a re-enters, and leads on
	// predicted seconds (3 s against 9 s) despite holding fewer free slots
	// (1 against 3) — the retired free-slot-primary ordering would have put
	// uuid-b first.
	observeAt(t, m, base.Add(11*time.Second), flappingFree)
	order, _, _ = m.modelOrderAt("llamacpp", "big.gguf", base.Add(11*time.Second))
	assert.Equal(t, []string{"uuid-a", "uuid-b"}, order, "after one window the host re-enters the free list, ranked by predicted seconds")
}

// TestModelOrderAt_UnknownRanksAfterEstimatedAtComparableLoad: ruling P-B4's
// band rule in both directions — an owner with no estimate ranks after every
// estimated owner at comparable load (never before), and it stays on the
// order (never blackholed), including once its samples have aged out of the
// freshness window.
func TestModelOrderAt_UnknownRanksAfterEstimatedAtComparableLoad(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)

	t.Run("a host never observed ranks after an estimated host", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-b-estimated","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}},
			{"id":"node-b","hostUuid":"uuid-a-unknown","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}}
		]`)
		observeSoloSamples(t, m, "uuid-b-estimated", "llamacpp", "big.gguf", 3, now, 3_000)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		// Comparable load: no pending work, no telemetry (unknown pressure
		// on both), equal free slots. The retired pending+gpuPressure
		// comparator would have tied them and ordered by host UUID — putting
		// uuid-a-unknown first; the band rule puts the estimated owner first.
		assert.Equal(t, []string{"uuid-b-estimated", "uuid-a-unknown"}, order,
			"the never-observed owner ranks after the estimated owner at comparable load")
	})

	t.Run("an owner whose samples aged out stays present, after the estimated owners", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-c-estimated","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}},
			{"id":"node-b","hostUuid":"uuid-a-unknown","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}},
			{"id":"node-c","hostUuid":"uuid-d-stale","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}}
		]`)
		observeSoloSamples(t, m, "uuid-c-estimated", "llamacpp", "big.gguf", 3, now, 3_000)
		observeSoloSamples(t, m, "uuid-d-stale", "llamacpp", "big.gguf", 3, now.Add(-observationFreshness-time.Minute), 3_000)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		// The stale owner is still present — unknown never blackholes — and
		// within the unknown band the deterministic prior ranking survives:
		// tied load, free slots, and pressure order by host UUID.
		assert.Equal(t, []string{"uuid-c-estimated", "uuid-a-unknown", "uuid-d-stale"}, order,
			"the estimated owner leads; the two unknowns follow in UUID order")
	})
}

// TestModelOrderAt_FastIdleBeatsBusySlow: the soak-failure case the block
// exists to fix. Equal free slots, no pending work, no telemetry on either
// owner — under the retired pending+gpuPressure comparator the fixture ties
// on every key and orders by host UUID, which puts the slow owner first.
// The measurements say otherwise: uuid-z-fast generated 400 tokens in 2 s
// (idle when measured, 3 s predicted), uuid-a-slow needed 8 s (busy when
// measured, 9 s predicted), so the fast owner leads on predicted seconds.
func TestModelOrderAt_FastIdleBeatsBusySlow(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-z-fast","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-a-slow","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)
	observeSoloSamples(t, m, "uuid-z-fast", "llamacpp", "big.gguf", 3, now, 3_000)
	observeSoloSamples(t, m, "uuid-a-slow", "llamacpp", "big.gguf", 3, now, 9_000)

	order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.Equal(t, []string{"uuid-z-fast", "uuid-a-slow"}, order,
		"the measured fast owner leads; the old comparator's UUID tie-break would have flipped this")
}

// observeFittedContentionSamples folds a two-bucket contention surface —
// four bucket-1 samples (solo decode rate from soloWallMs) and four
// bucket-2 samples (busyWallMs, no stated wait) — for one host through the
// real intake at seenAt, on a 2 000 ms TTFB carrying 400 prompt tokens
// (200 tokens/s prefill) and 400 output tokens. Eight samples across two
// full buckets clear the P-B2 fit gate, so the ranking fixtures that read
// this helper price a fitted curve, and R2A-16's wait term has its curve to
// ride.
func observeFittedContentionSamples(t *testing.T, m *Manager, host, engine, model string, seenAt time.Time, soloWallMs, busyWallMs int64) {
	t.Helper()
	samples := []schedulerwire.Observation{
		{Bucket: 1, WallMs: soloWallMs, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400},
		{Bucket: 2, WallMs: busyWallMs, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400},
	}
	for _, sample := range samples {
		for range 4 {
			sample.Engine, sample.Model, sample.HostUUID = engine, model, host
			require.Truef(t, m.applyObservationAt(sample, seenAt), "store the bucket-%d sample for %s", sample.Bucket, host)
		}
	}
}

// TestModelOrderAt_WaitFiresFromQueueStateNotOccupancy: the ranking-level
// wiring pin for the admission wait under R2A-23 — the wait must reach the
// comparator from the proxy's STORED queue state, and engine occupancy must
// price nothing on its own. The five live drives proved occupancy cannot
// serve as queue state; subtest 1 inverts the old overflow arm into the
// retirement pin (occupancy screaming overflow, no statement, no wait), and
// subtest 2 adds the statement to the same fixture (wait fires, owner drops).
// Each arm's expected order is one a missing or mis-sourced wait term would
// flip. Subtests 1–2 deliberately pair DIFFERENT surfaces: a same-surface
// pair would order the same whether or not the wait fired, because §6.5's
// concurrency term alone already lifts a joining owner's price — the wait has
// to overcome that lift to be visible in the order at all.
func TestModelOrderAt_WaitFiresFromQueueStateNotOccupancy(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)

	t.Run("occupancy overflow without a queue statement earns no wait", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-a-queued","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":3}]}}},
			{"id":"node-b","hostUuid":"uuid-b-idle","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}}
		]`)
		// uuid-a-queued measures fast (200 tokens/s solo decode, 1.1 one
		// bucket deep) and its occupancy screams overflow — three in flight
		// against two free slots — but NO proxy queue statement is stored
		// for it, and the five-drive finding is that occupancy cannot serve
		// as queue state: no statement, no wait. Its 4.2 s execution (2.0
		// prefill + 2.2 decode at the clamped 1.1) leads uuid-b-idle's
		// slower 6.0 s. The old occupancy-fed wait would have priced the
		// overflow at 1.5 (6.3 s) and flipped this order — the pin fails on
		// any feed that guesses a wait from occupancy.
		observeFittedContentionSamples(t, m, "uuid-a-queued", "llamacpp", "big.gguf", now, 4_000, 4_200)
		observeFittedContentionSamples(t, m, "uuid-b-idle", "llamacpp", "big.gguf", now, 6_000, 6_400)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		assert.Equal(t, []string{"uuid-a-queued", "uuid-b-idle"}, order,
			"occupancy overflow without a stored queue statement prices the execution alone")
	})

	t.Run("a stored queue statement fires the wait behind the idle twin", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-a-queued","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":3}]}}},
			{"id":"node-b","hostUuid":"uuid-b-idle","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}}
		]`)
		// The same fixture as the retirement pin, plus the statement: the
		// proxy states a ledger of five against a ceiling of two — depth
		// three, the four joiners' waits {0,0,1,1}τ, mean 1/2τ, factor 1.5.
		// The ledger (5) deliberately disagrees with occupancy (3): the wait
		// reads the ledger, and only the ledger. 4.2 × 1.5 = 6.3 s now sits
		// behind uuid-b-idle's 6.0 s.
		observeFittedContentionSamples(t, m, "uuid-a-queued", "llamacpp", "big.gguf", now, 4_000, 4_200)
		observeFittedContentionSamples(t, m, "uuid-b-idle", "llamacpp", "big.gguf", now, 6_000, 6_400)
		ceiling := 2
		require.True(t, m.applyQueueStateAt(schedulerwire.QueueState{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a-queued",
			InFlightPair: 5, Ceiling: &ceiling, Seq: 1, EmittedAtUnixMs: now.UnixMilli(),
		}, now), "store the ledger statement")

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		assert.Equal(t, []string{"uuid-b-idle", "uuid-a-queued"}, order,
			"the stored ledger states the overflow and drops the faster owner behind the slower idle twin")
	})

	t.Run("occupancy without a statement ties matched owners to UUID order", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-a-atfree","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":2}]}}},
			{"id":"node-b","hostUuid":"uuid-b-roomy","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":1}]}}}
		]`)
		observeFittedContentionSamples(t, m, "uuid-a-atfree", "llamacpp", "big.gguf", now, 6_000, 6_400)
		observeFittedContentionSamples(t, m, "uuid-b-roomy", "llamacpp", "big.gguf", now, 6_000, 6_400)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		// Both price the clamped 6.4 s execution — c=3 and c=2 both sit at
		// or past the bucket-2 anchor — and neither owner has a stored
		// statement, so neither earns a wait. The tie falls to UUID order;
		// a wait that fired without a statement would charge one owner and
		// reorder. The in-flight counts feed the execution's multiplier and
		// the free tie-break, never a wait.
		assert.Equal(t, []string{"uuid-a-atfree", "uuid-b-roomy"}, order,
			"matched owners without a queue statement price the execution alone")
	})

	t.Run("equal prices order by the free-slot tie-break, unstated last", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-a-unstated","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","models":[{"name":"big.gguf","loaded":true,"inFlightEngine":5}]}}},
			{"id":"node-b","hostUuid":"uuid-b-mild","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":7,"slotsInUse":3,
				"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":5}]}}}
		]`)
		observeFittedContentionSamples(t, m, "uuid-a-unstated", "llamacpp", "big.gguf", now, 6_000, 6_400)
		observeFittedContentionSamples(t, m, "uuid-b-mild", "llamacpp", "big.gguf", now, 6_000, 6_400)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		// Both join five in flight and neither has a stored statement: both
		// price the 6.4 s execution — uuid-b-mild's occupancy overflow (five
		// against four free) charges nothing, the retired feed. The equal
		// prices fall to the tie-break chain, untouched by R2A-23: free
		// slots descending puts uuid-b-mild's stated four ahead of
		// uuid-a-unstated's none (-1 never wins a position).
		assert.Equal(t, []string{"uuid-b-mild", "uuid-a-unstated"}, order,
			"occupancy overflow charges nothing; the tie-break orders the equal prices, unstated last")
	})

	t.Run("a stale stated-full record still prices no wait", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-a-stale-full","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":4,
				"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":3}]}}},
			{"id":"node-b","hostUuid":"uuid-b-idle","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
				"models":[{"name":"big.gguf","loaded":true}]}}}
		]`)
		// The capacity feed went silent on uuid-a: its stated-full record
		// (usage == ceiling, stated free = 0) is stale, so it reads as an
		// unknown ceiling and stays eligible — but its unclamped stated
		// count still reaches pricing. Ages the receipt stamp exactly as
		// TestModelOrderAt_StaleRecordIsUnknown does.
		m.mu.Lock()
		m.capacityAt["uuid-a-stale-full"] = now.Add(-capacityFreshness - time.Second)
		m.mu.Unlock()
		// Fitted estimates at now: pricing runs.
		observeFittedContentionSamples(t, m, "uuid-a-stale-full", "llamacpp", "big.gguf", now, 4_000, 4_200)
		observeFittedContentionSamples(t, m, "uuid-b-idle", "llamacpp", "big.gguf", now, 6_000, 6_400)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		// Stated free = 0 now feeds only the tie-break — the wait reads the
		// queue store, not occupancy, so there is no divisor to guard against
		// and no statement to misread. uuid-a measures fast (a 4.2 s
		// execution) and leads uuid-b's 6.0 s; the stale-full host is never
		// blackholed nor panicked out of the frame.
		assert.Equal(t, []string{"uuid-a-stale-full", "uuid-b-idle"}, order,
			"a stale stated-full record prices no wait and keeps the fast owner leading")
	})
}

// TestModelOrderAt_ColdLoadPenaltyOrdering: the load term's C1 shape on the
// facts the capacity rows carry today. All three owners state equal free
// slots with no pending work and no telemetry; the estimates alone would
// order uuid-resident (3 s) and uuid-cold (3 s) level, but uuid-cold states
// the model downloaded and not loaded, so the loadSeconds prior puts it
// behind uuid-nofacts (5 s, unpenalized) — and uuid-nofacts states nothing
// about download, so absent ≠ zero earns it no penalty either. The retired
// comparator would have tied all three and ordered by UUID, cold first.
func TestModelOrderAt_ColdLoadPenaltyOrdering(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-resident","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-nofacts","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":false}]}}},
		{"id":"node-c","hostUuid":"uuid-cold","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}}
	]`)
	observeSoloSamples(t, m, "uuid-resident", "llamacpp", "big.gguf", 3, now, 3_000) // 3 s, penalty 0
	observeSoloSamples(t, m, "uuid-nofacts", "llamacpp", "big.gguf", 3, now, 5_000)  // 5 s, penalty 0
	observeSoloSamples(t, m, "uuid-cold", "llamacpp", "big.gguf", 3, now, 3_000)     // 3 s + 35 s prior

	order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.Equal(t, []string{"uuid-resident", "uuid-nofacts", "uuid-cold"}, order,
		"resident < cold-and-empty; a download-silent owner earns no penalty")
}

// The C4 order on stated Class-B facts: ON-and-already-serving beats
// cold-and-empty beats ON-but-serving-something-else (spec §6.5.2's hard
// rule). The elsewhere owner's strict penalty is keyed to the key's SLOWEST
// estimated term — the largest predicted-plus-prior any owner of this key
// produced — so it dominates every in-model term and no spread of estimates
// flips the order.
func TestLoadPenalty_ResidentBeatsColdBeatsServingElsewhere(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)

	t.Run("the hard order holds with uniform slow estimates", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-resident","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":true,"servingModel":"big.gguf"}]}}},
			{"id":"node-b","hostUuid":"uuid-cold","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}},
			{"id":"node-c","hostUuid":"uuid-elsewhere","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true,"servingModel":"other-model"}]}}}
		]`)
		// The slow regime: 10 s estimates, where a cold load (≈35 s measured)
		// dominates the request itself and the strict penalty must dominate both.
		observeSoloSamples(t, m, "uuid-resident", "llamacpp", "big.gguf", 3, now, 10_000)
		observeSoloSamples(t, m, "uuid-cold", "llamacpp", "big.gguf", 3, now, 10_000)
		observeSoloSamples(t, m, "uuid-elsewhere", "llamacpp", "big.gguf", 3, now, 10_000)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		assert.Equal(t, []string{"uuid-resident", "uuid-cold", "uuid-elsewhere"}, order,
			"serving-this-model < cold-and-empty < serving-something-else")
	})

	t.Run("the strictness: the elsewhere owner stays last even with the fastest estimate", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-resident","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":true,"servingModel":"big.gguf"}]}}},
			{"id":"node-b","hostUuid":"uuid-cold","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}},
			{"id":"node-c","hostUuid":"uuid-elsewhere","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true,"servingModel":"other-model"}]}}}
		]`)
		// Maximum spread: the elsewhere owner measures FASTEST. A penalty keyed
		// to its own estimate would shrink with it and let the fast elsewhere
		// owner overtake the cold one; keyed to the key's slowest term (the
		// cold owner's 10 s + 35 s prior), it cannot.
		observeSoloSamples(t, m, "uuid-resident", "llamacpp", "big.gguf", 3, now, 10_000)
		observeSoloSamples(t, m, "uuid-cold", "llamacpp", "big.gguf", 3, now, 10_000)
		observeSoloSamples(t, m, "uuid-elsewhere", "llamacpp", "big.gguf", 3, now, 2_000)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		assert.Equal(t, []string{"uuid-resident", "uuid-cold", "uuid-elsewhere"}, order,
			"the penalty scales with the key's slowest term, so speed cannot rescue an engine serving another model")
	})
}

// C3: a starting engine is unpenalized-unknown, never cheaply loadable. An
// awaiting owner with no estimate lands in the unknown band behind every
// estimated owner; an awaiting owner with a fresh estimate is priced by that
// estimate alone — the cold-load prior is the cost of STARTING a cold load,
// and an engine already mid-start would be charged it twice.
func TestLoadPenalty_StartingIsUnknownNotCheap(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)

	t.Run("an awaiting owner with no estimate ranks in the unknown band", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-resident","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":true,"servingModel":"big.gguf"}]}}},
			{"id":"node-b","hostUuid":"uuid-cold-normal","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}},
			{"id":"node-c","hostUuid":"uuid-awaiting","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":true,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}}
		]`)
		observeSoloSamples(t, m, "uuid-resident", "llamacpp", "big.gguf", 3, now, 3_000)
		observeSoloSamples(t, m, "uuid-cold-normal", "llamacpp", "big.gguf", 3, now, 5_000)
		// uuid-awaiting states no samples: it is starting, not serving.

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		assert.Equal(t, []string{"uuid-resident", "uuid-cold-normal", "uuid-awaiting"}, order,
			"starting is not cheaply loadable: the awaiting owner ranks after every estimated owner")
	})

	t.Run("an awaiting owner with an estimate is priced without the cold-load prior", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		observeAt(t, m, now, `[
			{"id":"node-a","hostUuid":"uuid-awaiting","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":true,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}},
			{"id":"node-b","hostUuid":"uuid-cold-normal","capacityByEngine":{"llamacpp":{
				"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
				"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}}
		]`)
		observeSoloSamples(t, m, "uuid-awaiting", "llamacpp", "big.gguf", 3, now, 6_000)
		observeSoloSamples(t, m, "uuid-cold-normal", "llamacpp", "big.gguf", 3, now, 4_000)

		order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

		assert.Equal(t, []string{"uuid-awaiting", "uuid-cold-normal"}, order,
			"the awaiting engine's own 6 s estimate prices it; the cold owner's 4 s carries the 35 s prior — charging the awaiting owner it too would flip this")
	})
}

// Absent ≠ zero through the gate: a row that states no Class-B facts keeps
// Task 6's behavior exactly, and the gates fire only on stated facts. A
// stated OFF engine earns no cold-load prior (the plan's C1 conjunct), a
// stated ServingModel without the ON statement earns neither prior nor strict
// penalty (C1 requires ServingModel ∈ {nil, model}; C4 requires both facts),
// and a stated ServingModel equal to the key's model is no statement of
// elsewhere at all.
func TestLoadPenalty_NoPenaltyWithoutFacts(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-serving-without-enabled","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":false,"downloaded":true,"servingModel":"other-model"}]}}},
		{"id":"node-b","hostUuid":"uuid-resident","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":true,"awaitingModel":false,
			"models":[{"name":"big.gguf","loaded":true,"servingModel":"big.gguf"}]}}},
		{"id":"node-c","hostUuid":"uuid-off-stated","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,"enabled":false,
			"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}},
		{"id":"node-d","hostUuid":"uuid-cold-download","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":false,"downloaded":true}]}}}
	]`)
	observeSoloSamples(t, m, "uuid-serving-without-enabled", "llamacpp", "big.gguf", 3, now, 2_000)
	observeSoloSamples(t, m, "uuid-resident", "llamacpp", "big.gguf", 3, now, 3_000)
	observeSoloSamples(t, m, "uuid-off-stated", "llamacpp", "big.gguf", 3, now, 5_000)
	observeSoloSamples(t, m, "uuid-cold-download", "llamacpp", "big.gguf", 3, now, 5_000)

	order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.Equal(t, []string{
		"uuid-serving-without-enabled", // 2 s + 0: a stated ServingModel without the ON statement fires neither gate
		"uuid-resident",                // 3 s + 0: loaded, and its stated ServingModel IS this model
		"uuid-off-stated",              // 5 s + 0: stated OFF earns no cold-load prior
		"uuid-cold-download",           // 5 s + 35: Class-B absent — Task 6's behavior, unchanged
	}, order, "the gates fire on stated facts only; absence keeps today's ordering")
}

// TestModelOrderAt_CollapsedTwinCountsOneOwner: a manual entry and the
// discovered record of one machine share a host UUID, so the scheduler counts
// one owner, not two. The verdict on that single owner is honestly saturated,
// but the ≥ 2 fresh owners emission gate keeps the key silent — the
// false-429 door stays shut.
func TestModelOrderAt_CollapsedTwinCountsOneOwner(t *testing.T) {
	now := time.Now()
	rec := &capRW{}
	m := NewManager(NewCodec(rec), time.Second)
	observeAt(t, m, now, `[
		{"id":"manual-twin","hostUuid":"uuid-twin","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"discovered-twin","hostUuid":"uuid-twin","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)
	m.mu.Lock()
	require.Contains(t, m.nodes, "uuid-twin")
	assert.Len(t, m.nodes, 1, "the twins collapse to one host UUID")
	m.mu.Unlock()

	order, saturated, retryAfter := m.modelOrderAt("llamacpp", "big.gguf", now)
	assert.Equal(t, []string{"uuid-twin"}, order, "the never-empty verdict lists the one owner")
	assert.True(t, saturated, "the one owner states a ceiling and is at it")
	assert.Equal(t, 1, retryAfter, "an unstated queue depth floors the hint at 1")

	// Demand exists, but one owner is below the ≥ 2 emission gate: no frame.
	pendingModelWork(m, "w1", "llamacpp", "big.gguf", "uuid-twin")
	m.recomputeAll(false)
	assert.Empty(t, rec.modelFrames(t, "llamacpp", "big.gguf"), "a single-owner key must never emit a frame")
}

// TestModelOrderAt_StaleRecordIsUnknown: a record older than the freshness
// window reads as an unknown ceiling — the owner stays eligible, but its
// busy-looking counters never vote saturation. A stale value that would have
// looked saturated must never produce a 429.
func TestModelOrderAt_StaleRecordIsUnknown(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)
	// Age only uuid-b's receipt stamp: uuid-a's peer re-sent its sample,
	// uuid-b's went silent past the window.
	m.mu.Lock()
	m.capacityAt["uuid-b"] = now.Add(-capacityFreshness - time.Second)
	m.mu.Unlock()

	order, saturated, retryAfter := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.Equal(t, []string{"uuid-b"}, order, "the stale owner reads as unknown and stays eligible")
	assert.False(t, saturated, "a stale sample must never vote saturation")
	assert.Zero(t, retryAfter, "no retry hint without a saturated verdict")
}

// TestModelOrderAt_SaturatedOrdersByEarliestRelease: the never-empty list is
// ordered by earliest expected slot release — queue length ascending, then the
// model row's in-flight count, then host UUID. An unstated counter ranks last:
// unknown never wins.
func TestModelOrderAt_SaturatedOrdersByEarliestRelease(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,"queueLength":2,
			"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":1}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":4,"queueLength":1,
			"models":[{"name":"big.gguf","loaded":true,"inFlightEngine":0}]}}},
		{"id":"node-c","hostUuid":"uuid-c","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)

	order, saturated, retryAfter := m.modelOrderAt("llamacpp", "big.gguf", now)

	assert.Equal(t, []string{"uuid-b", "uuid-a", "uuid-c"}, order,
		"queues 1, 2, then the unstated queue last")
	assert.True(t, saturated)
	assert.Equal(t, 30, retryAfter, "ceil((2+1+0) × 10s / 1s) — the unstated queue counts as 0 in the sum")
}

// TestEmitModelPriorities_EmitsFrameOnceAndOnForce: demand plus two owners
// emits one constrained frame; an unchanged frame does not re-emit; a forced
// tick re-emits. The fixture's owners carry measured estimates, so the frame
// order is the §6.5 one — predicted seconds leads.
func TestEmitModelPriorities_EmitsFrameOnceAndOnForce(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	rec := &capRW{}
	m := NewManager(NewCodec(rec), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)
	// uuid-b measured fast (3 s predicted), uuid-a slow (9 s).
	observeSoloSamples(t, m, "uuid-b", "llamacpp", "big.gguf", 3, now, 3_000)
	observeSoloSamples(t, m, "uuid-a", "llamacpp", "big.gguf", 3, now, 9_000)
	pendingModelWork(m, "w1", "llamacpp", "big.gguf", "uuid-a")

	m.emitModelPriorities(now, false)
	frames := rec.modelFrames(t, "llamacpp", "big.gguf")
	require.Len(t, frames, 1, "demand plus two owners emits one frame")
	assert.Equal(t, schedulerwire.ModelPriority{
		Engine: "llamacpp",
		Model:  "big.gguf",
		Nodes:  []string{"uuid-b", "uuid-a"},
	}, frames[0], "uuid-b leads on predicted seconds; the scheduler emits Generation 0")

	m.emitModelPriorities(now, false)
	assert.Len(t, rec.modelFrames(t, "llamacpp", "big.gguf"), 1, "an unchanged frame must not re-emit")

	m.emitModelPriorities(now, true)
	frames = rec.modelFrames(t, "llamacpp", "big.gguf")
	require.Len(t, frames, 2, "a forced tick re-emits")
	assert.True(t, frames[1].SameFrame(frames[0]), "the forced re-emission carries the same frame")
}

// TestEmitModelPriorities_SkipsKeysWithoutOwners: a demanded model nobody
// advertises has no owners, so the scheduler stays silent rather than emitting
// an empty constrained order — absence means unconstrained, never zero
// candidates.
func TestEmitModelPriorities_SkipsKeysWithoutOwners(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	rec := &capRW{}
	m := NewManager(NewCodec(rec), time.Second)
	observeAt(t, m, now, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,
			"models":[{"name":"other.gguf","loaded":true}]}}}
	]`)
	pendingModelWork(m, "w1", "llamacpp", "big.gguf", "uuid-a")

	m.emitModelPriorities(now, false)

	assert.Empty(t, rec.modelFrames(t, "llamacpp", "big.gguf"), "no owners, no frame")
}

// TestEmitModelPriorities_DemandWindowKeepsKeyAliveThenDrops: a key with no
// pending work keeps being evaluated while its last emission is within the
// demand window, so an order change still reaches the proxies; once the window
// expires with no demand the key is dropped.
func TestEmitModelPriorities_DemandWindowKeepsKeyAliveThenDrops(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	rec := &capRW{}
	m := NewManager(NewCodec(rec), time.Second)
	observeAt(t, m, base, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)
	pendingModelWork(m, "w1", "llamacpp", "big.gguf", "uuid-a")

	m.emitModelPriorities(base, false)
	require.Len(t, rec.modelFrames(t, "llamacpp", "big.gguf"), 1, "first frame")

	// The work drains, but uuid-b goes full at base+30 s: inside the demand
	// window the key keeps being evaluated, so the changed order still emits.
	assert.True(t, m.applyRemove(removeJSON(t, "w1", "local")), "draining the workload changes pending load")
	observeAt(t, m, base.Add(30*time.Second), `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":4,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)
	m.emitModelPriorities(base.Add(30*time.Second), false)
	frames := rec.modelFrames(t, "llamacpp", "big.gguf")
	require.Len(t, frames, 2, "the demand window keeps a drained key emitting while its order changes")
	assert.Equal(t, []string{"uuid-a"}, frames[1].Nodes, "the full owner drops off the free list")

	// At base+91 s the window has expired with no pending work: the key is
	// dropped even though its order would change again (both owners free).
	observeAt(t, m, base.Add(91*time.Second), `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}},
		{"id":"node-b","hostUuid":"uuid-b","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":4,"slotsInUse":1,
			"models":[{"name":"big.gguf","loaded":true}]}}}
	]`)
	m.emitModelPriorities(base.Add(91*time.Second), false)
	assert.Len(t, rec.modelFrames(t, "llamacpp", "big.gguf"), 2, "a key with no demand and an expired window is not evaluated")
}

// TestFreeSinceSweep_DropsHoldsForVanishedModelRows: ruling P-B8 — a
// re-entry hold whose (host, engine, model) row vanished from the capacity
// snapshots is never evaluated again: modelDecisionLocked only reaches rows
// the current snapshots still name, so the entry leaks unless the emit
// pass's sweep frees it. The sweep drops holds orphaned past the idle TTL;
// a hold whose row is still collected belongs to modelDecisionLocked's
// expiry and is left untouched, and a hold that has not aged past the TTL
// survives even once its row is gone.
func TestFreeSinceSweep_DropsHoldsForVanishedModelRows(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	busyOnThree := `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"big.gguf","loaded":true},
			          {"name":"keep.gguf","loaded":true},
			          {"name":"young.gguf","loaded":true}]}}}
	]`
	// uuid-a is known-busy on three models: every busy observation starts a
	// re-entry hold for its row.
	observeAt(t, m, base, busyOnThree)
	m.modelOrderAt("llamacpp", "big.gguf", base)
	m.modelOrderAt("llamacpp", "keep.gguf", base)

	// The third hold is stamped a minute inside the TTL at the sweep time:
	// young enough to survive the sweep even after its row vanishes.
	youngAt := base.Add(freeSinceIdleTTL - time.Minute)
	observeAt(t, m, youngAt, busyOnThree)
	m.modelOrderAt("llamacpp", "young.gguf", youngAt)

	m.mu.Lock()
	_, vanishedHold := m.freeSince[freeKey{host: "uuid-a", engine: "llamacpp", model: "big.gguf"}]
	_, keptHold := m.freeSince[freeKey{host: "uuid-a", engine: "llamacpp", model: "keep.gguf"}]
	_, youngHold := m.freeSince[freeKey{host: "uuid-a", engine: "llamacpp", model: "young.gguf"}]
	m.mu.Unlock()
	require.True(t, vanishedHold, "the busy observation started no hold for big.gguf")
	require.True(t, keptHold, "the busy observation started no hold for keep.gguf")
	require.True(t, youngHold, "the busy observation started no hold for young.gguf")

	// At the sweep time the snapshots have dropped big.gguf and young.gguf;
	// keep.gguf is still collected. The emit pass carries the sweep.
	sweepAt := base.Add(freeSinceIdleTTL + time.Millisecond)
	observeAt(t, m, sweepAt, `[
		{"id":"node-a","hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{
			"engine":"llamacpp","slotsTotal":2,"slotsInUse":2,
			"models":[{"name":"keep.gguf","loaded":true}]}}}
	]`)
	m.emitModelPriorities(sweepAt, false)

	m.mu.Lock()
	_, vanished := m.freeSince[freeKey{host: "uuid-a", engine: "llamacpp", model: "big.gguf"}]
	_, kept := m.freeSince[freeKey{host: "uuid-a", engine: "llamacpp", model: "keep.gguf"}]
	_, young := m.freeSince[freeKey{host: "uuid-a", engine: "llamacpp", model: "young.gguf"}]
	m.mu.Unlock()

	assert.False(t, vanished, "a hold past the TTL whose row vanished from the snapshots must be swept")
	assert.True(t, kept, "a hold whose row is still collected belongs to modelDecisionLocked and must not be swept")
	assert.True(t, young, "a hold inside the TTL must survive even once its row is gone")
}
