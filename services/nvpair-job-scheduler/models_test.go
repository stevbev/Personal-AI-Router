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
// is absent at t+5 s and present at t+11 s.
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

	observeAt(t, m, base, flappingBusy)
	order, _, _ := m.modelOrderAt("llamacpp", "big.gguf", base)
	assert.Equal(t, []string{"uuid-b"}, order, "a known-busy owner is absent")

	// The flip: uuid-a's sample says free at base+5 s. One window has not
	// passed since the busy observation, so it stays out of the list.
	observeAt(t, m, base.Add(5*time.Second), flappingFree)
	order, _, _ = m.modelOrderAt("llamacpp", "big.gguf", base.Add(5*time.Second))
	assert.NotContains(t, order, "uuid-a", "re-entry is held for one window after the busy observation")
	assert.Equal(t, []string{"uuid-b"}, order)

	// At base+11 s the window has passed: uuid-a re-enters, ranked by free
	// slots (1 free) after uuid-b (3 free).
	observeAt(t, m, base.Add(11*time.Second), flappingFree)
	order, _, _ = m.modelOrderAt("llamacpp", "big.gguf", base.Add(11*time.Second))
	assert.Equal(t, []string{"uuid-b", "uuid-a"}, order, "after one window the host re-enters the free list")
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
// tick re-emits.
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
	pendingModelWork(m, "w1", "llamacpp", "big.gguf", "uuid-a")

	m.emitModelPriorities(now, false)
	frames := rec.modelFrames(t, "llamacpp", "big.gguf")
	require.Len(t, frames, 1, "demand plus two owners emits one frame")
	assert.Equal(t, schedulerwire.ModelPriority{
		Engine: "llamacpp",
		Model:  "big.gguf",
		Nodes:  []string{"uuid-b", "uuid-a"},
	}, frames[0], "uuid-b leads on load and free slots; the scheduler emits Generation 0")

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
