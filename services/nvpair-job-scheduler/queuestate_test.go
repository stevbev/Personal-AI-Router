// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The queue-state store (ruling R2A-22, part 2 of 2): the scheduler keeps what
// the proxies state about their admission queues — in-flight counts, stated
// slot ceilings, measured wait EMAs — per (engine, host, model), and surfaces
// it beside the estimates for the drives to cite. The estimator's
// admission-wait term reads it at ranking time (R2A-23, task 18); the intake
// itself remains store-only — a statement prices the next scheduled recompute,
// it never wakes one — and the recompute pin below is the proof that
// discipline holds. Frame emission still reads nothing.
//
// The doctrine the pins guard, in order of how each drove a live drive to
// burn: absent is not zero at every layer (no-statement stays a missing key
// from wire to status); a drained pair's stated zero is a fact with an expiry,
// not a permanent opinion; and a stale sequence never overwrites a newer one.

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// queueStateParams marshals the payload exactly as the proxy's broker link
// sends it (via the broker relay verbatim), so the intake under test parses
// wire bytes, not a native struct.
func queueStateParams(t *testing.T, state schedulerwire.QueueState) json.RawMessage {
	t.Helper()
	params, err := json.Marshal(state)
	require.NoError(t, err, "marshal queue state")
	return params
}

func TestApplyQueueState_StoresTruthForTheKey(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	ceiling, wait := 4, 350.5

	stored := manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 2, Ceiling: &ceiling, WaitEmaMs: &wait,
		Seq: 7, EmittedAtUnixMs: now.UnixMilli(),
	}, now)
	require.True(t, stored, "a complete statement is stored")

	entry, ok := manager.queueStateAt("llamacpp", "uuid-a", "big.gguf", now)
	require.True(t, ok, "the statement reads back fresh")
	assert.Equal(t, 2, entry.inFlightPair)
	require.NotNil(t, entry.ceiling, "a stated ceiling is stored as a statement")
	assert.Equal(t, 4, *entry.ceiling)
	require.NotNil(t, entry.waitEmaMs, "a stated wait EMA is stored as a statement")
	assert.Equal(t, 350.5, *entry.waitEmaMs)
	assert.Equal(t, uint64(7), entry.seq)
	assert.Equal(t, now.UnixMilli(), entry.emittedAtUnixMs, "the proxy's wall time rides for the drive logs")

	// The full tuple is identity: none of the neighbors crosses.
	_, ok = manager.queueStateAt("ollama", "uuid-a", "big.gguf", now)
	assert.False(t, ok, "the statement leaked across the engine term")
	_, ok = manager.queueStateAt("llamacpp", "uuid-b", "big.gguf", now)
	assert.False(t, ok, "the statement leaked across the host term")
	_, ok = manager.queueStateAt("llamacpp", "uuid-a", "other.gguf", now)
	assert.False(t, ok, "the statement leaked across the model term")
}

// TestApplyQueueState_RejectsIncompleteKeyTuples is the T2 guard, mirrored: a
// tuple missing any piece belongs to no key, and storing it under a partial
// key would attribute queue truth to a phantom host or model — worse than
// losing the statement.
func TestApplyQueueState_RejectsIncompleteKeyTuples(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	base := schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 1, Seq: 1, EmittedAtUnixMs: now.UnixMilli(),
	}

	for _, test := range []struct {
		name   string
		mutate func(*schedulerwire.QueueState)
	}{
		{"no engine", func(s *schedulerwire.QueueState) { s.Engine = "" }},
		{"no model", func(s *schedulerwire.QueueState) { s.Model = "" }},
		{"no host", func(s *schedulerwire.QueueState) { s.HostUUID = "" }},
	} {
		broken := base
		test.mutate(&broken)
		assert.False(t, manager.applyQueueStateAt(broken, now), "%s: a partial key was stored", test.name)
	}
	assert.False(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: -1, Seq: 2, EmittedAtUnixMs: now.UnixMilli(),
	}, now), "a negative in-flight count is corruption, not a truth")

	manager.mu.Lock()
	size := len(manager.queueStates)
	manager.mu.Unlock()
	assert.Zero(t, size, "a rejected statement must leave no partial-key entry behind")

	// A malformed payload at intake is rejected the same way, with nothing
	// stored under any key.
	assert.False(t, manager.applyQueueState(json.RawMessage(`{"engine":`)), "a corrupt payload was accepted")
}

// TestApplyQueueState_IgnoresStaleOrDuplicateSeq pins the monotonic gate: a
// delayed duplicate or an older generation never overwrites the newer fact,
// and an equal Seq — the same statement arriving twice — is the same case.
func TestApplyQueueState_IgnoresStaleOrDuplicateSeq(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 3, Seq: 5, EmittedAtUnixMs: now.UnixMilli(),
	}, now))

	for name, seq := range map[string]uint64{"older": 4, "duplicate": 5} {
		assert.False(t, manager.applyQueueStateAt(schedulerwire.QueueState{
			Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
			InFlightPair: 9, Seq: seq, EmittedAtUnixMs: now.Add(time.Second).UnixMilli(),
		}, now.Add(time.Second)), "%s Seq must not overwrite the stored fact", name)
	}
	entry, ok := manager.queueStateAt("ollama", "uuid-a", "m1", now.Add(time.Second))
	require.True(t, ok)
	assert.Equal(t, 3, entry.inFlightPair, "the stale payload changed what the scheduler believes")

	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 4, Seq: 6, EmittedAtUnixMs: now.Add(2 * time.Second).UnixMilli(),
	}, now.Add(2*time.Second)), "a newer Seq is applied")
	entry, _ = manager.queueStateAt("ollama", "uuid-a", "m1", now.Add(2*time.Second))
	assert.Equal(t, 4, entry.inFlightPair)
}

// TestQueueState_ExpiredEntryAcceptsAnySeq pins the self-consistency that
// makes a proxy restart survivable: an entry past its freshness window is
// already absent to every reader, so it must also stop vetoing Seq — an
// invisible entry that blocked a restarted proxy's low sequences would freeze
// the store past any documented window.
func TestQueueState_ExpiredEntryAcceptsAnySeq(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 8, Seq: 40, EmittedAtUnixMs: now.UnixMilli(),
	}, now))

	later := now.Add(queueStateFreshness + time.Millisecond)
	_, ok := manager.queueStateAt("ollama", "uuid-a", "m1", later)
	require.False(t, ok, "the entry is already past its window and reads absent")
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 1, Seq: 1, EmittedAtUnixMs: later.UnixMilli(),
	}, later), "a restarted proxy must re-establish truth against an expired entry")
	entry, ok := manager.queueStateAt("ollama", "uuid-a", "m1", later)
	require.True(t, ok)
	assert.Equal(t, 1, entry.inFlightPair)
}

// TestQueueState_FreshnessWindowExpiresToAbsent pins the P-B11 window's shape:
// believed inside it, absent — never a zero — past it, the boundary belonging
// to the window's end exactly like every other freshness read here.
func TestQueueState_FreshnessWindowExpiresToAbsent(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 2, Seq: 1, EmittedAtUnixMs: now.UnixMilli(),
	}, now))

	inside, ok := manager.queueStateAt("ollama", "uuid-a", "m1", now.Add(queueStateFreshness-time.Millisecond))
	require.True(t, ok, "one instant before the boundary the statement is believed")
	assert.Equal(t, 2, inside.inFlightPair)

	past, ok := manager.queueStateAt("ollama", "uuid-a", "m1", now.Add(queueStateFreshness+time.Millisecond))
	assert.False(t, ok, "past the boundary the pair reads absent — not zero, not frozen")
	assert.Zero(t, past.inFlightPair, "the absent read must not smuggle a count")
}

// TestApplyQueueState_StatedZeroVersusNoStatement pins the two pointers at
// the store: an absent ceiling/wait stays nil (no statement), and the proxy's
// own doctrine read at this boundary — a non-positive stated ceiling is the
// unknown it always is here (models.go's non-positive-free-slots ruling, the
// same fact never constraining), and a negative wait cannot exist, so neither
// becomes a statement. A stated zero WAIT is a real statement: it says waits
// smoothed down to none, which a nil cannot say.
func TestApplyQueueState_StatedZeroVersusNoStatement(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()

	for name, ceiling := range map[string]*int{
		"absent":          nil,
		"stated zero":     func() *int { z := 0; return &z }(),
		"stated negative": func() *int { z := -3; return &z }(),
	} {
		require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
			Engine: "ollama", Model: "m1", HostUUID: name,
			InFlightPair: 1, Ceiling: ceiling, Seq: 1, EmittedAtUnixMs: now.UnixMilli(),
		}, now))
		entry, ok := manager.queueStateAt("ollama", name, "m1", now)
		require.True(t, ok)
		switch name {
		case "absent":
			assert.Nil(t, entry.ceiling)
		default:
			assert.Nil(t, entry.ceiling, "%s: a non-positive stated ceiling is no statement, never a bound", name)
		}
	}

	negative := -1.0
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 1, WaitEmaMs: &negative, Seq: 1, EmittedAtUnixMs: now.UnixMilli(),
	}, now))
	entry, _ := manager.queueStateAt("ollama", "uuid-a", "m1", now)
	assert.Nil(t, entry.waitEmaMs, "a negative wait cannot exist and does not become a statement")

	zero := 0.0
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 1, WaitEmaMs: &zero, Seq: 2, EmittedAtUnixMs: now.UnixMilli(),
	}, now))
	entry, _ = manager.queueStateAt("ollama", "uuid-a", "m1", now)
	require.NotNil(t, entry.waitEmaMs, "a stated zero wait IS a statement: waits smoothed to none")
	assert.Zero(t, *entry.waitEmaMs)
}

// TestSweepQueueStatesAt_BoundsTheStoreUnderChurn pins the memory bound: keys
// churned by any proxy — every model on every host over a long run — are all
// gone one sweep past the window, while entries still inside it survive.
func TestSweepQueueStatesAt_BoundsTheStoreUnderChurn(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	const churn = 500
	for i := range churn {
		require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
			Engine: "ollama", Model: fmt.Sprintf("m%d", i), HostUUID: "uuid-a",
			InFlightPair: i % 7, Seq: 1, EmittedAtUnixMs: now.UnixMilli(),
		}, now))
	}
	manager.sweepQueueStatesAt(now.Add(queueStateFreshness / 2))
	manager.mu.Lock()
	half := len(manager.queueStates)
	manager.mu.Unlock()
	assert.Equal(t, churn, half, "entries inside the window survived a sweep")

	manager.sweepQueueStatesAt(now.Add(queueStateFreshness + time.Millisecond))
	manager.mu.Lock()
	all := len(manager.queueStates)
	manager.mu.Unlock()
	assert.Zero(t, all, "the store is bounded by the window times the live pair rate, not by history")
}

// TestStatus_QueueStates_SurfacesStatedZeroDistinctFromAbsent puts the
// five-drive lesson on the status surface: a drained pair stated zero is
// PRESENT with inFlightPair 0 and the two statement keys absent; a stated
// ceiling rides as a number; an unseen or expired pair is not in the section
// at all. A drive 6 reading must never be able to confuse the two zeroes.
func TestStatus_QueueStates_SurfacesStatedZeroDistinctFromAbsent(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	ceiling := 3

	// A drained pair: the final zero, no stated ceiling, no observed wait.
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-a",
		InFlightPair: 0, Seq: 2, EmittedAtUnixMs: now.UnixMilli(),
	}, now))
	// A loaded pair with stated facts.
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-b",
		InFlightPair: 5, Ceiling: &ceiling, Seq: 9, EmittedAtUnixMs: now.UnixMilli(),
	}, now))
	// A long-dead pair: stated long ago, past the window, swept or not.
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "ollama", Model: "m1", HostUUID: "uuid-dead",
		InFlightPair: 4, Seq: 1, EmittedAtUnixMs: now.Add(-time.Minute).UnixMilli(),
	}, now.Add(-time.Minute)))

	result := manager.status()
	raw, err := json.Marshal(result.QueueStates)
	require.NoError(t, err, "marshal the queueStates section")
	var section map[string]map[string]map[string]map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(raw, &section), "decode the queueStates section")

	drained := section["ollama"]["m1"]["uuid-a"]
	require.NotNil(t, drained, "the drained pair is present while its stated zero is fresh")
	assert.Equal(t, json.RawMessage("0"), drained["inFlightPair"], "the stated zero surfaces as a zero")
	assert.NotContains(t, drained, "ceiling", "an unstated ceiling stays absent on the surface")
	assert.NotContains(t, drained, "waitEmaMs", "an unobserved wait stays absent on the surface")
	assert.Equal(t, json.RawMessage("2"), drained["seq"])

	loaded := section["llamacpp"]["big.gguf"]["uuid-b"]
	require.NotNil(t, loaded)
	assert.Equal(t, json.RawMessage("5"), loaded["inFlightPair"])
	assert.Equal(t, json.RawMessage("3"), loaded["ceiling"], "a stated ceiling surfaces as the number")

	assert.NotContains(t, section["ollama"]["m1"], "uuid-dead", "a pair past the window is absent, never a zero")
}

// TestHandleMessage_QueueStateNotificationStoresWithoutRecompute proves the
// store-only discipline from the intake side: the notification lands in the
// store and moves nothing else — not a re-emitted ranking, not a recompute
// pass (the demand-window prune that only a recompute performs stays undone).
func TestHandleMessage_QueueStateNotificationStoresWithoutRecompute(t *testing.T) {
	recorder := &capRW{}
	manager := NewManager(NewCodec(recorder), time.Second)
	manager.handleMessage(&Message{
		JSONRPC: "2.0",
		Method:  "discovery:nodes-changed",
		Params:  json.RawMessage(`[{"hostUuid":"uuid-a"},{"hostUuid":"uuid-b"}]`),
	})

	staleKey := schedulerwire.ModelKey{Engine: "llamacpp", Model: "big.gguf"}
	manager.mu.Lock()
	manager.emittedModels[staleKey] = modelFrame{
		frame: schedulerwire.ModelPriority{Engine: "llamacpp", Model: "big.gguf", Nodes: []string{"uuid-a"}},
		at:    time.Now().Add(-demandWindow - time.Second),
	}
	manager.mu.Unlock()

	params := queueStateParams(t, schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 2, Seq: 1, EmittedAtUnixMs: time.Now().UnixMilli(),
	})
	manager.handleMessage(&Message{JSONRPC: "2.0", Method: schedulerwire.MethodQueueState, Params: params})

	_, ok := manager.queueStateAt("llamacpp", "uuid-a", "big.gguf", time.Now())
	require.True(t, ok, "the notification was not stored")

	manager.mu.Lock()
	_, stillTracked := manager.emittedModels[staleKey]
	manager.mu.Unlock()
	assert.True(t, stillTracked, "the queue-state intake triggered a recompute pass")

	for _, engine := range schedulerEngines {
		require.Len(t, recorder.priorities(t, engine), 1,
			"%s re-emitted its ranking; queue state must not move node-wide ranks", engine)
	}
	assert.Empty(t, recorder.modelFrames(t, "llamacpp", "big.gguf"), "queue state minted a constrained frame")
}

// TestPredictedSeconds_RestartedProxyConvergesAfterWindow pins R2A-25's
// convergence doctrine at the estimator level — the store-level half is
// TestQueueState_ExpiredEntryAcceptsAnySeq. A proxy restarted mid-drive
// re-sequences from 1, and until its first statement lands the scheduler's
// belief about the queue is the last statement the old process left. The pin
// walks that handoff through pricing:
//
//   - inside the window the pre-restart deep count is a believed fact and
//     the wait prices it; the restarted proxy's Seq-1 restatement is vetoed
//     by the believed entry's Seq (R2A-22's replay protection) and moves
//     nothing;
//   - past the window the old count is absent to every reader: the
//     estimator prices the execution alone, never a stale-count wait
//     (R2A-25: no fresh QueueState ⇒ factor 1);
//   - the restarted proxy's next statement — still a low Seq, but the
//     expired entry no longer vetoes — is accepted and the price converges
//     to the new truth.
func TestPredictedSeconds_RestartedProxyConvergesAfterWindow(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	storeOllamaShapeSurface(t, manager, base)
	ceiling := 2

	// The pre-restart proxy left a deep queue stated: ledger 8 against
	// ceiling 2 (q=6, the seven joiners' waits {0,0,1,1,2,2,3}τ, mean 9/7τ,
	// factor 16/7).
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 8, Ceiling: &ceiling, Seq: 40, EmittedAtUnixMs: base.UnixMilli(),
	}, base))

	// Inside the window the believed deep count prices: 7.600 × 16/7 s at
	// seven in flight. The restarted proxy's first (drained) restatement is
	// vetoed by the believed entry's Seq — the price does not budge.
	priced, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, base)
	require.True(t, ok)
	assert.InDelta(t, 7.600*16.0/7.0, priced, 1e-9, "the believed pre-restart statement prices the wait")
	assert.False(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 1, Ceiling: &ceiling, Seq: 1, EmittedAtUnixMs: base.Add(time.Second).UnixMilli(),
	}, base.Add(time.Second)), "the restarted proxy's low Seq is vetoed while the old entry is believed")
	priced, ok = manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, base.Add(time.Second))
	require.True(t, ok)
	assert.InDelta(t, 7.600*16.0/7.0, priced, 1e-9, "the veto leaves the believed truth pricing")

	// Past the window the old count is absent to every reader: the
	// estimator prices the execution alone — never a stale-count wait.
	expired := base.Add(queueStateFreshness + time.Millisecond)
	priced, ok = manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, expired)
	require.True(t, ok)
	assert.InDelta(t, 7.600, priced, 1e-9, "an expired count prices no wait — absence is factor 1")

	// The restarted proxy's next statement — Seq 2, still low — is accepted
	// (the expired entry stopped vetoing) and the price converges to the
	// new truth: ledger 5 against ceiling 2 (q=3, the four joiners' waits
	// {0,0,1,1}τ, mean 1/2τ, factor 1.5) prices 11.400 s.
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 5, Ceiling: &ceiling, Seq: 2, EmittedAtUnixMs: expired.UnixMilli(),
	}, expired), "after expiry the restarted proxy re-establishes truth")
	priced, ok = manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, expired)
	require.True(t, ok)
	assert.InDelta(t, 11.400, priced, 1e-9, "the price converges to the restarted proxy's stated truth")
}

// TestStatus_QueueStates_AgreeWithThePricedWait is task 18's consistency
// pin: the queueStates section and the estimator's wait term must read ONE
// stored fact. One fixture — a fitted surface and one stored statement —
// and the audit re-prices the wait from the surface's own published fields:
// the execution alone (priced past the window, where the statement is absent
// to the estimator) times the factor of the surface's inFlightPair and
// ceiling reproduces the priced seconds exactly. A drive-6 reading can cite
// the surface as the explanation of the price, and a price can be audited
// against the surface; neither can explain the other wrongly.
func TestStatus_QueueStates_AgreeWithThePricedWait(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	now := time.Now()
	storeOllamaShapeSurface(t, manager, now)
	ceiling := 2
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 7, Ceiling: &ceiling, Seq: 1, EmittedAtUnixMs: now.UnixMilli(),
	}, now))

	// The estimator prices the statement while it is fresh: 7.600 s of
	// execution at six in flight, doubled by the expected-joiner factor of
	// ledger 7 against ceiling 2 (q=5, the six joiners' waits
	// {0,0,1,1,2,2}τ, mean 1τ).
	priced, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 6, 400, 0, 400, now)
	require.True(t, ok)
	assert.InDelta(t, 15.200, priced, 1e-9, "the stored statement prices into the estimate")

	// The surface publishes the very facts the price consumed.
	byHost := manager.status().QueueStates["llamacpp"]["big.gguf"]
	require.Contains(t, byHost, "uuid-a", "the fresh statement is on the surface")
	surface := byHost["uuid-a"]
	assert.Equal(t, 7, surface.InFlightPair, "the surface's ledger is the ledger the wait priced")
	require.NotNil(t, surface.Ceiling, "the stated ceiling is on the surface")
	assert.Equal(t, 2, *surface.Ceiling, "the surface's ceiling is the divisor the wait priced")

	// The audit: the execution alone — priced past the window, where the
	// statement is absent to the estimator — times the factor of the
	// surface's own facts reproduces the priced seconds.
	expired := now.Add(queueStateFreshness + time.Millisecond)
	exec, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 6, 400, 0, 400, expired)
	require.True(t, ok)
	assert.InDelta(t, 7.600, exec, 1e-9, "past the window the statement is absent to the estimator")
	assert.InDelta(t, exec*expectedJoinerWaitFactor(surface.InFlightPair, surface.Ceiling), priced, 1e-9,
		"the surface's facts reproduce the price exactly — one stored fact, two readers")
}
