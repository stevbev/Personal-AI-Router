// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The queue-state store (ruling R2A-22, part 2 of 2): the scheduler keeps what
// the proxies state about their admission queues — in-flight counts, stated
// slot ceilings, measured wait EMAs — per (engine, host, model), and surfaces
// it beside the estimates for the drives to cite. The surface is DIAGNOSTIC-
// ONLY (ruling R2A-26): the estimator's admission-wait term that briefly read
// it (R2A-23) was retired after drive 6 proved the factor structurally cannot
// fire under admission control — the plan doc's drive-6 record — and the
// admission policy (§6.9.1) owns queue cost. The intake remains store-only: a
// statement moves no price and wakes no recompute, and the recompute pin below
// is the proof that discipline holds. Frame emission still reads nothing.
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
