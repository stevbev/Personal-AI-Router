// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The queue-state emitter (ruling R2A-22): the proxy publishes its admission
// truth — the pairInFlight ledger, the stated slot ceiling, and the waits
// awaitLocalSlot actually imposed — as scheduler:queue-state notifications.
// These tests drive the emitter through the same calls the dispatch path makes
// (ledger notes and clears, ceiling-bearing capacity records, bounded slot
// waits) and read what lands on the recorded broker link, so a wiring mistake
// shows up here rather than only in a live drive.
//
// The pass takes `now` explicitly, like reapLedgers and the scheduler's
// apply*At pattern: the throttle floor and heartbeat pin without wall-clock
// sleeps, and only the awaitLocalSlot fold and the wake-loop tests pay real
// milliseconds.

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

const (
	// queueNode / queueModel / queueOtherModel key the emitter cases. The
	// spellings are the ledger's ExactID discipline, the same one
	// notePairDispatchLocked writes under.
	queueNode       = "host-uuid-q"
	queueModel      = "qwen3:0.6b"
	queueOtherModel = "qwen2.5:7b"
)

// newQueueStateProxy builds a proxy whose broker link is recorded, with one
// manual node and no upstream: the emitter reads the ledger and the node's
// capacity record, so nothing here needs an engine to answer.
func newQueueStateProxy(t *testing.T) (*Proxy, *facade, *recRW) {
	t.Helper()
	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(Node{
		ID:        queueNode,
		Addresses: []string{"127.0.0.1"},
		Port:      61434,
		Models:    []string{queueModel, queueOtherModel},
	})
	proxy := newTestProxy(ollama, NewCodec(link), disc, 61435)
	return proxy, proxy.soleFacade(), link
}

// setQueueNodeCeiling replaces the queue node's record with one whose engine
// states a slot pool, receipt-stamped at observedAt. AddManual replaces an
// existing entry wholesale, which is the point: the tests change one fact.
func setQueueNodeCeiling(t *testing.T, f *facade, slots int, observedAt time.Time) {
	t.Helper()
	total := slots
	f.discovery.AddManual(Node{
		ID:        queueNode,
		Addresses: []string{"127.0.0.1"},
		Port:      61434,
		Models:    []string{queueModel, queueOtherModel},
		Capacity: &noderec.EngineCapacity{
			ObservedAtUnix: observedAt.Unix(),
			SlotsTotal:     &total,
		},
	})
}

// queueDispatchOn counts one more live dispatch on the ledger cell, the way
// reserveCandidate does when it claims a node.
func queueDispatchOn(t *testing.T, proxy *Proxy, nodeID, model string) {
	t.Helper()
	proxy.priorityMu.Lock()
	defer proxy.priorityMu.Unlock()
	proxy.notePairDispatchLocked("ollama", nodeID, model)
}

// queueDispatchOff retires one, the way releaseReservation does when the
// request ends.
func queueDispatchOff(t *testing.T, proxy *Proxy, nodeID, model string) {
	t.Helper()
	proxy.priorityMu.Lock()
	defer proxy.priorityMu.Unlock()
	proxy.clearPairDispatchLocked("ollama", nodeID, model)
}

// queueStateFrames decodes every scheduler:queue-state notification the proxy
// wrote to its broker link, in order.
func queueStateFrames(t *testing.T, link *recRW) []schedulerwire.QueueState {
	t.Helper()
	var out []schedulerwire.QueueState
	for line := range bytes.SplitSeq([]byte(link.String()), []byte("\n")) {
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) == 0 {
			continue
		}
		var frame struct {
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		require.NoError(t, json.Unmarshal(trimmed, &frame), "decode frame %q", line)
		if frame.Method != schedulerwire.MethodQueueState {
			continue
		}
		var state schedulerwire.QueueState
		require.NoError(t, json.Unmarshal(frame.Params, &state), "decode queue state %q", frame.Params)
		out = append(out, state)
	}
	return out
}

// TestQueueState_LedgerEdge_EmitsLiveCount is the primary truth pin: a ledger
// move wakes the pass and the payload carries the live count for the exact key,
// sequenced from one. Two notes coalesced before one pass still arrive as the
// one truth at emit — the count, not the events.
func TestQueueState_LedgerEdge_EmitsLiveCount(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	now := time.Now()

	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(now)
	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(now.Add(2 * queueStateEmitFloor))

	got := queueStateFrames(t, link)
	require.Len(t, got, 2, "one frame per pass that moved or elapsed its heartbeat")
	assert.Equal(t, schedulerwire.QueueState{
		Engine: "ollama", Model: queueModel, HostUUID: queueNode,
		InFlightPair:    1,
		Seq:             1,
		EmittedAtUnixMs: now.UnixMilli(),
	}, got[0], "the first edge states the live count under the ledger's ExactID key")
	assert.Equal(t, 2, got[1].InFlightPair, "the second pass states the truth at emit, not a replay of the events")
	assert.Equal(t, uint64(2), got[1].Seq, "Seq is monotonic per key")
	assert.Nil(t, got[0].Ceiling, "a node stating no slots is no statement, not a stated zero")
	assert.Nil(t, got[0].WaitEmaMs, "no observed wait is no statement, not zero")
}

// TestQueueState_CeilingChange_EmitsNewStatement pins the ceiling edge: a node
// whose stated slot pool changes must reach the scheduler as a new statement
// (throttled, not skipped), and unstated must stay distinguishable from 2.
func TestQueueState_CeilingChange_EmitsNewStatement(t *testing.T) {
	proxy, facade, link := newQueueStateProxy(t)
	now := time.Now()
	setQueueNodeCeiling(t, facade, 2, now.Add(10*time.Minute))

	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(now)

	setQueueNodeCeiling(t, facade, 4, now.Add(10*time.Minute))
	proxy.emitQueueStates(now.Add(queueStateEmitFloor / 2))
	frames := queueStateFrames(t, link)
	require.Len(t, frames, 1, "a ceiling change inside the floor is held, not fired twice")

	proxy.emitQueueStates(now.Add(queueStateEmitFloor))
	frames = queueStateFrames(t, link)
	require.Len(t, frames, 2, "the changed ceiling is stated once the floor has passed")
	require.NotNil(t, frames[0].Ceiling, "the first pass had a stated ceiling")
	assert.Equal(t, 2, *frames[0].Ceiling)
	require.NotNil(t, frames[1].Ceiling)
	assert.Equal(t, 4, *frames[1].Ceiling, "the new statement supersedes the old")
}

// TestQueueState_Drain_EmitsFinalZeroOnce is the drained-pair contract: the
// scheduler must be able to tell "stated zero" from silence, so a drained pair
// gets exactly one final zero InFlightPair and then goes quiet — the stale
// expiry at the consumer reads as absent, and only that does.
func TestQueueState_Drain_EmitsFinalZeroOnce(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	now := time.Now()

	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(now)
	require.Len(t, queueStateFrames(t, link), 1)

	queueDispatchOff(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(now.Add(queueStateEmitFloor))
	proxy.emitQueueStates(now.Add(10 * queueStateEmitFloor))
	proxy.emitQueueStates(now.Add(queueStateHeartbeat * 2))

	frames := queueStateFrames(t, link)
	require.Len(t, frames, 2, "the drain earns exactly one final zero, then silence")
	assert.Equal(t, 1, frames[0].InFlightPair)
	assert.Zero(t, frames[1].InFlightPair, "the final statement of a drained pair is a stated zero")
	assert.Equal(t, uint64(2), frames[1].Seq)
}

// TestQueueState_EmitFloor_HoldsBackRapidFacts pins the throttle: a fact that
// arrives inside the floor is not dropped — the pass reports the wait it owes
// and states the fact when the floor has passed.
func TestQueueState_EmitFloor_HoldsBackRapidFacts(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	now := time.Now()

	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(now)
	require.Len(t, queueStateFrames(t, link), 1, "the first fact goes out at once")

	queueDispatchOff(t, proxy, queueNode, queueModel)
	retryIn := proxy.emitQueueStates(now.Add(queueStateEmitFloor / 2))
	assert.Empty(t, queueStateFrames(t, link)[1:], "the second fact waits for the floor")
	require.Positive(t, retryIn, "a held fact reports when it is owed")
	assert.LessOrEqual(t, retryIn, queueStateEmitFloor)

	proxy.emitQueueStates(now.Add(queueStateEmitFloor))
	frames := queueStateFrames(t, link)
	require.Len(t, frames, 2, "the held fact is stated when the floor has passed")
	assert.Zero(t, frames[1].InFlightPair)
}

// TestQueueState_Heartbeat_ReaffirmsLivePairs pins the heartbeat: with no
// ledger or ceiling movement, every live pair is re-stated once the heartbeat
// is due — that re-statement is what keeps the consumer's freshness window
// open for a pair whose single long request never moves the count.
func TestQueueState_Heartbeat_ReaffirmsLivePairs(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	now := time.Now()

	queueDispatchOn(t, proxy, queueNode, queueModel)
	queueDispatchOn(t, proxy, queueNode, queueOtherModel)
	proxy.emitQueueStates(now)
	require.Len(t, queueStateFrames(t, link), 2, "both live pairs are stated on first sight")

	proxy.emitQueueStates(now.Add(queueStateHeartbeat - time.Millisecond))
	assert.Len(t, queueStateFrames(t, link), 2, "an unchanged pair re-states no early")

	proxy.emitQueueStates(now.Add(queueStateHeartbeat))
	frames := queueStateFrames(t, link)
	require.Len(t, frames, 4, "the heartbeat covers every live pair")
	assert.Equal(t, []uint64{2, 2}, []uint64{frames[2].Seq, frames[3].Seq}, "re-affirmations carry the next Seq")
	assert.Equal(t, frames[0].Engine+frames[0].Model, frames[2].Engine+frames[2].Model)
	assert.Equal(t, frames[1].Engine+frames[1].Model, frames[3].Engine+frames[3].Model)
}

// TestQueueState_AdmittedWait_FoldsMeasuredWaitEma is the wait seam: a slot
// wait that admission completed is measured and folded, and the pair's next
// statement carries it. A drive needs to see the wait awaitLocalSlot imposed,
// not infer that one must have happened.
func TestQueueState_AdmittedWait_FoldsMeasuredWaitEma(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	oldPoll := slotWaitPollInterval
	slotWaitPollInterval = 5 * time.Millisecond
	t.Cleanup(func() { slotWaitPollInterval = oldPoll })

	// One live claim against a ceiling of 1: the joiner must wait for it.
	queueDispatchOn(t, proxy, queueNode, queueModel)
	done := make(chan error, 1)
	key := schedulerwire.ModelKey{Engine: "ollama", Model: queueModel}
	go func() {
		done <- proxy.awaitLocalSlot(context.Background(), queueNode, key, 1)
	}()
	time.Sleep(40 * time.Millisecond)
	queueDispatchOff(t, proxy, queueNode, queueModel)
	require.NoError(t, <-done, "the waiter is admitted once the cell frees")

	proxy.priorityMu.Lock()
	ema := proxy.slotWaits[dispatchPair{engine: "ollama", nodeID: queueNode, model: queueModel}]
	proxy.priorityMu.Unlock()
	require.Equal(t, 1, ema.samples, "a completed wait is one folded sample")
	assert.GreaterOrEqual(t, ema.meanMs, 30.0, "the sample is the measured wait, not a guess")
	assert.Less(t, ema.meanMs, 5_000.0)

	// The admitted joiner's dispatch is then counted, as reserveCandidate
	// counts it, and the pair's next statement carries the measured wait.
	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(time.Now())
	frames := queueStateFrames(t, link)
	require.NotEmpty(t, frames)
	last := frames[len(frames)-1]
	require.NotNil(t, last.WaitEmaMs, "the pair's statement carries the measured wait")
	assert.InDelta(t, ema.meanMs, *last.WaitEmaMs, 0.001)
}

// TestQueueState_InstantAdmission_StatesNoWait pins that an unimpeded check —
// admission with no poll at all — is not a wait sample. Folding zero-wait
// admissions would dilute the one number that says "this pair made joiners
// wait", and absent (nil) is how "never observed a wait" must read.
func TestQueueState_InstantAdmission_StatesNoWait(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)

	require.NoError(t, proxy.awaitLocalSlot(context.Background(), queueNode,
		schedulerwire.ModelKey{Engine: "ollama", Model: queueModel}, 4))

	proxy.priorityMu.Lock()
	_, folded := proxy.slotWaits[dispatchPair{engine: "ollama", nodeID: queueNode, model: queueModel}]
	proxy.priorityMu.Unlock()
	assert.False(t, folded, "an admission that never polled folded no wait")

	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(time.Now())
	frames := queueStateFrames(t, link)
	require.Len(t, frames, 1)
	assert.Nil(t, frames[0].WaitEmaMs, "an unobserved wait stays a key that is not there")
}

// TestQueueState_AgedWaitStatement_GoesQuiet pins the "recent window" half of
// WaitEmaMs: a wait the pair has not re-measured inside the statement window
// is no longer a statement — stale is absent, never a frozen number.
func TestQueueState_AgedWaitStatement_GoesQuiet(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	now := time.Now()

	proxy.noteSlotWait(dispatchPair{engine: "ollama", nodeID: queueNode, model: queueModel}, 400*time.Millisecond)
	queueDispatchOn(t, proxy, queueNode, queueModel)

	proxy.emitQueueStates(now)
	proxy.emitQueueStates(now.Add(queueWaitStatementWindow + queueStateHeartbeat))

	frames := queueStateFrames(t, link)
	require.Len(t, frames, 2, "the wait going quiet is itself a change, stated once")
	require.NotNil(t, frames[0].WaitEmaMs, "a fresh wait is stated")
	assert.Nil(t, frames[1].WaitEmaMs, "a wait past the statement window is no statement, never a frozen number")

	proxy.priorityMu.Lock()
	ema, kept := proxy.slotWaits[dispatchPair{engine: "ollama", nodeID: queueNode, model: queueModel}]
	proxy.priorityMu.Unlock()
	require.True(t, kept, "aging the statement does not drop the evidence; the ledger reap owns that")
	assert.Equal(t, 1, ema.samples)
}

// TestQueueState_BrokerLinkFailure_LeavesTheRequestAlone mirrors the
// observation emitter's pin: a broker link that will not take the notification
// must never disturb a request. The emitter writes from its own goroutine, so
// the request path cannot even see the failure — this proves it.
func TestQueueState_BrokerLinkFailure_LeavesTheRequestAlone(t *testing.T) {
	engine := ollamaNativeStreamEngine(t, 40*time.Millisecond)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "serving-node", engine.URL, queueModel))
	proxy := newTestProxy(ollama, NewCodec(brokenBrokerLink{}), disc, 61435)

	queueDispatchOn(t, proxy, "serving-node", queueModel)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for range 8 {
			proxy.emitQueueStates(time.Now())
			queueDispatchOff(t, proxy, "serving-node", queueModel)
			queueDispatchOn(t, proxy, "serving-node", queueModel)
		}
		proxy.emitQueueStates(time.Now())
	}()

	rec := httptest.NewRecorder()
	proxy.soleFacade().handleHTTP(rec, nativeStreamRequest(t, queueModel))

	require.Equal(t, http.StatusOK, rec.Code, "a broker link that refuses notifications still served the request")
	<-done
}

// TestQueueState_LedgerEdge_WakesTheEmitter pins the wiring, not just the
// pass: with the heartbeat set far out, a ledger note alone must bring a
// statement to the link — the edge signal, not the timer, is the truth carrier.
func TestQueueState_LedgerEdge_WakesTheEmitter(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	oldBeat := queueStateHeartbeat
	queueStateHeartbeat = time.Minute
	t.Cleanup(func() { queueStateHeartbeat = oldBeat })

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go proxy.runQueueStateEmitter(ctx)

	queueDispatchOn(t, proxy, queueNode, queueModel)

	deadline := time.After(5 * time.Second)
	for range 200 {
		if len(queueStateFrames(t, link)) > 0 {
			cancel()
			return
		}
		select {
		case <-deadline:
			require.FailNow(t, "a ledger edge did not wake the emitter ahead of the heartbeat")
		case <-time.After(25 * time.Millisecond):
		}
	}
}

// TestQueueState_EmissionCarriesOnlyQueueFacts is the privacy pin at the
// proxy boundary: the frame carries exactly the R2A-22 field set, and the
// only strings on it are the keying tuple.
func TestQueueState_EmissionCarriesOnlyQueueFacts(t *testing.T) {
	proxy, facade, link := newQueueStateProxy(t)
	setQueueNodeCeiling(t, facade, 3, time.Now().Add(10*time.Minute))
	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(time.Now())

	// The emitted frame, decoded as the wire sees it rather than as the struct.
	var emitted string
	for line := range bytes.SplitSeq([]byte(link.String()), []byte("\n")) {
		if strings.Contains(string(line), schedulerwire.MethodQueueState) {
			emitted = strings.TrimSpace(string(line))
		}
	}
	require.NotEmpty(t, emitted, "the edge reached the broker link")
	var frame struct {
		Params map[string]json.RawMessage `json:"params"`
	}
	require.NoError(t, json.Unmarshal([]byte(emitted), &frame))

	want := map[string]bool{"ceiling": true, "emittedAtUnixMs": true, "engine": true,
		"hostUuid": true, "inFlightPair": true, "model": true, "seq": true, "waitEmaMs": true}
	for key := range frame.Params {
		assert.True(t, want[key], "the payload carries %q, which is not an R2A-22 field", key)
	}
	for _, required := range []string{"engine", "model", "hostUuid", "inFlightPair", "seq", "emittedAtUnixMs", "ceiling"} {
		assert.Contains(t, frame.Params, required, "the stated fact %q must ride", required)
	}
	assert.NotContains(t, frame.Params, "waitEmaMs", "an unobserved wait stays a key that is not there")

	// The same set derived from the struct, so a field added to
	// schedulerwire.QueueState without amending R2A-22 fails here too.
	queueType := reflect.TypeOf(schedulerwire.QueueState{})
	fromStruct := make(map[string]bool)
	for _, field := range reflect.VisibleFields(queueType) {
		if tag := strings.Split(field.Tag.Get("json"), ",")[0]; tag != "" && tag != "-" {
			fromStruct[tag] = true
		}
	}
	assert.Equal(t, want, fromStruct, "the wire type itself grew past R2A-22")

	// The only strings on the wire are the keying tuple. A count, a sequence,
	// and wall time are all numbers, so naming the three string fields closes
	// the content door outright — the same shape the observation pin uses.
	for key, raw := range frame.Params {
		var value string
		if json.Unmarshal(raw, &value) != nil {
			continue
		}
		assert.Contains(t, []string{"engine", "model", "hostUuid"}, key,
			"%s carries a string, and only the keying tuple may", key)
	}
}

// TestQueueStateLedgerReap_PrunesIdleWaitEmaAndEmitState bounds the two new
// stores the same way the ledger reaper bounds the others: a drained pair's
// wait EMA and emission bookkeeping rotate out once the pair is idle, while a
// live pair's never do.
func TestQueueStateLedgerReap_PrunesIdleWaitEmaAndEmitState(t *testing.T) {
	proxy, _, link := newQueueStateProxy(t)
	now := time.Now()

	// Drained: emitted, zeroed, waited on.
	queueDispatchOn(t, proxy, queueNode, queueModel)
	proxy.noteSlotWait(dispatchPair{engine: "ollama", nodeID: queueNode, model: queueModel}, 250*time.Millisecond)
	proxy.emitQueueStates(now)
	queueDispatchOff(t, proxy, queueNode, queueModel)
	proxy.emitQueueStates(now.Add(queueStateEmitFloor))
	require.Len(t, queueStateFrames(t, link), 2)

	// Live: two dispatches, still counted.
	queueDispatchOn(t, proxy, queueNode, queueOtherModel)
	queueDispatchOn(t, proxy, queueNode, queueOtherModel)
	proxy.emitQueueStates(now.Add(2 * queueStateEmitFloor))

	proxy.reapLedgers(time.Now().Add(ledgerIdleTTL + time.Minute))

	proxy.priorityMu.Lock()
	_, waitKept := proxy.slotWaits[dispatchPair{engine: "ollama", nodeID: queueNode, model: queueModel}]
	_, emitKept := proxy.queueEmit[dispatchPair{engine: "ollama", nodeID: queueNode, model: queueModel}]
	liveEmit := proxy.queueEmit[dispatchPair{engine: "ollama", nodeID: queueNode, model: queueOtherModel}]
	proxy.priorityMu.Unlock()
	assert.False(t, waitKept, "a drained pair's wait EMA rotates out with the ledgers")
	assert.False(t, emitKept, "a drained pair's emission bookkeeping rotates out too")
	require.Equal(t, uint64(1), liveEmit.seq, "a live pair's state never rotates out")
}
