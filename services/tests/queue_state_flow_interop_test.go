// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Cross-process queue-state flow (ruling R2A-22). A real nvpair-proxy answers
// a small concurrent burst through its facade, with a slot ceiling stated for
// the serving node so its admission wait is real, and the scheduler:queue-
// state statements its ledger produces travel — the way the broker carries
// them, verbatim — to a real nvpair-job-scheduler binary, which stores them
// and surfaces them on scheduler:get-status. This is the five-drive lesson
// made testable end to end: the queue facts the estimator could never infer
// from engine occupancy now arrive as the proxy's own truth, with stated
// zeroes distinguishable from silence.
//
// The burst is sized against the ceiling of 1, and its sequencing is gated:
// request 1 goes first, and the joiners are fired only once the proxy's own
// first statement says InFlightPair >= 1 — proof the slot is held. Each
// joiner's first awaitLocalSlot read then provably sees the pair occupied,
// polls at the 250 ms production interval, and folds a real admission wait,
// so the wait EMA on the wire is measured, not assumed. (A lockstep burst
// would leave that to goroutine luck inside a microsecond check-then-act
// window the product deliberately does not close.) Should the product's own
// 250 ms emit floor coalesce a folded wait away before it reaches the wire,
// one restatement request — fired only after the burst has drained with the
// wait still unstated — puts it back on the wire (see the completion case
// below). The old-consumer tolerance
// pin rides alongside: notifications for a method a scheduler has never heard
// of (which is exactly what this one is for a pre-R2A-22 intake during a
// rolling upgrade) must leave the process healthy, answering, and unmodified
// in its other stores.
package tests

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// queueStateBurst is how many requests the burst drives. Three is the minimum
// that produces a second waiter while the ceiling holds one slot — request 1
// plus the two joiners the gate fires — and small enough that the whole burst
// finishes in a few stream holds.
const queueStateBurst = 3

// queueStateCapacity stamps the serving node with a stated slot pool of 1 and
// a fresh receipt — the manual-node shape of "this engine states a ceiling".
// slotsInUse stays unstated on purpose: the pre-dispatch 429 verdict needs it,
// and its absence keeps the burst on the waiting path the test is about.
func queueStateCapacity() map[string]any {
	return map[string]any{
		"observedAtUnix": time.Now().Unix(),
		"slotsTotal":     1,
	}
}

// postQueueStateRequest sends one streaming chat completion and reads the
// whole response.
func postQueueStateRequest(t *testing.T, facadePort int) {
	t.Helper()
	client := &http.Client{Timeout: 25 * time.Second}
	t.Cleanup(client.CloseIdleConnections)
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi"}],"stream":true}`, streamingUsageModel)
	response, err := client.Post(
		fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", facadePort),
		"application/json", strings.NewReader(body))
	require.NoError(t, err, "post streaming request")
	defer func() { _ = response.Body.Close() }()
	got, err := io.ReadAll(response.Body)
	require.NoError(t, err, "read streaming response")
	require.Equal(t, http.StatusOK, response.StatusCode, "facade response body: %s", got)
}

// TestProxy_QueueStateOfADrivenBurstReachesTheScheduler is the cross-process
// pin: a real burst through the real proxy produces statements a real
// scheduler stores — ledger counts that bracket the burst, the stated ceiling,
// a wait EMA past zero because the ceiling made joiners wait — and the drained
// pair's final zero lands as a stated zero, which is what lets the scheduler
// tell "empty" from "never heard of it".
func TestProxy_QueueStateOfADrivenBurstReachesTheScheduler(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy and scheduler binaries and binds a live facade port; skipped under -short")
	}
	schedulerIn, schedulerMsgs, cleanupScheduler := startSchedulerProc(t, "--interval", "1h")
	t.Cleanup(cleanupScheduler)
	waitForMethod(t, schedulerMsgs, "ready", 10*time.Second)

	engine := observationFlowEngine(t)
	facadePort, proxyMsgs, _ := startUsageProxyWithStdin(t, portOfURL(t, engine.URL), map[string]any{
		"capacity": queueStateCapacity(),
	})
	// The manual node's add (with its capacity record) was answered inside
	// the helper, so the ceiling is in place before the burst starts.

	// Request 1 goes first, alone: the gate below needs its in-flight edge.
	// Every request signals its own completion — deferred so a failed request
	// still counts, because the restatement trigger needs every request
	// accounted for, not every request successful. The buffer holds every
	// request the burst can spawn, including the one restatement below.
	var wg sync.WaitGroup
	completed := make(chan struct{}, queueStateBurst+1)
	post := func() {
		defer func() { completed <- struct{}{} }()
		postQueueStateRequest(t, facadePort)
	}
	spawn := func() { wg.Go(post) }
	spawn()

	// Collect every queue-state statement the burst produced, relaying each
	// to the scheduler exactly as the broker would — verbatim params, same
	// order — with one gate in the middle. The first statement with
	// InFlightPair >= 1 is the proxy's own proof that request 1 holds the
	// slot; the joiners are fired only then, while request 1's stream hold
	// still covers their first check, so each joiner's first awaitLocalSlot
	// read provably sees the pair occupied, polls at the 250 ms production
	// interval, and folds a real admission wait. A lockstep burst leaves that
	// to goroutine luck inside a microsecond check-then-act window the
	// product deliberately does not close.
	//
	// The stop is a zero accepted only once a measured wait has been stated
	// (by this statement or an earlier one), not the first zero: request 1's
	// drain zero lands on a 250 ms-floor retry tick that can fire before the
	// joiners' folded wait reaches the wire. Stopping at the first zero would
	// collect a burst whose measured wait never got stated; holding the loop
	// until a zero arrives with a wait stated keeps the wait-carrying
	// statements — and the drained zero that proves the pair emptied — on the
	// wire. If a folded wait never reaches the wire at all, the restatement
	// driver in the completion case below fires one more request to state it.
	var (
		states     []schedulerwire.QueueState
		gated      bool
		waitStated bool
		restated   bool
		doneCount  int
		finalZero  bool
		collector  = time.After(15 * time.Second)
	)
	// statementDump renders each collected statement's seq, in-flight count,
	// and wait EMA as readable text. The collector timeout below is the real
	// "a folded wait never reached the wire" failure path — the loop's stop
	// condition only fires once a wait HAS been stated — so a timeout reports
	// with these values instead of raw pointers.
	statementDump := func() string {
		var lines []string
		for _, state := range states {
			wait := "nil"
			if state.WaitEmaMs != nil {
				wait = fmt.Sprintf("%.1f", *state.WaitEmaMs)
			}
			lines = append(lines, fmt.Sprintf("seq=%d inFlight=%d waitEmaMs=%s", state.Seq, state.InFlightPair, wait))
		}
		return strings.Join(lines, "; ")
	}
	for !finalZero {
		select {
		case msg, ok := <-proxyMsgs:
			require.True(t, ok, "proxy stream closed before the queue drained")
			if msg.Method != schedulerwire.MethodQueueState {
				continue
			}
			var state schedulerwire.QueueState
			require.NoError(t, json.Unmarshal(msg.Params, &state), "decode queue-state params %s", msg.Params)
			// Nothing but queue facts crosses the process boundary: this is
			// the byte frame as the relay sees it.
			assert.NotContains(t, string(msg.Params), "messages", "the request never rides a queue statement")
			writeRawFrame(t, schedulerIn,
				`{"jsonrpc":"2.0","method":"`+schedulerwire.MethodQueueState+`","params":`+string(msg.Params)+`}`)
			states = append(states, state)
			if state.WaitEmaMs != nil {
				waitStated = true
			}
			if !gated {
				if state.InFlightPair >= 1 {
					gated = true
					for range queueStateBurst - 1 {
						spawn()
					}
				}
				continue
			}
			finalZero = state.InFlightPair == 0 && waitStated
		case <-completed:
			doneCount++
			// Restatement driver — the one deviation from a pure three-request
			// burst. The burst is over but no measured wait ever reached the
			// wire: the product's 250 ms emit floor can coalesce a joiner's
			// dispatch edge away (its retry tick finds the pair already drained),
			// so a wait the proxy DID fold goes unstated and the pair falls
			// silent. Every request has returned, so the pair is quiet; one more
			// request is admitted at once and its dispatch edge restates the
			// folded wait, giving the zero-then-wait stop above a final zero to
			// land on. One shot only — a pair the wire already carried needs no
			// second driving.
			if doneCount == queueStateBurst && !waitStated && !restated {
				restated = true
				spawn()
			}
		case <-collector:
			require.FailNow(t, "no final zero arrived within the window", "states so far: %s", statementDump())
		}
	}
	wg.Wait()

	require.NotEmpty(t, states, "a driven burst must produce at least one statement")
	var maxInFlight int
	for i, state := range states {
		assert.Equal(t, "ollama", state.Engine, "the ledger's engine spelling is the proxy's own")
		assert.Equal(t, streamingUsageModel, state.Model, "the ledger's model spelling is the request's ExactID")
		assert.Equal(t, "stream-engine", state.HostUUID, "the ledger's node spelling is the routing id")
		assert.Positive(t, state.Seq, "Seq starts at one")
		if i > 0 {
			assert.Greater(t, state.Seq, states[i-1].Seq, "Seq is monotonic per key across processes")
		}
		require.NotNil(t, state.Ceiling, "the node stated a slot pool, so every statement states it too")
		assert.Equal(t, 1, *state.Ceiling, "the stated ceiling is the one the capacity record carries")
		assert.GreaterOrEqual(t, state.InFlightPair, 0)
		assert.LessOrEqual(t, state.InFlightPair, queueStateBurst)
		if state.InFlightPair > maxInFlight {
			maxInFlight = state.InFlightPair
		}
	}
	assert.GreaterOrEqual(t, maxInFlight, 1, "at least one statement caught the burst in flight")
	assert.Zero(t, states[len(states)-1].InFlightPair, "the pair's last word is a stated zero")

	// The final statement before the zero: two joiners paid real admission
	// waits against a ceiling of 1, so the wait EMA they folded is stated and
	// positive on at least the later statements. A burst that folded no wait
	// cannot reach here — the collect loop stops only once a wait is stated,
	// and the collector timeout above is that failure path.
	for _, state := range states {
		if state.WaitEmaMs != nil {
			require.Positive(t, *state.WaitEmaMs,
				"the ceiling made joiners wait at slotWaitPollInterval resolution, so the EMA is measured, not zero")
		}
	}

	// The scheduler, fed only through the relay-shaped frames above, now
	// believes the queue: stated zero present (not absent), ceiling carried,
	// wait carried.
	writeRawFrame(t, schedulerIn, `{"jsonrpc":"2.0","id":97,"method":"scheduler:get-status"}`)
	status := waitForResponseID(t, schedulerMsgs, 97, 10*time.Second)
	require.Nil(t, status.Error, "scheduler:get-status")
	var result struct {
		QueueStates map[string]map[string]map[string]struct {
			InFlightPair int      `json:"inFlightPair"`
			Ceiling      *int     `json:"ceiling"`
			WaitEmaMs    *float64 `json:"waitEmaMs"`
			Seq          uint64   `json:"seq"`
		} `json:"queueStates"`
	}
	require.NoError(t, json.Unmarshal(status.Result, &result), "decode scheduler:get-status result")

	stored, ok := result.QueueStates["ollama"][streamingUsageModel]["stream-engine"]
	require.True(t, ok, "the final zero must be a present, stated entry: %s", status.Result)
	assert.Zero(t, stored.InFlightPair, "the drained pair reads as a stated zero")
	require.NotNil(t, stored.Ceiling, "the scheduler stored the stated ceiling")
	assert.Equal(t, 1, *stored.Ceiling)
	require.NotNil(t, stored.WaitEmaMs, "the scheduler stored the measured wait")
	assert.Equal(t, states[len(states)-1].Seq, stored.Seq, "the newest statement is what stands, stale-over-newer impossible")

	// Absent is not zero, cross-process: a model nobody drove is not in the
	// section at all — never a zeroed neighbor.
	neighbors := result.QueueStates["ollama"]
	for model := range neighbors {
		assert.Equal(t, streamingUsageModel, model, "a queue-state neighbor arrived for a model this test never requested")
	}
}

// TestScheduler_UnknownNotificationLeavesItServing is the old-consumer mixed-
// version pin for the queue-state wire: a scheduler intake without the method
// — which is exactly what a pre-R2A-22 scheduler is when a newer proxy (or a
// broker beside one) states queue truth — must ignore the notification on the
// same default path as any unknown, and stay healthy, answering, and
// unmodified. If a queued unknown ever poisoned the read loop or was
// partially stored, drive 6's upgrade window would lose the scheduler itself.
func TestScheduler_UnknownNotificationLeavesItServing(t *testing.T) {
	schedulerIn, msgs, cleanup := startSchedulerProc(t, "--interval", "1h")
	t.Cleanup(cleanup)
	waitForMethod(t, msgs, "ready", 10*time.Second)

	// A method name no intake has ever claimed, sent with a payload shaped
	// like a queue statement and like nothing else: the default branch is
	// what an old scheduler runs here.
	writeRawFrame(t, schedulerIn,
		`{"jsonrpc":"2.0","method":"`+schedulerwire.MethodQueueState+`-from-the-future","params":{"engine":"ollama","model":"m","hostUuid":"h","inFlightPair":4}}`)
	// And one shaped notification the OLD intake also ignores (no method of
	// that name exists before R2A-22): the real frame, ignored verbatim.
	writeRawFrame(t, schedulerIn,
		`{"jsonrpc":"2.0","method":"scheduler:queue-state","params":{"engine":"ollama","model":"m","hostUuid":"h","inFlightPair":4,"seq":1}}`)

	// The process still answers, and the ignored payload touched no store:
	// a pre-R2A-22 status has no queueStates section at all, so the pin is
	// that the response arrives clean — the loop never died on the unknown.
	writeRawFrame(t, schedulerIn, `{"jsonrpc":"2.0","id":7,"method":"scheduler:get-status"}`)
	status := waitForResponseID(t, msgs, 7, 10*time.Second)
	require.Nil(t, status.Error, "scheduler:get-status after unknown notifications")

	// And it keeps working: a nodes-changed after the unknowns still drives
	// a ranking, so the read loop survived both shapes intact.
	writeRawFrame(t, schedulerIn, `{"jsonrpc":"2.0","method":"discovery:nodes-changed","params":[{"hostUuid":"a"},{"hostUuid":"b"}]}`)
	priority := waitForPriorityPair(t, msgs, 5*time.Second)
	assert.NotEmpty(t, priority["ollama"].Nodes, "the ranking loop survived an unknown notification")
}
