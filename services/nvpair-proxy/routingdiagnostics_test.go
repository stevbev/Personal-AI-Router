// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// safeBuffer is a bytes.Buffer a test can keep mounted as the slog writer
// while request goroutines (the ReverseProxy's copy path, the disconnect
// watcher) also log.
type safeBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *safeBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *safeBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// captureDebugLogs mounts a debug-level text handler for the duration of the
// test and returns what was written to it. The routing snapshot line is
// debug-level on purpose (routing detail stays below info), so a capture that
// does not ask for debug would silently prove nothing.
func captureDebugLogs(t *testing.T) *safeBuffer {
	t.Helper()
	out := &safeBuffer{}
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(out, &slog.HandlerOptions{Level: slog.LevelDebug})))
	t.Cleanup(func() { slog.SetDefault(previous) })
	return out
}

// rpcFrames decodes every newline-delimited frame the codec captured.
func rpcFrames(t *testing.T, rec *recRW) []map[string]any {
	t.Helper()
	var frames []map[string]any
	for _, line := range strings.Split(strings.TrimSpace(rec.String()), "\n") {
		if line == "" {
			continue
		}
		var frame map[string]any
		require.NoError(t, json.Unmarshal([]byte(line), &frame), "decode frame %q", line)
		frames = append(frames, frame)
	}
	return frames
}

// lastDiagnosticsResponse returns the result of the newest routing/diagnostics
// response on the wire. Tests call the method more than once to pin that the
// generation moves only when a snapshot is applied.
func lastDiagnosticsResponse(t *testing.T, rec *recRW) map[string]any {
	t.Helper()
	var result map[string]any
	for _, frame := range rpcFrames(t, rec) {
		candidate, _ := frame["result"].(map[string]any)
		if _, ok := candidate["engines"]; ok {
			result = candidate
		}
	}
	require.NotNil(t, result, "no routing/diagnostics response frame in %s", rec.String())
	return result
}

// firstEngineSnapshot returns the single engine entry of a diagnostics result.
func firstEngineSnapshot(t *testing.T, result map[string]any) map[string]any {
	t.Helper()
	engines, ok := result["engines"].([]any)
	require.True(t, ok, "engines section")
	require.Len(t, engines, 1, "one facade, one engine entry")
	entry, ok := engines[0].(map[string]any)
	require.True(t, ok, "engine entry")
	return entry
}

func TestInFlightLedger_RecordsTheHighestConcurrencyItHasSeenPerNodeAndModel(t *testing.T) {
	tc := anyCase(t)
	const (
		busyModel   = "busy-model"
		serialModel = "serial-model"
	)

	// The fake upstream is a barrier, not a sleep: it holds every request
	// until all three have arrived, so the three reservations provably
	// overlap and a peak that never rose above 1 cannot hide behind a
	// serialized fake.
	entered := make(chan string, 3)
	release := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if !assert.NoError(t, err, "read forwarded body") {
			return
		}
		var probe struct {
			Model string `json:"model"`
		}
		if err := json.Unmarshal(body, &probe); err != nil {
			assert.Fail(t, "decode forwarded body", "err", err)
			return
		}
		entered <- probe.Model
		<-release
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	disc := NewDiscovery()
	node := nodeFor(t, "engine", upstream.URL)
	node.Models = []string{busyModel, serialModel}
	disc.AddManual(node)
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"engine"})

	send := func(model string) (int, error) {
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello"}]}`, model)
		rec := httptest.NewRecorder()
		p.soleFacade().handleHTTP(rec, httptest.NewRequest(http.MethodPost, tc.inferencePath, strings.NewReader(body)))
		return rec.Code, nil
	}

	// Three requests for one model, all three inside the upstream at once.
	var wg sync.WaitGroup
	codes := make(chan int, 3)
	for range 3 {
		wg.Go(func() {
			code, _ := send(busyModel)
			codes <- code
		})
	}
	for range 3 {
		select {
		case got := <-entered:
			require.Equal(t, busyModel, got, "model of the concurrent request")
		case <-time.After(5 * time.Second):
			require.FailNow(t, "the fake upstream never held all three requests in flight at once")
		}
	}
	close(release)
	wg.Wait()
	for range 3 {
		require.Equal(t, http.StatusOK, <-codes, "concurrent request status")
	}

	// Two requests for another model on the same node, strictly one at a
	// time. A ledger that counted requests seen rather than concurrency
	// would read 2 here; the true observed peak is 1.
	for range 2 {
		code, err := send(serialModel)
		require.NoError(t, err, "serial request")
		require.Equal(t, http.StatusOK, code, "serial request status")
	}

	p.priorityMu.RLock()
	peakBusy := p.observedPeakPair[dispatchPair{engine: tc.profile.Name, nodeID: "engine", model: busyModel}]
	peakSerial := p.observedPeakPair[dispatchPair{engine: tc.profile.Name, nodeID: "engine", model: serialModel}]
	drained := len(p.pairInFlight)
	p.priorityMu.RUnlock()
	assert.Equal(t, 3, peakBusy, "observed peak for the (node, model) that ran three at once")
	assert.Equal(t, 1, peakSerial, "a model that only ever ran one at a time must not read its request total")
	assert.Zero(t, drained, "in-flight counts must drain when every request ends")

	// The peak is a measurement that outlives scheduler state: a new
	// snapshot clears the claim reservations, never the peaks, and under
	// R2A-15 it no longer touches the live dispatch counts either. Only a
	// proxy restart resets the peaks.
	p.SetPriority([]string{"engine"})
	p.priorityMu.RLock()
	peakAfterSnapshot := p.observedPeakPair[dispatchPair{engine: tc.profile.Name, nodeID: "engine", model: busyModel}]
	liveAfterSnapshot := len(p.pairInFlight)
	p.priorityMu.RUnlock()
	assert.Equal(t, 3, peakAfterSnapshot, "a priority snapshot must not reset the observed peak")
	assert.Zero(t, liveAfterSnapshot, "live counts are zero because every request has completed and released; the snapshot no longer clears them (R2A-15)")
}

// A throttled routing snapshot copies nodeactivity.Reporter's coalesced
// interval: with traffic on the routing path, one line per interval, never
// one per request.
func TestRoutingSnapshot_LogsOncePerInterval(t *testing.T) {
	logs := captureDebugLogs(t)
	p := prProxy(t, "a")
	frozen := time.Unix(1700000000, 0)
	p.snapshot.now = func() time.Time { return frozen }

	p.logRoutingSnapshotIfDue()
	p.logRoutingSnapshotIfDue()
	require.Equal(t, 1, strings.Count(logs.String(), "proxy routing snapshot"),
		"two checks inside one interval must coalesce into one line")

	frozen = frozen.Add(routingSnapshotInterval)
	p.logRoutingSnapshotIfDue()
	assert.Equal(t, 2, strings.Count(logs.String(), "proxy routing snapshot"),
		"a fresh interval must produce a fresh line")
}

func TestRoutingDiagnostics_ReportsTheAppliedGenerationReservationsAndCooling(t *testing.T) {
	tc := anyCase(t)
	disc := NewDiscovery()
	a, b := prNode("a"), prNode("b")
	// b carries a capacity record whose unreported counters must stay
	// unreported on the way out; a carries none at all.
	b.Capacity = &noderec.EngineCapacity{Engine: tc.profile.Name, SlotsTotal: capacityInt(4)}
	disc.AddManual(a)
	disc.AddManual(b)
	rec := &recRW{}
	p := newTestProxy(tc.profile, NewCodec(rec), disc, 11435)

	id := json.RawMessage(`70`)
	p.handleMessage(&Message{
		JSONRPC: "2.0",
		ID:      &id,
		Method:  "node/set-priority",
		Params:  json.RawMessage(`{"generation":7,"nodes":["a","b"]}`),
	})

	// A dispatch against the applied snapshot, and a node in cooldown.
	_, held := p.reserveCandidate(p.soleFacade(), "diag-model", reservationCandidates("a", "b"))
	require.True(t, held.held, "no reservation was taken against the snapshot")
	now := time.Now()
	p.noteNoFirstByte("b", now)

	p.handleMessage(&Message{JSONRPC: "2.0", ID: &id, Method: "routing/diagnostics"})

	result := lastDiagnosticsResponse(t, rec)
	assert.Equal(t, float64(7), result["generation"], "the applied priority generation")
	assert.NotEmpty(t, result["appliedAt"], "the time that generation was applied")
	assert.NotEqual(t, "0001-01-01T00:00:00Z", result["appliedAt"], "appliedAt must name the snapshot, not the zero time")

	entry := firstEngineSnapshot(t, result)
	assert.Equal(t, tc.profile.Name, entry["engine"], "engine name")
	assert.Equal(t, []any{"a", "b"}, entry["order"], "the scheduler's ordered node ids")
	assert.Equal(t, []any{map[string]any{"nodeId": "a", "count": float64(1)}}, entry["reservations"],
		"the optimistic reservation taken above")

	cooling, ok := entry["cooling"].([]any)
	require.True(t, ok, "cooling section")
	require.Len(t, cooling, 1, "cooling entries (%v)", cooling)
	stamp, ok := cooling[0].(map[string]any)
	require.True(t, ok, "cooling entry")
	assert.Equal(t, "b", stamp["nodeId"], "cooling node id")
	until, ok := stamp["untilUnix"].(float64)
	require.True(t, ok, "cooling untilUnix")
	assert.WithinDuration(t, now.Add(candidateCooldown), time.Unix(int64(until), 0), 5*time.Second,
		"cooling expiry is the proxy's own cooldown stamp")

	// Capacity is relayed, never rewritten: a and b each get a row, a's
	// absence stays an absence, and b's unreported counters are absent
	// rather than zero-filled.
	capacity, ok := entry["capacity"].([]any)
	require.True(t, ok, "capacity section")
	require.Len(t, capacity, 2, "one row per discovered node (%v)", capacity)
	rowA, ok := capacity[0].(map[string]any)
	require.True(t, ok, "capacity row")
	assert.Equal(t, "a", rowA["nodeId"], "capacity row node id")
	assert.NotContains(t, rowA, "capacity", "a node stating nothing must not gain a capacity object")
	rowB, ok := capacity[1].(map[string]any)
	require.True(t, ok, "capacity row")
	assert.Equal(t, "b", rowB["nodeId"], "capacity row node id")
	record, ok := rowB["capacity"].(map[string]any)
	require.True(t, ok, "b's capacity record")
	assert.Equal(t, float64(4), record["slotsTotal"], "b's stated slot ceiling")
	assert.NotContains(t, record, "slotsInUse", "an unreported counter must stay unreported, not become zero")

	// Observed peaks ride the same response: the reservation above is the
	// only dispatch, so its (node, model) peak is 1.
	assert.Equal(t, []any{map[string]any{"nodeId": "a", "model": "diag-model", "peak": float64(1)}},
		entry["observedPeak"], "observed peaks from the ledger")

	// The generation is the snapshot's counter, not a private one: it
	// survived the reservation, the cooldown stamp, and one diagnostics
	// call unchanged, and moves exactly when a snapshot is applied.
	id2 := json.RawMessage(`71`)
	p.handleMessage(&Message{
		JSONRPC: "2.0",
		ID:      &id2,
		Method:  "node/set-priority",
		Params:  json.RawMessage(`{"generation":9,"nodes":["b","a"]}`),
	})
	p.handleMessage(&Message{JSONRPC: "2.0", ID: &id2, Method: "routing/diagnostics"})

	after := lastDiagnosticsResponse(t, rec)
	assert.Equal(t, float64(9), after["generation"], "the generation moves only with an applied snapshot")
	afterEntry := firstEngineSnapshot(t, after)
	assert.Equal(t, []any{"b", "a"}, afterEntry["order"], "the new snapshot's order")
	assert.Empty(t, afterEntry["reservations"], "a new snapshot clears the reservations, and the dump says so")
}

// TestRoutingDiagnostics_NeverIncludesPromptMessageOrBodyContent is the
// logging rule as a test: prompt, message, and body content may not reach the
// RPC, the coalesced log line, or any other outbound frame, while the
// operational metadata the instruments exist to carry is present.
func TestRoutingDiagnostics_NeverIncludesPromptMessageOrBodyContent(t *testing.T) {
	const marker = "SECRETCANARY-8f2a17-do-not-log"
	tc := anyCase(t)

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer upstream.Close()

	disc := NewDiscovery()
	node := nodeFor(t, "engine", upstream.URL)
	node.Models = []string{"canary-model"}
	disc.AddManual(node)
	rec := &recRW{}
	p := newTestProxy(tc.profile, NewCodec(rec), disc, tc.profile.FacadePort)
	p.SetPriority([]string{"engine"})
	logs := captureDebugLogs(t)

	// A marker in every content slot a routed request carries: the model
	// field stays clean so the instruments still have something to show.
	body := fmt.Sprintf(
		`{"model":"canary-model","prompt":"%s","messages":[{"role":"user","content":"%s"}]}`, marker, marker)
	httpRec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(httpRec, httptest.NewRequest(http.MethodPost, tc.inferencePath, strings.NewReader(body)))
	require.Equal(t, http.StatusOK, httpRec.Code, "routed request status")

	id := json.RawMessage(`72`)
	p.handleMessage(&Message{JSONRPC: "2.0", ID: &id, Method: "routing/diagnostics"})

	// Positive control first: the same request path must actually have
	// produced the snapshot line, or the negative assertions below prove
	// nothing about it.
	line := logs.String()
	require.Contains(t, line, "proxy routing snapshot", "the 30 s snapshot line did not run on this path")
	require.Contains(t, line, "canary-model", "the snapshot line must still carry model names")
	// The per-decision line gained model + ordered candidate IDs in this task;
	// without this assertion those two fields could silently stop being written
	// and only the diagnostics RPC would stay provably readable.
	require.Contains(t, line, "resolveCandidates resolved", "the per-decision line did not run for a routed request")
	require.Contains(t, line, "model=canary-model", "the per-decision line must name the requested model")
	require.Contains(t, line, "candidate_ids=", "the per-decision line must list ordered candidate IDs, not just counts")
	assert.NotContains(t, line, marker, "the 30 s log line carries request content")

	// And nothing the proxy writes to the broker, response frames
	// included, may carry it either.
	assert.NotContains(t, rec.String(), marker, "an outbound JSON-RPC frame carries request content")

	result := lastDiagnosticsResponse(t, rec)
	entry := firstEngineSnapshot(t, result)
	assert.Equal(t, []any{map[string]any{"nodeId": "engine", "model": "canary-model", "peak": float64(1)}},
		entry["observedPeak"], "the ledger still records its numbers while content stays out")
}
