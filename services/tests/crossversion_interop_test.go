// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Cross-version interop tests for the stage-2 priority wire surface
// (design spec §8: "older-node frame decoding as unknown rather than zero,
// and generation/redelivery behavior"). Each drives the real broker and the
// real proxy across process boundaries against a wire-level scheduler fixture
// (testdata/fakescheduler) and, where a pre-stage-2 proxy is the subject, a
// passthrough proxy fixture (testdata/fakeproxy) that answers
// model/set-priority with method-not-found exactly as a build without the
// method would.
//
//   - TestInterop_OldSchedulerFramesStillRoute: a scheduler that only ever
//     emitted node-wide schedule:priority (the stage-1 feed) must still drive
//     correct proxy routing. No model frame is ever required.
//   - TestInterop_ModelFramesToLegacyProxyAreHarmless: a proxy build lacking
//     model/set-priority answers -32601; the broker logs the rejection and
//     keeps routing through the node-wide feed.
//   - TestInterop_PerKeyGenerationRedeliveryIsIdempotent: a redelivery of the
//     same per-key generation must not clear the (node, model) reservations
//     taken since the first apply — the §6.5.1 undercount guard.
package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/jsonrpc"
	"nvpair-shared/noderec"
)

// xvModel is the model name every fixture node in these tests advertises.
const xvModel = "xv-model"

// xvUpstream is one manual node's stand-in engine. hits counts the requests
// that reached it; when release is non-nil every request parks on it before
// answering, so the proxy holds the dispatch — and its reservation — in
// flight for the duration of the assertion window.
type xvUpstream struct {
	server  *httptest.Server
	host    string
	port    int
	hits    atomic.Int32
	release chan struct{}
}

func newXVUpstream(t *testing.T, block bool) *xvUpstream {
	t.Helper()
	u := &xvUpstream{host: "127.0.0.1"}
	if block {
		u.release = make(chan struct{})
	}
	u.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		u.hits.Add(1)
		_, copyErr := io.Copy(io.Discard, r.Body)
		assert.NoError(t, copyErr)
		if u.release != nil {
			select {
			case <-u.release:
			case <-r.Context().Done():
				return
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_, writeErr := io.WriteString(w, `{"done":true,"choices":[]}`)
		assert.NoError(t, writeErr)
	}))
	u.port = portOfURL(t, u.server.URL)
	t.Cleanup(u.server.Close)
	return u
}

// startXVBroker starts the broker with the Ollama facade fronted by
// proxyPath, the scheduler replaced by the wire fixture, and the fixture's
// feed configured through schedulerEnv. It returns the broker's stdin, its
// JSON-RPC stdout, its stderr lines, and a cleanup.
func startXVBroker(t *testing.T, proxyPath string, schedulerEnv []string, extraArgs ...string) (io.WriteCloser, <-chan jsonrpc.Message, <-chan string, func()) {
	t.Helper()
	args := append([]string{
		"--proxy-path", proxyPath,
		"--proxy-engines", "ollama",
		"--scheduler-path", fakeSchedulerBin,
	}, extraArgs...)
	return startBrokerWithEnv(t, schedulerEnv, args...)
}

// xvSchedulerEnv builds the fakescheduler feed configuration. nodes is the
// node-wide ranking; model, when non-empty, adds one schedule:model-priority
// frame for it over modelNodes (defaulting to nodes).
func xvSchedulerEnv(emitFile, nodes string, model string, modelNodes string) []string {
	env := []string{
		"PAIR_TEST_SCHED_ENGINES=ollama",
		"PAIR_TEST_SCHED_NODES=" + nodes,
		"PAIR_TEST_SCHED_EMIT_FILE=" + emitFile,
	}
	if model != "" {
		env = append(env, "PAIR_TEST_SCHED_MODEL="+model)
		if modelNodes != "" {
			env = append(env, "PAIR_TEST_SCHED_MODEL_NODES="+modelNodes)
		}
	}
	return env
}

// xvAddManualNode registers one manual node advertising xvModel at upstream.
func xvAddManualNode(t *testing.T, stdin io.Writer, msgs <-chan jsonrpc.Message, id int, nodeID string, u *xvUpstream) {
	t.Helper()
	callBrokerRPC(t, stdin, msgs, id, "ollama-proxy:node/add-manual", map[string]any{
		"id":        nodeID,
		"host":      u.host,
		"port":      u.port,
		"addresses": []string{u.host},
		"models":    []string{xvModel},
	})
}

// xvPostInference posts one chat completion for xvModel to the facade and
// returns the status code.
func xvPostInference(t *testing.T, facadePort int) int {
	t.Helper()
	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Post(
		fmt.Sprintf("http://127.0.0.1:%d/api/chat", facadePort),
		"application/json",
		bytes.NewReader([]byte(fmt.Sprintf(`{"model":%q,"messages":[]}`, xvModel))),
	)
	require.NoError(t, err, "inference request failed")
	_, readErr := io.Copy(io.Discard, resp.Body)
	require.NoError(t, readErr)
	_ = resp.Body.Close()
	return resp.StatusCode
}

// xvDiagnostics mirrors the proxy's routing/diagnostics result — the fields
// these tests read. The proxy's own types live in its main package, so the
// wire shape is restated here.
type xvDiagnostics struct {
	Engines []xvEngineSnapshot `json:"engines"`
}

type xvEngineSnapshot struct {
	Engine            string         `json:"engine"`
	Order             []string       `json:"order"`
	Reservations      []xvNodeCount  `json:"reservations"`
	ModelFrames       []xvModelFrame `json:"modelFrames"`
	ModelReservations []xvNodeModel  `json:"modelReservations"`
}

type xvNodeCount struct {
	NodeID string `json:"nodeId"`
	Count  int    `json:"count"`
}

type xvModelFrame struct {
	Model      string    `json:"model"`
	Nodes      []string  `json:"nodes"`
	Generation uint64    `json:"generation"`
	AppliedAt  time.Time `json:"appliedAt"`
}

type xvNodeModel struct {
	NodeID string `json:"nodeId"`
	Model  string `json:"model"`
	Count  int    `json:"count"`
}

// xvRoutingDiagnostics calls ollama-proxy:routing/diagnostics through the
// broker relay and decodes the result.
func xvRoutingDiagnostics(t *testing.T, stdin io.Writer, msgs <-chan jsonrpc.Message, id int) xvDiagnostics {
	t.Helper()
	writeRawFrame(t, stdin, fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"method":"ollama-proxy:routing/diagnostics"}`, id))
	resp := waitForResponseID(t, msgs, id, 5*time.Second)
	require.Nil(t, resp.Error, "routing/diagnostics")
	var d xvDiagnostics
	require.NoError(t, json.Unmarshal(resp.Result, &d), "decode routing/diagnostics")
	return d
}

func xvEngineSnapshotFor(t *testing.T, d xvDiagnostics, engine string) xvEngineSnapshot {
	t.Helper()
	for _, e := range d.Engines {
		if e.Engine == engine {
			return e
		}
	}
	require.FailNowf(t, "engine absent from routing/diagnostics", "%q not in %+v", engine, d.Engines)
	return xvEngineSnapshot{}
}

// xvWaitForEngine polls routing/diagnostics until predicate holds for the
// named engine, so no test sleeps on a fixed delay for an async fan-out.
func xvWaitForEngine(t *testing.T, stdin io.Writer, msgs <-chan jsonrpc.Message, engine string, timeout time.Duration, id *int, predicate func(xvEngineSnapshot) bool) xvEngineSnapshot {
	t.Helper()
	deadline := time.After(timeout)
	tick := time.NewTicker(150 * time.Millisecond)
	defer tick.Stop()
	for {
		*id++
		snap := xvEngineSnapshotFor(t, xvRoutingDiagnostics(t, stdin, msgs, *id), engine)
		if predicate(snap) {
			return snap
		}
		select {
		case <-tick.C:
		case <-deadline:
			require.FailNowf(t, "routing/diagnostics condition not met", "engine %q last snapshot %+v", engine, snap)
		}
	}
}

// TestInterop_OldSchedulerFramesStillRoute proves the stage-1 feed is still
// sufficient: a scheduler that only ever emitted node-wide schedule:priority
// (no model frame, ever) drives correct proxy routing end-to-end. This is
// Review Focus 1 — the proxy must not require a model frame to route a
// model-bearing request.
func TestInterop_OldSchedulerFramesStillRoute(t *testing.T) {
	if portBusy(11435) {
		t.Skip("ollama-proxy port 11435 already in use; skipping")
	}

	emitFile := filepath.Join(t.TempDir(), "emit")
	// Node-wide ranking puts node-b ahead of node-a. No PAIR_TEST_SCHED_MODEL:
	// this scheduler never emits a model frame, exactly like a stage-1 build.
	stdin, msgs, stderr, cleanup := startXVBroker(t, proxyBin,
		xvSchedulerEnv(emitFile, "xv-node-b,xv-node-a", "", ""))
	t.Cleanup(cleanup)
	go func() {
		for range stderr {
		}
	}()

	waitForMethod(t, msgs, "app:ready", 10*time.Second)
	facadePort := waitProxyReady(t, stdin, msgs, 15*time.Second)

	nodeA := newXVUpstream(t, false)
	nodeB := newXVUpstream(t, false)
	xvAddManualNode(t, stdin, msgs, 100, "xv-node-a", nodeA)
	xvAddManualNode(t, stdin, msgs, 101, "xv-node-b", nodeB)

	// Signal the scheduler now that the proxy is ready and the nodes exist.
	require.NoError(t, os.WriteFile(emitFile, []byte("go"), 0o600))

	// The node-wide frame must reach the proxy and set the order.
	id := 200
	snap := xvWaitForEngine(t, stdin, msgs, "ollama", 10*time.Second, &id, func(s xvEngineSnapshot) bool {
		return len(s.Order) == 2 && s.Order[0] == "xv-node-b" && s.Order[1] == "xv-node-a"
	})

	// No model frame was ever emitted, so none may be applied.
	require.Empty(t, snap.ModelFrames, "a stage-1-only feed must leave modelFrames empty")

	// Both nodes advertise the model at equal load, so the node-wide order's
	// head (node-b) must win the dispatch.
	require.Equal(t, http.StatusOK, xvPostInference(t, facadePort), "stage-1 routing must succeed")
	require.Equal(t, int32(1), nodeB.hits.Load(), "the node-wide order's head must receive the request")
	require.Zero(t, nodeA.hits.Load(), "the lower-ranked node must not receive it")
	t.Log("old scheduler's node-wide frame routed stage-1 style with no model frame")
}

// modelFrameRejectedRe matches the broker's own log line when a proxy build
// without model/set-priority answers -32601. At HEAD the broker logs this at
// WARN on every rejected delivery (broker.go sendModelPriority); there is no
// info-level-once dedupe. The test pins that truth rather than the brief's
// prose — see the task report.
var modelFrameRejectedRe = regexp.MustCompile(`WARN model/set-priority rejected.*code=-32601`)

// TestInterop_ModelFramesToLegacyProxyAreHarmless proves a mixed fleet where
// the broker emits stage-2 model frames but the proxy build predates the
// method: the proxy answers method-not-found, the broker logs the rejection,
// and routing through the node-wide feed continues unaffected.
func TestInterop_ModelFramesToLegacyProxyAreHarmless(t *testing.T) {
	if portBusy(11435) {
		t.Skip("ollama-proxy port 11435 already in use; skipping")
	}

	emitFile := filepath.Join(t.TempDir(), "emit")
	// fakeproxy wraps the real proxy but answers model/set-priority itself.
	// The scheduler emits BOTH a node-wide frame and a model frame, so the
	// broker attempts a model/set-priority delivery that the legacy proxy
	// must reject.
	env := xvSchedulerEnv(emitFile, "xv-node-b,xv-node-a", xvModel, "xv-node-b,xv-node-a")
	env = append(env, "NVPAIR_TEST_REAL_PROXY="+proxyBin)
	stdin, msgs, stderr, cleanup := startXVBroker(t, fakeProxyBin, env)
	t.Cleanup(cleanup)

	waitForMethod(t, msgs, "app:ready", 10*time.Second)
	facadePort := waitProxyReady(t, stdin, msgs, 15*time.Second)

	nodeA := newXVUpstream(t, false)
	nodeB := newXVUpstream(t, false)
	xvAddManualNode(t, stdin, msgs, 100, "xv-node-a", nodeA)
	xvAddManualNode(t, stdin, msgs, 101, "xv-node-b", nodeB)

	require.NoError(t, os.WriteFile(emitFile, []byte("go"), 0o600))

	// The broker must log the legacy proxy's method-not-found rejection. This
	// is the HEAD behavior: a WARN per rejected delivery, not info-once.
	waitForStderr(t, stderr, modelFrameRejectedRe, 15*time.Second)
	t.Log("broker logged the legacy proxy's model/set-priority rejection (WARN, code -32601)")

	// The node-wide frame was forwarded to the real proxy behind the shim, so
	// routing through it continues.
	id := 200
	snap := xvWaitForEngine(t, stdin, msgs, "ollama", 10*time.Second, &id, func(s xvEngineSnapshot) bool {
		return len(s.Order) == 2 && s.Order[0] == "xv-node-b" && s.Order[1] == "xv-node-a"
	})
	// The model frame never landed: the legacy proxy has no such state.
	require.Empty(t, snap.ModelFrames, "a rejected model frame must leave no applied state")

	require.Equal(t, http.StatusOK, xvPostInference(t, facadePort), "node-wide routing must continue")
	require.Equal(t, int32(1), nodeB.hits.Load(), "the node-wide order's head must receive the request")
	require.Zero(t, nodeA.hits.Load(), "the lower-ranked node must not receive it")
	t.Log("model frames to a legacy proxy are harmless; node-wide routing continues")
}

// TestInterop_PerKeyGenerationRedeliveryIsIdempotent proves the §6.5.1
// undercount guard across processes: when the same per-key generation is
// redelivered to a proxy that already holds a (node, model) reservation taken
// under that generation, the reservation and the applied frame must be
// untouched. A redelivery that cleared the reservation would let a dispatch
// taken before it release one taken after it — the undercount Generation
// exists to prevent.
//
// The test runs the guard over both redelivery routes the broker has:
//
//  1. Live relay (ollama-proxy:model/set-priority). A blocked request holds a
//     (node, model) reservation in flight; the SAME generation is relayed to
//     the live proxy and the reservation, the applied frame, and its appliedAt
//     must all be untouched. This is the route that reaches a proxy holding
//     state, which is what makes "reservations unchanged" observable.
//  2. Respawn replay. The supervised proxy is killed; the broker's supervisor
//     restarts it and replayProxyStateAfterSpawn → repushPriority re-sends the
//     CACHED frame at its CACHED generation (it mints nothing). The restarted
//     proxy must show the same generation, proving the broker's per-key cache
//     survives a proxy restart instead of minting a fresh generation.
func TestInterop_PerKeyGenerationRedeliveryIsIdempotent(t *testing.T) {
	if portBusy(11435) {
		t.Skip("ollama-proxy port 11435 already in use; skipping")
	}

	emitFile := filepath.Join(t.TempDir(), "emit")
	// Node-wide frame keeps p.priority non-empty (reserveCandidate returns
	// early without one); the model frame scopes the dispatch to node-a and
	// is what the (node, model) reservation is taken against.
	stdin, msgs, stderr, cleanup := startXVBroker(t, proxyBin,
		xvSchedulerEnv(emitFile, "xv-node-a", xvModel, "xv-node-a"))
	t.Cleanup(cleanup)
	// stderr is deliberately NOT drained here: the respawn leg reads the proxy
	// pids off it with waitForStderr, and a draining goroutine would race that
	// for the same lines. The broker's stderr channel is buffered (512 lines),
	// far more than this short test emits before the respawn leg reads it.

	waitForMethod(t, msgs, "app:ready", 10*time.Second)
	facadePort := waitProxyReady(t, stdin, msgs, 15*time.Second)

	// A blocked upstream holds the dispatch — and its reservation — in flight.
	nodeA := newXVUpstream(t, true)
	xvAddManualNode(t, stdin, msgs, 100, "xv-node-a", nodeA)

	require.NoError(t, os.WriteFile(emitFile, []byte("go"), 0o600))

	// Wait for both the node-wide order and the model frame to be applied.
	id := 200
	snap := xvWaitForEngine(t, stdin, msgs, "ollama", 10*time.Second, &id, func(s xvEngineSnapshot) bool {
		return len(s.Order) == 1 && s.Order[0] == "xv-node-a" &&
			len(s.ModelFrames) == 1 && s.ModelFrames[0].Model == xvModel &&
			s.ModelFrames[0].Generation == 1
	})
	require.Len(t, snap.ModelFrames, 1)
	appliedFrame := snap.ModelFrames[0]
	require.Equal(t, []string{"xv-node-a"}, appliedFrame.Nodes)
	generation := appliedFrame.Generation
	require.Equal(t, uint64(1), generation, "the broker mints generation 1 for a key's first frame")

	// Fire a request that parks at the upstream, taking the (node, model)
	// reservation under the applied frame.
	type result struct {
		status int
		err    error
	}
	results := make(chan result, 1)
	go func() {
		client := &http.Client{Timeout: 30 * time.Second}
		resp, err := client.Post(
			fmt.Sprintf("http://127.0.0.1:%d/api/chat", facadePort),
			"application/json",
			bytes.NewReader([]byte(fmt.Sprintf(`{"model":%q,"messages":[]}`, xvModel))),
		)
		if err != nil {
			results <- result{err: err}
			return
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		results <- result{status: resp.StatusCode}
	}()

	// Wait until the request has reached the upstream (and so the proxy holds
	// the reservation), then read the ledger.
	hitDeadline := time.After(15 * time.Second)
	for nodeA.hits.Load() == 0 {
		select {
		case <-hitDeadline:
			require.FailNow(t, "timed out waiting for the blocked request to reach the upstream")
		case <-time.After(50 * time.Millisecond):
		}
	}

	id++
	before := xvEngineSnapshotFor(t, xvRoutingDiagnostics(t, stdin, msgs, id), "ollama")
	require.Len(t, before.ModelReservations, 1, "the in-flight dispatch must hold one (node, model) reservation")
	require.Equal(t, "xv-node-a", before.ModelReservations[0].NodeID)
	require.Equal(t, xvModel, before.ModelReservations[0].Model)
	require.Equal(t, 1, before.ModelReservations[0].Count)
	require.Len(t, before.ModelFrames, 1)
	require.Equal(t, generation, before.ModelFrames[0].Generation)

	// Redeliver the SAME generation through the broker's engine relay. The
	// proxy must acknowledge it as a no-op: frame and reservations untouched.
	callBrokerRPC(t, stdin, msgs, 300, "ollama-proxy:model/set-priority", map[string]any{
		"engine":     "ollama",
		"model":      xvModel,
		"nodes":      []string{"xv-node-a"},
		"generation": generation,
	})

	id++
	after := xvEngineSnapshotFor(t, xvRoutingDiagnostics(t, stdin, msgs, id), "ollama")
	require.Len(t, after.ModelReservations, 1, "a same-generation redelivery must not clear the reservation")
	require.Equal(t, before.ModelReservations, after.ModelReservations, "the (node, model) ledger must be unchanged")
	require.Len(t, after.ModelFrames, 1)
	require.Equal(t, generation, after.ModelFrames[0].Generation, "the applied frame's generation must not change")
	require.True(t, appliedFrame.AppliedAt.Equal(after.ModelFrames[0].AppliedAt),
		"a no-op redelivery must not re-stamp appliedAt: before=%v after=%v", appliedFrame.AppliedAt, after.ModelFrames[0].AppliedAt)
	require.Equal(t, before.Reservations, after.Reservations, "the node-total ledger must be unchanged")

	// Release the blocked request and let it complete.
	close(nodeA.release)
	select {
	case r := <-results:
		require.NoError(t, r.err, "blocked inference request failed")
		require.Equal(t, http.StatusOK, r.status)
	case <-time.After(15 * time.Second):
		require.FailNow(t, "timed out waiting for the blocked request to complete")
	}
	t.Log("live relay: same-generation redelivery left reservations and the applied frame unchanged")

	// Respawn leg: kill the supervised proxy. The broker restarts it, and
	// replayProxyStateAfterSpawn → repushPriority re-sends the CACHED frame at its
	// CACHED generation — it mints nothing. Poll diagnostics through the restart
	// window until the frame reappears at the same generation, proving the broker's
	// per-key generation cache survives a proxy restart instead of minting a fresh
	// generation (which the proxy's per-key rules would then treat as a new frame).
	firstLine := waitForStderr(t, stderr, proxyPidRe, 10*time.Second)
	pid1 := mustPid(t, firstLine)
	t.Logf("respawn leg: killing supervised proxy pid=%d", pid1)
	proc, err := os.FindProcess(pid1)
	require.NoError(t, err, "find supervised proxy")
	require.NoError(t, proc.Kill(), "kill supervised proxy")

	// The supervisor restarts the proxy (backoff ~1s): a second "proxy started"
	// line, with a different pid.
	secondLine := waitForStderr(t, stderr, proxyPidRe, 15*time.Second)
	pid2 := mustPid(t, secondLine)
	require.NotEqual(t, pid1, pid2, "proxy was not restarted")
	t.Logf("proxy auto-restarted: pid %d -> %d", pid1, pid2)

	xvWaitForRepushedFrame(t, stdin, msgs, &id, generation, 20*time.Second)
	t.Log("respawn leg: broker replayed the cached frame at the same generation")
}

// xvTryResponseID is waitForResponseID without the fail-fast: it returns
// (msg, true) when the response with the given id arrives within timeout, and
// (zero, false) on timeout or stream close. The respawn leg polls across a
// proxy restart, where a relayed call can briefly find no live proxy, so one
// miss must not fail the test. Non-matching frames — pushes and late replies to
// earlier polls — are consumed and skipped, exactly as waitForResponseID does.
func xvTryResponseID(t *testing.T, msgs <-chan jsonrpc.Message, id int, timeout time.Duration) (jsonrpc.Message, bool) {
	t.Helper()
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	for {
		select {
		case msg, ok := <-msgs:
			if !ok {
				return jsonrpc.Message{}, false
			}
			if msg.Method == "" && idEquals(t, msg.ID, id) {
				return msg, true
			}
		case <-timer.C:
			return jsonrpc.Message{}, false
		}
	}
}

// xvWaitForRepushedFrame polls ollama-proxy:routing/diagnostics until the
// ollama engine shows the xvModel frame at wantGeneration. It is the respawn
// leg's tolerant poll: across a proxy restart a relayed call can briefly find no
// live proxy (a relay error, or no reply within the attempt window), and a fresh
// proxy registers its engine a moment after spawn, so one miss must not fail the
// test. It fails the test only when the deadline passes.
func xvWaitForRepushedFrame(t *testing.T, stdin io.Writer, msgs <-chan jsonrpc.Message, id *int, wantGeneration uint64, timeout time.Duration) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for {
		*id++
		writeRawFrame(t, stdin, fmt.Sprintf(`{"jsonrpc":"2.0","id":%d,"method":"ollama-proxy:routing/diagnostics"}`, *id))
		resp, ok := xvTryResponseID(t, msgs, *id, 2*time.Second)
		if ok && resp.Error == nil {
			var d xvDiagnostics
			if err := json.Unmarshal(resp.Result, &d); err == nil {
				for i := range d.Engines {
					if d.Engines[i].Engine != "ollama" {
						continue
					}
					snap := d.Engines[i]
					if len(snap.ModelFrames) == 1 && snap.ModelFrames[0].Model == xvModel &&
						snap.ModelFrames[0].Generation == wantGeneration {
						return
					}
				}
			}
		}
		if time.Now().After(deadline) {
			require.FailNowf(t, "repushed model frame never reappeared",
				"engine ollama did not show a %q frame at generation %d within %s", xvModel, wantGeneration, timeout)
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// legacyCapacityRecord restates the pre-Class-B capacity wire shape — what a
// consumer build from before the engine-state facts existed decodes. The
// proxy's own types live in its main package, so the wire shape is restated
// here, the same way xvDiagnostics restates the proxy's result.
type legacyCapacityRecord struct {
	Engine         string                `json:"engine"`
	SlotsTotal     *int                  `json:"slotsTotal,omitempty"`
	SlotsInUse     *int                  `json:"slotsInUse,omitempty"`
	QueueLength    *int                  `json:"queueLength,omitempty"`
	ContextPool    *int                  `json:"contextPool,omitempty"`
	ObservedAtUnix int64                 `json:"observedAtUnix,omitempty"`
	Models         []legacyCapacityModel `json:"models"`
}

type legacyCapacityModel struct {
	Name           string `json:"name"`
	Loaded         bool   `json:"loaded"`
	Downloaded     *bool  `json:"downloaded,omitempty"`
	SlotsShare     *int   `json:"slotsShare,omitempty"`
	SlotsSource    string `json:"slotsSource,omitempty"`
	ContextPerSlot *int   `json:"contextPerSlot,omitempty"`
	InFlightEngine *int   `json:"inFlightEngine,omitempty"`
}

// TestInterop_OldConsumersTolerateClassBFields pins the mixed-version
// contract for the Class-B engine-state facts in both directions: a record a
// pre-Class-B producer published (no new keys on the wire) decodes into
// today's type with every Class-B field nil — absence is no statement, never
// a stated false or zero — and a record today's producer publishes (new keys
// present) decodes cleanly for the pre-Class-B consumer shape, which ignores
// the added keys and keeps every legacy field. An old peer on the fleet must
// neither break on the new fields nor mistake their absence for a fact.
func TestInterop_OldConsumersTolerateClassBFields(t *testing.T) {
	t.Run("an old producer's record decodes with the new fields absent", func(t *testing.T) {
		// The exact wire shape a pre-Class-B engine-manager published: the
		// capacity fixture document the scheduler interop pins drive, keys
		// and all — no enabled, awaitingModel, servingModel or kvCachePct.
		var record noderec.EngineCapacity
		require.NoError(t, json.Unmarshal([]byte(`{"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,"observedAtUnix":1700000000,"models":[`+
			`{"name":"warm.gguf","loaded":true,"downloaded":true,"slotsShare":2,"inFlightEngine":0},`+
			`{"name":"cold.gguf","loaded":false,"downloaded":false}]}`), &record))

		assert.Nil(t, record.Enabled, "absence is no statement, never a stated false")
		assert.Nil(t, record.AwaitingModel)
		require.Len(t, record.Models, 2)
		assert.Nil(t, record.Models[0].ServingModel, "an old row states no served model")
		assert.Nil(t, record.Models[0].KVCachePct, "an old row states no KV figure")
		assert.Nil(t, record.Models[1].ServingModel)
		assert.Nil(t, record.Models[1].KVCachePct)

		// The legacy fields still decode exactly as the old producer stated.
		require.NotNil(t, record.SlotsTotal)
		assert.Equal(t, 2, *record.SlotsTotal)
		require.NotNil(t, record.SlotsInUse)
		assert.Equal(t, 1, *record.SlotsInUse)
		require.NotNil(t, record.Models[0].Downloaded)
		assert.True(t, *record.Models[0].Downloaded)
		require.NotNil(t, record.Models[1].Downloaded)
		assert.False(t, *record.Models[1].Downloaded)
	})

	t.Run("a new producer's record decodes for an old consumer", func(t *testing.T) {
		enabled, awaiting, serving := true, false, "svc/qwen"
		ceiling, kv := 8, 26
		produced := noderec.EngineCapacity{
			Engine:        "vllm",
			SlotsTotal:    &ceiling,
			Enabled:       &enabled,
			AwaitingModel: &awaiting,
			Models: []noderec.ModelEntry{{
				Name:         "svc/qwen",
				Loaded:       true,
				ServingModel: &serving,
				KVCachePct:   &kv,
			}},
		}
		body, err := json.Marshal(produced)
		require.NoError(t, err)
		assert.Contains(t, string(body), `"enabled":true`, "the new producer states the fact on the wire")
		assert.Contains(t, string(body), `"servingModel":"svc/qwen"`)
		assert.Contains(t, string(body), `"kvCachePct":26`)

		var legacy legacyCapacityRecord
		require.NoError(t, json.Unmarshal(body, &legacy), "an old consumer must not break on the added keys")
		assert.Equal(t, "vllm", legacy.Engine)
		require.NotNil(t, legacy.SlotsTotal)
		assert.Equal(t, 8, *legacy.SlotsTotal)
		require.Len(t, legacy.Models, 1)
		assert.Equal(t, "svc/qwen", legacy.Models[0].Name)
		assert.True(t, legacy.Models[0].Loaded, "the legacy fields survive an old consumer's decode")
	})
}
