// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Cross-process observation flow. A real nvpair-proxy binary answers streaming
// requests from a fake engine, and every clean completion arrives on its stdio
// link as one scheduler:observation notification — the frame the broker relays
// verbatim to a real nvpair-job-scheduler binary. The pair is joined here the
// way the broker joins them in production, because the two halves are only
// worth something if the frame one produces is the frame the other stores:
//
//   - one clean completion produces exactly one notification, keyed by the
//     serving node and carrying the counts read off the stream's tail;
//   - the payload is the P-B9 field set — integers plus the keying tuple — so
//     nothing the prompt or the response contained can ride it;
//   - relaying those frames fills the scheduler's estimate store for that key,
//     which is what the model-key ranking will price with later.
//
// The fake upstream binds an ephemeral port and the facade binds a probed free
// port, so nothing here touches a live PAIR installation.
package tests

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/jsonrpc"
	"nvpair-shared/schedulerwire"
)

// observationFlowDelay is how long the fake engine holds its stream between the
// first content chunk and the terminal usage record. It has to exist: wall
// minus ttfb is the decode window the scheduler derives its rate from, and an
// engine that answered a declared stream in one write would be dropped by the
// proxy's own gate (ruling R2A-8) before any of this could be checked.
const observationFlowDelay = 150 * time.Millisecond

// observationFlowEngine is a fake OpenAI-dialect engine that streams content,
// waits, then closes with the usage chunk the injected stream_options asked
// for — the shape the proxy's tail parser reads and strips back.
func observationFlowEngine(t *testing.T) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		chunk := func(line string) {
			_, _ = io.WriteString(w, line+"\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		chunk(streamingUsageContentFirst)
		time.Sleep(observationFlowDelay)
		chunk(streamingUsageContentLast)
		if bodyAsksForUsage(body) {
			chunk(streamingUsageChunk)
		}
		chunk(streamingUsageDone)
	}))
	t.Cleanup(server.Close)
	return server
}

// postObservationFlowRequest sends one streaming chat completion and reads the
// whole response, so the request is finished from the proxy's point of view
// before the next line of the test runs.
func postObservationFlowRequest(t *testing.T, facadePort int) {
	t.Helper()
	client := &http.Client{Timeout: 15 * time.Second}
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

// TestProxy_CleanCompletionsReachTheSchedulerAsObservations is the end-to-end
// pin for the whole estimator feed: three sequential streaming requests through
// the real proxy binary become three notifications on its link, and the real
// scheduler that receives them reports three samples under the key the request
// was actually served on.
func TestProxy_CleanCompletionsReachTheSchedulerAsObservations(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy and scheduler binaries and binds a live facade port; skipped under -short")
	}
	schedulerIn, schedulerMsgs, cleanupScheduler := startSchedulerProc(t, "--interval", "1h")
	t.Cleanup(cleanupScheduler)
	waitForMethod(t, schedulerMsgs, "ready", 10*time.Second)

	engine := observationFlowEngine(t)
	facadePort, proxyMsgs := startUsageProxy(t, portOfURL(t, engine.URL))

	for range 3 {
		postObservationFlowRequest(t, facadePort)

		frame := waitForMethod(t, proxyMsgs, schedulerwire.MethodObservation, 15*time.Second)
		var observed schedulerwire.Observation
		require.NoError(t, json.Unmarshal(frame.Params, &observed), "decode scheduler:observation params %s", frame.Params)

		assert.Equal(t, "ollama", observed.Engine)
		assert.Equal(t, streamingUsageModel, observed.Model)
		assert.Equal(t, "stream-engine", observed.HostUUID,
			"the sample is keyed by the node that served it, which is the id the scheduler's own keys name")
		assert.Equal(t, 1, observed.Bucket, "one request at a time on this triple is a bucket-1 sample")
		assert.Equal(t, 12, observed.PromptTokens, "counts read off the stream's terminal usage record")
		assert.Equal(t, 34, observed.OutputTokens)
		require.NotNil(t, observed.CachedTokens, "the usage chunk stated a cached count, so the sample carries it")
		assert.Equal(t, 5, *observed.CachedTokens)
		assert.GreaterOrEqual(t, observed.WallMs, observationFlowDelay.Milliseconds(),
			"the wall spans the stream the engine held open")
		assert.Greater(t, observed.WallMs, observed.TTFBMs, "wall past ttfb is the decode window the scheduler divides by")
		assert.False(t, observed.ColdLoad, "nothing loaded a model for this request")

		// The privacy pin, at the only boundary that matters: this is the byte
		// frame leaving the proxy, and the stream's content is not in it.
		assert.NotContains(t, string(frame.Params), "Hel", "the response content never rides an observation")
		assert.NotContains(t, string(frame.Params), "messages", "the request never rides an observation")

		// The broker's job, done faithfully: the frame moves on unchanged.
		writeRawFrame(t, schedulerIn,
			`{"jsonrpc":"2.0","method":"`+schedulerwire.MethodObservation+`","params":`+string(frame.Params)+`}`)
	}

	// Three requests, three notifications — no straggler arrives after the last
	// response was read, which is what "one per clean completion" has to mean.
	assertNoExtraObservation(t, proxyMsgs, 750*time.Millisecond)

	writeRawFrame(t, schedulerIn, `{"jsonrpc":"2.0","id":97,"method":"scheduler:get-status"}`)
	status := waitForResponseID(t, schedulerMsgs, 97, 10*time.Second)
	require.Nil(t, status.Error, "scheduler:get-status")
	var result struct {
		Estimates map[string]map[string]map[string]struct {
			SamplesPerBucket []int   `json:"samplesPerBucket"`
			SoloRate         float64 `json:"soloRate"`
			Usable           bool    `json:"usable"`
		} `json:"estimates"`
	}
	require.NoError(t, json.Unmarshal(status.Result, &result), "decode scheduler:get-status result")

	stored, ok := result.Estimates["ollama"][streamingUsageModel]["stream-engine"]
	require.True(t, ok, "the proxy's samples must land under the key it served: %s", status.Result)
	require.Len(t, stored.SamplesPerBucket, 5, "the store keeps one count per bucket (ruling P-B1)")
	assert.Equal(t, 3, stored.SamplesPerBucket[0], "all three samples were bucket 1")
	assert.Zero(t, stored.SamplesPerBucket[1], "no sample claimed concurrency this traffic never had")
	assert.True(t, stored.Usable, "three clean samples are a fit the scheduler believes")
	assert.Positive(t, stored.SoloRate, "the decode rate comes from the window and the tokens the proxy reported")
}

// assertNoExtraObservation fails if another scheduler:observation arrives on
// the proxy's link within the window.
func assertNoExtraObservation(t *testing.T, msgs <-chan jsonrpc.Message, window time.Duration) {
	t.Helper()
	timer := time.NewTimer(window)
	defer timer.Stop()
	for {
		select {
		case msg, ok := <-msgs:
			if !ok {
				return
			}
			if msg.Method == schedulerwire.MethodObservation {
				require.FailNow(t, "an unexpected scheduler:observation arrived", "params %s", msg.Params)
			}
		case <-timer.C:
			return
		}
	}
}

// TestProxy_UnroutableInferenceReportsNoObservationToTheScheduler pins the drop
// side of the boundary across processes: an inference request that never reached
// an engine — no node advertises its model — produces no sample at all, because
// P-B6 excludes rather than discounts, and a request with no serving node has
// no window to measure.
func TestProxy_UnroutableInferenceReportsNoObservationToTheScheduler(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy binary and binds a live facade port; skipped under -short")
	}
	engine := observationFlowEngine(t)
	facadePort, proxyMsgs := startUsageProxy(t, portOfURL(t, engine.URL))

	client := &http.Client{Timeout: 15 * time.Second}
	t.Cleanup(client.CloseIdleConnections)
	body := `{"model":"never-advertised-m1","messages":[{"role":"user","content":"hi"}],"stream":true}`
	response, err := client.Post(
		fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", facadePort),
		"application/json", strings.NewReader(body))
	require.NoError(t, err, "post unroutable request")
	defer func() { _ = response.Body.Close() }()
	got, err := io.ReadAll(response.Body)
	require.NoError(t, err, "read unroutable response")
	require.NotEqual(t, http.StatusOK, response.StatusCode, "the request was not served: %s", got)

	assertNoExtraObservation(t, proxyMsgs, 750*time.Millisecond)
}
