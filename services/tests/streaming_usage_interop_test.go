// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Cross-process streaming usage interop. A real nvpair-proxy binary, enabled
// the way the broker enables it (facade/enable over stdio), fronts a fake
// OpenAI-dialect engine that emits a multi-chunk SSE stream and grows a
// trailing usage chunk when the request asks for usage. These tests close the
// flagged zero-coverage gap for multi-chunk streaming through the facade:
//
//   - the injected usage tail is taken back before the client sees it
//     (byte-exact strip-back, Review-Focus-1),
//   - --no-usage-injection forwards the request uninjected and changes no
//     response byte,
//   - a client-set stream_options is forwarded verbatim and its usage chunk
//     is not stripped.
//
// The fake upstreams bind ephemeral ports and the facades bind probed free
// ports, so nothing here ever touches a live PAIR installation.
package tests

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/jsonrpc"
)

const streamingUsageModel = "stream-usage-m1"

// The exact SSE lines the fake engine writes. The assertions compare whole
// streams against these, so the expected bytes are visible here rather than
// reconstructed from fragments.
const (
	streamingUsageContentFirst = `data: {"choices":[{"delta":{"content":"Hel"}}]}`
	streamingUsageContentLast  = `data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}`
	streamingUsageChunk        = `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":34,"total_tokens":46,"prompt_tokens_details":{"cached_tokens":5}}}`
	streamingUsageDone         = `data: [DONE]`
)

// streamingUsageStream is the byte stream the fake engine writes, with or
// without the usage chunk — the bytes the strip-back is measured against.
func streamingUsageStream(withUsage bool) string {
	stream := streamingUsageContentFirst + "\n\n" + streamingUsageContentLast + "\n\n"
	if withUsage {
		stream += streamingUsageChunk + "\n\n"
	}
	return stream + streamingUsageDone + "\n\n"
}

// bodyAsksForUsage reports whether a request body carried
// stream_options.include_usage — the condition under which the fake engine
// grows a usage chunk, exactly as llama.cpp and vLLM do.
func bodyAsksForUsage(body []byte) bool {
	var doc struct {
		StreamOptions *struct {
			IncludeUsage bool `json:"include_usage"`
		} `json:"stream_options"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return false
	}
	return doc.StreamOptions != nil && doc.StreamOptions.IncludeUsage
}

// streamingUsageEngine is the fake upstream: it captures each inference
// request's body and Content-Length and answers it with a multi-chunk SSE
// stream, growing the trailing usage chunk exactly when the request asked
// for usage.
func streamingUsageEngine(t *testing.T) (*httptest.Server, func() (string, int64)) {
	t.Helper()
	var mu sync.Mutex
	var body string
	var contentLength int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		read, err := io.ReadAll(r.Body)
		if err == nil {
			mu.Lock()
			body = string(read)
			contentLength = r.ContentLength
			mu.Unlock()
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
		mu.Lock()
		asked := bodyAsksForUsage([]byte(body))
		mu.Unlock()
		chunk(streamingUsageContentFirst)
		chunk(streamingUsageContentLast)
		if asked {
			chunk(streamingUsageChunk)
		}
		chunk(streamingUsageDone)
	}))
	t.Cleanup(server.Close)
	return server, func() (string, int64) {
		mu.Lock()
		defer mu.Unlock()
		return body, contentLength
	}
}

// startUsageProxy starts the real proxy binary (with the given arguments) and
// brings up an Ollama facade on a free port, with one manual node pointing at
// the fake engine on enginePort. It returns the facade's port and the proxy's
// notification stream — the stdio link a broker would be reading, which is
// where a completed request's scheduler:observation shows up.
func startUsageProxy(t *testing.T, enginePort int, args ...string) (int, <-chan jsonrpc.Message) {
	t.Helper()
	port, msgs, _ := startUsageProxyWithStdin(t, enginePort, nil, args...)
	return port, msgs
}

// startUsageProxyWithStdin is startUsageProxy with two extra handles and one
// extra degree of freedom: it also returns the proxy's stdin (so a caller can
// push more than the canned startup), and it can replace the canned manual
// node's fields — AddManual replaces an existing entry wholesale, so a test
// that wants the node to state, say, a slot ceiling re-adds it with the
// capacity field set.
func startUsageProxyWithStdin(t *testing.T, enginePort int, nodeOverrides map[string]any, args ...string) (int, <-chan jsonrpc.Message, io.WriteCloser) {
	t.Helper()
	cmd := exec.Command(proxyBin, args...)
	stdin, err := cmd.StdinPipe()
	require.NoError(t, err, "proxy stdin pipe")
	stdout, err := cmd.StdoutPipe()
	require.NoError(t, err, "proxy stdout pipe")
	require.NoError(t, cmd.Start(), "start proxy")
	t.Cleanup(func() {
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})
	msgs := startMsgReader(t, stdout)

	port := requestOnFreePort(t, stdin, msgs, 15*time.Second, func(port int) map[string]any {
		return map[string]any{
			"jsonrpc": "2.0",
			"id":      1,
			"method":  "facade/enable",
			"params": map[string]any{
				"engine":              "ollama",
				"port":                port,
				"ignorePersistedPort": true,
			},
		}
	})

	node := map[string]any{
		"id":        "stream-engine",
		"host":      "127.0.0.1",
		"port":      enginePort,
		"addresses": []string{"127.0.0.1"},
		"models":    []string{streamingUsageModel},
	}
	for key, value := range nodeOverrides {
		node[key] = value
	}
	sendLine(t, stdin, map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "ollama:node/add-manual",
		"params":  node,
	})
	waitForResponse(t, msgs, 15*time.Second)
	return port, msgs, stdin
}

// postStreamingUsage sends one streaming chat-completion request to the
// facade and returns the exact bytes the client received.
func postStreamingUsage(t *testing.T, facadePort int, body string) string {
	t.Helper()
	client := &http.Client{Timeout: 15 * time.Second}
	t.Cleanup(client.CloseIdleConnections)
	response, err := client.Post(
		fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", facadePort),
		"application/json", strings.NewReader(body))
	require.NoError(t, err, "post streaming request")
	defer func() { _ = response.Body.Close() }()
	got, err := io.ReadAll(response.Body)
	require.NoError(t, err, "read streaming response")
	require.Equal(t, http.StatusOK, response.StatusCode, "facade response body: %s", got)
	return string(got)
}

// streamingUsageGatedEngine is a fake engine whose stream is gated
// mid-flight: it writes the content chunks, signals that they are out, and
// waits to be released before writing the usage chunk and [DONE]. A client
// that receives content while the gate is closed has proven the stream is
// live — the proxy is not buffering the response — and the bytes received
// after release are what the strip-back is measured against.
func streamingUsageGatedEngine(t *testing.T, withUsage bool) (*httptest.Server, <-chan struct{}, chan<- struct{}) {
	t.Helper()
	written := make(chan struct{})
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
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
		chunk(streamingUsageContentLast)
		close(written)
		select {
		case <-release:
		case <-time.After(10 * time.Second):
			// Never let a stuck test hang the engine: finish the stream.
		}
		if withUsage {
			chunk(streamingUsageChunk)
		}
		chunk(streamingUsageDone)
	}))
	t.Cleanup(server.Close)
	return server, written, release
}

func TestStreamingUsage_InjectedUsageTailIsStrippedBackBeforeTheClient(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy binary and binds a live facade port; skipped under -short")
	}
	engine, captured := streamingUsageEngine(t)
	facadePort, _ := startUsageProxy(t, portOfURL(t, engine.URL))

	clientBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi"}],"stream":true}`, streamingUsageModel)
	got := postStreamingUsage(t, facadePort, clientBody)

	// The client received the multi-chunk stream minus the usage chunk,
	// byte-for-byte: exactly what it would have seen without the injection.
	assert.Equal(t, streamingUsageStream(false), got, "client stream minus the usage chunk")

	sentBody, sentLength := captured()
	assert.True(t, bodyAsksForUsage([]byte(sentBody)), "the injected stream_options.include_usage reached the engine: %s", sentBody)
	assert.Equal(t, int64(len(sentBody)), sentLength, "the replayed request advertised the re-encoded body's length")
	var sent map[string]any
	require.NoError(t, json.Unmarshal([]byte(sentBody), &sent), "decode the body the engine received")
	assert.Equal(t, streamingUsageModel, sent["model"])
}

func TestStreamingUsage_NoInjectionFlag_ForwardsTheRequestUninjected(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy binary and binds a live facade port; skipped under -short")
	}
	engine, captured := streamingUsageEngine(t)
	facadePort, _ := startUsageProxy(t, portOfURL(t, engine.URL), "--no-usage-injection")

	clientBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi"}],"stream":true}`, streamingUsageModel)
	got := postStreamingUsage(t, facadePort, clientBody)

	// With injection disabled the request reaches the engine exactly as the
	// client sent it — no stream_options — and the response passes through
	// as-is.
	sentBody, _ := captured()
	assert.Equal(t, clientBody, sentBody, "body forwarded byte-identical with injection disabled")
	assert.False(t, bodyAsksForUsage([]byte(sentBody)), "no stream_options on the forwarded request")
	assert.Equal(t, streamingUsageStream(false), got, "the client saw the engine's stream as-is")
}

func TestStreamingUsage_ClientSetStreamOptions_IsForwardedVerbatimAndNotStripped(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy binary and binds a live facade port; skipped under -short")
	}
	engine, captured := streamingUsageEngine(t)
	facadePort, _ := startUsageProxy(t, portOfURL(t, engine.URL))

	// The client asked for usage itself: the proxy must not override that in
	// either direction, and the usage chunk the engine grew in response
	// belongs to the client — PAIR only strips tails it injected.
	clientBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`, streamingUsageModel)
	got := postStreamingUsage(t, facadePort, clientBody)

	sentBody, _ := captured()
	assert.Equal(t, clientBody, sentBody, "client stream_options forwarded verbatim")
	assert.Equal(t, streamingUsageStream(true), got, "the usage chunk the client asked for reached the client")
}

func TestStreamingUsage_StreamArrivesLiveWhileTheTailIsWithheld(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy binary and binds a live facade port; skipped under -short")
	}
	// The strip-back holds only the terminal usage event: the content chunks
	// must reach the client while the engine is still generating, or the
	// filter has turned streaming into buffering.
	engine, written, release := streamingUsageGatedEngine(t, true)
	facadePort, _ := startUsageProxy(t, portOfURL(t, engine.URL))

	client := &http.Client{Timeout: 15 * time.Second}
	t.Cleanup(client.CloseIdleConnections)
	clientBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hi"}],"stream":true}`, streamingUsageModel)
	response, err := client.Post(
		fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", facadePort),
		"application/json", strings.NewReader(clientBody))
	require.NoError(t, err, "post streaming request")
	defer func() { _ = response.Body.Close() }()
	require.Equal(t, http.StatusOK, response.StatusCode)

	reader := bufio.NewReader(response.Body)

	// The first content line must arrive while the engine is still gated:
	// read it against a deadline shorter than the engine's fallback release,
	// so a proxy that buffered the stream would fail here instead of passing
	// slowly.
	type lineResult struct {
		line string
		err  error
	}
	lines := make(chan lineResult, 1)
	go func() {
		line, err := reader.ReadString('\n')
		lines <- lineResult{line, err}
	}()
	select {
	case res := <-lines:
		require.NoError(t, res.err, "read first content line")
		assert.Equal(t, streamingUsageContentFirst+"\n", res.line, "first content chunk")
	case <-time.After(5 * time.Second):
		require.Fail(t, "first content chunk never arrived — the proxy is buffering the stream instead of flushing it")
	}

	select {
	case <-written:
	case <-time.After(10 * time.Second):
		require.Fail(t, "engine never finished writing its content chunks")
	}
	close(release)

	// Read through the same bufio.Reader: it already holds whatever the
	// proxy flushed after the first line, and reading the raw body would
	// skip those buffered bytes.
	rest, err := io.ReadAll(reader)
	require.NoError(t, err, "read the rest of the stream")
	expectedRest := "\n" + streamingUsageContentLast + "\n\n" + streamingUsageDone + "\n\n"
	assert.Equal(t, expectedRest, string(rest), "bytes after the first chunk, minus the withheld usage chunk")
}
