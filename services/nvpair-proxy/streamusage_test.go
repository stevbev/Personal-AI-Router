// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// dribbleReader feeds a fixed byte stream in small pieces so the tail
// filter's line assembly is exercised across chunk boundaries, the way a
// real stream arrives.
type dribbleReader struct {
	data []byte
	pos  int
}

func (r *dribbleReader) Read(p []byte) (int, error) {
	if r.pos >= len(r.data) {
		return 0, io.EOF
	}
	n := min(len(p), 5, len(r.data)-r.pos)
	copy(p, r.data[r.pos:r.pos+n])
	r.pos += n
	return n, nil
}

func (r *dribbleReader) Close() error { return nil }

// The SSE lines the fake streaming engines below write. The assertions
// compare whole streams against them, so the expected bytes are visible here
// rather than reconstructed from fragments.
const (
	sseContentFirst  = `data: {"choices":[{"delta":{"content":"Hel"}}]}`
	sseContentLast   = `data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}`
	sseUsageChunk    = `data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":34,"total_tokens":46,"prompt_tokens_details":{"cached_tokens":5}}}`
	sseDoneChunk     = `data: [DONE]`
	nativeDoneRecord = `{"model":"qwen3:latest","done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":34}`
)

// engineStream is the exact byte stream a fake OpenAI-dialect engine writes,
// with or without the trailing usage chunk — the bytes the strip-back is
// measured against.
func engineStream(withUsage bool) string {
	stream := sseContentFirst + "\n\n" + sseContentLast + "\n\n"
	if withUsage {
		stream += sseUsageChunk + "\n\n"
	}
	return stream + sseDoneChunk + "\n\n"
}

// bodyAsksForUsage reports whether a request body carried
// stream_options.include_usage — the condition under which the fake engines
// grow a usage chunk, exactly as llama.cpp and vLLM do.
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

func TestInjectUsageOptions_AddsOnlyWhenAbsentAndStreamTrue(t *testing.T) {
	t.Run("adds include_usage to a streaming body with no stream_options", func(t *testing.T) {
		body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`)
		out, injected := injectUsageOptions(body)
		require.True(t, injected)

		var doc map[string]any
		require.NoError(t, json.Unmarshal(out, &doc))
		opts, ok := doc["stream_options"].(map[string]any)
		require.True(t, ok, "stream_options present in %v", doc)
		assert.Equal(t, true, opts["include_usage"])
		assert.Equal(t, "m", doc["model"])
	})

	t.Run("never overrides the client's own stream_options", func(t *testing.T) {
		// Either direction is forbidden: a client that asked for usage keeps
		// its request, and a client that refused it is not overridden.
		for _, body := range []string{
			`{"stream":true,"stream_options":{"include_usage":true}}`,
			`{"stream":true,"stream_options":{"include_usage":false}}`,
			`{"stream":true,"stream_options":{}}`,
		} {
			out, injected := injectUsageOptions([]byte(body))
			assert.False(t, injected, "body %q", body)
			assert.Equal(t, body, string(out), "body %q must be forwarded byte-identical", body)
		}
	})

	t.Run("leaves non-streaming bodies untouched", func(t *testing.T) {
		for _, body := range []string{
			`{"model":"m","stream":false}`,
			`{"model":"m"}`,
			`{"model":"m","stream":"true"}`,
		} {
			out, injected := injectUsageOptions([]byte(body))
			assert.False(t, injected, "body %q", body)
			assert.Equal(t, body, string(out))
		}
	})

	t.Run("leaves non-object and invalid bodies byte-identical", func(t *testing.T) {
		for _, body := range []string{
			``,
			`[{"stream":true}]`,
			`"stream"`,
			`not json`,
			`{"stream":true} trailing`,
		} {
			out, injected := injectUsageOptions([]byte(body))
			assert.False(t, injected, "body %q", body)
			assert.Equal(t, body, string(out))
		}
	})
}

func TestInjectUsageOptions_KeepsJSONSemanticsAndFixesContentLength(t *testing.T) {
	original := []byte(`{"model":"qwen3","messages":[{"role":"user","content":"héllo <world> & \"quotes\""}],"stream":true,"temperature":0.5}`)

	out, injected := injectUsageOptions(original)
	require.True(t, injected)

	var before, after map[string]any
	require.NoError(t, json.Unmarshal(original, &before))
	require.NoError(t, json.Unmarshal(out, &after))
	injectedOptions := after["stream_options"]
	delete(before, "stream_options")
	delete(after, "stream_options")
	assert.Equal(t, before, after, "every original field survives the re-encode")

	opts, ok := injectedOptions.(map[string]any)
	require.True(t, ok, "stream_options is an object, got %T", injectedOptions)
	assert.Equal(t, true, opts["include_usage"])

	// The re-encoded body is a different length than the client sent, so the
	// caller-side contract is that the replayed request advertises the new
	// length: handleHTTP recomputes attemptReq.ContentLength at the attempt
	// loop (proxy.go, the attemptReq.Body replay site) from len(bodyBytes).
	// A declared length that disagrees with the bytes truncates or corrupts
	// the forwarded request — the wiring test below pins the header the
	// engine actually receives.
	assert.Greater(t, len(out), len(original))
}

func TestUsageTailParser_TakesNumbersAndStripsTheUsageChunkByteExactly(t *testing.T) {
	// The engine grew the usage chunk because PAIR injected
	// stream_options; a client that did not ask for usage must receive
	// exactly the stream it would have received without the injection
	// (Review-Focus-1's byte-exact strip-back).
	stream := engineStream(true)
	expected := engineStream(false)

	var calls []usageObservation
	parser := newUsageTailParser(usageDialectInjectOpenAI, func(u usageObservation) {
		calls = append(calls, u)
	})
	tail := &usageTail{rc: &dribbleReader{data: []byte(stream)}, parser: parser, strip: true}

	got, err := io.ReadAll(tail)
	require.NoError(t, err)
	assert.Equal(t, expected, string(got), "client received the stream minus the usage chunk, byte-for-byte")

	require.Len(t, calls, 1, "observer called exactly once")
	assert.Equal(t, 12, calls[0].PromptTokens)
	assert.Equal(t, 34, calls[0].CompletionTokens)
	require.NotNil(t, calls[0].CachedTokens)
	assert.Equal(t, 5, *calls[0].CachedTokens)
}

func TestUsageTailParser_KeepsTheTailWhenTheClientStreamWasNotInjected(t *testing.T) {
	// strip=false is the uninjected configuration (flag off, or the client
	// set stream_options itself): the parser still takes the numbers, but
	// every byte — usage chunk included — reaches the client untouched.
	stream := engineStream(true)

	var calls []usageObservation
	parser := newUsageTailParser(usageDialectInjectOpenAI, func(u usageObservation) {
		calls = append(calls, u)
	})
	tail := &usageTail{rc: &dribbleReader{data: []byte(stream)}, parser: parser, strip: false}

	got, err := io.ReadAll(tail)
	require.NoError(t, err)
	assert.Equal(t, stream, string(got), "uninjected streams pass through byte-identical")

	require.Len(t, calls, 1, "observation still runs without injection")
	assert.Equal(t, 12, calls[0].PromptTokens)
	assert.Equal(t, 34, calls[0].CompletionTokens)
}

func TestUsageTailParser_OllamaNativeNeverStripsOnlyObserves(t *testing.T) {
	// Ollama-native streams already carry their counts in the terminal
	// done:true record, so the filter observes and nothing else: the record
	// is part of the client's stream and passes through untouched — even
	// under a strip-enabled configuration, because the native dialect never
	// marks a record strippable.
	stream := `{"model":"qwen3:latest","done":false}` + "\n" + nativeDoneRecord + "\n"

	var calls []usageObservation
	parser := newUsageTailParser(usageDialectObserveNative, func(u usageObservation) {
		calls = append(calls, u)
	})
	tail := &usageTail{rc: &dribbleReader{data: []byte(stream)}, parser: parser, strip: true}

	got, err := io.ReadAll(tail)
	require.NoError(t, err)
	assert.Equal(t, stream, string(got), "native NDJSON passes through untouched")

	require.Len(t, calls, 1)
	assert.Equal(t, 12, calls[0].PromptTokens)
	assert.Equal(t, 34, calls[0].CompletionTokens)
	assert.Nil(t, calls[0].CachedTokens, "the native record's cached count is out of this task's scope")
}

func TestUsageTailParser_NativeNonStreamingProducesNoObservation(t *testing.T) {
	// Ruling R2A-6: a non-streaming native response states nothing about
	// first-content timing (its ttfb ≈ wall), and the scheduler derives the
	// decode span from wallMs − ttfbMs — such a sample would claim thousands
	// of tok/s and poison the estimator. So native observation is gated on
	// the request declaring "stream":true; without it the route classifies
	// none and the single done:true record of a buffered response can never
	// reach the estimator.
	ollama, ok := profileFor("ollama")
	require.True(t, ok)
	require.Equal(t, usageDialectObserveNative, ollama.usageDialect(http.MethodPost, "/api/chat", true),
		"a streaming native request still observes")
	assert.Equal(t, usageDialectNone, ollama.usageDialect(http.MethodPost, "/api/chat", false),
		"a non-streaming native request grows no tail")
	assert.Equal(t, usageDialectNone, ollama.usageDialect(http.MethodPost, "/api/generate", false),
		"a non-streaming native request grows no tail")

	// The gated classifier's answer is what the copy path attaches, so show
	// the whole chain: the none parser the gate produces passes the done
	// record through and never fires an observation.
	stream := nativeDoneRecord + "\n"
	var calls int
	parser := newUsageTailParser(usageDialectNone, func(u usageObservation) { calls++ })
	tail := &usageTail{rc: &dribbleReader{data: []byte(stream)}, parser: parser, strip: false}

	got, err := io.ReadAll(tail)
	require.NoError(t, err)
	assert.Equal(t, stream, string(got), "bytes pass through untouched")
	assert.Zero(t, calls, "a non-streaming native response produces no observation")
}

func TestUsageTailParser_AntropicNeverParses(t *testing.T) {
	// Anthropic-dialect routes carry usage in message_delta events, which are
	// out of scope this task. The classifier marks them non-observable on
	// every profile, and a non-observable parser never calls the observer
	// even when usage-shaped bytes flow through it.
	for _, profile := range profiles {
		assert.Equal(t, usageDialectNone, profile.usageDialect(http.MethodPost, "/v1/messages", true),
			"Anthropic route on the %s profile", profile.Name)
	}

	stream := "event: message_delta\n" +
		`data: {"type":"message_delta","usage":{"output_tokens":34}}` + "\n\n" +
		"event: message_stop\n" +
		`data: {"type":"message_stop"}` + "\n\n"

	var calls int
	parser := newUsageTailParser(usageDialectNone, func(u usageObservation) { calls++ })
	tail := &usageTail{rc: io.NopCloser(strings.NewReader(stream)), parser: parser, strip: true}

	got, err := io.ReadAll(tail)
	require.NoError(t, err)
	assert.Equal(t, stream, string(got), "bytes pass through untouched")
	assert.Zero(t, calls, "observer never called for a non-observable dialect")
}

func TestUsageDialect_PerProfileRouteTable(t *testing.T) {
	// The dialect table (P-B7): injection on the two readable OpenAI chat
	// routes of llamacpp/vLLM/ollama, observe-only on Ollama's native
	// generation routes (streaming requests only, ruling R2A-6), and nothing
	// on /v1/responses (ruling R2A-5), LM Studio (its usage support is
	// unvalidated), or Anthropic routes.
	const streaming = true
	injectable := []string{"ollama", "llamacpp", "vllm"}
	for _, name := range injectable {
		profile, ok := profileFor(name)
		require.True(t, ok, "%s profile missing", name)
		assert.True(t, profile.UsageInjectable, "%s is usage-injectable", name)
		assert.Equal(t, usageDialectInjectOpenAI, profile.usageDialect(http.MethodPost, "/v1/chat/completions", streaming), name)
		assert.Equal(t, usageDialectInjectOpenAI, profile.usageDialect(http.MethodPost, "/v1/completions", streaming), name)
		// Ruling R2A-5: /v1/responses answers in the responses dialect, whose
		// usage rides an event shape the parser cannot read — injecting there
		// is pure risk with no observation to show for it, so the route is
		// classified none: no injection, no parse.
		assert.Equal(t, usageDialectNone, profile.usageDialect(http.MethodPost, "/v1/responses", streaming), name)
	}

	ollama, ok := profileFor("ollama")
	require.True(t, ok)
	assert.Equal(t, usageDialectObserveNative, ollama.usageDialect(http.MethodPost, "/api/chat", streaming), "ollama native /api/chat observes")
	assert.Equal(t, usageDialectObserveNative, ollama.usageDialect(http.MethodPost, "/api/generate", streaming), "ollama native /api/generate observes")
	assert.Equal(t, usageDialectNone, ollama.usageDialect(http.MethodGet, "/v1/chat/completions", streaming), "non-POST is never observable")
	assert.Equal(t, usageDialectNone, ollama.usageDialect(http.MethodPost, "/api/pull", streaming), "unclassified paths are never observable")

	lmstudio, ok := profileFor("lmstudio")
	require.True(t, ok)
	assert.False(t, lmstudio.UsageInjectable, "LM Studio's usage support is unvalidated — recorded as unknown")
	assert.Equal(t, usageDialectNone, lmstudio.usageDialect(http.MethodPost, "/v1/chat/completions", streaming), "LM Studio never injects")
}

// newUsageStreamEngine returns a fake OpenAI-dialect engine: it captures each
// inference request's body and Content-Length and answers it with a
// multi-chunk SSE stream, growing the trailing usage chunk exactly when the
// request asked for usage.
func newUsageStreamEngine(t *testing.T) (*httptest.Server, func() (string, int64)) {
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
		chunk(sseContentFirst)
		chunk(sseContentLast)
		mu.Lock()
		asked := bodyAsksForUsage([]byte(body))
		mu.Unlock()
		if asked {
			chunk(sseUsageChunk)
		}
		chunk(sseDoneChunk)
	}))
	t.Cleanup(server.Close)
	return server, func() (string, int64) {
		mu.Lock()
		defer mu.Unlock()
		return body, contentLength
	}
}

// streamThroughFacade drives one inference request through the local facade
// path (handlePlain) and returns the bytes the client received.
func streamThroughFacade(t *testing.T, p *Proxy, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.RemoteAddr = "127.0.0.1:40000"
	rec := httptest.NewRecorder()
	p.soleFacade().handlePlain(rec, req)
	return rec
}

func TestHandlePlain_InjectsUsageOptionsAndStripsTailBackToClient(t *testing.T) {
	// The local-facade wiring, end to end inside one process: the injected
	// stream_options reach the engine with a consistent Content-Length, and
	// the client receives exactly the stream it would have received without
	// the injection.
	profile, ok := profileFor("ollama")
	require.True(t, ok)
	engine, captured := newUsageStreamEngine(t)

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "engine", engine.URL, "qwen3:latest"))
	p := testProxy(profile, disc, profile.FacadePort)

	clientBody := `{"model":"qwen3:latest","messages":[{"role":"user","content":"hi"}],"stream":true}`
	rec := streamThroughFacade(t, p, "/v1/chat/completions", clientBody)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	sentBody, sentLength := captured()
	assert.True(t, bodyAsksForUsage([]byte(sentBody)), "the engine received the injected stream_options: %s", sentBody)
	var sent map[string]any
	require.NoError(t, json.Unmarshal([]byte(sentBody), &sent))
	assert.Equal(t, "qwen3:latest", sent["model"])
	assert.Equal(t, int64(len(sentBody)), sentLength, "the replayed request advertised the re-encoded body's length")

	assert.Equal(t, engineStream(false), rec.Body.String(), "client received the multi-chunk stream minus the usage chunk")
}

func TestHandlePlain_NoUsageInjectionFlag_ForwardsTheRequestUninjected(t *testing.T) {
	// The P-B7 kill switch: with injection disabled the engine receives the
	// client's body byte-identical (no stream_options), and the client sees
	// the engine's stream as-is.
	profile, ok := profileFor("ollama")
	require.True(t, ok)
	engine, captured := newUsageStreamEngine(t)

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "engine", engine.URL, "qwen3:latest"))
	p := testProxy(profile, disc, profile.FacadePort)
	p.noUsageInjection = true

	clientBody := `{"model":"qwen3:latest","messages":[{"role":"user","content":"hi"}],"stream":true}`
	rec := streamThroughFacade(t, p, "/v1/chat/completions", clientBody)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	sentBody, _ := captured()
	assert.Equal(t, clientBody, sentBody, "body forwarded byte-identical with injection disabled")

	// The engine was never asked for usage, so it never grew one: the client
	// saw exactly the engine's stream.
	assert.Equal(t, engineStream(false), rec.Body.String())
}

func TestHandlePlain_ClientStreamOptions_PassesThroughAndIsNotStripped(t *testing.T) {
	// A client that set stream_options itself keeps its request verbatim
	// (never overridden in either direction), and the usage chunk the engine
	// grew in response reaches the client — PAIR only strips tails it
	// injected.
	profile, ok := profileFor("ollama")
	require.True(t, ok)
	engine, captured := newUsageStreamEngine(t)

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "engine", engine.URL, "qwen3:latest"))
	p := testProxy(profile, disc, profile.FacadePort)

	clientBody := `{"model":"qwen3:latest","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}`
	rec := streamThroughFacade(t, p, "/v1/chat/completions", clientBody)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	sentBody, _ := captured()
	assert.Equal(t, clientBody, sentBody, "client stream_options forwarded verbatim")
	assert.Equal(t, engineStream(true), rec.Body.String(), "the usage chunk the client asked for is not stripped")
}

func TestHandlePlain_OllamaNativeStream_PassesThroughUntouched(t *testing.T) {
	// Native /api/chat streams are observe-only: the request is never
	// injected, and the done:true record carrying the counts reaches the
	// client untouched.
	profile, ok := profileFor("ollama")
	require.True(t, ok)
	nativeStream := `{"model":"qwen3:latest","done":false}` + "\n" + nativeDoneRecord + "\n"
	var mu sync.Mutex
	var sentBody string
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		read, err := io.ReadAll(r.Body)
		if err == nil {
			mu.Lock()
			sentBody = string(read)
			mu.Unlock()
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, nativeStream)
	}))
	t.Cleanup(engine.Close)

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "engine", engine.URL, "qwen3:latest"))
	p := testProxy(profile, disc, profile.FacadePort)

	clientBody := `{"model":"qwen3:latest","messages":[{"role":"user","content":"hi"}],"stream":true}`
	rec := streamThroughFacade(t, p, "/api/chat", clientBody)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	mu.Lock()
	defer mu.Unlock()
	assert.Equal(t, clientBody, sentBody, "native request never injected")
	assert.Equal(t, nativeStream, rec.Body.String(), "native response passes through untouched")
}

func TestHandlePlain_ResponsesStream_IsForwardedByteIdentical(t *testing.T) {
	// Ruling R2A-5: the tail parser cannot read the responses dialect's usage
	// (a different event shape), so /v1/responses is never injected — not
	// even when the request streams and the profile is injectable. The
	// client's body must reach the engine exactly as sent, with no
	// stream_options added.
	profile, ok := profileFor("ollama")
	require.True(t, ok)
	engine, captured := newUsageStreamEngine(t)

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "engine", engine.URL, "qwen3:latest"))
	p := testProxy(profile, disc, profile.FacadePort)

	clientBody := `{"model":"qwen3:latest","input":"hi","stream":true}`
	rec := streamThroughFacade(t, p, "/v1/responses", clientBody)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

	sentBody, sentLength := captured()
	assert.Equal(t, clientBody, sentBody, "the responses route must not receive an injected stream_options")
	assert.Equal(t, int64(len(sentBody)), sentLength)
	assert.Equal(t, engineStream(false), rec.Body.String(), "the client sees the engine's stream verbatim")
}

func TestObservePeerUsage_NeverStripsTheTail(t *testing.T) {
	// The peer/mTLS ingress path (ruling R2A-2) attaches the same tail
	// filter, but it never injects — so it must never strip: the tail the
	// originating proxy injected still has to reach that proxy's own filter,
	// and a tail the engine grew on its own belongs to the client either way.
	profile, ok := profileFor("ollama")
	require.True(t, ok)
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, engineStream(true))
	}))
	t.Cleanup(engine.Close)
	target, err := url.Parse(engine.URL)
	require.NoError(t, err)

	p := testProxy(profile, NewDiscovery(), profile.FacadePort)
	f := p.soleFacade()
	proxy := f.newLocalReverseProxy(target)
	f.observePeerUsage(proxy, usageDialectInjectOpenAI, "qwen3:latest")

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"qwen3:latest","stream":true}`))
	rec := httptest.NewRecorder()
	proxy.ServeHTTP(rec, req)

	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	assert.Equal(t, engineStream(true), rec.Body.String(), "the peer path forwards the usage chunk untouched")
}
