// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// slotRows is one decoded GET /slots answer: in the pinned build the child
// answers with a BARE ARRAY (server-task.cpp:1513-1515) whose rows carry the
// boolean is_processing — no envelope, no "state" string, no "model" field
// (server-context.cpp:686-694). Kept as a local type so the test reads the
// same fields a capacity reader will.
type slotRows struct {
	ID           int  `json:"id"`
	Nctx         int  `json:"n_ctx"`
	Speculative  bool `json:"speculative"`
	IsProcessing bool `json:"is_processing"`
}

// setEngineState replaces the fake engine's capacity state via its
// /testctl/state endpoint, standing in for whatever the router and its
// children's slots, per-slot contexts and queues happen to look like at the
// moment a reader looks.
func setEngineState(t *testing.T, ex *Executor, engine string, body map[string]any) {
	t.Helper()
	st, err := ex.Status(engine)
	require.NoError(t, err, "status")
	raw, err := json.Marshal(body)
	require.NoError(t, err)
	postURL := fmt.Sprintf("http://127.0.0.1:%d/testctl/state", st.Port)
	resp, err := http.Post(postURL, "application/json", bytes.NewReader(raw))
	require.NoError(t, err, "set engine state")
	require.Equal(t, http.StatusOK, resp.StatusCode, "POST /testctl/state")
	require.NoError(t, resp.Body.Close())
}

// paintFakeModelRegistry widens the fake engine's model registry (one
// /api/pull per name) and replaces its resident set (one /testctl/loaded),
// so a test can shape what the fake's DEFAULT inventory and residency
// handlers render for the engine under test — the LM Studio recording's
// /api/v1/models shape (key + loaded_instances), or the Ollama recording's
// /api/tags + /api/ps pair — without inventing capacity fields the
// recordings do not have.
func paintFakeModelRegistry(t *testing.T, ex *Executor, engine string, models, loaded []string) {
	t.Helper()
	st, err := ex.Status(engine)
	require.NoError(t, err, "status")
	for _, name := range models {
		raw, err := json.Marshal(map[string]string{"name": name})
		require.NoError(t, err)
		resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/api/pull", st.Port), "application/json", bytes.NewReader(raw))
		require.NoError(t, err, "pull %s", name)
		_, err = io.ReadAll(resp.Body) // the pull answer is an NDJSON status stream
		require.NoError(t, err)
		require.NoError(t, resp.Body.Close())
		require.Equal(t, http.StatusOK, resp.StatusCode, "POST /api/pull for %s", name)
	}
	raw, err := json.Marshal(map[string][]string{"names": loaded})
	require.NoError(t, err)
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/testctl/loaded", st.Port), "application/json", bytes.NewReader(raw))
	require.NoError(t, err, "set loaded")
	require.NoError(t, resp.Body.Close())
	require.Equal(t, http.StatusOK, resp.StatusCode, "POST /testctl/loaded")
}

// getFromFake GETs one path on the running fake engine and returns its status
// and body verbatim, so assertions can be made about the exact document the
// reader would parse — including the trailing line of the /metrics text.
func getFromFake(t *testing.T, ex *Executor, engine, path string) (int, string) {
	t.Helper()
	st, err := ex.Status(engine)
	require.NoError(t, err, "status")
	resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d%s", st.Port, path))
	require.NoError(t, err, "GET %s", path)
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err, "read %s body", path)
	return resp.StatusCode, string(body)
}

// modelQuery encodes a model-parameter path exactly the way the reader and
// the fixtures do, so the fake is exercised through the same spelling.
func modelQuery(path, model string) string {
	return path + "?" + url.Values{"model": []string{model}}.Encode()
}

// TestFakeEngineStateSurfaces_ReflectTheConfiguredSlotsUntilReportingIsTurnedOff
// is the control surface every capacity reader in this stage is tested
// against. Every shape it asserts was recorded from the pinned build b11146
// (see enginestate_llamacpp.go for the file:line record): the router owns the
// port and refuses model-less slot and metrics reads; a child answers /slots
// with a bare array of boolean-occupied rows; sleeping models answer cached
// props but must never be asked for slots; the deferred gauge is
// llamacpp:requests_deferred; and "known": false takes all four read surfaces
// away at once — the adopted-Ollama case, where the engine has no capacity
// surface to read.
func TestFakeEngineStateSurfaces_ReflectTheConfiguredSlotsUntilReportingIsTurnedOff(t *testing.T) {
	ex := newTestExecutor(t, testEngineManifest(fakeEngineBin))
	t.Cleanup(func() { _ = ex.Stop("fake") })
	require.NoError(t, ex.Start(context.Background(), "fake"), "start")

	setEngineState(t, ex, "fake", map[string]any{
		"known":   true,
		"metrics": true,
		"models": []map[string]any{
			{"name": "qwen:7b", "status": "loaded", "slots": 8, "busy": 2, "n_ctx": 4096, "deferred": 3},
			{"name": "deepseek:r1", "status": "sleeping", "slots": 8, "busy": 0, "n_ctx": 2048, "deferred": 0},
			{"name": "llama3.2:1b", "status": "downloaded", "slots": 0, "busy": 0, "n_ctx": 0, "deferred": 0},
		},
	})

	// The router's own /props is what the readiness probe reads, and it
	// carries no capacity facts at all (server-models.cpp:1947-1969): a
	// reader looking for n_ctx or kv_unified here must find neither.
	code, body := getFromFake(t, ex, "fake", "/props")
	require.Equal(t, http.StatusOK, code, "GET /props")
	var props map[string]any
	require.NoError(t, json.Unmarshal([]byte(body), &props), "GET /props body: %s", body)
	require.Equal(t, "router", props["role"], `router /props must keep role "router" for the readiness probe`)
	for _, absent := range []string{"n_ctx", "kv_unified", "total_slots", "busy"} {
		require.NotContains(t, props, absent, "the router's /props reports no %s (recorded)", absent)
	}

	// /slots and /metrics without a model are refused, in the recorded words
	// (server-models.cpp:1876-1878).
	code, body = getFromFake(t, ex, "fake", "/slots")
	require.Equal(t, http.StatusBadRequest, code, "GET /slots without a model")
	require.Contains(t, body, "model name is missing from the request", "/slots refusal: %s", body)
	code, body = getFromFake(t, ex, "fake", "/metrics")
	require.Equal(t, http.StatusBadRequest, code, "GET /metrics without a model")
	require.Contains(t, body, "model name is missing from the request", "/metrics refusal: %s", body)

	// GET /slots?model=… is the slot authority for one model: a bare array
	// whose length is the pool and whose is_processing rows are the occupancy.
	code, body = getFromFake(t, ex, "fake", modelQuery("/slots", "qwen:7b"))
	require.Equal(t, http.StatusOK, code, "GET /slots?model=qwen:7b")
	var rows []slotRows
	require.NoError(t, json.Unmarshal([]byte(body), &rows), "GET /slots body must be a bare array: %s", body)
	require.Len(t, rows, 8, "the length of /slots is the slot ceiling")
	busy := 0
	for _, row := range rows {
		require.Equal(t, 4096, row.Nctx, "slot %d per-slot context", row.ID)
		if row.IsProcessing {
			busy++
		}
	}
	require.Equal(t, 2, busy, "is_processing rows are the in-use count")
	require.NotContains(t, body, `"state"`, "a recorded /slots row carries no state string: %s", body)
	require.NotContains(t, body, `"model"`, "a recorded /slots row names no model; the query is the attribution: %s", body)

	// Refusals per model, in the recorded words (server-models.cpp:1880-1889).
	code, body = getFromFake(t, ex, "fake", modelQuery("/slots", "llama3.2:1b"))
	require.Equal(t, http.StatusBadRequest, code, "a downloaded-but-not-loaded model has no slots to read")
	require.Contains(t, body, "model is not loaded", "/slots refusal: %s", body)
	code, body = getFromFake(t, ex, "fake", modelQuery("/slots", "nope:9b"))
	require.Equal(t, http.StatusBadRequest, code, "an unknown model cannot be probed")
	require.Contains(t, body, "model 'nope:9b' not found", "/slots refusal: %s", body)

	// A sleeping model must never be asked for slots — in the real engine
	// that request queues until the model wakes, so the fake refuses with 503
	// and a reader must go to the cached props instead.
	code, body = getFromFake(t, ex, "fake", modelQuery("/slots", "deepseek:r1"))
	require.Equal(t, http.StatusServiceUnavailable, code, "the fake refuses (never wakes) a sleeping model's slot read: %s", body)
	code, body = getFromFake(t, ex, "fake", modelQuery("/props", "deepseek:r1"))
	require.Equal(t, http.StatusOK, code, "a sleeping model answers cached props")
	var childProps struct {
		TotalSlots                int `json:"total_slots"`
		DefaultGenerationSettings struct {
			Nctx int `json:"n_ctx"`
		} `json:"default_generation_settings"`
		IsSleeping *bool `json:"is_sleeping"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &childProps), "child /props body: %s", body)
	require.Equal(t, 8, childProps.TotalSlots, "total_slots is the child's pool")
	require.Equal(t, 2048, childProps.DefaultGenerationSettings.Nctx, "default_generation_settings.n_ctx is the per-slot context")
	require.NotNil(t, childProps.IsSleeping)
	require.True(t, *childProps.IsSleeping, "is_sleeping")

	// /metrics carries the recorded "llamacpp:" names. requests_processing is
	// emitted because the real engine emits it; the deferred gauge is the one
	// fact a capacity reader may take from this surface (R13).
	code, body = getFromFake(t, ex, "fake", modelQuery("/metrics", "qwen:7b"))
	require.Equal(t, http.StatusOK, code, "GET /metrics?model=qwen:7b")
	require.Contains(t, body, "# TYPE llamacpp:requests_deferred gauge", "/metrics body:\n%s", body)
	require.True(t, strings.HasSuffix(strings.TrimSpace(body), "llamacpp:requests_deferred 3"), "/metrics must end with the deferred gauge, got:\n%s", body)
	require.Contains(t, body, "llamacpp:requests_processing 2", "/metrics body:\n%s", body)
	require.NotContains(t, body, "llama_deferred_requests_total", "the guessed metric name must be gone")

	// The started-without---metrics refusal, in the recorded words
	// (server-context.cpp:4669-4671).
	setEngineState(t, ex, "fake", map[string]any{
		"known":   true,
		"metrics": false,
		"models":  []map[string]any{{"name": "qwen:7b", "status": "loaded", "slots": 2, "busy": 0, "n_ctx": 1024, "deferred": 0}},
	})
	code, body = getFromFake(t, ex, "fake", modelQuery("/metrics", "qwen:7b"))
	require.Equal(t, http.StatusBadRequest, code, "GET /metrics without --metrics")
	require.Contains(t, body, "does not support metrics endpoint", "/metrics refusal: %s", body)

	// The router inventory: one row per model with the engine's own status
	// spellings (server-models.h:52-62).
	code, body = getFromFake(t, ex, "fake", "/models")
	require.Equal(t, http.StatusOK, code, "GET /models")
	var modelsDoc struct {
		Object string `json:"object"`
		Data   []struct {
			ID     string `json:"id"`
			Status struct {
				Value string `json:"value"`
			} `json:"status"`
		} `json:"data"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &modelsDoc), "GET /models body: %s", body)
	require.Equal(t, "list", modelsDoc.Object)
	statuses := map[string]string{}
	for _, m := range modelsDoc.Data {
		statuses[m.ID] = m.Status.Value
	}
	require.Equal(t, map[string]string{"qwen:7b": "loaded"}, statuses, "a POST replaces the whole state, so only the posted model is listed")

	// A state outside the recorded spellings cannot be configured, and the
	// refusal leaves the state untouched (400-before-mutation).
	st, err := ex.Status("fake")
	require.NoError(t, err, "status")
	raw, err := json.Marshal(map[string]any{"known": true, "models": []map[string]any{{"name": "x", "status": "busy", "slots": 2}}})
	require.NoError(t, err)
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/testctl/state", st.Port), "application/json", bytes.NewReader(raw))
	require.NoError(t, err, "POST /testctl/state with a bogus status")
	require.Equal(t, http.StatusBadRequest, resp.StatusCode, "a bogus status is refused")
	require.NoError(t, resp.Body.Close())
	code, body = getFromFake(t, ex, "fake", "/models")
	require.Contains(t, body, "qwen:7b", "the refused POST must leave the state alone")

	// Surface-read counters, so a reader test can prove it stayed off a
	// surface. The state has been replaced since the earlier probes (which
	// resets the counts), so probe once more against the fresh counters.
	code, _ = getFromFake(t, ex, "fake", modelQuery("/slots", "qwen:7b"))
	require.Equal(t, http.StatusOK, code)
	code, body = getFromFake(t, ex, "fake", "/testctl/calls")
	require.Equal(t, http.StatusOK, code, "GET /testctl/calls")
	var calls struct {
		Slots map[string]int `json:"slots"`
		Props map[string]int `json:"props"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &calls), "calls body: %s", body)
	require.Equal(t, map[string]int{"qwen:7b": 1}, calls.Slots, "only the loaded model's slots were read since the last state set")
	require.Empty(t, calls.Props, "no props read since the last state set")

	// No capacity surface at all: all four read surfaces answer 404 together.
	setEngineState(t, ex, "fake", map[string]any{"known": false})
	for _, path := range []string{"/props", "/slots", "/metrics", "/models"} {
		code, body = getFromFake(t, ex, "fake", path)
		require.Equal(t, http.StatusNotFound, code, "GET %s after \"known\": false, body: %s", path, body)
	}
}
