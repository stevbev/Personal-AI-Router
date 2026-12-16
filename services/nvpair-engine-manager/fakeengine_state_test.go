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
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// slotRows is one decoded GET /slots answer, kept as a local type so the test
// reads the same fields a capacity reader will.
type slotRows struct {
	Slots []struct {
		ID    int     `json:"id"`
		State string  `json:"state"`
		Model *string `json:"model"`
	} `json:"slots"`
}

// setEngineState replaces the fake engine's capacity state via its
// /testctl/state endpoint, standing in for whatever a real engine's slots,
// context pool and queue happen to be at the moment a reader looks.
func setEngineState(t *testing.T, ex *Executor, body map[string]any) {
	t.Helper()
	st, err := ex.Status("fake")
	require.NoError(t, err, "status")
	raw, err := json.Marshal(body)
	require.NoError(t, err)
	url := fmt.Sprintf("http://127.0.0.1:%d/testctl/state", st.Port)
	resp, err := http.Post(url, "application/json", bytes.NewReader(raw))
	require.NoError(t, err, "set engine state")
	require.Equal(t, http.StatusOK, resp.StatusCode, "POST /testctl/state")
	require.NoError(t, resp.Body.Close())
}

// getFromFake GETs one path on the running fake engine and returns its status
// and body verbatim, so assertions can be made about the exact document the
// reader would parse — including the trailing line of the /metrics text.
func getFromFake(t *testing.T, ex *Executor, path string) (int, string) {
	t.Helper()
	st, err := ex.Status("fake")
	require.NoError(t, err, "status")
	resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d%s", st.Port, path))
	require.NoError(t, err, "GET %s", path)
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err, "read %s body", path)
	return resp.StatusCode, string(body)
}

// TestFakeEngineStateSurfaces is the control surface every capacity reader in
// this stage is tested against: one POST says what the engine's slots, context
// pool and queue look like, the three read surfaces say the same thing back in
// llama.cpp's own shapes, POSTing again replaces the whole state rather than
// patching it, the in-use rows can be spelled either way llama.cpp spells them
// because the reader's rule is "not idle", and "known": false takes all three
// read surfaces away at once — the adopted-Ollama case, where the engine has no
// capacity surface to read.
func TestFakeEngineStateSurfaces_ReflectTheConfiguredSlotsUntilReportingIsTurnedOff(t *testing.T) {
	ex := newTestExecutor(t, testEngineManifest(fakeEngineBin))
	t.Cleanup(func() { _ = ex.Stop("fake") })
	require.NoError(t, ex.Start(context.Background(), "fake"), "start")

	setEngineState(t, ex, map[string]any{
		"slots_total":    8,
		"running":        2,
		"running_models": []string{"qwen:7b", "qwen:7b"},
		"n_ctx":          32768,
		"deferred":       1,
	})

	// /slots carries the ceiling and the occupancy in one document: the length
	// of the array is the ceiling, the occupied rows are the in-use count, and
	// each occupied row names the model resident on it.
	code, body := getFromFake(t, ex, "/slots")
	require.Equal(t, http.StatusOK, code, "GET /slots")
	var rows slotRows
	require.NoError(t, json.Unmarshal([]byte(body), &rows), "GET /slots body: %s", body)
	require.Len(t, rows.Slots, 8, "the length of /slots is the slot ceiling")
	running := 0
	for _, s := range rows.Slots {
		require.Contains(t, []string{"idle", "running", "processing"}, s.State, "slot %d state", s.ID)
		if s.State == "idle" {
			require.Nil(t, s.Model, "idle slot %d must name no model", s.ID)
			continue
		}
		running++
		require.NotNil(t, s.Model, "occupied slot %d must name its resident model", s.ID)
		require.Equal(t, "qwen:7b", *s.Model, "occupied slot %d model", s.ID)
	}
	require.Equal(t, 2, running, "occupied slots are the in-use count")

	// /props keeps role "router": that is what the readiness probe in
	// manifests/llamacpp.json matches, so a fake that dropped it would make a
	// llama.cpp engine read as never-ready.
	code, body = getFromFake(t, ex, "/props")
	require.Equal(t, http.StatusOK, code, "GET /props")
	var props struct {
		Role      string `json:"role"`
		Busy      bool   `json:"busy"`
		Nctx      int    `json:"n_ctx"`
		KVUnified *bool  `json:"kv_unified"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &props), "GET /props body: %s", body)
	require.Equal(t, "router", props.Role, `/props must keep role "router" for the readiness probe`)
	require.True(t, props.Busy, "two slots are running")
	require.Equal(t, 32768, props.Nctx, "n_ctx")
	require.NotNil(t, props.KVUnified, "kv_unified")
	require.False(t, *props.KVUnified, "kv_unified")

	// /metrics is Prometheus text, and the deferred counter is the one fact
	// /slots cannot express: a deferred request never appears as a slot. The
	// ceiling and the in-use count come from /slots alone, so no gauge lines
	// belong here — a gauge the real engine does not publish would read
	// "unknown" on every real node while passing here.
	code, body = getFromFake(t, ex, "/metrics")
	require.Equal(t, http.StatusOK, code, "GET /metrics")
	require.NotContains(t, body, "gauge", "/metrics must publish only the deferred counter, got:\n%s", body)
	require.Contains(t, body, "# TYPE llama_deferred_requests_total counter", "/metrics body:\n%s", body)
	require.True(t, strings.HasSuffix(strings.TrimSpace(body), "llama_deferred_requests_total 1"),
		"/metrics must end with the deferred counter, got:\n%s", body)

	// A POST replaces the whole state, so an omission is a zero rather than the
	// value the previous POST left behind.
	setEngineState(t, ex, map[string]any{"slots_total": 4})
	code, body = getFromFake(t, ex, "/slots")
	require.Equal(t, http.StatusOK, code, "GET /slots after replacing the state")
	rows = slotRows{}
	require.NoError(t, json.Unmarshal([]byte(body), &rows), "GET /slots body: %s", body)
	require.Len(t, rows.Slots, 4, "the new ceiling replaces the old one")
	for _, s := range rows.Slots {
		require.Equal(t, "idle", s.State, "slot %d: nothing is running any more", s.ID)
		require.Nil(t, s.Model, "idle slot %d must name no model", s.ID)
	}
	code, body = getFromFake(t, ex, "/metrics")
	require.Equal(t, http.StatusOK, code, "GET /metrics after replacing the state")
	require.True(t, strings.HasSuffix(strings.TrimSpace(body), "llama_deferred_requests_total 0"),
		"the old counter must not survive the replace, got:\n%s", body)

	// The same slots spelled the other way llama.cpp uses. The contract a
	// reader must implement is "not idle is in use", so the fixture has to be
	// able to say "processing": a decoder written as state == "running" would
	// read these busy slots as idle, which is the saturation blind spot this
	// plan exists to close.
	setEngineState(t, ex, map[string]any{
		"slots_total":    3,
		"running":        2,
		"running_models": []string{"qwen:7b", "deepseek:r1"},
		"running_state":  "processing",
	})
	code, body = getFromFake(t, ex, "/slots")
	require.Equal(t, http.StatusOK, code, "GET /slots with running_state \"processing\"")
	rows = slotRows{}
	require.NoError(t, json.Unmarshal([]byte(body), &rows), "GET /slots body: %s", body)
	require.Len(t, rows.Slots, 3, "ceiling")
	busy := 0
	for _, s := range rows.Slots {
		require.Contains(t, []string{"idle", "running", "processing"}, s.State, "slot %d state", s.ID)
		if s.State == "idle" {
			continue
		}
		busy++
		require.Equal(t, "processing", s.State, "the occupied rows carry the configured spelling")
		require.NotNil(t, s.Model, "a non-idle slot %d is in use and must name its model", s.ID)
	}
	require.Equal(t, 2, busy, "non-idle rows are the in-use count whatever the spelling")

	// A state outside the set cannot be configured, so a typo in a test cannot
	// quietly invent a fourth state for a reader to trip over.
	st, err := ex.Status("fake")
	require.NoError(t, err, "status")
	raw, err := json.Marshal(map[string]any{"slots_total": 2, "running": 1, "running_state": "busy"})
	require.NoError(t, err)
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/testctl/state", st.Port), "application/json", bytes.NewReader(raw))
	require.NoError(t, err, "POST /testctl/state with a bogus running_state")
	require.Equal(t, http.StatusBadRequest, resp.StatusCode, "a bogus running_state is refused")
	require.NoError(t, resp.Body.Close())
	code, body = getFromFake(t, ex, "/slots")
	require.Equal(t, http.StatusOK, code, "GET /slots after the refused POST")
	rows = slotRows{}
	require.NoError(t, json.Unmarshal([]byte(body), &rows), "GET /slots body: %s", body)
	require.Equal(t, "processing", rows.Slots[0].State, "the refused POST must leave the state alone")

	// No capacity surface at all: all three read surfaces answer 404 together.
	setEngineState(t, ex, map[string]any{"known": false})
	for _, path := range []string{"/props", "/slots", "/metrics"} {
		code, body = getFromFake(t, ex, path)
		require.Equal(t, http.StatusNotFound, code, "GET %s after \"known\": false, body: %s", path, body)
	}
}
