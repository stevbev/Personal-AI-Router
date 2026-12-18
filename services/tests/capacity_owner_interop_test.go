// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package tests

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// TestProxy_RoutesToTheEngineWhoseCapacityRecordsAdvertiseTheModel drives the
// real broker and proxy binaries with two manual nodes that name their models
// ONLY through a capacity record — the node/add-manual payloads carry no
// "models" key at all — and asserts the routing outcome the one-record world
// depends on: the request is dispatched (not locally rejected) and lands on
// the owner that serves it. The two owners are ID-ordered so the 502-answerer
// is dialed first and the failover to the 200-answerer is the request path,
// not a coincidence of ordering.
//
// This is a skip-free private-port test from the runBlockedProxyBurst family:
// it uses no multicast, no real cluster, and no fixed port, so it never
// self-skips on a developer machine the way the multicast-gated interop tests
// can. It is the cross-process twin of the Task 13 pins in the proxy's own
// priority_test.go and must keep passing when the name inventories are
// deleted; if it ever needs a "models" key to pass, the deletion regressed.
func TestProxy_RoutesToTheEngineWhoseCapacityRecordsAdvertiseTheModel(t *testing.T) {
	var busyHits, okHits atomic.Int64
	busy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		busyHits.Add(1)
		w.WriteHeader(http.StatusBadGateway)
	}))
	serving := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		okHits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, writeErr := io.WriteString(w, `{"message":{"role":"assistant","content":"served"},"done":true}`)
		require.NoError(t, writeErr)
	}))
	t.Cleanup(func() {
		busy.Close()
		serving.Close()
	})

	stdin, msgs, stderr, cleanup := startBrokerWith(t, "--proxy-path", proxyBin, "--proxy-engines", "ollama")
	t.Cleanup(cleanup)
	go func() {
		for range stderr {
		}
	}()

	waitForMethod(t, msgs, "app:ready", 15*time.Second)
	proxyPort := waitProxyReady(t, stdin, msgs, 15*time.Second)

	// Both nodes advertise "capacity-model" through their capacity record
	// only. IDs sort so the 502-answerer ("inv-a-*") precedes the serving one
	// ("inv-b-*") in the stable-ID fallback order resolveCandidates uses with
	// no scheduler priority set.
	capacityRows := map[string]any{
		"engine": "ollama",
		"models": []any{map[string]any{"name": "capacity-model", "loaded": true}},
	}
	requestID := 200
	for _, target := range []struct {
		id   string
		port int
	}{{"inv-a-502", portOfURL(t, busy.URL)}, {"inv-b-200", portOfURL(t, serving.URL)}} {
		callBrokerRPC(t, stdin, msgs, requestID, "ollama-proxy:node/add-manual", map[string]any{
			"id":        target.id,
			"host":      "127.0.0.1",
			"port":      target.port,
			"addresses": []string{"127.0.0.1"},
			"capacity":  capacityRows,
		})
		requestID++
	}

	client := &http.Client{Timeout: 15 * time.Second}
	post := func(model string) (int, string) {
		resp, err := client.Post(
			fmt.Sprintf("http://127.0.0.1:%d/api/chat", proxyPort),
			"application/json",
			strings.NewReader(fmt.Sprintf(`{"model":%q,"messages":[]}`, model)),
		)
		require.NoError(t, err, "POST through the proxy")
		body, readErr := io.ReadAll(resp.Body)
		require.NoError(t, readErr)
		_ = resp.Body.Close()
		return resp.StatusCode, string(body)
	}

	// One: the request lands on the serving owner. Both nodes own the model
	// on the strength of their rows; the first dials answer 502 and the
	// failover walks to the second.
	status, body := post("capacity-model")
	require.Equal(t, http.StatusOK, status, "capacity-only owners must be dispatched to and the healthy one serve: %s", body)
	require.Contains(t, body, "served")
	require.Equal(t, int64(1), busyHits.Load(), "the 502 owner was dialed once")
	require.Equal(t, int64(1), okHits.Load(), "the request landed on the healthy owner")

	// Two: a model NO capacity record names is rejected locally with zero new
	// upstream dials — both records state rows, so the stated inventory rules
	// the model out (ruling R35's fourth row, end-to-end through real
	// binaries). A name list is nowhere in this test to rescue it.
	busyBefore, okBefore := busyHits.Load(), okHits.Load()
	status, body = post("absent-model")
	require.Equal(t, http.StatusBadGateway, status,
		"an unlisted model against stated inventories is a local rejection: %s", body)
	require.Equal(t, busyBefore, busyHits.Load(), "a local rejection dials nobody")
	require.Equal(t, okBefore, okHits.Load(), "a local rejection dials nobody")
}
