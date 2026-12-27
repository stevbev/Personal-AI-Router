// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Cross-process smoke for the availability endpoint. A real nvpair-proxy
// binary, enabled the way the broker enables it (facade/enable over stdio),
// answers GET /v1/capacity on its loopback facade port from stored state —
// with nothing discovered and no engine behind it, the document must still
// arrive. This is the end-to-end pin the projector unit tests cannot make:
// the route survives the real HTTP server, the plain/loopback personality,
// and the real JSON encoding all together.
package tests

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProxy_CapacityEndpointAnswersFromStoredState(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns the real proxy binary and binds a live facade port; skipped under -short")
	}

	// No engine on argv and no broker: the proxy starts with nothing
	// discovered, so every assertion here proves the endpoint answers from
	// empty state rather than from traffic.
	cmd := exec.Command(proxyBin)
	stdin, err := cmd.StdinPipe()
	require.NoError(t, err, "proxy stdin pipe")
	stdout, err := cmd.StdoutPipe()
	require.NoError(t, err, "proxy stdout pipe")
	require.NoError(t, cmd.Start(), "start proxy")
	defer func() {
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}()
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

	client := &http.Client{Timeout: 15 * time.Second}
	get := func(path string) (int, string, map[string]any) {
		response, err := client.Get(fmt.Sprintf("http://127.0.0.1:%d%s", port, path))
		require.NoError(t, err, "GET %s", path)
		defer func() { _ = response.Body.Close() }()
		body, err := io.ReadAll(response.Body)
		require.NoError(t, err, "read %s body", path)
		var doc map[string]any
		require.NoError(t, json.Unmarshal(body, &doc), "decode %s body: %s", path, body)
		return response.StatusCode, response.Header.Get("Content-Type"), doc
	}

	status, contentType, doc := get("/v1/capacity")
	require.Equal(t, http.StatusOK, status, "an empty store still answers 200")
	assert.Equal(t, "application/json", contentType)
	assert.Equal(t, "ollama", doc["engine"], "the document names the facade's engine")
	require.Contains(t, doc, "models", "the models field is present even when nothing is discovered (empty is fine)")
	models, isArray := doc["models"].([]any)
	require.True(t, isArray, "models is an array, got %T", doc["models"])
	t.Logf("capacity document: %d models", len(models))
	require.Contains(t, doc, "nextCursor", "the end of the walk is a present, null cursor")
	assert.Nil(t, doc["nextCursor"])
	require.Contains(t, doc, "observedAt")

	// limit=0 is clamped to the default page, never a 400: a poller that
	// sends a degenerate limit still gets a document, not an error to parse.
	status, _, doc = get("/v1/capacity?limit=0")
	require.Equal(t, http.StatusOK, status, "limit=0 is clamped, not rejected")
	assert.NotContains(t, doc, "error")
	assert.Contains(t, doc, "models")
}
