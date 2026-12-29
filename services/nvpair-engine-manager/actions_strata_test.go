// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// strataActionBody is the model list a keyless Strata would state for
// /v1/models; a GUI-keyed instance answers 401 until the reader brings the
// instance key resolved from its config.
const strataActionBody = `{"data":[{"id":"qwen3.8-flash-next-unsloth-ud-iq4_xs-v31"}]}`

// strata401Body is the refusal serve.server answers a gated surface with;
// dispatchAction embeds it trimmed into the action error, and the
// state-file fallback consumes that error unchanged.
const strata401Body = `{"error": {"type": "authentication_error", "message": "missing or wrong API key"}}`

const strataActionPort = 47831

// strataActionExecutor is a running one-port engine named engine whose only
// action is an HTTP GET /v1/models, the shape strata's loaded_models takes.
func strataActionExecutor(t *testing.T, engine string, act Action) *Executor {
	t.Helper()
	m := testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt()))
	m.Engine = engine
	m.Actions = map[string]Action{"loaded_models": act}
	ex := newTestExecutor(t, m)
	st, err := ex.state(engine)
	require.NoError(t, err)
	st.mu.Lock()
	st.installed = true
	st.running = true
	st.healthy = true
	st.port = strataActionPort
	st.mu.Unlock()
	return ex
}

// strataHTTPResponse builds an answer for the inline transports below,
// which steer on the request's Authorization header — something the
// table-driven guarded transport cannot express.
func strataHTTPResponse(status int, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
}

func strataModelsAction() Action {
	return Action{HTTP: &ActionHTTP{Method: "GET", Path: "/v1/models"}}
}

// A GUI-keyed Strata refuses the action's first keyless attempt; the retry
// brings the key resolved from the instance config, and the primary engine
// surface — not the state-file fallback — states the model list.
func TestAction_StrataAuthenticatesFromTheInstanceConfigAfterARefusal(t *testing.T) {
	const key = "a-generated-instance-key"
	ex := strataActionExecutor(t, "strata", strataModelsAction())
	hits := map[string]int{}
	auth := map[string][]string{}
	ex.client = capacityTransportGuarded(t,
		func(path string) string {
			if path == "/v1/models" {
				return key
			}
			return ""
		},
		map[string]string{"/v1/models": strataActionBody}, hits, auth)
	ex.strataKeyLookup = func(port int) (string, bool) {
		require.Equal(t, strataActionPort, port, "the key is resolved for the refused engine's port")
		return key, true
	}

	captured := &captureDebug{}
	previousLogger := slog.Default()
	slog.SetDefault(slog.New(captured))
	t.Cleanup(func() { slog.SetDefault(previousLogger) })

	raw, err := ex.Action(context.Background(), "strata", "loaded_models", nil)
	require.NoError(t, err, "a resolvable key must make the action answer")
	assert.Equal(t, strataActionBody, string(raw))
	assert.Equal(t, []string{"", "Bearer " + key}, auth["/v1/models"], "one keyless attempt, one authenticated retry, never more")
	assert.Equal(t, 2, hits["/v1/models"])
	assert.NotEmpty(t, captured.matching("strata action read with instance-config key"),
		"the authenticated answer says so in Debug — metadata only, never the key")
}

// A refusal whose key cannot be resolved is today's error, byte for byte:
// the engine:models inventory path (models.go) falls back to
// loadedModelsFromStateFiles whenever this action fails, and consumers of
// the failure keep seeing exactly the text they see today.
func TestAction_StrataRefusalWithNoKeyKeepsTheFallbackErrorText(t *testing.T) {
	ex := strataActionExecutor(t, "strata", strataModelsAction())
	hits := map[string]int{}
	auth := map[string][]string{}
	ex.client = capacityTransportGuarded(t,
		func(path string) string {
			if path == "/v1/models" {
				return "some-key"
			}
			return ""
		},
		map[string]string{"/v1/models": strataActionBody}, hits, auth)
	ex.strataKeyLookup = func(int) (string, bool) { return "", false }

	_, err := ex.Action(context.Background(), "strata", "loaded_models", nil)
	require.Error(t, err)
	assert.Equal(t, fmt.Sprintf("action %q: engine returned HTTP 401: %s", "loaded_models", strata401Body), err.Error(),
		"the error the fallback consumes today, unchanged")
	assert.Equal(t, 1, hits["/v1/models"], "one attempt, no retry without a key")
	assert.Equal(t, []string{""}, auth["/v1/models"])
}

// When the resolved key still gets refused, the retry's answer is the one
// reported — the engine that refused the credential is the more current
// witness than the one that refused its absence.
func TestAction_StrataRetryStillRefusedKeepsTheErrorShape(t *testing.T) {
	ex := strataActionExecutor(t, "strata", strataModelsAction())
	hits := map[string]int{}
	ex.client = &http.Client{Transport: healthProbeTransport(func(req *http.Request) (*http.Response, error) {
		hits[req.URL.Path]++
		switch req.Header.Get("Authorization") {
		case "":
			return strataHTTPResponse(401, `{"error": "first refusal"}`), nil
		case "Bearer a-stale-key":
			return strataHTTPResponse(401, `{"error": "second refusal"}`), nil
		}
		return strataHTTPResponse(200, strataActionBody), nil
	})}
	lookups := 0
	ex.strataKeyLookup = func(int) (string, bool) {
		lookups++
		return "a-stale-key", true
	}

	_, err := ex.Action(context.Background(), "strata", "loaded_models", nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "second refusal", "the retry's body answers")
	assert.NotContains(t, err.Error(), "first refusal")
	assert.Equal(t, 1, lookups, "one resolution per action call")
	assert.Equal(t, 2, hits["/v1/models"], "one keyless attempt, one retry")
}

// The first attempt consumes the request body's reader; a naive retry would
// send params-in-body actions — the engine's mutating surfaces — with an
// empty body, which no test would notice until production.
func TestAction_StrataRetryCarriesTheRequestBodyAgain(t *testing.T) {
	const key = "a-generated-instance-key"
	params := `{"model":"qwen/q2_0"}`
	ex := strataActionExecutor(t, "strata", Action{HTTP: &ActionHTTP{Method: "POST", Path: "/v1/models/start"}})
	var bodies []string
	ex.client = &http.Client{Transport: healthProbeTransport(func(req *http.Request) (*http.Response, error) {
		raw, err := io.ReadAll(req.Body)
		require.NoError(t, err)
		bodies = append(bodies, string(raw))
		if req.Header.Get("Authorization") != "Bearer "+key {
			return strataHTTPResponse(401, strata401Body), nil
		}
		return strataHTTPResponse(200, `{"started":true}`), nil
	})}
	ex.strataKeyLookup = func(int) (string, bool) { return key, true }

	raw, err := ex.Action(context.Background(), "strata", "loaded_models", json.RawMessage(params))
	require.NoError(t, err)
	assert.Equal(t, `{"started":true}`, string(raw))
	require.Len(t, bodies, 2)
	assert.Equal(t, params, bodies[0], "the keyless attempt carries the params")
	assert.Equal(t, params, bodies[1], "the retry carries the params again, not an empty body")
}

// The action path follows redirects with the shared client today. Adding a
// credential must not add a leak: the authenticated attempt refuses to
// follow, so the bearer never travels to the redirect target.
func TestAction_StrataAuthenticatedReadNeverFollowsARedirect(t *testing.T) {
	const key = "a-generated-instance-key"
	ex := strataActionExecutor(t, "strata", strataModelsAction())
	hits := map[string]int{}
	ex.client = &http.Client{Transport: healthProbeTransport(func(req *http.Request) (*http.Response, error) {
		hits[req.URL.Path]++
		switch req.URL.Path {
		case "/v1/models":
			if req.Header.Get("Authorization") == "" {
				return strataHTTPResponse(401, strata401Body), nil
			}
			resp := strataHTTPResponse(302, `{"redirected":true}`)
			resp.Header.Set("Location", "/elsewhere")
			return resp, nil
		default:
			return strataHTTPResponse(200, strataActionBody), nil
		}
	})}
	ex.strataKeyLookup = func(int) (string, bool) { return key, true }

	_, err := ex.Action(context.Background(), "strata", "loaded_models", nil)
	require.Error(t, err, "the authenticated attempt surfaces the redirect instead of riding it")
	assert.Contains(t, err.Error(), "engine returned HTTP 302")
	assert.Equal(t, 2, hits["/v1/models"], "one keyless attempt, one authenticated attempt")
	assert.NotContains(t, hits, "/elsewhere", "the redirect was never followed: a bearer never travels")
}

// An open-gate Strata never triggers a lookup, and a non-Strata engine's
// 401 is nobody's key problem: no lookups, no Authorization header, today's
// failure.
func TestAction_PaysNothingForKeylessStrataAndOtherEngines(t *testing.T) {
	lookups := 0
	for _, engine := range []string{"strata", "ollama"} {
		t.Run(engine, func(t *testing.T) {
			ex := strataActionExecutor(t, engine, strataModelsAction())
			auth := map[string][]string{}
			keyFor := func(string) string { return "" }
			if engine == "ollama" {
				keyFor = func(path string) string {
					if path == "/v1/models" {
						return "ollama-answers-401-without-a-key-we-own"
					}
					return ""
				}
			}
			ex.client = capacityTransportGuarded(t, keyFor,
				map[string]string{"/v1/models": strataActionBody}, nil, auth)
			ex.strataKeyLookup = func(int) (string, bool) {
				lookups++
				return "", false
			}

			_, err := ex.Action(context.Background(), engine, "loaded_models", nil)
			if engine == "ollama" {
				require.Error(t, err, "another engine's 401 stays today's failure")
			} else {
				require.NoError(t, err, "an open-gate Strata answers keyless")
			}
			assert.Zero(t, lookups, "no refusal we could act on, no disk lookup")
			for path, headers := range auth {
				for _, h := range headers {
					assert.Empty(t, h, "read of %s carried a credential it was not earned for", path)
				}
			}
		})
	}
}

// The key is a credential: not in the sweep's Debug records, not in the
// success path, not in the stale-key error.
func TestAction_KeepsTheKeyOutOfActionErrorsAndLogs(t *testing.T) {
	const key = "sensitive-generated-key"
	const staleKey = "a-rotated-away-key"

	ex := strataActionExecutor(t, "strata", strataModelsAction())
	guard := func(path string) string {
		if path == "/v1/models" {
			return key
		}
		return ""
	}
	captured := &captureDebug{}
	previousLogger := slog.Default()
	slog.SetDefault(slog.New(captured))
	t.Cleanup(func() { slog.SetDefault(previousLogger) })

	ex.client = capacityTransportGuarded(t, guard, map[string]string{"/v1/models": strataActionBody}, nil, nil)
	ex.strataKeyLookup = func(int) (string, bool) { return key, true }
	_, err := ex.Action(context.Background(), "strata", "loaded_models", nil)
	require.NoError(t, err)
	require.NotEmpty(t, captured.matching("strata"), "the sweep logged at all — the assertion below would otherwise pass vacuously")
	for _, rec := range captured.matching() {
		require.NotContains(t, rec, key, "a Debug record carried the credential")
	}

	ex2 := strataActionExecutor(t, "strata", strataModelsAction())
	ex2.client = capacityTransportGuarded(t, guard, map[string]string{"/v1/models": strataActionBody}, nil, nil)
	ex2.strataKeyLookup = func(int) (string, bool) { return staleKey, true }
	_, err = ex2.Action(context.Background(), "strata", "loaded_models", nil)
	require.Error(t, err)
	require.NotContains(t, err.Error(), key)
	require.NotContains(t, err.Error(), staleKey)
}
