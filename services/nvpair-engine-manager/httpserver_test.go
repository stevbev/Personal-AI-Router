// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// Inventory must report a timeout as unavailable. A successful empty list
// would make clients discard models when only the status probe was slow.
func TestModelsHandler_RejectsSweepThatExpiresDuringStatusProbe(t *testing.T) {
	fixture := newBlockedReadinessFixture(t)
	ex := fixture.executor
	enableModelInventory(t, ex)
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	req := httptest.NewRequest(http.MethodGet, modelsPath, nil).WithContext(ctx)
	response := httptest.NewRecorder()
	// Signal that the handler returned so its deadline can be checked separately.
	finished := make(chan struct{})
	go func() {
		modelsHandler(ex)(response, req)
		close(finished)
	}()
	awaitProbeStart(t, fixture.probeStarted)
	select {
	case <-finished:
	case <-time.After(time.Second):
		fixture.releaseProbe()
		require.FailNow(t, "inventory response ignored its deadline")
	}
	require.Equal(t, http.StatusServiceUnavailable, response.Code)
	fixture.releaseProbe()
}

// Model requests must stop waiting for an engine operation at the caller's
// deadline or the service's own limit, whichever expires first.
func TestModelsHandler_EnforcesDeadlinesDuringEngineOperation(t *testing.T) {
	test := func(name string, callerTimeout, wantElapsed time.Duration) {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				m := testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt()))
				platform := m.Platforms[runtime.GOOS+"/"+runtime.GOARCH]
				platform.Runtime.Ready = nil
				platform.Runtime.Health = nil
				m.Platforms[runtime.GOOS+"/"+runtime.GOARCH] = platform
				ex := newTestExecutor(t, m)
				enableModelInventory(t, ex)
				st, err := ex.state("fake")
				require.NoError(t, err)
				st.lockOperation()
				defer st.unlockOperation()
				ctx := context.Background()
				if callerTimeout > 0 {
					var cancel context.CancelFunc
					ctx, cancel = context.WithTimeout(ctx, callerTimeout)
					defer cancel()
				}
				req := httptest.NewRequest(http.MethodGet, modelsPath, nil).WithContext(ctx)
				response := httptest.NewRecorder()
				// Observe completion while the operation stays held. The outer
				// limit catches a handler that ignores its deadline.
				finished := make(chan struct{})
				started := time.Now()
				go func() {
					modelsHandler(ex)(response, req)
					close(finished)
				}()
				select {
				case <-finished:
				case <-time.After(wantElapsed + 2*time.Second):
					t.Fatal("model request kept waiting past its deadline")
				}
				require.Equal(t, wantElapsed, time.Since(started))
				require.Equal(t, http.StatusServiceUnavailable, response.Code)
			})
		})
	}
	test("honors shorter caller deadline", 50*time.Millisecond, 50*time.Millisecond)
	test("enforces service deadline without caller deadline", 0, 5*time.Second)
}

// Keep the operation active until synctest confirms the model request is
// waiting. An in-memory engine response avoids network scheduling in the test.
func TestModelsHandler_ReturnsModelsAfterEngineOperation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt()))
		platform := m.Platforms[runtime.GOOS+"/"+runtime.GOARCH]
		platform.Runtime.Ready = nil
		platform.Runtime.Health = nil
		m.Platforms[runtime.GOOS+"/"+runtime.GOARCH] = platform
		ex := newTestExecutor(t, m)
		enableModelInventory(t, ex)
		ex.client = &http.Client{Transport: healthProbeTransport(func(req *http.Request) (*http.Response, error) {
			if req.Method != http.MethodGet || req.URL.Path != "/api/tags" {
				return nil, fmt.Errorf("unexpected model request: %s %s", req.Method, req.URL.Path)
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     make(http.Header),
				Body:       io.NopCloser(strings.NewReader(`{"models":[{"name":"fixture-model"}]}`)),
			}, nil
		})}
		st, err := ex.state("fake")
		require.NoError(t, err)
		st.mu.Lock()
		st.running = true
		st.healthy = true
		st.adopted = true
		st.mu.Unlock()
		st.lockOperation()
		var once sync.Once
		unlock := func() { once.Do(st.unlockOperation) }
		defer unlock()
		req := httptest.NewRequest(http.MethodGet, modelsPath, nil)
		response := httptest.NewRecorder()
		// Distinguish a request waiting for the operation from an early reply.
		finished := make(chan struct{})
		go func() {
			modelsHandler(ex)(response, req)
			close(finished)
		}()
		synctest.Wait()
		select {
		case <-finished:
			t.Fatal("model request returned before the operation finished")
		default:
		}
		unlock()
		awaitResult(t, finished)
		require.Equal(t, http.StatusOK, response.Code)
		require.Equal(t, "application/json", response.Header().Get("Content-Type"))
		var result ModelsResult
		require.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
		require.Equal(t, []string{"fixture-model"}, result.Models)
		require.Equal(t, map[string][]string{"fake": {"fixture-model"}}, result.ByEngine)
	})
}

// The modelAliases key is additive on the /v1/models contract: peers running
// older scanners decode only the model lists, so nothing may change about the
// body until this node actually has an alias document. Once the broker delivers
// one (from the settings service, through the courier), the list rides every
// fetch and replaces whole, exactly as it was pushed.
//
// What the key cannot be is ambiguous. The machine reading this list offers to
// replace the whole document it shows, so "[]" has to mean "configured with
// none" and the absence of the key has to mean "has not said" — a node that
// announces nothing for a node that configures nothing invites a save that
// erases a working alias set.

func TestModelsHandler_OmitsAliasKeyUntilTheBrokerDeliversADocument(t *testing.T) {
	ex := newTestExecutor(t, testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt())))

	req := httptest.NewRequest(http.MethodGet, modelsPath, nil)
	response := httptest.NewRecorder()
	modelsHandler(ex)(response, req)

	require.Equal(t, http.StatusOK, response.Code)
	require.NotContains(t, response.Body.String(), "modelAliases",
		"a node whose settings service has not answered announced an alias document")
}

func TestModelsHandler_AnnouncesConfiguredAliasesUntilTheDocumentIsWithdrawn(t *testing.T) {
	ex := newTestExecutor(t, testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt())))
	ex.SetModelAliases([]noderec.ModelAlias{{Name: "quick-chat", Model: "qwen/qwen3.6-35b-a3b"}})

	req := httptest.NewRequest(http.MethodGet, modelsPath, nil)
	response := httptest.NewRecorder()
	modelsHandler(ex)(response, req)
	require.Equal(t, http.StatusOK, response.Code)

	var announcement struct {
		ModelsResult
		ModelAliases []noderec.ModelAlias `json:"modelAliases"`
	}
	require.NoError(t, json.Unmarshal(response.Body.Bytes(), &announcement))
	// A peer's scanner reads a synonym as the two names it is. No node and no
	// engine travel with it, which is what lets the same list route on the
	// machine that reads it.
	require.Len(t, announcement.ModelAliases, 1)
	require.Equal(t, noderec.ModelAlias{Name: "quick-chat", Model: "qwen/qwen3.6-35b-a3b"},
		announcement.ModelAliases[0])

	// A document withdrawn — the courier sent no list at all, so nothing is
	// known — takes the key off the wire again rather than serving a stale list.
	ex.SetModelAliases(nil)
	cleared := httptest.NewRecorder()
	modelsHandler(ex)(cleared, httptest.NewRequest(http.MethodGet, modelsPath, nil))
	require.NotContains(t, cleared.Body.String(), "modelAliases")
}

// --- GET /v1/engine-state: the capacity surface ---

// capacityWireDoc is what the node-scanner decodes: the shared noderec type, so
// these tests prove the wire shape is the published contract rather than a
// coincidence of a locally-declared struct.
type capacityWireDoc struct {
	Engines map[string]noderec.EngineCapacity `json:"engines"`
}

func serveEngineCapacity(t *testing.T, ex *Executor) (int, string) {
	t.Helper()
	response := httptest.NewRecorder()
	engineCapacityHandler(ex)(response, httptest.NewRequest(http.MethodGet, engineCapacityPath, nil))
	return response.Code, response.Body.String()
}

// backdateCapacity republishes the last sweep with an older observation time.
// Every reader sets ObservedAt to time.Now, so without this a wire timestamp
// that came from the request instead of the sample would pass every assertion.
func backdateCapacity(t *testing.T, ex *Executor, observedAt time.Time) {
	t.Helper()
	snapshot := ex.capacitySnapshot()
	require.NotNil(t, snapshot, "backdating needs a completed sweep")
	for name, sample := range snapshot {
		sample.ObservedAt = observedAt
		snapshot[name] = sample
	}
	ex.capacityMu.Lock()
	ex.capacity = snapshot
	ex.capacityMu.Unlock()
}

// TestEngineCapacityHandler_ReportsTheCachedSampleWithoutSweepingTheEngine pins
// the two things a routing consumer depends on: the answer comes from the cache
// the watch already maintains (an HTTP request must never reach an engine, or
// every peer's fetch would become slot and props reads on this host's engines),
// and observedAtUnix is when the engine was read. The launch-args ceiling is
// seeded as corroboration to prove it stays off the wire.
func TestEngineCapacityHandler_ReportsTheCachedSampleWithoutSweepingTheEngine(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models":                 ok(modelsDoc(llamaQwen)),
		"/slots" + q(llamaQwen):   ok(slotsJSON(8, 3, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(3, 1)),
	}, hits)
	// PAIR's own remembered --parallel says 4 while the engine's slot rows say
	// 8. The engine's number is the wire's number; the argv figure is internal
	// corroboration with no counterpart on the shared type.
	markRunning(t, ex, "llamacpp", []string{"/usr/local/bin/llama-server", "--model", "/models/qwen-7b.gguf", "--parallel", "4"})

	samples, err := ex.engineCapacity(context.Background())
	require.NoError(t, err)
	require.Len(t, samples, 1)
	requireReported(t, "SlotsTotalArgs (the seed must exercise the corroboration path)", samples["llamacpp"].SlotsTotalArgs, 4)
	require.Equal(t, 1, hits["/slots"+q(llamaQwen)], "the seeding sweep really did read the engine")

	observedAt := time.Now().Add(-10 * time.Minute)
	backdateCapacity(t, ex, observedAt)

	code, body := serveEngineCapacity(t, ex)
	require.Equal(t, http.StatusOK, code)
	require.Contains(t, body, `"slotsInUse":3`,
		"a reported counter must be on the wire, so the absent-counter assertions elsewhere cannot pass by accident")
	require.NotContains(t, body, "slotsTotalArgs",
		"internal corroboration must not be reachable through the wire type")
	require.NotContains(t, body, "--parallel", "launch argv never travels")

	require.Equal(t, 1, hits["/models"], "serving capacity read /models no more than the seeding sweep did")
	require.Equal(t, 1, hits["/slots"+q(llamaQwen)], "serving capacity read /slots no more than the seeding sweep did")
	require.Equal(t, 1, hits["/metrics"+q(llamaQwen)], "serving capacity read /metrics no more than the seeding sweep did")
	require.NotContains(t, hits, "/props"+q(llamaQwen), "serving capacity never asks for props")

	var doc capacityWireDoc
	require.NoError(t, json.Unmarshal([]byte(body), &doc))
	record, found := doc.Engines["llamacpp"]
	require.True(t, found, "the installed engine keeps its key: absence would read as not-read")
	require.Equal(t, "llamacpp", record.Engine)
	requireReported(t, "slotsTotal", record.SlotsTotal, 8)
	requireReported(t, "slotsInUse", record.SlotsInUse, 3)
	requireReported(t, "queueLength", record.QueueLength, 1)
	requireUnknown(t, "contextPool (no b11146 surface reports a process-wide pool)", record.ContextPool)

	// The staleness signal: a consumer computing age has nothing else — the
	// cache carries no error state and no blackout duration — so a timestamp
	// taken at request time would make a frozen sample look permanently fresh.
	require.Equal(t, observedAt.Unix(), record.ObservedAtUnix)
	require.Greater(t, time.Now().Unix()-record.ObservedAtUnix, int64(9*60),
		"a ten-minute-old sample must still look ten minutes old")
	require.NotContains(t, body, `"observedAtUnix":0`, "a real sample never omits its observation time")

	require.Len(t, record.Models, 1)
	// Downloaded:true is R41 on the wire. This literal used to omit the key,
	// which was correct only while no producer stated download state at all;
	// a resident llama.cpp model is trivially on disk, and the reader now says
	// so on every row it writes.
	require.Equal(t, noderec.ModelEntry{
		Name:           llamaQwen,
		Loaded:         true,
		Downloaded:     boolPtr(true),
		SlotsShare:     intPtr(8),
		ContextPerSlot: intPtr(4096),
		InFlightEngine: intPtr(3),
	}, record.Models[0])
}

// TestEngineCapacityHandler_ListsEachEnginesModelsInNameOrder pins that repeated
// fetches of an unchanged sweep are byte-identical, which is the stated reason
// the rows are sorted: they come out of a Go map, so an unsorted toWire would
// answer the same question differently on each request. Byte-equality across
// calls is the assertion that cannot be faked — one call that happens to come
// out in name order proves nothing, because map order is randomized per iteration.
func TestEngineCapacityHandler_ListsEachEnginesModelsInNameOrder(t *testing.T) {
	resident := []string{llamaQwen, llamaDeep, "alpha:y", "zephyr:x"}
	routes := map[string]capacityRoute{"/models": ok(modelsDoc(resident...))}
	for _, model := range resident {
		routes["/slots"+q(model)] = ok(slotsJSON(8, 1, 4096))
		routes["/metrics"+q(model)] = ok(metricsText(1, 0))
	}
	ex := llamaTestExecutor(t, "llamacpp")
	ex.client = capacityTransport(t, routes, nil)
	markRunning(t, ex, "llamacpp", nil)
	_, err := ex.engineCapacity(context.Background())
	require.NoError(t, err)

	first := ""
	for fetch := range 6 {
		code, body := serveEngineCapacity(t, ex)
		require.Equal(t, http.StatusOK, code)
		if fetch == 0 {
			first = body
			continue
		}
		require.Equal(t, first, body,
			"fetch %d of an unchanged sweep differed; the first fetch was %s", fetch, first)
	}

	var doc capacityWireDoc
	require.NoError(t, json.Unmarshal([]byte(first), &doc))
	names := make([]string, 0, len(doc.Engines["llamacpp"].Models))
	for _, entry := range doc.Engines["llamacpp"].Models {
		names = append(names, entry.Name)
	}
	require.Equal(t, []string{"alpha:y", llamaDeep, llamaQwen, "zephyr:x"}, names)
}

// TestEngineCapacityHandler_AnswersServiceUnavailableWhenNoSampleHasBeenTaken
// keeps "nothing swept" away from "swept, nothing installed". The first is a
// host with no information and must not look like an authoritative empty list
// (the modelsResult rule); the second is a complete answer.
func TestEngineCapacityHandler_AnswersServiceUnavailableWhenNoSampleHasBeenTaken(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	markRunning(t, ex, "llamacpp", nil)
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models":                 ok(modelsDoc(llamaQwen)),
		"/slots" + q(llamaQwen):   ok(slotsJSON(8, 0, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(0, 0)),
	}, hits)
	require.Nil(t, ex.capacitySnapshot(), "no capacity sweep has completed since process start")

	code, body := serveEngineCapacity(t, ex)
	require.Equal(t, http.StatusServiceUnavailable, code)
	require.NotContains(t, body, `"engines"`, "an unanswered host must not answer with an empty engine map")
	require.Empty(t, hits, "a missing sample is answered as unavailable, not by sweeping the engine on the caller's clock")

	t.Run("a completed sweep that found no installed engines answers an empty map", func(t *testing.T) {
		// Same manifest, never marked installed: the sweep runs, finds nothing
		// installed, and publishes an empty-but-present map. "This host has
		// nothing to report" is true information, and 503-ing it would make an
		// engine-less node indistinguishable from a broken one.
		swept := llamaTestExecutor(t, "llamacpp")
		samples, err := swept.engineCapacity(context.Background())
		require.NoError(t, err)
		require.NotNil(t, samples, "a sweep that found no installed engines still publishes a map")
		require.Empty(t, samples)

		code, body := serveEngineCapacity(t, swept)
		require.Equal(t, http.StatusOK, code)
		require.JSONEq(t, `{"engines":{}}`, body)
	})
}

// TestEngineCapacityHandler_OmitsUnreportedCountersInsteadOfSendingZero asserts
// on the bytes, because a decoded *int cannot tell an omitted key from a
// reported zero — and a zero where the engine said nothing is the exact
// fabrication this surface exists to avoid.
func TestEngineCapacityHandler_OmitsUnreportedCountersInsteadOfSendingZero(t *testing.T) {
	t.Run("an engine read as serving nothing answers an empty model list", func(t *testing.T) {
		ex := llamaTestExecutor(t, "llamacpp")
		// A router that lists no models: the inventory WAS read, and its answer
		// is that nothing is served. No model children means no ceiling, no
		// usage, no queue — every counter unreported rather than zero.
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/models": ok(modelsDoc()),
		}, nil)
		markRunning(t, ex, "llamacpp", nil)
		_, err := ex.engineCapacity(context.Background())
		require.NoError(t, err)

		code, body := serveEngineCapacity(t, ex)
		require.Equal(t, http.StatusOK, code)
		t.Logf("wire: %s", body)
		require.Contains(t, body, `"models":[]`,
			`"models":[] is "inventory read, this engine serves nothing"; null would say "inventory not read"`)
		for _, counter := range []string{"slotsTotal", "slotsInUse", "queueLength", "contextPool"} {
			require.NotContains(t, body, `"`+counter+`"`, "an unreported counter is omitted, never 0")
		}
		require.NotContains(t, body, "contextPerSlot", "an unreported per-slot context is omitted, never 0")
		require.Contains(t, body, `"observedAtUnix":`, "the sample still says when it was read")

		var doc capacityWireDoc
		require.NoError(t, json.Unmarshal([]byte(body), &doc))
		record := doc.Engines["llamacpp"]
		require.NotNil(t, record.Models, "an empty inventory must survive decoding as [] and not become nil")
		require.Empty(t, record.Models)
		requireUnknown(t, "slotsInUse", record.SlotsInUse)
	})

	t.Run("an engine whose inventory was never read stays distinguishable", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		// vLLM answers /metrics, but its /v1/models inventory read fails here
		// (no route painted), so its Models is nil — an UNREAD inventory, not
		// an empty one. The two states must not collide on the wire.
		markRunning(t, ex, "vllm", []string{"/opt/venv/bin/vllm", "serve", "--model", "/models/qwen", "--max-num-seqs", "256"})
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/metrics": ok("vllm:num_requests_running{model_name=\"qwen\"} 5.0\nvllm:num_requests_waiting 2.0\n"),
		}, nil)
		_, err := ex.engineCapacity(context.Background())
		require.NoError(t, err)

		code, body := serveEngineCapacity(t, ex)
		require.Equal(t, http.StatusOK, code)
		t.Logf("wire: %s", body)
		require.Contains(t, body, `"models":null`, "an unread inventory stays null, never []")
		require.Contains(t, body, `"slotsInUse":5`, "a counter the engine did report is present")
		require.NotContains(t, body, `"queueLength":0`)
		require.NotContains(t, body, `"contextPool":0`)

		var doc capacityWireDoc
		require.NoError(t, json.Unmarshal([]byte(body), &doc))
		record := doc.Engines["vllm"]
		require.Nil(t, record.Models, "null decodes back to nil: the unread state survives the round trip")
		requireReported(t, "slotsTotal (PAIR's own launch claim)", record.SlotsTotal, 256)
		requireUnknown(t, "contextPool", record.ContextPool)
	})
}

// TestEngineCapacityHandler_ReportsAnUnreadInventoryWhenTheEngineStopsAnswering
// keeps a transient read failure away from the authoritative empty list. "This
// engine serves nothing" is a claim a router acts on — Task 9's owner gate will
// refuse a node it believes does not own a model — so a /models read that fails
// at the transport level must publish "not read", which is what "models":null
// says, and never the [] that a successful empty read owns.
func TestEngineCapacityHandler_ReportsAnUnreadInventoryWhenTheEngineStopsAnswering(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	ex.client = capacityTransport(t, nil, nil) // /models answers 404: the read failed, it did not answer empty
	markRunning(t, ex, "llamacpp", nil)
	_, err := ex.engineCapacity(context.Background())
	require.NoError(t, err, "an engine that answers nothing is an unknown answer, not a failed sweep")

	code, body := serveEngineCapacity(t, ex)
	require.Equal(t, http.StatusOK, code)
	t.Logf("wire: %s", body)
	require.Contains(t, body, `"engines":{"llamacpp":`,
		"the installed engine keeps its key; only its inventory is unknown")
	require.Contains(t, body, `"models":null`,
		"a failed inventory read is 'not read', never the [] that means 'read, serves nothing'")
	require.NotContains(t, body, `"models":[]`)
	for _, counter := range []string{"slotsTotal", "slotsInUse", "queueLength", "contextPool"} {
		require.NotContains(t, body, `"`+counter+`"`, "a failed read reports no counters")
	}
	require.Contains(t, body, `"observedAtUnix":`, "the record still says when the attempt was made")
}

func TestModelsHandler_AnnouncesAnEmptyDocumentAsAnEmptyList(t *testing.T) {
	ex := newTestExecutor(t, testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt())))
	// The broker reads a settings service that answered "no aliases" and pushes
	// that answer as an empty list, which is a document like any other.
	ex.SetModelAliases([]noderec.ModelAlias{})

	response := httptest.NewRecorder()
	modelsHandler(ex)(response, httptest.NewRequest(http.MethodGet, modelsPath, nil))
	require.Equal(t, http.StatusOK, response.Code)

	var announcement struct {
		ModelsResult
		ModelAliases *[]noderec.ModelAlias `json:"modelAliases"`
	}
	require.NoError(t, json.Unmarshal(response.Body.Bytes(), &announcement))
	require.NotNil(t, announcement.ModelAliases,
		"an empty document must arrive as [] so it cannot be read as no answer")
	require.Empty(t, *announcement.ModelAliases)
}
