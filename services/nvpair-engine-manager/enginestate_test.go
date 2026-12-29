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
	"net/url"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// The fixtures in this file are transcribed from the pinned llama.cpp build
// b11146 (manifests/llamacpp.json), whose server source was read while writing
// the reader, not invented:
//
//   - A llama-server started without a model — which is how PAIR launches it,
//     since runtime.args carry no --model and models are loaded through the
//     /models API — is a ROUTER (server.cpp:139). The router owns the port,
//     and its /slots and /metrics routes are proxies that require a "model"
//     query parameter (server.cpp:216,237,241 → server-models.cpp:1974-1986);
//     without one they answer 400 "model name is missing from the request"
//     (server-models.cpp:1876-1878). The running model set comes from the
//     router's GET /models, whose rows carry status.value (server-models.cpp:
//     2037-2110, spellings at server-models.h:52-62).
//   - GET /slots?model=<name> answers with a BARE ARRAY of slot rows
//     (server-task.cpp:1513-1515), each row {"id", "n_ctx", "speculative",
//     "is_processing"} plus task keys while occupied (server-context.cpp:
//     686-720). There is no "state" string and no "model" field on a row in
//     this build: occupancy is the boolean is_processing, which is exactly
//     "state != SLOT_STATE_IDLE" (server-context.cpp:466-468) — the engine's
//     own spelling of "non-idle" (R14). A row names no model because in
//     router mode a child process serves one model: the model attribution is
//     the query.
//   - The child's GET /props (reached as /props?model=<name>) reports
//     "total_slots" and the per-slot context at
//     default_generation_settings.n_ctx (server-context.cpp:4599-4644). A
//     sleeping model still passes the router's is_running() gate
//     (server-models.h:94-96), and props and metrics answer it without
//     waking it — props is built from meta and params only
//     ("do NOT use ctx_server here, otherwise it's not possible to use
//     this during sleep", server-context.cpp:4599-4643, served from
//     cached_props at 4804-4814), and metrics renders cached_metrics when
//     queue_tasks.is_sleeping() instead of enqueueing (4674-4689). GET
//     /slots does neither: its task queues until the model wakes
//     (4729-4769). No surface of this build emits a process-wide
//     context-pool key or a kv_unified flag, so ContextPool reads nil and
//     per-slot context is a per-model fact.
//   - Under --metrics the text body names gauges llamacpp:requests_processing
//     and llamacpp:requests_deferred (server-task.cpp:1568-1603). By R13 the
//     reader takes ONLY the deferred gauge from here; the ceiling and the
//     in-use count are row counts of /slots, and a fixture below keeps a
//     divergent requests_processing to prove the reader does not read it.

const (
	llamaQwen  = "qwen:7b"
	llamaDeep  = "deepseek:r1"
	llamaCache = "llama3.2:1b" // on disk, never loaded
	llamaPull  = "gemma:3b"    // still downloading: not yet on disk
)

// modelsDoc builds the router's GET /models answer (server-models.cpp:2037-2110).
func modelsDoc(models ...string) string {
	var b strings.Builder
	b.WriteString(`{"object":"list","data":[`)
	for i, m := range models {
		if i > 0 {
			b.WriteString(",")
		}
		fmt.Fprintf(&b, `{"id":%q,"aliases":[],"tags":[],"object":"model","owned_by":"llamacpp","created":1765000000,"status":{"value":"loaded","args":["llama-server","--model","/models/%s.gguf"]},"source":"cache","can_remove":true}`, m, strings.ReplaceAll(m, ":", "-"))
	}
	b.WriteString("]}")
	return b.String()
}

// modelsDocWithStatus is modelsDoc for a mix of runtimes: each model with the
// status.value spelling the engine itself uses (server-models.h:52-62).
func modelsDocWithStatus(statuses map[string]string, order ...string) string {
	var b strings.Builder
	b.WriteString(`{"object":"list","data":[`)
	for i, m := range order {
		if i > 0 {
			b.WriteString(",")
		}
		fmt.Fprintf(&b, `{"id":%q,"aliases":[],"tags":[],"object":"model","owned_by":"llamacpp","created":1765000000,"status":{"value":%q,"args":["llama-server"]},"source":"cache","can_remove":true}`, m, statuses[m])
	}
	b.WriteString("]}")
	return b.String()
}

// slotsJSON builds a bare slot array as the child of b11146 renders it
// (server-context.cpp:686-720): occupied rows carry the task keys the real
// rows carry, and no row names a model.
func slotsJSON(pool, busy, nctx int) string {
	var b strings.Builder
	b.WriteString("[")
	for id := range pool {
		if id > 0 {
			b.WriteString(",")
		}
		if id < busy {
			fmt.Fprintf(&b, `{"id":%d,"n_ctx":%d,"speculative":false,"is_processing":true,"id_task":%d,"n_prompt_tokens":31,"params":{},"prompt":"hi","generated":""}`, id, nctx, 100+id)
		} else {
			fmt.Fprintf(&b, `{"id":%d,"n_ctx":%d,"speculative":false,"is_processing":false}`, id, nctx)
		}
	}
	b.WriteString("]")
	return b.String()
}

// childPropsJSON builds the child's GET /props document, answerable even while
// sleeping (server-context.cpp:4599-4644, cached by server-context.cpp:4804-4814).
func childPropsJSON(name string, totalSlots, slotCtx int, sleeping bool) string {
	return fmt.Sprintf(`{"default_generation_settings":{"params":{},"n_ctx":%d},"total_slots":%d,"model_alias":%q,"model_path":"/models/%s.gguf","model_ftype":"Q4_K_M","modalities":{"vision":false,"video":false,"audio":false},"media_marker":"<__media__>","endpoint_slots":true,"endpoint_props":false,"endpoint_metrics":true,"ui":{},"ui_settings":{},"chat_template":"","bos_token":"<s>","eos_token":"</s>","build_info":"b11146","is_sleeping":%t,"cors_proxy_enabled":false}`, slotCtx, totalSlots, name, strings.ReplaceAll(name, ":", "-"), sleeping)
}

// metricsText builds the /metrics body with the recorded gauge names
// (server-task.cpp:1568-1603). processing deliberately differs from the slot
// fixture so a reader that took the in-use count from the metric fails.
func metricsText(processing, deferred int) string {
	return fmt.Sprintf("# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens\n"+
		"# TYPE llamacpp:prompt_tokens_total counter\n"+
		"llamacpp:prompt_tokens_total 1234\n"+
		"# HELP llamacpp:requests_processing Number of requests processing\n"+
		"# TYPE llamacpp:requests_processing gauge\n"+
		"llamacpp:requests_processing %d\n"+
		"# HELP llamacpp:requests_deferred Number of requests deferred\n"+
		"# TYPE llamacpp:requests_deferred gauge\n"+
		"llamacpp:requests_deferred %d\n", processing, deferred)
}

type capacityRoute struct {
	status int
	body   string
	// location, when set, is sent as a Location header so a route can
	// actually offer a redirect — a 3xx without one is never followed and
	// never reaches a refusal policy.
	location string
}

func ok(body string) capacityRoute { return capacityRoute{status: http.StatusOK, body: body} }

func refused(status int, body string) capacityRoute {
	return capacityRoute{status: status, body: body}
}

// capacityTransport answers loopback capacity reads from a route table. An
// unlisted path answers 404, which is how an older engine answers a surface it
// never served. hits records every request by path?query so a test can prove
// the reader stayed off a surface — most importantly that it never asks a
// sleeping model for its slots, because that request queues inside the child
// until the model wakes.
func capacityTransport(t *testing.T, routes map[string]capacityRoute, hits map[string]int) *http.Client {
	t.Helper()
	return &http.Client{Transport: healthProbeTransport(func(req *http.Request) (*http.Response, error) {
		require.Equal(t, http.MethodGet, req.Method, "capacity reads are GETs")
		require.Equal(t, "1", req.Header.Get(engineIdentityProbeHeader), "capacity read %s lost the identity-probe header", req.URL)
		key := req.URL.Path
		if q := req.URL.RawQuery; q != "" {
			key += "?" + q
		}
		if hits != nil {
			hits[key]++
		}
		route, found := routes[key]
		if !found {
			route = refused(http.StatusNotFound, `{"error":{"code":404,"message":"not found","type":"invalid_request"}}`)
		}
		resp := &http.Response{StatusCode: route.status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(route.body))}
		if route.location != "" {
			resp.Header.Set("Location", route.location)
		}
		return resp, nil
	})}
}

// q is the query suffix every routed capacity read carries: the router proxy
// resolves the model name exactly as it receives it (server-models.cpp:1976).
// Both the fixtures and the reader build it through url.Values, so the route
// keys match whatever encoding that encoder chooses.
func q(model string) string { return "?" + url.Values{"model": []string{model}}.Encode() }

// llamaTestExecutor registers the bundled-shape manifest under a given engine
// id with a manually managed running state, so readEngineCapacity sees what it
// would see for a PAIR-started engine.
func llamaTestExecutor(t *testing.T, engine string) *Executor {
	t.Helper()
	m := testEngineManifest(filepath.Join(t.TempDir(), "missing"+exeExt()))
	m.Engine = engine
	return newTestExecutor(t, m)
}

func markRunning(t *testing.T, ex *Executor, engine string, procArgs []string) {
	t.Helper()
	st, err := ex.state(engine)
	require.NoError(t, err)
	st.mu.Lock()
	st.installed = true
	st.running = true
	st.healthy = true
	st.port = 8123
	if procArgs != nil {
		st.proc = &managedProc{cmd: &exec.Cmd{Path: procArgs[0], Args: procArgs}}
	}
	st.mu.Unlock()
}

// markRunningWithEnv is markRunning with a remembered launch environment on
// the fake supervised process — the record the declared-env rung reads
// through launchEnvIfOurs. procArgs must be non-nil: an environment needs a
// process to be a record of.
func markRunningWithEnv(t *testing.T, ex *Executor, engine string, procArgs, env []string) {
	t.Helper()
	require.NotNil(t, procArgs, "a remembered launch environment needs a process to carry it")
	markRunning(t, ex, engine, procArgs)
	st, err := ex.state(engine)
	require.NoError(t, err)
	st.mu.Lock()
	st.proc.cmd.Env = env
	st.mu.Unlock()
}

func requireReported(t *testing.T, name string, got *int, want int) {
	t.Helper()
	require.NotNil(t, got, "%s must be reported, not nil", name)
	require.Equal(t, want, *got, name)
}

func requireUnknown(t *testing.T, name string, got *int) {
	t.Helper()
	require.Nil(t, got, "%s must stay nil (not reported), never a zero or a guess", name)
}

// engineStatusPort returns the live port of a running test engine.
func engineStatusPort(t *testing.T, ex *Executor, engine string) EngineStatus {
	t.Helper()
	st, err := ex.Status(engine)
	require.NoError(t, err, "status %s", engine)
	require.True(t, st.Running, "%s should be running", engine)
	return st
}

// fakeCapacityCalls reads the fake engine's per-model surface-hit counters, so
// a test can prove which surfaces the reader touched.
func fakeCapacityCalls(t *testing.T, ex *Executor, engine string) map[string]int {
	t.Helper()
	st := engineStatusPort(t, ex, engine)
	resp, err := http.Get(fmt.Sprintf("http://127.0.0.1:%d/testctl/calls", st.Port))
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode, "GET /testctl/calls")
	var doc struct {
		Slots   map[string]int `json:"slots"`
		Props   map[string]int `json:"props"`
		Metrics map[string]int `json:"metrics"`
	}
	require.NoError(t, json.NewDecoder(resp.Body).Decode(&doc))
	out := map[string]int{}
	for name, n := range doc.Slots {
		out[name+" /slots"] = n
	}
	for name, n := range doc.Props {
		out[name+" /props"] = n
	}
	for name, n := range doc.Metrics {
		out[name+" /metrics"] = n
	}
	return out
}

func TestReadEngineCapacity_TakesTheSlotCeilingAndUsageFromSlots(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	// One loaded model, 8 slot rows, 2 of them non-idle, plus a model the
	// router lists but has not loaded: a slot read would answer 400 there,
	// and the sweep must not ask at all. The metrics gauge says 99 requests
	// are processing: /slots is the slot authority (R13), so the sample must
	// read 2 from the rows, not 99 from the metric.
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models": ok(modelsDocWithStatus(map[string]string{
			llamaQwen:  "loaded",
			llamaCache: "downloaded",
		}, llamaQwen, llamaCache)),
		"/slots" + q(llamaQwen):   ok(slotsJSON(8, 2, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(99, 3)),
	}, hits)
	markRunning(t, ex, "llamacpp", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	require.Equal(t, 1, hits["/slots"+q(llamaQwen)], "the loaded model's slots are read once")
	require.NotContains(t, hits, "/slots"+q(llamaCache), "a not-loaded model is not asked for slots")
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 8)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 2)
	requireReported(t, "QueueLength", sample.QueueLength, 3) // the only fact /metrics contributes (R13)

	// No surface of b11146 reports a process-wide context pool, so the pool
	// stays unknown while the per-slot figure is the reported 4096.
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireReported(t, "ContextPerSlot", sample.ContextPerSlot, 4096)
	requireUnknown(t, "SlotsTotalArgs", sample.SlotsTotalArgs)

	// Two rows: the loaded model, and the downloaded one the router also lists.
	// R41 keeps the cold model listed (its row and its nil facts are pinned by
	// TestReadEngineCapacity_ListsEveryEngineListedModelWithoutQueryingItsChild);
	// what this test owns is that only the child that was queried feeds the rows
	// and the engine sums.
	require.Len(t, sample.Models, 2)
	m := sample.Models[llamaQwen]
	require.True(t, m.Loaded)
	requireReported(t, "Models[qwen:7b].SlotsShare", m.SlotsShare, 8)
	requireReported(t, "Models[qwen:7b].ContextPerSlot", m.ContextPerSlot, 4096)
	requireReported(t, "Models[qwen:7b].InFlightEngine", m.InFlightEngine, 2)

	t.Run("engine facts need unanimity and never merge silently", func(t *testing.T) {
		// Two models whose children disagree about the slot pool and about the
		// per-slot context: the per-model facts stand, the engine-level
		// ceiling and per-slot figure have no honest value and stay nil.
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/models":                 ok(modelsDoc(llamaQwen, llamaDeep)),
			"/slots" + q(llamaQwen):   ok(slotsJSON(8, 2, 4096)),
			"/slots" + q(llamaDeep):   ok(slotsJSON(6, 1, 2048)),
			"/metrics" + q(llamaQwen): ok(metricsText(2, 0)),
			"/metrics" + q(llamaDeep): ok(metricsText(1, 4)),
		}, nil)
		sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
		require.NoError(t, err)
		requireUnknown(t, "SlotsTotal (6 vs 8 disagree)", sample.SlotsTotal)
		requireUnknown(t, "ContextPerSlot (2048 vs 4096 disagree)", sample.ContextPerSlot)
		requireUnknown(t, "ContextPool", sample.ContextPool)
		requireReported(t, "SlotsInUse", sample.SlotsInUse, 3)
		requireReported(t, "QueueLength", sample.QueueLength, 4)
		requireReported(t, "Models[qwen:7b].SlotsShare", sample.Models[llamaQwen].SlotsShare, 8)
		requireReported(t, "Models[deepseek:r1].SlotsShare", sample.Models[llamaDeep].SlotsShare, 6)
		requireReported(t, "Models[deepseek:r1].InFlightEngine", sample.Models[llamaDeep].InFlightEngine, 1)
	})
}

func TestReadEngineCapacity_AttributesOccupiedSlotsToTheirModel(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	routes := map[string]capacityRoute{
		"/models":                 ok(modelsDoc(llamaQwen, llamaDeep)),
		"/slots" + q(llamaQwen):   ok(slotsJSON(8, 2, 4096)),
		"/slots" + q(llamaDeep):   ok(slotsJSON(8, 1, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(2, 0)),
		"/metrics" + q(llamaDeep): ok(metricsText(1, 0)),
	}
	ex.client = capacityTransport(t, routes, nil)
	markRunning(t, ex, "llamacpp", nil)

	first, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireReported(t, "Models[qwen:7b].InFlightEngine", first.Models[llamaQwen].InFlightEngine, 2)
	requireReported(t, "Models[deepseek:r1].InFlightEngine", first.Models[llamaDeep].InFlightEngine, 1)
	requireReported(t, "SlotsInUse", first.SlotsInUse, 3)
	// Rows carry no model field in this build; the fan-out query is what
	// attributes each occupied row, so each model's own busy rows count only
	// toward itself.
	requireReported(t, "Models[qwen:7b].SlotsShare", first.Models[llamaQwen].SlotsShare, 8)

	// R9: SlotsShare is an allocation. Only occupancy moves between the two
	// reads; the model's slot share (and the engine's config facts) must not
	// move with it, or every sweep would republish the directory.
	routes["/slots"+q(llamaQwen)] = ok(slotsJSON(8, 5, 4096))
	second, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireReported(t, "Models[qwen:7b].InFlightEngine (occupancy moved)", second.Models[llamaQwen].InFlightEngine, 5)
	requireReported(t, "SlotsInUse (occupancy moved)", second.SlotsInUse, 6)
	requireReported(t, "Models[qwen:7b].SlotsShare (allocation is unchanged by occupancy)", second.Models[llamaQwen].SlotsShare, 8)
	require.Equal(t, *first.SlotsTotal, *second.SlotsTotal, "SlotsTotal is config and is unchanged by occupancy")
}

func TestReadEngineCapacity_KeepsDeferredCountersSeparateFromSlotUsage(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	routes := map[string]capacityRoute{
		"/models":               ok(modelsDoc(llamaQwen)),
		"/slots" + q(llamaQwen): ok(slotsJSON(8, 2, 4096)),
	}
	ex.client = capacityTransport(t, routes, nil)
	markRunning(t, ex, "llamacpp", nil)

	// No /metrics at all (HTTP 404): an engine started without --metrics.
	// The queue stays unknown while every /slots fact is still reported.
	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 8)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 2)
	requireReported(t, "Models[qwen:7b].InFlightEngine", sample.Models[llamaQwen].InFlightEngine, 2)

	// The refusal b11146 answers with while started without --metrics:
	// "This server does not support metrics endpoint. Start it with
	// `--metrics`" (server-context.cpp:4669-4671) — same unknown, no opinion.
	routes["/metrics"+q(llamaQwen)] = refused(http.StatusBadRequest, `{"error":{"code":400,"message":"This server does not support metrics endpoint. Start it with `+"`--metrics`"+`","type":"not_supported"}}`)
	sample, err = ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 2)

	// /metrics answers but names none of the recorded gauges: a body nothing
	// decodes must not become a zero.
	routes["/metrics"+q(llamaQwen)] = ok("# a metrics body from some other engine\nother_gauge{kind=\"none\"} 5\n")
	sample, err = ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 2)
}

// The deferred gauge is the only fact /metrics contributes to the llama.cpp
// sample (R13), and the reader sums it across models into the engine's queue
// fact. A non-finite sample states nothing: the queue stays unknown under the
// same all-or-nothing discipline a missing or timed-out metrics read already
// follows, while the /slots facts stand, because the slot rows are the usage
// authority.
func TestReadEngineCapacity_KeepsTheQueueUnknownWhenTheDeferredGaugeStatesNothing(t *testing.T) {
	sweepWithDeferred := func(t *testing.T, deferred string) engineCapacitySample {
		t.Helper()
		ex := llamaTestExecutor(t, "llamacpp")
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/models":               ok(modelsDoc(llamaQwen)),
			"/slots" + q(llamaQwen): ok(slotsJSON(8, 2, 4096)),
			"/metrics" + q(llamaQwen): ok("# HELP llamacpp:requests_deferred Number of requests deferred\n" +
				"# TYPE llamacpp:requests_deferred gauge\n" +
				"llamacpp:requests_deferred " + deferred + "\n"),
		}, nil)
		markRunning(t, ex, "llamacpp", nil)

		sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
		require.NoError(t, err)
		return sample
	}

	t.Run("a NaN deferred sample states no queue", func(t *testing.T) {
		sample := sweepWithDeferred(t, "NaN")
		requireUnknown(t, "QueueLength (NaN is not a count; stating it would state int(NaN))", sample.QueueLength)
		requireReported(t, "SlotsInUse (the slot rows are the usage authority)", sample.SlotsInUse, 2)
	})

	t.Run("a positive-infinite deferred sample states no queue", func(t *testing.T) {
		sample := sweepWithDeferred(t, "+Inf")
		requireUnknown(t, "QueueLength (+Inf is not a count)", sample.QueueLength)
		requireReported(t, "SlotsInUse (the slot rows are the usage authority)", sample.SlotsInUse, 2)
	})

	t.Run("a negative-infinite deferred sample states no queue", func(t *testing.T) {
		sample := sweepWithDeferred(t, "-Inf")
		requireUnknown(t, "QueueLength (-Inf is not a count)", sample.QueueLength)
		requireReported(t, "SlotsInUse (the slot rows are the usage authority)", sample.SlotsInUse, 2)
	})
}

// TestReadEngineCapacity_ReportsNoEngineUsageWhenAModelStatusIsUnrecognized
// guards the version-bump direction: a status.value outside the recorded set
// (server-models.h:52-62) is a model whose running-ness the reader cannot
// classify. It must not be silently reclassified as "not running": the
// engine-wide usage and queue go unknown — one recognized model's busy rows
// must never pose as the whole truth — while the facts the engine did report
// stand and the unrecognized spelling is named in one debug line.
func TestReadEngineCapacity_ReportsNoEngineUsageWhenAModelStatusIsUnrecognized(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models": ok(modelsDocWithStatus(map[string]string{
			llamaQwen: "loaded",
			"glint:x": "ready", // a spelling b11146 never emits: a bump renamed it
		}, llamaQwen, "glint:x")),
		"/slots" + q(llamaQwen):   ok(slotsJSON(8, 2, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(2, 3)),
	}, nil)
	markRunning(t, ex, "llamacpp", nil)

	captured := &captureDebug{}
	previousLogger := slog.Default()
	slog.SetDefault(slog.New(captured))
	t.Cleanup(func() { slog.SetDefault(previousLogger) })

	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err, "not understanding one model is an unknown answer, not a failure")
	requireUnknown(t, "SlotsInUse (one model unclassifiable: any sum here is partial)", sample.SlotsInUse)
	requireUnknown(t, "QueueLength (same all-or-nothing rule)", sample.QueueLength)
	// Facts the engine did report remain reported: SlotsTotal is a per-model
	// config fact stated by the models that spoke, not a usage sum, so an
	// unclassifiable row elsewhere does not invalidate it. And the
	// unclassifiable model gets no invented entry.
	requireReported(t, "SlotsTotal (reported config fact, unchanged)", sample.SlotsTotal, 8)
	require.Len(t, sample.Models, 1)
	requireReported(t, "Models[qwen:7b].InFlightEngine", sample.Models[llamaQwen].InFlightEngine, 2)
	require.NotContains(t, sample.Models, "glint:x", "an unclassifiable model has no reported capacity")
	require.Len(t, captured.matching("status_value", "ready"), 1,
		"the unrecognized status must be named exactly once, got: %v", captured.recs)
}

// TestReadEngineCapacity_ReportsNothingWhenEveryModelStatusIsUnrecognized pins
// the worst failure direction this plan exists to close: a tag bump renaming
// "loaded", on a saturated engine, must read as "engine reports nothing I
// understand" — never as a *int pointing at 0 beside a nil ceiling, which
// downstream means "everything idle".
func TestReadEngineCapacity_ReportsNothingWhenEveryModelStatusIsUnrecognized(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models": ok(modelsDocWithStatus(map[string]string{
			llamaQwen: "ready",
			llamaDeep: "waiting",
		}, llamaQwen, llamaDeep)),
	}, nil)
	markRunning(t, ex, "llamacpp", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err, "not understanding the engine is an unknown answer, not a sweep failure")
	requireUnknown(t, "SlotsInUse (never a *int pointing at 0 on an unclassifiable engine)", sample.SlotsInUse)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
	require.Empty(t, sample.Models, "no capacity entry may be invented for a model the reader cannot classify")
}

// R41: the router's GET /models is the engine's complete statement of what it
// can serve, and — since the proxy's owner gate started reading these rows — a
// row is routing's ownership claim. So the reader emits one row per listed model
// and invents nothing for the cold ones. A downloaded-but-idle GGUF is the
// routine state after --sleep-idle-seconds evicts a child, and the only state on
// a node where a model has never loaded; the engine itself serves it by loading on
// demand, while an omitted row reads as "this machine does not serve that" and
// answers locally.
//
// The hard half of the same ruling: a non-resident row may not cost a single
// child-scoped request. /slots, /props and /metrics are all proxied to a child,
// and a query through the router can START that child; the scanner sweeps every
// ~2 s, so a reader that woke models to fill their rows would pin every downloaded
// model resident forever. Every fact on a cold row comes from the /models document
// the sweep already read, so the whole sweep for a cold-only engine is one request.
func TestReadEngineCapacity_ListsEveryEngineListedModelWithoutQueryingItsChild(t *testing.T) {
	t.Run("each engine-listed cold status becomes a row with only the facts the engine stated", func(t *testing.T) {
		cases := []struct {
			name           string
			status         string
			wantLoaded     bool
			wantDownloaded bool
		}{
			{name: "loading is not yet resident and the file is already on disk", status: "loading", wantLoaded: false, wantDownloaded: true},
			{name: "downloaded is on disk and not resident", status: "downloaded", wantLoaded: false, wantDownloaded: true},
			{name: "unloaded is on disk and not resident", status: "unloaded", wantLoaded: false, wantDownloaded: true},
			{name: "downloading is honest about not being on disk yet", status: "downloading", wantLoaded: false, wantDownloaded: false},
		}
		for _, tc := range cases {
			t.Run("status "+tc.status, func(t *testing.T) {
				ex := llamaTestExecutor(t, "llamacpp")
				hits := map[string]int{}
				ex.client = capacityTransport(t, map[string]capacityRoute{
					"/models": ok(modelsDocWithStatus(map[string]string{llamaCache: tc.status}, llamaCache)),
				}, hits)
				markRunning(t, ex, "llamacpp", nil)

				sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
				require.NoError(t, err)

				entry, listed := sample.Models[llamaCache]
				require.True(t, listed, "R41: a model the engine lists must carry a row (status %s)", tc.status)
				require.Equal(t, tc.wantLoaded, entry.Loaded, "Loaded states residency only (status %s)", tc.status)
				require.NotNil(t, entry.Downloaded, "the reader read a status, so download state is stated, never nil (status %s)", tc.status)
				require.Equal(t, tc.wantDownloaded, *entry.Downloaded, "Downloaded for status %s", tc.status)
				requireUnknown(t, "Models[llama3.2:1b].SlotsShare (no child was asked)", entry.SlotsShare)
				requireUnknown(t, "Models[llama3.2:1b].ContextPerSlot (no child was asked)", entry.ContextPerSlot)
				requireUnknown(t, "Models[llama3.2:1b].InFlightEngine (no child was asked)", entry.InFlightEngine)

				// The whole sweep for a cold model is the /models read alone. Any
				// child-scoped query here is the wake-on-read defect, not a
				// missing number.
				require.Equal(t, map[string]int{"/models": 1}, hits,
					"R41's hard rule: a non-resident row may not cost any child-scoped read (status %s)", tc.status)

				// And nothing about a cold model reaches the engine-wide sums: no
				// child answered, so usage and queue stay unknown rather than zero.
				requireUnknown(t, "SlotsTotal (no child reported a pool)", sample.SlotsTotal)
				requireUnknown(t, "SlotsInUse (a cold model has no child to sum)", sample.SlotsInUse)
				requireUnknown(t, "QueueLength (same rule)", sample.QueueLength)
			})
		}
	})

	t.Run("a mixed sweep takes engine facts only from the children it actually queried", func(t *testing.T) {
		ex := llamaTestExecutor(t, "llamacpp")
		hits := map[string]int{}
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/models": ok(modelsDocWithStatus(map[string]string{
				llamaQwen:  "loaded",
				llamaDeep:  "sleeping",
				llamaCache: "downloaded",
				llamaPull:  "downloading",
			}, llamaQwen, llamaDeep, llamaCache, llamaPull)),
			"/slots" + q(llamaQwen):   ok(slotsJSON(8, 2, 4096)),
			"/metrics" + q(llamaQwen): ok(metricsText(99, 3)),
			"/props" + q(llamaDeep):   ok(childPropsJSON(llamaDeep, 8, 2048, true)),
			"/metrics" + q(llamaDeep): ok(metricsText(0, 0)),
		}, hits)
		markRunning(t, ex, "llamacpp", nil)

		sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
		require.NoError(t, err)

		// Four listed models, four rows: the router's list is the inventory.
		require.Len(t, sample.Models, 4, "every engine-listed model carries a row")
		require.True(t, sample.Models[llamaQwen].Loaded)
		require.True(t, sample.Models[llamaDeep].Loaded, "sleeping counts as resident, as it always has")
		require.False(t, sample.Models[llamaCache].Loaded)
		require.False(t, sample.Models[llamaPull].Loaded)
		require.NotNil(t, sample.Models[llamaCache].Downloaded)
		require.True(t, *sample.Models[llamaCache].Downloaded)
		require.NotNil(t, sample.Models[llamaPull].Downloaded)
		require.False(t, *sample.Models[llamaPull].Downloaded, "the engine says the file is incomplete")
		for _, cold := range []string{llamaCache, llamaPull} {
			requireUnknown(t, "Models["+cold+"].SlotsShare", sample.Models[cold].SlotsShare)
			requireUnknown(t, "Models["+cold+"].ContextPerSlot", sample.Models[cold].ContextPerSlot)
			requireUnknown(t, "Models["+cold+"].InFlightEngine", sample.Models[cold].InFlightEngine)
			require.NotContains(t, hits, "/slots"+q(cold), "the reader asked a cold model for its slots: that query can wake it")
			require.NotContains(t, hits, "/props"+q(cold), "the reader asked a cold model for its props: that query can wake it")
			require.NotContains(t, hits, "/metrics"+q(cold), "the reader asked a cold model for its metrics: that query can wake it")
		}

		// Engine-wide usage is the busy rows of the children that were queried:
		// qwen's two, sleeping deepseek's implied zero, and nothing at all from
		// the two cold models — a downloading model in particular must never
		// become occupancy.
		require.Equal(t, 5, len(hits), "the sweep is /models plus each resident model's surfaces, got %v", hits)
		requireReported(t, "SlotsTotal", sample.SlotsTotal, 8)
		requireReported(t, "SlotsInUse", sample.SlotsInUse, 2)
		requireReported(t, "QueueLength", sample.QueueLength, 3)
		requireUnknown(t, "ContextPerSlot (4096 vs 2048 disagree)", sample.ContextPerSlot)
	})
}

// TestReadEngineCapacity_ReportsNoEngineUsageForAnEmptyModelList: with zero
// listed models there is no running model whose usage could be summed, so
// "0 in use" and "nothing to say" are indistinguishable — and the sum must
// stay unknown rather than become a zero.
func TestReadEngineCapacity_ReportsNoEngineUsageForAnEmptyModelList(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models": ok(`{"object":"list","data":[]}`),
	}, nil)
	markRunning(t, ex, "llamacpp", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireUnknown(t, "SlotsInUse (no running models to sum)", sample.SlotsInUse)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	require.NotNil(t, sample.Models, "the inventory was read, so an empty list must stay [] and not become unread")
	require.Empty(t, sample.Models, "an empty list invents no entries")
}

// Under the standing rule, adoption changes nothing about the capacity
// read: this test reads a running Ollama through the same path any running
// engine takes. With every surface refusing, the answer is the all-unknown
// sample and it is not an error; the inventory read failing first ends the
// reads, so the residency surface is not consulted.
func TestReadEngineCapacity_KeepsAllCapacityUnknownWhenEveryOllamaSurfaceRefuses(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	hits := map[string]int{}
	ex.client = capacityTransport(t, nil, hits)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 11434)
	require.NoError(t, err, "unknown is a valid answer, not a failure")
	require.Nil(t, sample.Models, "an engine whose inventory was never read is unread, not empty")
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
	requireUnknown(t, "SlotsTotalArgs", sample.SlotsTotalArgs)
	require.False(t, sample.ObservedAt.IsZero())
	require.Equal(t, 1, hits["/api/tags"], "the reader ran and its first read was attempted")
	require.NotContains(t, hits, "/api/ps", "the failed inventory ends the reads")
}

// captureDebug collects Debug records so a test can require the corroboration
// log exists and names both sources.
type captureDebug struct {
	mu   sync.Mutex
	recs []string
}

func (c *captureDebug) Enabled(context.Context, slog.Level) bool { return true }

func (c *captureDebug) Handle(_ context.Context, r slog.Record) error {
	var b strings.Builder
	b.WriteString(r.Message)
	r.Attrs(func(a slog.Attr) bool {
		fmt.Fprintf(&b, " %s=%s", a.Key, a.Value)
		return true
	})
	c.mu.Lock()
	c.recs = append(c.recs, b.String())
	c.mu.Unlock()
	return nil
}

func (c *captureDebug) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *captureDebug) WithGroup(string) slog.Handler      { return c }

func (c *captureDebug) matching(parts ...string) []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []string
	for _, rec := range c.recs {
		all := true
		for _, p := range parts {
			if !strings.Contains(rec, p) {
				all = false
				break
			}
		}
		if all {
			out = append(out, rec)
		}
	}
	return out
}

func TestReadEngineCapacity_CorrobatesTheSlotCeilingFromLaunchArgsWhenTheProcessIsOurs(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	// PAIR's own remembered argv says --parallel 4; the engine's rows say 8.
	// Neither merges into the other: argv lands in SlotsTotalArgs, /slots in
	// SlotsTotal, and one slog.Debug names both.
	markRunning(t, ex, "llamacpp", []string{"/opt/llama-server", "--sleep-idle-seconds", "300", "--metrics", "--host", "127.0.0.1", "--port", "8123", "--cors-origins", "", "--parallel", "4"})
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models":                 ok(modelsDoc(llamaQwen)),
		"/slots" + q(llamaQwen):   ok(slotsJSON(8, 2, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(2, 1)),
	}, nil)

	captured := &captureDebug{}
	previousLogger := slog.Default()
	slog.SetDefault(slog.New(captured))
	t.Cleanup(func() { slog.SetDefault(previousLogger) })

	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal (from /slots rows)", sample.SlotsTotal, 8)
	requireReported(t, "SlotsTotalArgs (from remembered argv)", sample.SlotsTotalArgs, 4)
	require.Len(t, captured.matching("slots_total", "8", "slots_total_args", "4"), 1,
		"exactly one debug record must name both ceilings, got: %v", captured.recs)

	// When the process is not PAIR's, argv is nobody's claim: the ceiling
	// stays uncorroborated rather than borrowed from an unknown source.
	st, err := ex.state("llamacpp")
	require.NoError(t, err)
	st.mu.Lock()
	st.proc = nil
	st.mu.Unlock()
	sample, err = ex.readEngineCapacity(context.Background(), "llamacpp", 8123)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 8)
	requireUnknown(t, "SlotsTotalArgs (the process is not ours)", sample.SlotsTotalArgs)
}

func TestEngineCapacity_DoesNotReportZeroWhenAnEngineReadFails(t *testing.T) {
	ex := llamaTestExecutor(t, "llamacpp")
	markRunning(t, ex, "llamacpp", nil)
	ex.client = capacityTransport(t, nil, nil) // every read answers 404

	samples, err := ex.engineCapacity(context.Background())
	require.NoError(t, err, "an engine that answers nothing is an unknown answer, not a failed sweep")
	sample, found := samples["llamacpp"]
	require.True(t, found, "an installed engine keeps its entry; absence would mean not-read")
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
	requireUnknown(t, "SlotsTotalArgs", sample.SlotsTotalArgs)
	require.Nil(t, sample.Models, "a failed /models read must not publish the empty list that means serves-nothing")
	for name, m := range sample.Models {
		requireUnknown(t, "Models["+name+"].SlotsShare", m.SlotsShare)
		requireUnknown(t, "Models["+name+"].ContextPerSlot", m.ContextPerSlot)
		requireUnknown(t, "Models["+name+"].InFlightEngine", m.InFlightEngine)
	}

	// The cached copy serves what the last successful sweep found, and the
	// sweep's cancellation is an error the handler answers 503 with rather
	// than an authoritative empty.
	require.Len(t, ex.capacitySnapshot(), 1)
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	samples, err = ex.engineCapacity(canceled)
	require.Error(t, err, "a canceled sweep is a failed sweep")
	require.Nil(t, samples, "a canceled sweep publishes nothing")
	require.Len(t, ex.capacitySnapshot(), 1, "the cache keeps the last completed sweep")
}

func TestEngineCapacitySampleToWire_CarriesTheSlotsSourceVerbatim(t *testing.T) {
	// toWire is the only exit from a sample to the shared wire type. A tag a
	// reader stated must ride out unchanged; a row that states nothing must
	// stay unstated — the empty string, never a default class.
	sample := engineCapacitySample{
		Models: map[string]modelCapacity{
			"tagged": {Loaded: true, SlotsShare: intPtr(4), SlotsSource: noderec.SlotsSourceRunnerArgv},
			"untag":  {Loaded: false},
		},
	}

	record := sample.toWire("ollama")
	require.Len(t, record.Models, 2)

	// Rows leave a Go map, so this looks each one up by name rather than
	// relying on the sort order to line them up.
	byName := make(map[string]noderec.ModelEntry, len(record.Models))
	for _, row := range record.Models {
		byName[row.Name] = row
	}
	assert.Equal(t, noderec.SlotsSourceRunnerArgv, byName["tagged"].SlotsSource, "the stated tag travels verbatim")
	assert.Empty(t, byName["untag"].SlotsSource, "a row that states nothing stays unstated")
}

// scanGauge is the shared /metrics parser: the vLLM reader takes its running
// and waiting counts from it, and the llama.cpp reader its deferred count. A
// sample that is not affirmatively finite — NaN or either infinity — states
// nothing for the whole family: the Prometheus format explicitly allows NaN
// samples, ParseFloat accepts them, and int(NaN) or int(Inf) is an
// implementation-defined integer, never a stated count. A gauge family
// emitting garbage gives no warrant to trust its siblings, so one non-finite
// sample poisons the family — the finite remainder is never summed into a
// stated figure — while the poisoning stays inside the family: another gauge
// in the same body still states.
func TestScanGauge_StatesNothingForANonFiniteSample(t *testing.T) {
	const gauge = "test_gauge"

	accept := func(name string, body string, want float64) {
		t.Run(name, func(t *testing.T) {
			value, found := scanGauge([]byte(body), gauge)
			require.True(t, found, "a family of finite samples states its sum")
			assert.Equal(t, want, value)
		})
	}
	reject := func(name string, body string) {
		t.Run(name, func(t *testing.T) {
			value, found := scanGauge([]byte(body), gauge)
			require.False(t, found, "a non-finite sample states nothing, never int(%v)", value)
			assert.Equal(t, float64(0), value, "the unstated family carries no value")
		})
	}

	// Acceptance first: the finite family still sums, with labelled series
	// matched by name and the label set stripped.
	accept("a finite family sums every matching series", "test_gauge{model=\"a\"} 2.0\ntest_gauge 3.0\n", 5.0)

	// Rejections: NaN and both infinities, alone and among finite siblings,
	// and a finite family whose sum overflows.
	reject("a NaN sample states nothing", "test_gauge NaN\n")
	reject("a positive-infinite sample states nothing", "test_gauge +Inf\n")
	reject("a negative-infinite sample states nothing", "test_gauge -Inf\n")
	reject("a finite sibling does not redeem a NaN sample", "test_gauge{model=\"a\"} 2.0\ntest_gauge{model=\"b\"} NaN\n")
	reject("a family of NaN and both infinities states nothing", "test_gauge NaN\ntest_gauge +Inf\ntest_gauge -Inf\n")
	reject("a sum that overflows to infinity states nothing", "test_gauge 1.7976931348623157e308\ntest_gauge 1.7976931348623157e308\n")
}

func TestReadEngineCapacity_TakesVLLMUsageFromMetricsAndTheCeilingFromLaunchArgs(t *testing.T) {
	ex := llamaTestExecutor(t, "vllm")
	// The honest asymmetry: for vLLM the ceiling is PAIR's own claim (only
	// ever known when PAIR wrote --max-num-seqs itself) while the usage is
	// the engine's. vLLM publishes no /slots.
	markRunning(t, ex, "vllm", []string{"/opt/venv/bin/vllm", "serve", "--model", "/models/qwen", "--max-num-seqs", "256"})
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/metrics": ok("# TYPE vllm:num_requests_running gauge\n" +
			"vllm:num_requests_running{model_name=\"qwen\"} 5.0\n" +
			"# TYPE vllm:num_requests_waiting gauge\n" +
			"vllm:num_requests_waiting 2.0\n" +
			"# TYPE vllm:gpu_cache_usage_perc gauge\n" +
			"vllm:gpu_cache_usage_perc{model_name=\"qwen\"} 0.73\n"),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal (PAIR's own launch claim)", sample.SlotsTotal, 256)
	requireReported(t, "SlotsInUse (the engine's)", sample.SlotsInUse, 5)
	requireReported(t, "QueueLength", sample.QueueLength, 2)
	requireUnknown(t, "SlotsTotalArgs (argv is the ceiling's only source here, not a corroboration)", sample.SlotsTotalArgs)
	requireUnknown(t, "ContextPool (VRAM occupancy never ranks)", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
	require.Nil(t, sample.Models, "no /v1/models route is painted, so the inventory is unreadable and the rows stay nil, never the serves-nothing list")
}

func TestReadEngineCapacity_LeavesVLLMCeilingUnknownWhenTheProcessIsNotOurs(t *testing.T) {
	ex := llamaTestExecutor(t, "vllm")
	markRunning(t, ex, "vllm", nil) // running, but no process handle: not PAIR's launch
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/metrics": ok("vllm:num_requests_running{model_name=\"qwen\"} 5.0\nvllm:num_requests_waiting 2.0\n"),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
	require.NoError(t, err)
	requireUnknown(t, "SlotsTotal (PAIR never wrote a ceiling for someone else's process)", sample.SlotsTotal)
	requireReported(t, "SlotsInUse (the engine still answers)", sample.SlotsInUse, 5)
	requireReported(t, "QueueLength (the engine still answers)", sample.QueueLength, 2)
}

// The vLLM row is the served model carrying the counters' slot usage: one
// model per process, so the /v1/models inventory names the row and the
// /metrics gauges fill its in-flight count. The ceiling and the per-slot
// context are PAIR's own launch claim (--max-num-seqs, --max-model-len),
// honest only while the process handle proves the argv is PAIR's.
func TestReadVLLMCapacity_ReportsServedModelRow(t *testing.T) {
	ex := llamaTestExecutor(t, "vllm")
	markRunning(t, ex, "vllm", []string{"/opt/venv/bin/vllm", "serve", "--model", "/models/llama-3.1-8b", "--max-num-seqs", "8", "--max-model-len", "4096"})
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/v1/models": ok(`{"object":"list","data":[{"id":"svc/llama-3.1-8b","object":"model"}]}`),
		"/metrics": ok("# TYPE vllm:num_requests_running gauge\n" +
			"vllm:num_requests_running{model_name=\"svc/llama-3.1-8b\"} 2.0\n" +
			"# TYPE vllm:num_requests_waiting gauge\n" +
			"vllm:num_requests_waiting 1.0\n"),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal (PAIR's own launch claim)", sample.SlotsTotal, 8)
	requireReported(t, "SlotsInUse (the engine's)", sample.SlotsInUse, 2)
	requireReported(t, "QueueLength (the engine's)", sample.QueueLength, 1)

	require.Len(t, sample.Models, 1, "the served model carries exactly one row")
	row, listed := sample.Models["svc/llama-3.1-8b"]
	require.True(t, listed, "the row is keyed by the served id /v1/models answers")
	require.True(t, row.Loaded, "a running vLLM process is serving its model")
	require.Nil(t, row.Downloaded, "the vLLM reader never sees a download state, so it states none")
	requireReported(t, "Models[svc/llama-3.1-8b].SlotsShare (the launch claim is the row's allocation)", row.SlotsShare, 8)
	requireReported(t, "Models[svc/llama-3.1-8b].ContextPerSlot (--max-model-len)", row.ContextPerSlot, 4096)
	requireReported(t, "Models[svc/llama-3.1-8b].InFlightEngine (the running gauge)", row.InFlightEngine, 2)
}

// The Class-B engine-state facts, vLLM's half: the reader states the ON fact
// from PAIR's own managed state (the sweep runs readers for installed,
// running engines only), stamps the served-model id every inventory row
// claims, and reads the KV-cache gauge from /metrics. The gauge is pinned to
// the LIVE-CAPTURED V1 spelling — vllm:kv_cache_usage_perc, the 2026-12-26
// hub capture, whose HELP reads "KV-cache usage. 1 means 100 percent usage" —
// and the pre-V1 spelling (vllm:gpu_cache_usage_perc) is deliberately not
// read: PAIR runs V1, and one canonical path beats a fallback. A stated zero
// is a fact; a fraction outside [0, 1] is corruption, not a percentage, and
// stays unknown — the same hostility to exclusion-shaped figures statedContext
// states for context lengths.
func TestReadVLLMCapacity_StatesEngineStateAndKVCachePct(t *testing.T) {
	ex := llamaTestExecutor(t, "vllm")
	markRunning(t, ex, "vllm", []string{"/opt/venv/bin/vllm", "serve", "--model", "/models/kjarni-ai/Qwen2.5-0.5B-Instruct", "--max-num-seqs", "8"})
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/v1/models": ok(`{"object":"list","data":[{"id":"kjarni-ai/Qwen2.5-0.5B-Instruct","object":"model"}]}`),
		"/metrics": ok("# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.\n" +
			"# TYPE vllm:kv_cache_usage_perc gauge\n" +
			"vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"kjarni-ai/Qwen2.5-0.5B-Instruct\"} 0.256\n" +
			"# TYPE vllm:num_requests_running gauge\n" +
			"vllm:num_requests_running{model_name=\"kjarni-ai/Qwen2.5-0.5B-Instruct\"} 1.0\n" +
			// The pre-V1 spelling rides along in the body and must stay unread:
			// a different value proves which series the reader took.
			"# TYPE vllm:gpu_cache_usage_perc gauge\n" +
			"vllm:gpu_cache_usage_perc{model_name=\"kjarni-ai/Qwen2.5-0.5B-Instruct\"} 0.73\n"),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
	require.NoError(t, err)

	require.NotNil(t, sample.Enabled, "the sweep only reads installed, running engines, so the ON fact is stated")
	assert.True(t, *sample.Enabled, "a running engine is ON, adopted or not")
	require.Nil(t, sample.AwaitingModel,
		"the capacity reader never observes an awaiting engine — it runs only for running ones, and awaiting means no serving process — so the field stays for carriage, never stated here")

	require.Len(t, sample.Models, 1)
	row := sample.Models["kjarni-ai/Qwen2.5-0.5B-Instruct"]
	require.NotNil(t, row.ServingModel, "the engine's own surface states the model it serves; the row carries the inventory id")
	assert.Equal(t, "kjarni-ai/Qwen2.5-0.5B-Instruct", *row.ServingModel)
	requireReported(t, "KVCachePct (the observed V1 gauge, ×100 rounded)", row.KVCachePct, 26)
}

// The KV figure is the only fact that goes unknown when the gauge does not
// state it honestly: a stated zero is a fact, a fraction outside [0, 1] is
// corruption, a NaN or infinite sample is not a fraction at all (the
// Prometheus format explicitly allows NaN, and ParseFloat accepts it),
// several labelled series are ambiguous (a percentage never sums the way a
// count does), and an unreadable /metrics states nothing. In every case the
// row and the ON fact stand.
func TestReadVLLMCapacity_KeepsKVCachePctUnknownUnlessTheGaugeStates(t *testing.T) {
	const inventory = `{"object":"list","data":[{"id":"svc/qwen","object":"model"}]}`
	metricsWith := func(value string) map[string]capacityRoute {
		return map[string]capacityRoute{
			"/v1/models": ok(inventory),
			"/metrics": ok("# TYPE vllm:num_requests_running gauge\n" +
				"vllm:num_requests_running{model_name=\"svc/qwen\"} 1.0\n" +
				"vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"svc/qwen\"} " + value + "\n"),
		}
	}

	t.Run("a stated zero is a fact", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("0.0"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireReported(t, "KVCachePct (the gauge said the cache is empty)", sample.Models["svc/qwen"].KVCachePct, 0)
	})

	t.Run("a fraction above one is corruption", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("1.5"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireUnknown(t, "KVCachePct (1.5 is not a percentage of anything)", sample.Models["svc/qwen"].KVCachePct)
	})

	t.Run("a fraction below zero is corruption", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("-0.2"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireUnknown(t, "KVCachePct (-0.2 is not a percentage of anything)", sample.Models["svc/qwen"].KVCachePct)
	})

	// The Prometheus format explicitly allows NaN and infinite samples, and
	// ParseFloat accepts them, so they reach the guard as real values. NaN
	// fails every comparison and int(NaN) is implementation-defined, so a
	// guard that only excludes out-of-range figures would state garbage.
	t.Run("a NaN sample states nothing", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("NaN"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireUnknown(t, "KVCachePct (NaN is not a fraction; stating it would state int(NaN))", sample.Models["svc/qwen"].KVCachePct)
	})

	t.Run("a positive-infinite sample states nothing", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("+Inf"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireUnknown(t, "KVCachePct (+Inf is not a percentage of anything)", sample.Models["svc/qwen"].KVCachePct)
	})

	t.Run("a negative-infinite sample states nothing", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("-Inf"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireUnknown(t, "KVCachePct (-Inf is not a percentage of anything)", sample.Models["svc/qwen"].KVCachePct)
	})

	t.Run("an unparseable sample states nothing", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("not-a-number"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireUnknown(t, "KVCachePct (a sample that does not parse is not a percentage)", sample.Models["svc/qwen"].KVCachePct)
	})

	t.Run("several labelled series are ambiguous, not summed", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/v1/models": ok(inventory),
			"/metrics": ok("vllm:kv_cache_usage_perc{engine=\"0\",model_name=\"svc/qwen\"} 0.25\n" +
				"vllm:kv_cache_usage_perc{engine=\"1\",model_name=\"svc/qwen\"} 0.5\n"),
		}, nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireUnknown(t, "KVCachePct (no single worker stated 75%)", sample.Models["svc/qwen"].KVCachePct)
	})

	t.Run("an unreadable metrics surface states no KV figure", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/v1/models": ok(inventory),
		}, nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err, "an unreadable /metrics is an unknown answer, not a failed sweep")
		requireUnknown(t, "KVCachePct (the gauge never answered)", sample.Models["svc/qwen"].KVCachePct)
		require.NotNil(t, sample.Enabled, "the ON fact comes from managed state, not the gauge")
		require.NotNil(t, sample.Models["svc/qwen"].ServingModel, "the inventory row stands without /metrics")
	})
}

// The count gauges feed the engine's stated usage and queue facts — the same
// facts the scheduler ranks saturated owners on and the pre-dispatch verdicts
// read — so a non-finite sample states nothing for its family, exactly as it
// does for the KV percentage. The poisoning stays inside the family: a NaN
// running gauge leaves the waiting gauge's queue fact standing, and vice
// versa. The inventory row and the ON fact stand.
func TestReadVLLMCapacity_KeepsCountFactsUnknownUnlessTheGaugesState(t *testing.T) {
	const inventory = `{"object":"list","data":[{"id":"svc/qwen","object":"model"}]}`
	metricsWith := func(running, waiting string) map[string]capacityRoute {
		return map[string]capacityRoute{
			"/v1/models": ok(inventory),
			"/metrics": ok("# TYPE vllm:num_requests_running gauge\n" +
				"vllm:num_requests_running{model_name=\"svc/qwen\"} " + running + "\n" +
				"# TYPE vllm:num_requests_waiting gauge\n" +
				"vllm:num_requests_waiting{model_name=\"svc/qwen\"} " + waiting + "\n"),
		}
	}

	t.Run("a NaN running sample states no usage", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("NaN", "2.0"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		require.Len(t, sample.Models, 1, "the inventory row stands without the gauge")
		requireUnknown(t, "SlotsInUse (NaN is not a count; stating it would state int(NaN))", sample.SlotsInUse)
		requireUnknown(t, "Models[svc/qwen].InFlightEngine (the running gauge is the row's count)", sample.Models["svc/qwen"].InFlightEngine)
		requireReported(t, "QueueLength (the waiting family answered on its own)", sample.QueueLength, 2)
	})

	t.Run("a NaN waiting sample states no queue", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("3.0", "NaN"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireReported(t, "SlotsInUse (the running family answered on its own)", sample.SlotsInUse, 3)
		require.Len(t, sample.Models, 1, "the inventory row stands without the gauge")
		requireReported(t, "Models[svc/qwen].InFlightEngine (the running gauge still states)", sample.Models["svc/qwen"].InFlightEngine, 3)
		requireUnknown(t, "QueueLength (NaN is not a count; stating it would state int(NaN))", sample.QueueLength)
	})

	t.Run("a positive-infinite running sample states no usage", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("+Inf", "2.0"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		require.Len(t, sample.Models, 1, "the inventory row stands without the gauge")
		requireUnknown(t, "SlotsInUse (+Inf is not a count)", sample.SlotsInUse)
		requireUnknown(t, "Models[svc/qwen].InFlightEngine (the running gauge is the row's count)", sample.Models["svc/qwen"].InFlightEngine)
		requireReported(t, "QueueLength (the waiting family answered on its own)", sample.QueueLength, 2)
	})

	t.Run("a negative-infinite waiting sample states no queue", func(t *testing.T) {
		ex := llamaTestExecutor(t, "vllm")
		markRunning(t, ex, "vllm", nil)
		ex.client = capacityTransport(t, metricsWith("3.0", "-Inf"), nil)
		sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
		require.NoError(t, err)
		requireReported(t, "SlotsInUse (the running family answered on its own)", sample.SlotsInUse, 3)
		requireUnknown(t, "QueueLength (-Inf is not a count)", sample.QueueLength)
	})
}

// An unreadable inventory must never publish the empty list that means
// "serves nothing" — the row list is the ownership claim, and a transport
// blip has no right to make it. The counters do not depend on the inventory:
// they survive an unreadable /v1/models.
func TestReadVLLMCapacity_UnreadableInventoryLeavesRowsNil(t *testing.T) {
	ex := llamaTestExecutor(t, "vllm")
	markRunning(t, ex, "vllm", []string{"/opt/venv/bin/vllm", "serve", "--model", "/models/qwen", "--max-num-seqs", "256"})
	// No /v1/models route: the inventory read fails while the /metrics read does not.
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/metrics": ok("vllm:num_requests_running{model_name=\"qwen\"} 5.0\nvllm:num_requests_waiting 2.0\n"),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
	require.NoError(t, err, "an unreadable inventory is an unknown answer, not a failed sweep")
	require.Nil(t, sample.Models, "an unreadable inventory stays nil, never the [] that claims serves-nothing")
	requireReported(t, "SlotsTotal (the launch claim survives)", sample.SlotsTotal, 256)
	requireReported(t, "SlotsInUse (counters survive an unreadable inventory)", sample.SlotsInUse, 5)
	requireReported(t, "QueueLength (counters survive an unreadable inventory)", sample.QueueLength, 2)
}

// LM Studio is managed in command mode: st.proc stays nil and argv is off
// the table, so every fact comes from the engine's own HTTP surface. The
// live-captured shape (see enginestate_lmstudio.go's provenance record) can
// state a row's capacity facts, but a row that states none keeps them
// unknown, never zero: this fixture's instance config is empty and no row
// carries a max_context_length, so every capacity fact stays nil. Name+loaded
// rows are the full R-B coverage: a row is the ownership claim.
func TestReadLMStudioCapacity_BuildsRowsFromNativeAPI(t *testing.T) {
	ex := llamaTestExecutor(t, "lmstudio")
	markRunning(t, ex, "lmstudio", nil) // command mode: no process handle, no argv
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/v1/models": ok(`{"models":[` +
			`{"key":"qwen3-4b","type":"llm","loaded_instances":[{"id":"qwen3-4b","config":{}}]},` +
			`{"key":"llama3.2-1b","type":"llm","loaded_instances":[]}` +
			`]}`),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", 1235)
	require.NoError(t, err)
	// This fixture states no capacity fact, so no counter is reported.
	requireUnknown(t, "SlotsTotal (the fixture states no parallel)", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse (the fixture states no usage)", sample.SlotsInUse)
	requireUnknown(t, "QueueLength (the fixture states no queue)", sample.QueueLength)
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)

	require.Len(t, sample.Models, 2, "every listed model carries a row: the row is the ownership claim")
	warm := sample.Models["qwen3-4b"]
	require.True(t, warm.Loaded, "a nonempty loaded_instances is the residency fact")
	require.Nil(t, warm.Downloaded, "the LM Studio reader never sees a download state")
	requireUnknown(t, "Models[qwen3-4b].SlotsShare (the fixture states none)", warm.SlotsShare)
	requireUnknown(t, "Models[qwen3-4b].ContextPerSlot (the fixture states none)", warm.ContextPerSlot)
	requireUnknown(t, "Models[qwen3-4b].InFlightEngine (the fixture states none)", warm.InFlightEngine)

	cold := sample.Models["llama3.2-1b"]
	require.False(t, cold.Loaded, "an empty loaded_instances is not resident")
	requireUnknown(t, "Models[llama3.2-1b].SlotsShare", cold.SlotsShare)
	requireUnknown(t, "Models[llama3.2-1b].ContextPerSlot", cold.ContextPerSlot)
	requireUnknown(t, "Models[llama3.2-1b].InFlightEngine", cold.InFlightEngine)
}

// A readable answer in a shape the reader does not know stays unknown:
// Models nil, never a list of zero-claim rows and never Loaded:false
// floors. This is the shapeless-but-readable ruling — an older build (or
// anything else fronting the port) that answers the OpenAI shape, or an
// envelope with no models array, is not an inventory the reader may turn
// into the authoritative "serves nothing" the empty list would claim.
func TestReadLMStudioCapacity_OlderBuildStaysUnknown(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{"an OpenAI-shaped list is not the recorded shape", `{"object":"list","data":[{"id":"qwen3-4b","loaded":true}]}`},
		{"a null models array is not an answer", `{"models":null}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ex := llamaTestExecutor(t, "lmstudio")
			markRunning(t, ex, "lmstudio", nil)
			ex.client = capacityTransport(t, map[string]capacityRoute{
				"/api/v1/models": ok(tc.body),
			}, nil)

			sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", 1235)
			require.NoError(t, err, "a readable answer in an unknown shape is an unknown answer, not a failed sweep")
			require.Nil(t, sample.Models, "an unknown shape stays nil, never a list of zero-claim rows")
		})
	}
}

// The pin for the ruling's naming rule: a row that cannot be named never
// converts the inventory into []. Only a well-formed recorded-shape answer
// with at least one nameable row may allocate; an empty list, a row without
// a key, or a null element all leave Models nil, because the empty non-nil
// map is the wire's "inventory read, this engine serves nothing".
func TestReadLMStudioCapacity_UnnameableRowsLeaveModelsNil(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{"an empty recorded list", `{"models":[]}`},
		{"a row with no key", `{"models":[{"type":"llm","loaded_instances":[]}]}`},
		{"a null element", `{"models":[null]}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ex := llamaTestExecutor(t, "lmstudio")
			markRunning(t, ex, "lmstudio", nil)
			ex.client = capacityTransport(t, map[string]capacityRoute{
				"/api/v1/models": ok(tc.body),
			}, nil)

			sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", 1235)
			require.NoError(t, err)
			require.Nil(t, sample.Models, "zero nameable rows stay nil, never the serves-nothing []")
		})
	}
}

// The captured MLX row (the 2026-12-25 hub live capture): a loaded instance
// states the config it loaded the model with, and the row states its static
// ceiling. The instance's figures are the row's — slots 4 from the single
// instance's config.parallel, context 8192 from its config.context_length,
// which wins over the row's own max_context_length ceiling.
func TestReadLMStudioCapacity_LoadedInstanceStatesSlotsAndContext(t *testing.T) {
	ex := llamaTestExecutor(t, "lmstudio")
	markRunning(t, ex, "lmstudio", nil) // command mode: no process handle, no argv
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/v1/models": ok(`{"models":[` +
			`{"key":"qwen3-4b","type":"llm","max_context_length":32768,` +
			`"loaded_instances":[{"id":"qwen3-4b","engine":"mlx-llm",` +
			`"config":{"context_length":8192,"parallel":4}}]}` +
			`]}`),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", 1235)
	require.NoError(t, err)
	require.Len(t, sample.Models, 1, "the listed model carries its row")
	row := sample.Models["qwen3-4b"]
	require.True(t, row.Loaded, "a nonempty loaded_instances is the residency fact")
	requireReported(t, "Models[qwen3-4b].SlotsShare (the single instance's config.parallel)", row.SlotsShare, 4)
	requireReported(t, "Models[qwen3-4b].ContextPerSlot (the instance's config.context_length over the row ceiling)", row.ContextPerSlot, 8192)
	require.Nil(t, row.Downloaded, "the LM Studio reader never sees a download state")
	require.Empty(t, row.SlotsSource, "LM Studio states no slot-source tag: its only slot source is the engine")
	// The captured surface states no process-wide fact, and the real build
	// states no queue field: every engine-level counter stays unknown.
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireUnknown(t, "QueueLength (the real build states no queue field)", sample.QueueLength)
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
}

// An unloaded row still publishes the context the row itself states: its
// max_context_length is the static ceiling, while slots stay absent — a
// model nothing loaded has no instance config to state them from.
func TestReadLMStudioCapacity_UnloadedRowCarriesStaticContext(t *testing.T) {
	ex := llamaTestExecutor(t, "lmstudio")
	markRunning(t, ex, "lmstudio", nil)
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/v1/models": ok(`{"models":[` +
			`{"key":"llama3.2-1b","type":"llm","max_context_length":2048,"loaded_instances":[]}` +
			`]}`),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", 1235)
	require.NoError(t, err)
	require.Len(t, sample.Models, 1, "the listed model carries its row")
	row := sample.Models["llama3.2-1b"]
	require.False(t, row.Loaded, "an empty loaded_instances is not resident")
	requireReported(t, "Models[llama3.2-1b].ContextPerSlot (the row's static ceiling)", row.ContextPerSlot, 2048)
	requireUnknown(t, "Models[llama3.2-1b].SlotsShare (no instance states them)", row.SlotsShare)
	require.Empty(t, row.SlotsSource, "an unstated row carries no source tag")
}

// R64's multi-instance rule: with more than one loaded instance the slots
// stay absent — PAIR never sums engine facts across instances — while the
// row stays loaded and the context is the FIRST instance that states a
// config.context_length, which wins over the row's static ceiling.
func TestReadLMStudioCapacity_MultipleInstancesStateNoSlots(t *testing.T) {
	cases := []struct {
		name        string
		body        string
		wantContext int
	}{
		{
			name: "both instances state configs: the first one's context",
			body: `{"models":[{"key":"qwen3-4b","type":"llm","max_context_length":32768,"loaded_instances":[` +
				`{"id":"qwen3-4b","engine":"mlx-llm","config":{"context_length":4096,"parallel":2}},` +
				`{"id":"qwen3-4b","engine":"mlx-llm","config":{"context_length":8192,"parallel":4}}` +
				`]}` +
				`]}`,
			wantContext: 4096,
		},
		{
			name: "the first instance states no context: the next one that does",
			body: `{"models":[{"key":"qwen3-4b","type":"llm","max_context_length":2048,"loaded_instances":[` +
				`{"id":"qwen3-4b","engine":"mlx-llm"},` +
				`{"id":"qwen3-4b","engine":"mlx-llm","config":{"context_length":8192}}` +
				`]}` +
				`]}`,
			wantContext: 8192,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ex := llamaTestExecutor(t, "lmstudio")
			markRunning(t, ex, "lmstudio", nil)
			ex.client = capacityTransport(t, map[string]capacityRoute{
				"/api/v1/models": ok(tc.body),
			}, nil)

			sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", 1235)
			require.NoError(t, err)
			require.Len(t, sample.Models, 1)
			row := sample.Models["qwen3-4b"]
			require.True(t, row.Loaded, "loaded instances keep the row loaded")
			requireUnknown(t, "Models[qwen3-4b].SlotsShare (instances != 1 states no slots)", row.SlotsShare)
			requireReported(t, "Models[qwen3-4b].ContextPerSlot (the first instance that states one)", row.ContextPerSlot, tc.wantContext)
			require.Empty(t, row.SlotsSource, "an unstated row carries no source tag")
		})
	}
}

// The per-row hostility doctrine on the captured fields: a missing or
// wrong-typed config drops just that fact — the row still publishes, loaded,
// with whatever it does state — and a row that states no context anywhere
// stays nil rather than zero.
func TestReadLMStudioCapacity_MissingOrWrongTypedConfigDropsJustTheFacts(t *testing.T) {
	cases := []struct {
		name        string
		body        string
		loaded      bool
		wantContext *int
	}{
		{
			name: "an instance without config drops only its facts",
			body: `{"models":[{"key":"qwen3-4b","type":"llm","max_context_length":32768,` +
				`"loaded_instances":[{"id":"qwen3-4b","engine":"mlx-llm"}]}]}`,
			loaded:      true,
			wantContext: intPtr(32768), // the row's stated ceiling still publishes
		},
		{
			name: "a wrong-typed config drops only its facts",
			body: `{"models":[{"key":"qwen3-4b","type":"llm","max_context_length":32768,` +
				`"loaded_instances":[{"id":"qwen3-4b","engine":"mlx-llm","config":"parallel-4"}]}]}`,
			loaded:      true,
			wantContext: intPtr(32768),
		},
		{
			name: "a row that states no context anywhere stays nil",
			body: `{"models":[{"key":"qwen3-4b","type":"llm",` +
				`"loaded_instances":[{"id":"qwen3-4b","engine":"mlx-llm"}]}]}`,
			loaded:      true,
			wantContext: nil,
		},
		{
			name: "a wrong-typed max_context_length states no context",
			body: `{"models":[{"key":"qwen3-4b","type":"llm","max_context_length":"big",` +
				`"loaded_instances":[]}]}`,
			loaded:      false,
			wantContext: nil,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ex := llamaTestExecutor(t, "lmstudio")
			markRunning(t, ex, "lmstudio", nil)
			ex.client = capacityTransport(t, map[string]capacityRoute{
				"/api/v1/models": ok(tc.body),
			}, nil)

			sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", 1235)
			require.NoError(t, err, "a dropped fact never fails the row or the sweep")
			require.Len(t, sample.Models, 1, "the row still publishes: a bad field drops the fact, not the row")
			row := sample.Models["qwen3-4b"]
			require.Equal(t, tc.loaded, row.Loaded, "residency still comes from the array's nonemptiness")
			if tc.wantContext == nil {
				requireUnknown(t, "Models[qwen3-4b].ContextPerSlot (nothing stated a usable context)", row.ContextPerSlot)
			} else {
				requireReported(t, "Models[qwen3-4b].ContextPerSlot", row.ContextPerSlot, *tc.wantContext)
			}
			requireUnknown(t, "Models[qwen3-4b].SlotsShare (no single instance states them)", row.SlotsShare)
			require.Empty(t, row.SlotsSource, "an unstated row carries no source tag")
		})
	}
}

// The same naming rule on the vLLM side: an empty data list, a null data
// list, or rows without an id leave Models nil. The counters do not depend
// on the inventory and survive all three.
func TestReadVLLMCapacity_UnnameableInventoryLeavesModelsNil(t *testing.T) {
	cases := []struct {
		name string
		body string
	}{
		{"an empty data list", `{"object":"list","data":[]}`},
		{"a null data list", `{"data":null}`},
		{"a row with no id", `{"object":"list","data":[{"object":"model"}]}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ex := llamaTestExecutor(t, "vllm")
			markRunning(t, ex, "vllm", []string{"/opt/venv/bin/vllm", "serve", "--model", "/models/qwen", "--max-num-seqs", "256"})
			ex.client = capacityTransport(t, map[string]capacityRoute{
				"/v1/models": ok(tc.body),
				"/metrics":   ok("vllm:num_requests_running{model_name=\"qwen\"} 5.0\n"),
			}, nil)

			sample, err := ex.readEngineCapacity(context.Background(), "vllm", 8000)
			require.NoError(t, err)
			require.Nil(t, sample.Models, "zero nameable rows stay nil, never the serves-nothing []")
			requireReported(t, "SlotsInUse (the counters survive)", sample.SlotsInUse, 5)
		})
	}
}

// ---------------------------------------------------------------------------
// Ollama capacity reading: the inventory (/api/tags), the residency overlay
// (/api/ps), and the context each surface states. The fixtures below are the
// live capture of Ollama 0.40.25 on the PAIR-managed engine (2026-12-26, the
// hub — see enginestate_ollama.go's provenance record): tags rows name the
// model with "name" and nest the STATIC context under details.context_length;
// ps rows state the ACTUAL context top-level and no parallel field anywhere.
// ---------------------------------------------------------------------------

// The reader's whole surface is the two captured reads — never a load, never
// /api/generate — because the sweep runs every 5 s against engines real users
// are inference on.
func TestReadOllamaCapacity_ListsModelsAsDownloadedNotLoaded(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","modified_at":"2026-12-24T12:44:45.236701658-07:00","size":397821516,` +
			`"digest":"4ff64a7f502a08b7616edb8ca0a79eb1853fc363d842b7df4b46915d11a3fb09",` +
			`"details":{"parent_model":"","format":"gguf","family":"qwen2","families":["qwen2"],"parameter_size":"494.03M",` +
			`"quantization_level":"Q4_K_M","context_length":32768,"embedding_length":896,"runner":"ggml"},` +
			`"capabilities":["completion","tools","insert"]},` +
			// A second listed model whose row states no static context at all:
			// its per-slot figure stays unknown, never zero.
			`{"name":"llama3.2:1b","model":"llama3.2:1b","size":1234}` +
			`]}`),
		"/api/ps": ok(`{"models":[]}`),
	}, hits)
	markRunning(t, ex, "ollama", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)
	require.False(t, sample.ObservedAt.IsZero())

	// The sweep is exactly the two captured reads, once each: anything else
	// here — /api/generate above all — is a wake-on-read defect.
	require.Equal(t, map[string]int{"/api/tags": 1, "/api/ps": 1}, hits,
		"the reader's whole surface is the inventory and residency reads")

	require.Len(t, sample.Models, 2, "every listed model carries a row: the row is the ownership claim")
	for _, name := range []string{"qwen2.5-coder:0.5b", "llama3.2:1b"} {
		row := sample.Models[name]
		require.False(t, row.Loaded, "a tags row is not a residency claim (name %s)", name)
		require.NotNil(t, row.Downloaded, "the tags listing states the file is on disk (name %s)", name)
		require.True(t, *row.Downloaded, "Downloaded for %s", name)
		requireUnknown(t, "Models["+name+"].SlotsShare (the capture states no parallel)", row.SlotsShare)
		requireUnknown(t, "Models["+name+"].InFlightEngine (no usage surface is read)", row.InFlightEngine)
		require.Empty(t, row.SlotsSource, "this reader states no slot source yet")
	}
	requireReported(t, "Models[qwen2.5-coder:0.5b].ContextPerSlot (the tags static)", sample.Models["qwen2.5-coder:0.5b"].ContextPerSlot, 32768)
	requireUnknown(t, "Models[llama3.2:1b].ContextPerSlot (the row states none)", sample.Models["llama3.2:1b"].ContextPerSlot)

	// The captured surfaces state no process-wide fact: every engine-level
	// counter stays unknown, never zero.
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
	requireUnknown(t, "SlotsTotalArgs", sample.SlotsTotalArgs)
}

// Ollama's captured surfaces state no engine-state facts: neither /api/tags
// nor /api/ps carries an ON/awaiting/served-model/KV figure, so the reader
// states NONE of the Class-B fields — every one stays nil, the honest "this
// reader reports no such fact". Pinned so a future edit cannot invent a
// statement the engine never made: absent is the reader's answer, not an
// oversight to fill.
func TestReadOllamaCapacity_StatesNoEngineStateFacts(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[{"name":"qwen2.5-coder:0.5b","details":{"context_length":32768}}]}`),
		"/api/ps":   ok(`{"models":[{"name":"qwen2.5-coder:0.5b","context_length":32768,"runner":"llamacpp"}]}`),
	}, nil)
	markRunning(t, ex, "ollama", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)

	require.Nil(t, sample.Enabled, "the capture states no ON fact, so the reader states none")
	require.Nil(t, sample.AwaitingModel, "the capture states no awaiting fact, so the reader states none")
	require.Len(t, sample.Models, 1)
	row := sample.Models["qwen2.5-coder:0.5b"]
	require.True(t, row.Loaded, "the ps row still marks residency — the rest of the reader is untouched")
	require.NotNil(t, row.Downloaded, "the tags listing still states the file is on disk")
	require.Nil(t, row.ServingModel, "the capture states no served-model fact on any row")
	require.Nil(t, row.KVCachePct, "the capture states no KV figure on any row")
}

// A loaded row's residency and context come from /api/ps: the ps row's
// top-level context_length is the loaded model's actual context and wins over
// the tags row's static figure (the capture shows the two spellings nested
// differently on purpose: tags nests under details, ps states top-level).
func TestReadOllamaCapacity_PsRowWinsLoadedAndActualContext(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b",` +
			`"details":{"format":"gguf","context_length":32768,"runner":"ggml"}},` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","details":{"context_length":4096}}` +
			`]}`),
		// The loaded row states 8192 — different from the 32768 static above,
		// so a reader that took the tags figure for a loaded model fails here.
		"/api/ps": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","size":928755219,` +
			`"digest":"4ff64a7f502a08b7616edb8ca0a79eb1853fc363d842b7df4b46915d11a3fb09",` +
			`"details":{"parent_model":"","format":"gguf","family":"qwen2","families":["qwen2"],` +
			`"parameter_size":"494.03M","quantization_level":"Q4_K_M"},` +
			`"expires_at":"2026-12-26T15:27:30.387765-07:00","size_vram":928755219,` +
			`"context_length":8192,"runner":"llamacpp"}` +
			`]}`),
	}, nil)
	markRunning(t, ex, "ollama", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)

	require.Len(t, sample.Models, 2)
	warm := sample.Models["qwen2.5-coder:0.5b"]
	require.True(t, warm.Loaded, "every /api/ps row is a resident model")
	require.NotNil(t, warm.Downloaded)
	require.True(t, *warm.Downloaded, "the tags listing still states the download")
	requireReported(t, "Models[qwen2.5-coder:0.5b].ContextPerSlot (the loaded actual over the static)", warm.ContextPerSlot, 8192)

	cold := sample.Models["llama3.2:1b"]
	require.False(t, cold.Loaded, "absent from /api/ps, the model is not resident")
	requireReported(t, "Models[llama3.2:1b].ContextPerSlot (the tags static)", cold.ContextPerSlot, 4096)
}

// The whole-surface failure doctrine, with the ruling this reader is built to:
// a row's Loaded comes ONLY from /api/ps, so a reader that cannot read the
// surface has no right to publish rows at all — neither the refusal, nor an
// undecodable body, nor a residency read that failed while the inventory
// answered. Models stays nil (never the serves-nothing list) and the failure
// is an unknown answer, not a failed sweep.
func TestReadOllamaCapacity_UnreadableEngineIsUnknownNotEmpty(t *testing.T) {
	tagsOneModel := ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}}]}`)
	cases := []struct {
		name   string
		routes map[string]capacityRoute
	}{
		{
			name:   "the inventory is refused",
			routes: map[string]capacityRoute{"/api/tags": refused(http.StatusServiceUnavailable, `{"error":"engine starting"}`)},
		},
		{
			name:   "the inventory body does not decode",
			routes: map[string]capacityRoute{"/api/tags": ok("this is not the engine's JSON")},
		},
		{
			name: "the residency read fails while the inventory answers",
			routes: map[string]capacityRoute{
				"/api/tags": tagsOneModel,
				"/api/ps":   refused(http.StatusInternalServerError, `{"error":"boom"}`),
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ex := llamaTestExecutor(t, "ollama")
			markRunning(t, ex, "ollama", nil)
			ex.client = capacityTransport(t, tc.routes, nil)

			sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
			require.NoError(t, err, "an unreadable surface is an unknown answer, not a failed sweep")
			require.Nil(t, sample.Models, "an unreadable surface stays nil, never the [] that claims serves-nothing")
			require.Empty(t, sample.Models)
			requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
			requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
			requireUnknown(t, "QueueLength", sample.QueueLength)
			requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
		})
	}

	// The inventory read failing first ends the sweep's reads: without the
	// inventory, a ps-only row list would publish an incomplete inventory —
	// an omitted row reads as "this machine does not serve that" — so the
	// residency surface is not consulted at all.
	t.Run("the failed inventory ends the reads", func(t *testing.T) {
		ex := llamaTestExecutor(t, "ollama")
		markRunning(t, ex, "ollama", nil)
		hits := map[string]int{}
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": refused(http.StatusServiceUnavailable, `{"error":"engine starting"}`),
			"/api/ps":   ok(`{"models":[]}`),
		}, hits)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err)
		require.Nil(t, sample.Models)
		require.Equal(t, map[string]int{"/api/tags": 1}, hits, "the reader stops at the unreadable inventory")
	})
}

// A model the engine reports resident but the tags list omits still carries a
// row — the residency is the stronger fact — with Downloaded nil, because the
// tags listing is the only download statement this reader sees.
func TestReadOllamaCapacity_LoadedRowMissingFromTagsStillCounts(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[{"name":"llama3.2:1b","model":"llama3.2:1b","details":{"context_length":4096}}]}`),
		"/api/ps": ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b",` +
			`"expires_at":"2026-12-26T15:27:30.387765-07:00","size_vram":928755219,` +
			`"context_length":32768,"runner":"llamacpp"}]}`),
	}, nil)
	markRunning(t, ex, "ollama", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)

	require.Len(t, sample.Models, 2, "the resident model the tags list omits still carries a row")
	ghost := sample.Models["qwen2.5-coder:0.5b"]
	require.True(t, ghost.Loaded, "the /api/ps row is the residency fact")
	require.Nil(t, ghost.Downloaded, "the tags listing never named it, so download state is unstated — never off disk")
	requireReported(t, "Models[qwen2.5-coder:0.5b].ContextPerSlot (the ps row states it)", ghost.ContextPerSlot, 32768)

	listed := sample.Models["llama3.2:1b"]
	require.False(t, listed.Loaded)
	require.NotNil(t, listed.Downloaded)
	require.True(t, *listed.Downloaded)
	requireReported(t, "Models[llama3.2:1b].ContextPerSlot", listed.ContextPerSlot, 4096)
}

// Per-row hostility on both surfaces: a row that cannot be named (the capture
// spells the name field "name"; a null element decodes to a rowless shape) is
// dropped, and the rows that can be named publish. One malformed row is never
// fatal to the inventory.
func TestReadOllamaCapacity_MalformedRowsAreDroppedNotFatal(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	markRunning(t, ex, "ollama", nil)

	t.Run("an unnamed tags row is dropped, the rest publish", func(t *testing.T) {
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": ok(`{"models":[` +
				`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}},` +
				`{"model":"nameless-but-present","size":123},` + // no "name": unnameable
				`null` +
				`]}`),
			"/api/ps": ok(`{"models":[]}`),
		}, nil)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err, "one malformed row is not a failed sweep")
		require.Len(t, sample.Models, 1, "only the nameable row publishes")
		row := sample.Models["qwen2.5-coder:0.5b"]
		require.NotNil(t, row.Downloaded)
		require.True(t, *row.Downloaded)
		requireReported(t, "Models[qwen2.5-coder:0.5b].ContextPerSlot", row.ContextPerSlot, 32768)
	})

	t.Run("an unnamed ps row is dropped, the inventory stands", func(t *testing.T) {
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}}]}`),
			"/api/ps":   ok(`{"models":[{"model":"ghost","size_vram":1}]}`),
		}, nil)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err)
		require.Len(t, sample.Models, 1, "the unnamed ps row invents no row")
		require.Contains(t, sample.Models, "qwen2.5-coder:0.5b")
	})

	t.Run("a wrong-typed parallel leaves the whole residency surface unknown", func(t *testing.T) {
		// Type errors are the other half of malformed input: the document
		// cannot be decoded row-by-row, so the sweep loses the residency
		// surface entirely — and the doctrine says what is lost stays lost.
		// The reader must publish nothing rather than publish the tags rows
		// without the residency grounding Loaded comes only from (nor guess
		// a type-tolerant read of the one field that disagreed).
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}}]}`),
			"/api/ps":   ok(`{"models":[{"name":"qwen2.5-coder:0.5b","parallel":"two"}]}`),
		}, nil)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err)
		assert.Nil(t, sample.Models, "unknown, not the tags half of a grounded answer")
	})
}

// A name that appears twice — on either surface, which is what a mid-rename
// engine or a hand-educed fixture can state — merges into one row with the
// LAST listing winning each fact, never into two rows and never a merge of
// the two statements. Last-wins is the same resolution the launch-environment
// reader pins for duplicate keys: the later statement is the newer fact.
func TestReadOllamaCapacity_DuplicateNamesMergeLastWinsNotDoubleRows(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	markRunning(t, ex, "ollama", nil)

	t.Run("a name listed twice on the inventory states one row from the later listing", func(t *testing.T) {
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": ok(`{"models":[` +
				`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":8192}},` +
				`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}}` +
				`]}`),
			"/api/ps": ok(`{"models":[]}`),
		}, nil)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err)
		require.Len(t, sample.Models, 1, "the duplicate is the same model, not a second row")
		requireReported(t, "Models[qwen2.5-coder:0.5b].ContextPerSlot (the later listing wins)",
			sample.Models["qwen2.5-coder:0.5b"].ContextPerSlot, 32768)
	})

	t.Run("a resident name listed twice states one row with the later parallel", func(t *testing.T) {
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}}]}`),
			"/api/ps": ok(`{"models":[` +
				`{"name":"qwen2.5-coder:0.5b","context_length":8192,"parallel":2,"runner":"llamacpp"},` +
				`{"name":"qwen2.5-coder:0.5b","context_length":16384,"parallel":3,"runner":"llamacpp"}` +
				`]}`),
		}, nil)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err)
		require.Len(t, sample.Models, 1, "the duplicate stays one model")
		row := sample.Models["qwen2.5-coder:0.5b"]
		requireReported(t, "Models[qwen2.5-coder:0.5b].ContextPerSlot (the later ps row wins)",
			row.ContextPerSlot, 16384)
		requireReported(t, "Models[qwen2.5-coder:0.5b].SlotsShare (the later parallel wins)",
			row.SlotsShare, 3)
	})
}

// The supervised ollama serve's runner children state the engine's effective
// slot count in their argv. When they agree, every loaded row carries that
// figure tagged runner-argv; the one unloaded row keeps slots absent because
// neither rung below reaches it — there is no declared env (no process record)
// and it never appeared in /api/ps, so no llamacpp runner memory gates a
// derivation for it. The enumeration seam is stubbed here so the test drives
// the reader's ladder without touching the process table.
func TestReadOllamaCapacity_LoadedRowsCarryRunnerArgvSlotsAndTag(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return [][]string{
			{runnerProc, "--model", "/blobs/sha256-aaa", "-c", "4096", "-np", "4"},
			{runnerProc, "--model", "/blobs/sha512-bbb", "-c", "4096", "-np", "4"},
		}, true
	}

	ex := llamaTestExecutor(t, "ollama")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}},` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","details":{"context_length":4096}},` +
			`{"name":"gemma:3b","model":"gemma:3b","details":{"context_length":8192}}` +
			`]}`),
		"/api/ps": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","context_length":8192,"runner":"llamacpp"},` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","context_length":4096,"runner":"llamacpp"}` +
			`]}`),
	}, hits)
	markRunning(t, ex, "ollama", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)

	// The slot ladder reads nothing the two captured reads do not already
	// carry: no new HTTP surface, and never a wake-on-read.
	require.Equal(t, map[string]int{"/api/tags": 1, "/api/ps": 1}, hits,
		"the sweep is exactly the inventory and residency reads")

	// Both resident rows carry the agreed figure and its source tag.
	for _, name := range []string{"qwen2.5-coder:0.5b", "llama3.2:1b"} {
		row := sample.Models[name]
		require.True(t, row.Loaded, "%s is resident", name)
		requireReported(t, "Models["+name+"].SlotsShare (the runners agree on 4)", row.SlotsShare, 4)
		require.Equal(t, noderec.SlotsSourceRunnerArgv, row.SlotsSource, "the figure is tagged where it came from")
	}

	// The downloaded-but-cold row keeps slots absent: the runner-argv rung
	// states loaded models only.
	cold := sample.Models["gemma:3b"]
	require.False(t, cold.Loaded, "absent from /api/ps, the model is not resident")
	requireUnknown(t, "Models[gemma:3b].SlotsShare (unloaded rows keep slots absent)", cold.SlotsShare)
	require.Empty(t, cold.SlotsSource, "an unstated row carries no source tag")
}

// Forward-compat rung: if a future Ollama build states the loaded model's
// effective slot count as "parallel" on /api/ps, that stated fact wins for the
// row over the runner argv's figure. Both carry the runner-argv tag (Task 6
// maps both to engine-stated). The runner argv here states 4, so a reader that
// took the argv over the ps row fails.
func TestReadOllamaCapacity_PsStatedParallelBeatsRunnerArgv(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return [][]string{
			{runnerProc, "--model", "/blobs/sha256-aaa", "-np", "4"},
		}, true
	}

	tags := `{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}}]}`

	t.Run("a stated positive parallel beats the runner argv", func(t *testing.T) {
		ex := llamaTestExecutor(t, "ollama")
		hits := map[string]int{}
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": ok(tags),
			"/api/ps":   ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","context_length":8192,"parallel":2,"runner":"llamacpp"}]}`),
		}, hits)
		markRunning(t, ex, "ollama", nil)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err)

		row := sample.Models["qwen2.5-coder:0.5b"]
		require.True(t, row.Loaded)
		requireReported(t, "Models[qwen2.5-coder:0.5b].SlotsShare (the ps-stated parallel beats the runner argv)", row.SlotsShare, 2)
		require.Equal(t, noderec.SlotsSourceRunnerArgv, row.SlotsSource)
		require.Equal(t, map[string]int{"/api/tags": 1, "/api/ps": 1}, hits,
			"the sweep is exactly the inventory and residency reads")
	})

	// The documented fall-through: a ps row stating a non-positive parallel is
	// no statement a model serves anything in — the same doctrine as a stated
	// context — so the row takes the runner argv's figure instead, never zero
	// and never the ps zero.
	t.Run("a non-positive parallel falls through to the runner argv", func(t *testing.T) {
		ex := llamaTestExecutor(t, "ollama")
		hits := map[string]int{}
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/api/tags": ok(tags),
			"/api/ps":   ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","context_length":8192,"parallel":0,"runner":"llamacpp"}]}`),
		}, hits)
		markRunning(t, ex, "ollama", nil)

		sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
		require.NoError(t, err)

		row := sample.Models["qwen2.5-coder:0.5b"]
		require.True(t, row.Loaded)
		requireReported(t, "Models[qwen2.5-coder:0.5b].SlotsShare (the ps zero falls through to the agreeing runner)", row.SlotsShare, 4)
		require.Equal(t, noderec.SlotsSourceRunnerArgv, row.SlotsSource)
		require.Equal(t, map[string]int{"/api/tags": 1, "/api/ps": 1}, hits,
			"the sweep is exactly the inventory and residency reads")
	})
}

// Enumeration failure keeps slots absent: with no supervised process handle (or
// a process-table read that failed), no runner argv is available, so every row
// — loaded or not — keeps SlotsShare nil and no source tag. Absent is never
// zero, and a failed enumeration is never a stated capacity of zero.
func TestReadOllamaCapacity_EnumerationFailureKeepsSlotsAbsent(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return nil, false
	}

	ex := llamaTestExecutor(t, "ollama")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}},` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","details":{"context_length":4096}}` +
			`]}`),
		"/api/ps": ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","context_length":8192,"runner":"llamacpp"}]}`),
	}, hits)
	markRunning(t, ex, "ollama", nil)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)

	// A failed rung never becomes a new HTTP read: the sweep is still exactly
	// the two captured reads.
	require.Equal(t, map[string]int{"/api/tags": 1, "/api/ps": 1}, hits,
		"the sweep is exactly the inventory and residency reads")

	require.Len(t, sample.Models, 2, "the rows still publish; only their slots stay absent")
	for name, row := range sample.Models {
		requireUnknown(t, "Models["+name+"].SlotsShare (enumeration failed)", row.SlotsShare)
		require.Empty(t, row.SlotsSource, "an unstated row carries no source tag")
	}
}

// Rung 2: the operator's declaration. OLLAMA_NUM_PARALLEL in the remembered
// launch environment of PAIR's own launch states a slot figure for every row
// rung 1 left unstated — the loaded rows keep the engine's own runner-argv
// figure (rung 1 outranks the declaration), the downloaded-but-cold row takes
// the declaration tagged launch-env. None of it is an HTTP read: the sweep
// stays the two captured reads.
func TestReadOllamaCapacity_DeclaredEnvStatesUnloadedSlots(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return [][]string{
			{runnerProc, "--model", "/blobs/sha256-aaa", "-c", "4096", "-np", "4"},
			{runnerProc, "--model", "/blobs/sha512-bbb", "-c", "4096", "-np", "4"},
		}, true
	}

	ex := llamaTestExecutor(t, "ollama")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}},` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","details":{"context_length":4096}},` +
			`{"name":"gemma:3b","model":"gemma:3b","details":{"context_length":8192}}` +
			`]}`),
		"/api/ps": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","context_length":8192,"runner":"llamacpp"},` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","context_length":4096,"runner":"llamacpp"}` +
			`]}`),
	}, hits)
	markRunningWithEnv(t, ex, "ollama", []string{"/opt/ollama", "serve"},
		[]string{"PATH=/usr/bin", "OLLAMA_NUM_PARALLEL=3"})

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)
	require.Equal(t, map[string]int{"/api/tags": 1, "/api/ps": 1}, hits,
		"the declaration comes from the process record, never from a new HTTP read")

	// The loaded rows keep the engine's own figure.
	for _, name := range []string{"qwen2.5-coder:0.5b", "llama3.2:1b"} {
		row := sample.Models[name]
		require.True(t, row.Loaded, "%s is resident", name)
		requireReported(t, "Models["+name+"].SlotsShare (the runners' figure outranks the declaration)", row.SlotsShare, 4)
		require.Equal(t, noderec.SlotsSourceRunnerArgv, row.SlotsSource,
			"a stated engine figure keeps its own tag")
	}

	// The cold row takes the declared figure, tagged where it came from.
	cold := sample.Models["gemma:3b"]
	require.False(t, cold.Loaded, "absent from /api/ps, the model is not resident")
	requireReported(t, "Models[gemma:3b].SlotsShare (the operator's declaration)", cold.SlotsShare, 3)
	require.Equal(t, noderec.SlotsSourceLaunchEnv, cold.SlotsSource,
		"the declared figure is tagged launch-env")
}

// Rung 2's falsifier, per the vendor FAQ's own semantics: a recorded
// OLLAMA_NUM_PARALLEL of zero, less, or unparseable is not a declaration the
// engine honors, so it is treated as UNSET and the rows behave exactly like an
// engine launched with no declaration. The one debug line that says so names
// the engine and the key — never the value.
func TestReadOllamaCapacity_DeclaredEnvZeroOrGarbageIsUnset(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return nil, false // rung 1 silent: only the declaration is in play
	}

	cases := []struct {
		name  string
		value string
	}{
		{name: "zero", value: "0"},
		{name: "negative", value: "-2"},
		{name: "unparseable garbage", value: "four"},
	}
	for _, tc := range cases {
		t.Run(tc.name+" behaves exactly like unset", func(t *testing.T) {
			ex := llamaTestExecutor(t, "ollama")
			ex.client = capacityTransport(t, map[string]capacityRoute{
				"/api/tags": ok(`{"models":[` +
					`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}},` +
					`{"name":"gemma:3b","model":"gemma:3b","details":{"context_length":8192}}` +
					`]}`),
				"/api/ps": ok(`{"models":[` +
					`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","context_length":8192,"runner":"llamacpp"}` +
					`]}`),
			}, nil)
			markRunningWithEnv(t, ex, "ollama", []string{"/opt/ollama", "serve"},
				[]string{"OLLAMA_NUM_PARALLEL=" + tc.value})

			captured := &captureDebug{}
			previousLogger := slog.Default()
			slog.SetDefault(slog.New(captured))
			t.Cleanup(func() { slog.SetDefault(previousLogger) })

			sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
			require.NoError(t, err)

			for name, row := range sample.Models {
				requireUnknown(t, "Models["+name+"].SlotsShare (an unusable declaration is no declaration)", row.SlotsShare)
				require.Empty(t, row.SlotsSource, "an unstated row carries no source tag")
			}

			// The unusable value is announced, never published: exactly one
			// debug line, naming the engine and the key, and that line does
			// not carry the value.
			announcements := captured.matching("treated as unset")
			require.Len(t, announcements, 1,
				"exactly one debug line announces the unusable declaration, got: %v", captured.recs)
			require.Contains(t, announcements[0], "engine=ollama",
				"the announcement names the engine")
			require.NotContains(t, announcements[0], tc.value,
				"the announcement never carries the declared value")

			// The garbage case, pinned by the brief: no line anywhere in the
			// buffer carries the value. ("0" is exempt from the whole-buffer
			// scan only because the rung-1 line's own "runners=0" contains
			// it; the announcement scan above already pins the one line this
			// rung could say.)
			if tc.value != "0" {
				for _, rec := range captured.recs {
					require.NotContains(t, rec, tc.value,
						"no log line may carry the declared value, got: %v", captured.recs)
				}
			}
		})
	}
}

// Rung 3: the derived default, and its gates. A model whose LAST STATED runner
// — the kind some earlier readable /api/ps sweep stated, which a later sweep
// that says nothing about the model never retracts — was "llamacpp", and that
// is NOT resident now derives
// slots 1, tagged derived-default — the only non-stated number this reader
// emits. A model that never appeared loaded derives nothing (after a restart
// the cache is empty, and nothing is derived for the same honest reason), a
// model last seen under any other runner — mlx above all — never derives, and
// a resident row never derives: the rung is for unloaded rows, where the
// engine has no present figure to state.
func TestReadOllamaCapacity_DerivedDefaultOnlyForStatedLlamaCppRunner(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return nil, false // rung 1 silent: the runner cache is the only fact in play
	}

	ex := llamaTestExecutor(t, "ollama")
	markRunning(t, ex, "ollama", nil)

	tags := `{"models":[` +
		`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}},` +
		`{"name":"llama3.2:1b","model":"llama3.2:1b","details":{"context_length":4096}},` +
		`{"name":"gemma:3b","model":"gemma:3b","details":{"context_length":8192}}` +
		`]}`

	// The earlier sweep: two of the three models are resident, each stating
	// its runner kind.
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(tags),
		"/api/ps": ok(`{"models":[` +
			`{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","context_length":8192,"runner":"llamacpp"},` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","context_length":4096,"runner":"mlx"}` +
			`]}`),
	}, nil)
	first, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)
	loaded := first.Models["qwen2.5-coder:0.5b"]
	require.True(t, loaded.Loaded, "the first sweep sees the model resident")
	requireUnknown(t, "the resident llamacpp model states nothing itself (rung 1 silent; the derived rung is unloaded-only)", loaded.SlotsShare)
	require.Empty(t, loaded.SlotsSource)

	// The later sweep: nothing is resident anymore.
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(tags),
		"/api/ps":   ok(`{"models":[]}`),
	}, nil)
	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)

	derived := sample.Models["qwen2.5-coder:0.5b"]
	require.False(t, derived.Loaded, "the model is cold again")
	requireReported(t, "Models[qwen2.5-coder:0.5b].SlotsShare (last stated llamacpp, derived default)", derived.SlotsShare, 1)
	require.Equal(t, noderec.SlotsSourceDerivedDefault, derived.SlotsSource,
		"the derived figure carries its falsifiable tag")

	mlx := sample.Models["llama3.2:1b"]
	require.False(t, mlx.Loaded)
	requireUnknown(t, "Models[llama3.2:1b].SlotsShare (last stated mlx: never derived)", mlx.SlotsShare)
	require.Empty(t, mlx.SlotsSource, "a never-derived row carries no source tag")

	never := sample.Models["gemma:3b"]
	require.False(t, never.Loaded)
	requireUnknown(t, "Models[gemma:3b].SlotsShare (never appeared loaded: nothing stated, nothing derived)", never.SlotsShare)
	require.Empty(t, never.SlotsSource, "a never-derived row carries no source tag")
}

// The precedence EDGE between rungs 2 and 3: both can speak for the same
// cold row at once — the operator declared a figure AND the engine last
// stated the model under llamacpp — and the declaration wins, tagged
// launch-env, never the derived 1. The composition matters too: when the
// declaration is unusable (treated as UNSET by rung 2's own semantics), the
// same row falls through to the derived default, tagged derived-default. A
// switch ladder that ordered these two rungs the other way would pass every
// rung-2 and rung-3 test above; only the collision pins the order.
func TestReadOllamaCapacity_DeclaredEnvOutranksDerivedDefault(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return nil, false // rung 1 silent: the declaration and the derived rung are all that is in play
	}

	cases := []struct {
		name       string
		envValue   string
		wantSlots  int
		wantSource string
	}{
		{name: "a valid declaration outranks the derived default", envValue: "3",
			wantSlots: 3, wantSource: noderec.SlotsSourceLaunchEnv},
		{name: "an unusable declaration falls through to the derived default", envValue: "four",
			wantSlots: 1, wantSource: noderec.SlotsSourceDerivedDefault},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ex := llamaTestExecutor(t, "ollama")
			markRunningWithEnv(t, ex, "ollama", []string{"/opt/ollama", "serve"},
				[]string{"OLLAMA_NUM_PARALLEL=" + tc.envValue})
			// The runner memory the derived rung keys off: an earlier
			// readable sweep stated this model under llamacpp while it was
			// resident, so rung 3 would state 1 for it once it is cold.
			ex.recordOllamaRunnerObservations(
				[]ollamaPsRow{{Name: "qwen2.5-coder:0.5b", Runner: ollamaRunnerLlamaCpp}},
				map[string]bool{"qwen2.5-coder:0.5b": true},
			)
			ex.client = capacityTransport(t, map[string]capacityRoute{
				"/api/tags": ok(`{"models":[{"name":"qwen2.5-coder:0.5b","model":"qwen2.5-coder:0.5b","details":{"context_length":32768}}]}`),
				"/api/ps":   ok(`{"models":[]}`),
			}, nil)

			sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
			require.NoError(t, err)

			row := sample.Models["qwen2.5-coder:0.5b"]
			require.False(t, row.Loaded, "the model is cold, so rungs 2 and 3 are both eligible to state it")
			requireReported(t, "Models[qwen2.5-coder:0.5b].SlotsShare", row.SlotsShare, tc.wantSlots)
			require.Equal(t, tc.wantSource, row.SlotsSource,
				"the published figure carries the tag of the rung that won")
		})
	}
}

// The runner cache is pruned to the current /api/tags listing every sweep:
// the tags listing is the row list's only source, so a model the inventory no
// longer lists has no row for its cached runner kind to state slots for. A
// model absent from the listing loses its entry; a listed model keeps the
// kind this sweep stated. The residency row itself survives — pruning the
// memory never prunes the reader's answer.
func TestReadOllamaCapacity_RunnerCachePrunedToListing(t *testing.T) {
	old := supervisedRunnerArgvs
	t.Cleanup(func() { supervisedRunnerArgvs = old })
	supervisedRunnerArgvs = func(_ *Executor, _ string) ([][]string, bool) {
		return nil, false
	}

	ex := llamaTestExecutor(t, "ollama")
	markRunning(t, ex, "ollama", nil)
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/api/tags": ok(`{"models":[{"name":"llama3.2:1b","model":"llama3.2:1b","details":{"context_length":4096}}]}`),
		"/api/ps": ok(`{"models":[` +
			`{"name":"llama3.2:1b","model":"llama3.2:1b","context_length":4096,"runner":"llamacpp"},` +
			`{"name":"ghost-model:latest","model":"ghost-model:latest","context_length":4096,"runner":"llamacpp"}` +
			`]}`),
	}, nil)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", 8123)
	require.NoError(t, err)
	require.Contains(t, sample.Models, "ghost-model:latest",
		"the residency row survives; only the cache is pruned")

	require.Equal(t, "llamacpp", ex.lastStatedOllamaRunner("llama3.2:1b"),
		"the listed model keeps the kind this sweep stated")
	require.Empty(t, ex.lastStatedOllamaRunner("ghost-model:latest"),
		"a model absent from the tags listing loses its cache entry")
}

func TestLaunchEnvIfOurs_NilProcIsFalse(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	markRunning(t, ex, "ollama", nil) // running, but no process handle: no launch record

	value, ok := ex.launchEnvIfOurs("ollama", "OLLAMA_NUM_PARALLEL")
	require.False(t, ok, "a running engine with no process record states no launch environment")
	require.Empty(t, value)

	// The state error is the same no: an engine the Executor does not know.
	value, ok = ex.launchEnvIfOurs("no-such-engine", "OLLAMA_NUM_PARALLEL")
	require.False(t, ok)
	require.Empty(t, value)
}

// The positive round-trip, mirroring launchArgsIfOurs's contract: the value
// comes back raw, exactly as recorded on PAIR's own launch. A duplicate key
// resolves last-wins WITHIN the recorded block — the reader reports PAIR's
// recorded value, whatever the child's libc getenv may honor — and a key the
// launch never set is no statement, never an empty one.
func TestLaunchEnvIfOurs_ReturnsTheRememberedEnvValue(t *testing.T) {
	ex := llamaTestExecutor(t, "ollama")
	markRunningWithEnv(t, ex, "ollama", []string{"/opt/ollama", "serve"},
		[]string{"PATH=/usr/bin", "OLLAMA_NUM_PARALLEL=3", "OLLAMA_HOST=127.0.0.1:11434", "OLLAMA_NUM_PARALLEL=5"})

	value, ok := ex.launchEnvIfOurs("ollama", "OLLAMA_NUM_PARALLEL")
	require.True(t, ok)
	require.Equal(t, "5", value, "a duplicate key resolves last-wins within the recorded block")

	value, ok = ex.launchEnvIfOurs("ollama", "OLLAMA_HOST")
	require.True(t, ok)
	require.Equal(t, "127.0.0.1:11434", value)

	value, ok = ex.launchEnvIfOurs("ollama", "OLLAMA_MAX_LOADED_MODELS")
	require.False(t, ok, "a key the launch never set states nothing")
	require.Empty(t, value)
}

// TestReadEngineCapacity_ReadsTheFakeEngineServingItsRecordedRouterShape drives
// the reader against the fake engine process itself, now rewritten to answer
// in the shapes recorded from b11146. It is the end-to-end proof that reader
// and fake agree with the engine, not merely with each other, and it pins that
// a capacity sweep never asks a sleeping model for slots — that request
// queues in the real child until the model wakes, which would defeat
// --sleep-idle-seconds.
func TestReadEngineCapacity_ReadsTheFakeEngineServingItsRecordedRouterShape(t *testing.T) {
	m := testEngineManifest(fakeEngineBin)
	m.Engine = "llamacpp"
	ex := newTestExecutor(t, m)
	t.Cleanup(func() { _ = ex.Stop("llamacpp") })
	require.NoError(t, ex.Start(context.Background(), "llamacpp"), "start")
	setEngineState(t, ex, "llamacpp", map[string]any{
		"known":   true,
		"metrics": true,
		"models": []map[string]any{
			{"name": llamaQwen, "status": "loaded", "slots": 8, "busy": 2, "n_ctx": 4096, "deferred": 3},
			{"name": llamaDeep, "status": "sleeping", "slots": 8, "busy": 0, "n_ctx": 2048, "deferred": 0},
			{"name": llamaCache, "status": "downloaded", "slots": 0, "busy": 0, "n_ctx": 0, "deferred": 0},
		},
	})
	st := engineStatusPort(t, ex, "llamacpp")

	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", st.Port)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 8)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 2)
	requireReported(t, "QueueLength", sample.QueueLength, 3)
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot) // 4096 vs 2048, no honest engine value
	requireReported(t, "Models[qwen:7b].SlotsShare", sample.Models[llamaQwen].SlotsShare, 8)
	requireReported(t, "Models[qwen:7b].InFlightEngine", sample.Models[llamaQwen].InFlightEngine, 2)
	requireReported(t, "Models[qwen:7b].ContextPerSlot", sample.Models[llamaQwen].ContextPerSlot, 4096)
	// The sleeping model answers from its cached props without being woken,
	// states its allocation, and reports its in-flight count as the zero the
	// sleep itself implies (sleep is reached only while idle).
	requireReported(t, "Models[deepseek:r1].SlotsShare", sample.Models[llamaDeep].SlotsShare, 8)
	requireReported(t, "Models[deepseek:r1].ContextPerSlot", sample.Models[llamaDeep].ContextPerSlot, 2048)
	requireReported(t, "Models[deepseek:r1].InFlightEngine (sleeping is reported idle)", sample.Models[llamaDeep].InFlightEngine, 0)
	// **Inverted here on purpose, per R41.** This line used to read
	// `require.NotContains(t, sample.Models, llamaCache)` with the message "a
	// downloaded-but-never-loaded model has no reported capacity". That was
	// faithful to Task 3's design, in which a row was a slot record and a cold
	// model has no slots — and it is the behavior R41 rules wrong, because once
	// the proxy's owner gate treats a non-empty row list as authoritative, an
	// omitted row is a local 502 for a model this router serves by cold-loading
	// it on request. The row must exist; what it may not do is invent slot facts.
	cold, listed := sample.Models[llamaCache]
	require.True(t, listed, "R41: the router lists this model, so its row must be published")
	require.False(t, cold.Loaded, "a downloaded-but-never-loaded model is not resident")
	require.NotNil(t, cold.Downloaded, "the reader read its status, so it states download state")
	require.True(t, *cold.Downloaded, "the engine says the file is on disk")
	requireUnknown(t, "Models[llama3.2:1b].SlotsShare (no child exists to ask)", cold.SlotsShare)
	requireUnknown(t, "Models[llama3.2:1b].ContextPerSlot (no child exists to ask)", cold.ContextPerSlot)
	requireUnknown(t, "Models[llama3.2:1b].InFlightEngine (no child exists to ask)", cold.InFlightEngine)

	calls := fakeCapacityCalls(t, ex, "llamacpp")
	require.Equal(t, 1, calls["qwen:7b /slots"], "the loaded model's slots are read")
	require.NotContains(t, calls, "deepseek:r1 /slots", "the sleeping model is never asked for slots: that request would queue until it wakes")
	require.Equal(t, 1, calls["deepseek:r1 /props"], "the sleeping model's cached props are read instead")
	// The fake counts every per-model query it receives, refused ones included,
	// so these two are the R41 hard rule measured against a real process: asking a
	// cold model anything child-scoped would show up here even though the fake
	// answers it with the router's refusal.
	require.NotContains(t, calls, "llama3.2:1b /slots", "R41: asking a cold model for slots can start its child")
	require.NotContains(t, calls, "llama3.2:1b /props", "R41: asking a cold model for props can start its child")
	// /metrics is child-scoped on the pinned build like the other two, so the
	// same rule covers it: the fake now counts /metrics hits too, closing the
	// gap where a reader could have woken a cold model through the only
	// untracked child surface.
	require.NotContains(t, calls, "llama3.2:1b /metrics", "R41: asking a cold model for metrics can start its child")
}

// TestReadEngineCapacity_ReadsTheFakeEngineServingItsLMStudioCapacityShape
// drives the LM Studio reader against the fake engine process itself, the
// same end-to-end proof the llama.cpp reader has: reader and fake must agree
// over real HTTP and the real readEngineCapacity dispatch, not merely with
// each other through a route table. The fake's DEFAULT /api/v1/models
// handler renders the LIVE-CAPTURED shape (key, type, max_context_length,
// and loaded_instances entries with the engine kind and its config) from
// its model registry — see testdata/fakeengine/main.go — so the test pins
// that the capture's spellings survive the trip and the reader decodes
// slots from the single instance's config and context from the instance
// first, then the row's static ceiling.
func TestReadEngineCapacity_ReadsTheFakeEngineServingItsLMStudioCapacityShape(t *testing.T) {
	m := testEngineManifest(fakeEngineBin)
	m.Engine = "lmstudio"
	ex := newTestExecutor(t, m)
	t.Cleanup(func() { _ = ex.Stop("lmstudio") })
	require.NoError(t, ex.Start(context.Background(), "lmstudio"), "start")
	// Widen the registry to two models and keep one resident, so the default
	// rendering holds a loaded row and an unloaded row.
	paintFakeModelRegistry(t, ex, "lmstudio", []string{"gemma-3-4b"}, []string{"llama3.2:1b"})
	st := engineStatusPort(t, ex, "lmstudio")

	// The fake's answer, verbatim: the captured shape and nothing the
	// capture never stated — no queue field anywhere.
	code, body := getFromFake(t, ex, "lmstudio", "/api/v1/models")
	require.Equal(t, http.StatusOK, code, "GET /api/v1/models")
	require.Contains(t, body, `"key"`, "the captured shape names rows by key: %s", body)
	require.Contains(t, body, `"loaded_instances"`, "the captured shape states residency by loaded_instances: %s", body)
	require.Contains(t, body, `"max_context_length"`, "the captured rows state the static ceiling: %s", body)
	require.Contains(t, body, `"mlx-llm"`, "the captured instances state the engine kind: %s", body)
	require.NotContains(t, body, "queue", "the real build states no queue field: %s", body)

	sample, err := ex.readEngineCapacity(context.Background(), "lmstudio", st.Port)
	require.NoError(t, err)
	require.Len(t, sample.Models, 2, "every registered model carries a row")
	warm := sample.Models["llama3.2:1b"]
	require.True(t, warm.Loaded, "the resident model's loaded_instances is nonempty")
	require.Nil(t, warm.Downloaded, "the reader never sees a download state")
	requireReported(t, "Models[llama3.2:1b].SlotsShare (the single instance's config.parallel)", warm.SlotsShare, 4)
	requireReported(t, "Models[llama3.2:1b].ContextPerSlot (the instance's config.context_length)", warm.ContextPerSlot, 8192)
	cold := sample.Models["gemma-3-4b"]
	require.False(t, cold.Loaded, "a registered model with no instance is not resident")
	requireReported(t, "Models[gemma-3-4b].ContextPerSlot (the row's static ceiling)", cold.ContextPerSlot, 32768)
	requireUnknown(t, "Models[gemma-3-4b].SlotsShare (no instance states them)", cold.SlotsShare)
	// The captured surface states no process-wide fact, and this reader tags
	// no slot source: LM Studio's only slot source is the engine.
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireUnknown(t, "QueueLength (the real build states no queue field)", sample.QueueLength)
	for name, row := range sample.Models {
		requireUnknown(t, "Models["+name+"].InFlightEngine (no usage surface is read)", row.InFlightEngine)
		require.Empty(t, row.SlotsSource, "this reader states no slot source: LM Studio's only slot source is the engine")
	}
}

// TestReadEngineCapacity_ReadsTheFakeEngineServingItsOllamaCapacityShape
// drives the Ollama reader against the fake engine process itself, the same
// end-to-end proof the llama.cpp and LM Studio readers have: reader and fake
// must agree with the LIVE CAPTURE of Ollama 0.40.25 over real HTTP and the
// real readEngineCapacity dispatch, not merely with each other through a
// route table. The fake's /api/tags and /api/ps handlers render that captured
// shape from their registries (see testdata/fakeengine/main.go), so this test
// pins that the capture's spellings — details-nested static context on tags,
// top-level actual context on ps, no parallel field anywhere — survive the
// trip, and that the reader decodes rows, residency, and context from them.
func TestReadEngineCapacity_ReadsTheFakeEngineServingItsOllamaCapacityShape(t *testing.T) {
	m := testEngineManifest(fakeEngineBin)
	m.Engine = "ollama"
	ex := newTestExecutor(t, m)
	t.Cleanup(func() { _ = ex.Stop("ollama") })
	require.NoError(t, ex.Start(context.Background(), "ollama"), "start")
	// Two models on disk, one resident: the warm row takes its context from
	// the ps overlay, the cold row from the tags static.
	paintFakeModelRegistry(t, ex, "ollama", []string{"qwen2.5-coder:0.5b"}, []string{"qwen2.5-coder:0.5b"})
	st := engineStatusPort(t, ex, "ollama")

	// The fake's answers, verbatim: the captured shape and nothing it never
	// captured — the capture states no parallel field, and the fake must not
	// invent one for a slot reader to trip over.
	code, body := getFromFake(t, ex, "ollama", "/api/tags")
	require.Equal(t, http.StatusOK, code, "GET /api/tags")
	require.Contains(t, body, `"details"`, "the captured tags shape nests facts under details: %s", body)
	require.Contains(t, body, `"context_length"`, "the captured tags shape states the static context: %s", body)
	require.Contains(t, body, `"capabilities"`, "the captured tags shape carries capabilities: %s", body)
	require.NotContains(t, body, "parallel", "the capture states no parallel field: %s", body)
	code, body = getFromFake(t, ex, "ollama", "/api/ps")
	require.Equal(t, http.StatusOK, code, "GET /api/ps")
	require.Contains(t, body, `"size_vram"`, "the captured ps shape states size_vram: %s", body)
	require.Contains(t, body, `"context_length"`, "the captured ps shape states the actual context top-level: %s", body)
	require.Contains(t, body, `"runner"`, "the captured ps shape states the runner: %s", body)
	require.NotContains(t, body, "parallel", "the capture states no parallel field: %s", body)

	sample, err := ex.readEngineCapacity(context.Background(), "ollama", st.Port)
	require.NoError(t, err)
	require.Len(t, sample.Models, 2, "every registry model carries a row")
	warm := sample.Models["qwen2.5-coder:0.5b"]
	require.True(t, warm.Loaded, "the resident model is listed by /api/ps")
	require.NotNil(t, warm.Downloaded)
	require.True(t, *warm.Downloaded)
	requireReported(t, "Models[qwen2.5-coder:0.5b].ContextPerSlot", warm.ContextPerSlot, 32768)
	cold := sample.Models["llama3.2:1b"]
	require.False(t, cold.Loaded, "a registered model the engine does not list as resident is not")
	require.NotNil(t, cold.Downloaded)
	require.True(t, *cold.Downloaded)
	requireReported(t, "Models[llama3.2:1b].ContextPerSlot", cold.ContextPerSlot, 32768)
	for name, row := range sample.Models {
		requireUnknown(t, "Models["+name+"].SlotsShare (the capture states no parallel)", row.SlotsShare)
		requireUnknown(t, "Models["+name+"].InFlightEngine (no usage surface is read)", row.InFlightEngine)
		require.Empty(t, row.SlotsSource, "this reader states no slot source yet")
	}
	// The captured surfaces state no process-wide fact either.
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireUnknown(t, "ContextPool", sample.ContextPool)
	requireUnknown(t, "ContextPerSlot", sample.ContextPerSlot)
}

func TestReadEngineCapacity_TreatsAMissingMetricsEndpointAsNoOpinion(t *testing.T) {
	// Confirmed against the process rather than a fixture: the fake answers
	// the recorded refusal while metrics are off, exactly as a llama.cpp
	// started without --metrics does.
	m := testEngineManifest(fakeEngineBin)
	m.Engine = "llamacpp"
	ex := newTestExecutor(t, m)
	t.Cleanup(func() { _ = ex.Stop("llamacpp") })
	require.NoError(t, ex.Start(context.Background(), "llamacpp"), "start")
	setEngineState(t, ex, "llamacpp", map[string]any{
		"known":   true,
		"metrics": false,
		"models":  []map[string]any{{"name": llamaQwen, "status": "loaded", "slots": 4, "busy": 1, "n_ctx": 2048, "deferred": 9}},
	})
	st := engineStatusPort(t, ex, "llamacpp")

	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", st.Port)
	require.NoError(t, err)
	requireUnknown(t, "QueueLength", sample.QueueLength)
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 4)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 1)
}

// TestLlamaCppLaunchArgs_IncludeTheMetricsFlagPAIRCannotAskTheUserToRemove
// pins the accepted trade for the deferred-request depth: --metrics is part
// of the assembled launch of every PAIR-started llama.cpp (and inherited by
// every model child, since the router seeds each child's preset from the
// router's own argv — server-models.cpp:585,726), it is fixed so the operator
// cannot remove it, and it is invisible in the editable launch text so the
// launch box does not display a flag they cannot remove.
func TestLlamaCppLaunchArgs_IncludeTheMetricsFlagPAIRCannotAskTheUserToRemove(t *testing.T) {
	reg := loadWithOverrides(t, t.TempDir())
	manifest, ok := reg.Get("llamacpp")
	require.True(t, ok, "missing bundled llama.cpp manifest")
	platform, ok := manifest.HostPlatform()
	require.True(t, ok, "llama.cpp must support the host platform")
	require.NotNil(t, platform.Runtime.EditableLaunch)
	require.Equal(t, []string{"--sleep-idle-seconds", "300", "--metrics"}, platform.Runtime.EditableLaunch.FixedArgs,
		"--metrics must be fixed so the operator cannot remove the surface the queue length is read from")

	vars := map[string]string{"host": "127.0.0.1", "port": "12345", "install_dir": "/test path", "models_dir": "/test models"}
	bin, err := resolvePlaceholders(platform.Runtime.Bin, vars)
	require.NoError(t, err)
	launch, err := resolveProcessLaunch(platform.Runtime, bin, vars, false)
	require.NoError(t, err)
	require.Contains(t, launch.Args, "--metrics", "assembled args of a managed llama.cpp must carry --metrics: %v", launch.Args)

	// The operator-visible editable text is the assembled args minus the
	// fixed prefix: --metrics must not appear there, while the editable
	// facts must.
	text, err := launch.argumentText(platform.Runtime.EditableLaunch)
	require.NoError(t, err)
	require.NotContains(t, text, "--metrics", "the editable launch box must not show a flag the operator cannot remove: %s", text)
	require.NotContains(t, text, "--sleep-idle-seconds", "idle policy stays hidden as before: %s", text)
	require.Contains(t, text, "--host 127.0.0.1", "editable facts stay visible: %s", text)
}

// ---------------------------------------------------------------------------
// Amendment 1(i): bounded capacity reads with row-granular staleness.
// ---------------------------------------------------------------------------

// TestLlamaCppSweep_HungModelRowAgesWithoutPoisoningSiblings is amendment
// 1(i)'s pairing test: one model's /slots read parks past every bound under
// test while a sibling answers, and the sweep must age that one row and go
// on. The hung model's row keeps its last successfully observed in-flight
// count with the age of that observation — never reset, never restamped by
// the failed read — the busy sum, which the hung model undercounts, stays
// unknown, and every healthy row and engine fact still updates.
func TestLlamaCppSweep_HungModelRowAgesWithoutPoisoningSiblings(t *testing.T) {
	m := testEngineManifest(fakeEngineBin)
	m.Engine = "llamacpp"
	ex := newTestExecutor(t, m)
	t.Cleanup(func() { _ = ex.Stop("llamacpp") })
	require.NoError(t, ex.Start(context.Background(), "llamacpp"), "start fake llama.cpp")
	setEngineState(t, ex, "llamacpp", map[string]any{
		"known":   true,
		"metrics": true,
		"models": []map[string]any{
			{"name": llamaQwen, "status": "loaded", "slots": 8, "busy": 2, "n_ctx": 4096, "deferred": 3},
			{"name": llamaDeep, "status": "loaded", "slots": 8, "busy": 0, "n_ctx": 2048, "deferred": 1},
		},
	})
	st := engineStatusPort(t, ex, "llamacpp")

	// Sweep one: both children answer. This seeds the bookkeeping the hung
	// sweep ages from.
	first, err := ex.readEngineCapacity(context.Background(), "llamacpp", st.Port)
	require.NoError(t, err)
	requireReported(t, "SlotsInUse (healthy sweep)", first.SlotsInUse, 2)
	requireReported(t, "Models[qwen:7b].InFlightEngine (healthy sweep)", first.Models[llamaQwen].InFlightEngine, 2)

	// The hung model's /slots answer now parks for 5 s — past every bound
	// under test — and the sibling's occupancy moves, so its freshness is
	// observable rather than assumed.
	setEngineState(t, ex, "llamacpp", map[string]any{
		"known":   true,
		"metrics": true,
		"models": []map[string]any{
			{"name": llamaQwen, "status": "loaded", "slots": 8, "busy": 5, "slots_delay_ms": 5000, "n_ctx": 4096, "deferred": 3},
			{"name": llamaDeep, "status": "loaded", "slots": 8, "busy": 1, "n_ctx": 2048, "deferred": 1},
		},
	})

	began := time.Now()
	second, err := ex.readEngineCapacity(context.Background(), "llamacpp", st.Port)
	elapsed := time.Since(began)
	require.NoError(t, err, "a hung model read is an unknown answer, not a failed sweep")
	require.Less(t, elapsed, capacityReadTimeout+time.Second,
		"the hung read must be cut at the per-read bound, not run out to the fake's 5 s delay")

	// The hung model's row ages: the in-flight count is the last
	// successfully observed one, kept as it was.
	requireReported(t, "Models[qwen:7b].InFlightEngine (kept from the last successful read)", second.Models[llamaQwen].InFlightEngine, 2)
	// The row still exists: a row is the ownership claim, and a hung read is
	// not an unload.
	require.True(t, second.Models[llamaQwen].Loaded, "the hung model is still resident as far as the inventory says")
	// Its slot facts are what the hung read left them: unknown, never guessed.
	requireUnknown(t, "Models[qwen:7b].SlotsShare (the hung read stated no rows)", second.Models[llamaQwen].SlotsShare)
	requireUnknown(t, "Models[qwen:7b].ContextPerSlot (the hung read stated no rows)", second.Models[llamaQwen].ContextPerSlot)
	// The sibling stays fresh: its new occupancy is on the row.
	requireReported(t, "Models[deepseek:r1].InFlightEngine (sibling fresh)", second.Models[llamaDeep].InFlightEngine, 1)
	// The busy sum with a hung model is an undercount — unknown beats wrong.
	requireUnknown(t, "SlotsInUse (a busy-row sum with a hung model is an undercount)", second.SlotsInUse)
	// The queue sum follows its own sources: every model's /metrics answered,
	// so it stands.
	requireReported(t, "QueueLength (the queue's own sources all answered)", second.QueueLength, 4)
	// The ceiling stands on the children that answered.
	requireReported(t, "SlotsTotal (stated by the answering child)", second.SlotsTotal, 8)
}

// deadlineCaptureTransport records the context deadline each capacity read
// left with, so a test can see the bound every read actually carried. Only
// the four capacity surfaces are recorded, whatever else the shared client
// carries.
type deadlineCaptureTransport struct {
	mu    sync.Mutex
	reads []capturedDeadline
}

// capturedDeadline is one capacity read as it left: which surface, and the
// deadline its context carried (hasBound false when the read inherited the
// caller's context unmodified).
type capturedDeadline struct {
	path      string
	hasBound  bool
	remaining time.Duration
}

func (c *deadlineCaptureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if path := req.URL.Path; path == "/models" || path == "/slots" || path == "/props" || path == "/metrics" {
		key := path
		if q := req.URL.RawQuery; q != "" {
			key += "?" + q
		}
		rec := capturedDeadline{path: key}
		if deadline, ok := req.Context().Deadline(); ok {
			rec.hasBound = true
			rec.remaining = time.Until(deadline)
		}
		c.mu.Lock()
		c.reads = append(c.reads, rec)
		c.mu.Unlock()
	}
	return http.DefaultTransport.RoundTrip(req)
}

// TestLlamaCppSweep_AllReadsBoundedIndividually pins the shape of the bound
// itself: every per-model proxied read carries its own ~2 s deadline — not
// the sweep's 4 s budget, and not one deadline shared across the sweep. The
// first model's /slots read is deliberately slowed by 500 ms (still under
// the bound): a sweep-wide or per-model bound would hand every later read
// less than 2 s, while a per-read bound hands each one a fresh full 2 s.
func TestLlamaCppSweep_AllReadsBoundedIndividually(t *testing.T) {
	m := testEngineManifest(fakeEngineBin)
	m.Engine = "llamacpp"
	// The health probe is disabled because this test swaps ex.client after
	// Start, and the probe loop reads it on every tick — a concurrent
	// swap of a field a goroutine reads is a data race whatever the test
	// means to do. The capacity reads are the only client users here.
	platform := m.Platforms[runtime.GOOS+"/"+runtime.GOARCH]
	platform.Runtime.Health = nil
	m.Platforms[runtime.GOOS+"/"+runtime.GOARCH] = platform
	ex := newTestExecutor(t, m)
	t.Cleanup(func() { _ = ex.Stop("llamacpp") })
	require.NoError(t, ex.Start(context.Background(), "llamacpp"), "start fake llama.cpp")
	setEngineState(t, ex, "llamacpp", map[string]any{
		"known":   true,
		"metrics": true,
		"models": []map[string]any{
			{"name": llamaQwen, "status": "loaded", "slots": 8, "busy": 1, "slots_delay_ms": 500, "n_ctx": 4096, "deferred": 0},
			{"name": llamaDeep, "status": "sleeping", "slots": 8, "busy": 0, "n_ctx": 2048, "deferred": 0},
		},
	})
	st := engineStatusPort(t, ex, "llamacpp")

	capture := &deadlineCaptureTransport{}
	ex.client = &http.Client{Transport: capture}
	sample, err := ex.readEngineCapacity(context.Background(), "llamacpp", st.Port)
	require.NoError(t, err)
	requireReported(t, "SlotsInUse (the sweep completed)", sample.SlotsInUse, 1)

	// The sweep's reads are exactly the inventory plus each resident model's
	// surfaces — once each: a retry would be a second wake attempt and must
	// not exist.
	paths := make([]string, 0, len(capture.reads))
	for _, rec := range capture.reads {
		paths = append(paths, rec.path)
	}
	require.ElementsMatch(t, []string{
		"/models",
		"/slots" + q(llamaQwen),
		"/metrics" + q(llamaQwen),
		"/props" + q(llamaDeep),
		"/metrics" + q(llamaDeep),
	}, paths, "the sweep is the inventory read plus each resident model's surfaces, once each")

	for _, rec := range capture.reads {
		if rec.path == "/models" {
			// The router's own inventory is not a proxied per-model read: it
			// keeps the sweep's context and is bounded only by the sweep
			// deadline — the stage-1 contract pinned by
			// TestLlamaCppSweep_ConnectionDownStillPublishesNothing.
			require.False(t, rec.hasBound, "the inventory read must not carry a per-read bound")
			continue
		}
		require.True(t, rec.hasBound, "per-model read %s carried no deadline", rec.path)
		require.Greater(t, rec.remaining, capacityReadTimeout-200*time.Millisecond,
			"per-model read %s carried %v of its %v bound: a shared or sweep-wide deadline lets later reads inherit the time the earlier ones spent", rec.path, rec.remaining, capacityReadTimeout)
		require.LessOrEqual(t, rec.remaining, capacityReadTimeout+100*time.Millisecond,
			"per-model read %s carried %v: the bound under test is %v, not the whole sweep budget", rec.path, rec.remaining, capacityReadTimeout)
	}
}

// TestLlamaCppSweep_ConnectionDownStillPublishesNothing is the stage-1 pin
// against the per-read bound: a connection-level failure — the router's own
// inventory surface stops answering — still fails the whole sweep, publishes
// nothing, and leaves the previous sample in the cache. The per-read bound
// belongs to the per-model proxied reads; the connection-level surface keeps
// the sweep deadline, and a sweep that published nothing still counts as
// missed.
func TestLlamaCppSweep_ConnectionDownStillPublishesNothing(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ex.capacityPollInterval = 50 * time.Millisecond

	setCapacityCeiling(t, h, 8)
	go h.ex.watchCapacity(ctx)
	waitForCapacity(t, "the seed sweep", func() bool { return capacityCeiling(h) != nil })
	require.Equal(t, 8, *capacityCeiling(h), "the seed sweep published the ceiling")

	// The router's inventory read stops answering: the request only returns
	// when its context dies, which is the sweep deadline's job to do.
	h.gate.gateOn("/models", true)
	blockedAt := time.Now()

	time.Sleep(1500 * time.Millisecond)
	got := capacityCeiling(h)
	require.NotNil(t, got, "a mid-flight sweep must not empty the cache")
	require.Equal(t, 8, *got, "the previous sample survives while the sweep is hung")

	waitForCapacity(t, "the hung inventory read to be released by the sweep deadline", func() bool {
		_, done := h.gate.abortAt()
		return done
	})
	abortedAt, _ := h.gate.abortAt()
	require.GreaterOrEqual(t, abortedAt.Sub(blockedAt), capacitySweepTimeout-250*time.Millisecond,
		"the connection-level read is bounded by the sweep deadline, not the per-read bound")
	waitForCapacity(t, "the missed sweep to be counted", func() bool {
		return h.ex.capacitySweepStreak.Load() >= 1
	})
	got = capacityCeiling(h)
	require.NotNil(t, got, "a failed sweep must not empty the cache")
	require.Equal(t, 8, *got, "a failed sweep publishes nothing; the cache keeps the previous sample")
}

func TestEngineCapacity_ReadsAnAdoptedEngineLikeAnyOther(t *testing.T) {
	// Adoption is no longer a reason to withhold the read: what an engine
	// reports is decided by what its reader can read. An adopted, running
	// llama.cpp with an answering surface must publish a stated pool.
	ex := llamaTestExecutor(t, "llamacpp")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/models":                 ok(modelsDoc(llamaQwen)),
		"/slots" + q(llamaQwen):   ok(slotsJSON(8, 2, 4096)),
		"/metrics" + q(llamaQwen): ok(metricsText(2, 1)),
	}, nil)
	markRunning(t, ex, "llamacpp", nil)
	st, err := ex.state("llamacpp")
	require.NoError(t, err)
	st.mu.Lock()
	st.adopted = true
	st.mu.Unlock()

	samples, err := ex.engineCapacity(context.Background())
	require.NoError(t, err)
	requireReported(t, "SlotsTotal", samples["llamacpp"].SlotsTotal, 8)
}

// capacityTransportAuth is capacityTransport with the Authorization header
// of every request recorded per path (the empty string when absent), so a
// test can prove which reads carried a credential and which did not. The
// identity-probe header is asserted on every request, authenticated or not.
func capacityTransportAuth(t *testing.T, routes map[string]capacityRoute, hits map[string]int, auth map[string][]string) *http.Client {
	t.Helper()
	return &http.Client{Transport: healthProbeTransport(func(req *http.Request) (*http.Response, error) {
		require.Equal(t, http.MethodGet, req.Method, "capacity reads are GETs")
		require.Equal(t, "1", req.Header.Get(engineIdentityProbeHeader), "capacity read %s lost the identity-probe header", req.URL)
		key := req.URL.Path
		if hits != nil {
			hits[key]++
		}
		if auth != nil {
			auth[key] = append(auth[key], req.Header.Get("Authorization"))
		}
		route, found := routes[key]
		if !found {
			route = refused(http.StatusNotFound, `{"error":{"code":404,"message":"not found","type":"invalid_request"}}`)
		}
		return &http.Response{StatusCode: route.status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(route.body))}, nil
	})}
}

// capacityTransportGuarded simulates a key-gated engine the way a
// GUI-started Strata answers: a path whose keyFor entry is non-empty is 401
// — with the observed Strata body — unless the request carries exactly
// "Authorization: Bearer <key>". A path with an empty keyFor is open. Paths
// answer the same way to every request, so tests never depend on ordering.
func capacityTransportGuarded(t *testing.T, keyFor func(path string) string, bodies map[string]string, hits map[string]int, auth map[string][]string) *http.Client {
	t.Helper()
	return &http.Client{Transport: healthProbeTransport(func(req *http.Request) (*http.Response, error) {
		require.Equal(t, http.MethodGet, req.Method, "capacity reads are GETs")
		require.Equal(t, "1", req.Header.Get(engineIdentityProbeHeader), "capacity read %s lost the identity-probe header", req.URL)
		key := req.URL.Path
		if hits != nil {
			hits[key]++
		}
		if auth != nil {
			auth[key] = append(auth[key], req.Header.Get("Authorization"))
		}
		status := http.StatusOK
		body, served := bodies[key]
		if !served {
			status = http.StatusNotFound
			body = `{"error":{"code":404,"message":"not found","type":"invalid_request"}}`
		}
		if want := keyFor(key); want != "" && req.Header.Get("Authorization") != "Bearer "+want {
			status = http.StatusUnauthorized
			body = `{"error": {"type": "authentication_error", "message": "missing or wrong API key"}}`
		}
		return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}, nil
	})}
}

func TestFetchEngine_ReportsUnauthorizedAsADetectableStatus(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/slots": refused(http.StatusUnauthorized, `{"error": {"type": "authentication_error", "message": "missing or wrong API key"}}`),
	}, nil)

	_, err := ex.fetchEngine(context.Background(), 8123, "/slots")
	var st *engineHTTPStatusError
	require.ErrorAs(t, err, &st)
	assert.Equal(t, http.StatusUnauthorized, st.code, "a refusal a reader could act on must be recognizable as a status, not just a string")
	assert.Equal(t, "GET /slots: HTTP 401", err.Error(), "the error text stays byte-identical to the untyped one it replaced")
}

func TestFetchEngineAuth_SendsTheBearerOnlyWhenGivenOne(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	auth := map[string][]string{}
	ex.client = capacityTransportAuth(t, map[string]capacityRoute{"/slots": ok(`[]`)}, nil, auth)

	for _, bearer := range []string{"", "k1", "k2"} {
		_, err := ex.fetchEngineAuth(context.Background(), 8123, "/slots", bearer)
		require.NoError(t, err)
	}
	assert.Equal(t, []string{"", "Bearer k1", "Bearer k2"}, auth["/slots"],
		"a credential rides only when one is given; an empty bearer never sets the header")
}

// A 3xx only tests the refusal policy if it actually offers the redirect:
// a bodyless 302 never reaches CheckRedirect, so without a Location route
// this test would pass even with the override deleted. The target route is
// served, so any client that followed would turn this into a success.
func TestFetchEngineAuth_KeepsRefusingRedirectsForAuthenticatedReads(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/slots":     {status: http.StatusFound, location: "/elsewhere"},
		"/elsewhere": ok(`[]`),
	}, hits)

	_, err := ex.fetchEngineAuth(context.Background(), 8123, "/slots", "k1")
	var st *engineHTTPStatusError
	require.ErrorAs(t, err, &st)
	assert.Equal(t, http.StatusFound, st.code, "the redirect itself is the answer: a bearer never rides a redirect to another engine")
	assert.Equal(t, 1, hits["/slots"], "one request, answered with the redirect")
	assert.NotContains(t, hits, "/elsewhere", "the redirect was never followed — following it would carry the bearer to another engine")
}
