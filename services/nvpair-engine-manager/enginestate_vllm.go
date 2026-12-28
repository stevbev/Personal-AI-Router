// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// vLLM capacity reading.
//
// The honest asymmetry against llama.cpp: vLLM has no slot table, so the
// ceiling and the usage come from different sources with different authority.
// The usage is the engine's own — the /metrics gauges vLLM always serves.
// The ceiling is PAIR's own claim: it is only ever known from the
// --max-num-seqs PAIR wrote into the launch itself (planMaxNumSeqs,
// launchauto.go), and only while st.proc != nil proves the argv is PAIR's
// record of a command PAIR ran. For llama.cpp both figures are the engine's;
// for vLLM one of them is ours, and that is what SlotsTotal means here.
//
// The rows follow from that split: vLLM serves one model per process, so
// the GET /v1/models inventory names the row, the row's allocation is the
// same launch-derived ceiling, its per-slot context is --max-model-len from
// the same argv, and its in-flight count is the running gauge. Models is
// allocated only when the inventory answers with at least one nameable id:
// an unreadable, empty or nameless inventory leaves it nil — never the
// empty list that would claim "serves nothing" — while the counters, which
// do not depend on the inventory, survive.
//
// vllm:kv_cache_usage_perc is read as the rows' KVCachePct — the gauge is a
// fraction where 1 means 100 percent (the live V1 capture's own HELP text),
// stated as whole percents. The pre-V1 spelling (vllm:gpu_cache_usage_perc) is
// deliberately NOT read: PAIR runs V1, and one canonical path beats a
// fallback. The figure carries nothing for ranking (resolution 4.3's KV
// carriage): it exists for consumers that show engine state, and a percentage
// that summed labelled series like a count would be a figure no worker stated.

package main

import (
	"bytes"
	"context"
	"log/slog"
	"math"
	"strconv"
	"strings"
	"time"
)

// The recorded vLLM gauge names. num_requests_running becomes the in-use
// count and num_requests_waiting the queue — the same two facts llama.cpp
// expresses as busy rows and deferred, read from the only surface vLLM has.
// kv_cache_usage_perc is the observed V1 spelling of the KV-cache gauge; the
// pre-V1 gpu_cache_usage_perc is not read (file comment).
const (
	vllmMetricRequestsRunning = "vllm:num_requests_running"
	vllmMetricRequestsWaiting = "vllm:num_requests_waiting"
	vllmMetricKVCacheUsage    = "vllm:kv_cache_usage_perc"
)

// vllmModelsDoc is the served-model inventory, to the extent this reader
// trusts it: the OpenAI-shape list whose data rows carry the id a request
// uses (a --served-model-name alias when one is set). PAIR launches one
// model per process, so the list normally holds exactly one row; every
// listed id still gets a row, because a row is the ownership claim.
type vllmModelsDoc struct {
	Data []struct {
		ID string `json:"id"`
	} `json:"data"`
}

func (e *Executor) readVLLMCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	sample := engineCapacitySample{ObservedAt: time.Now()}

	// The ON fact first: this reader only ever runs for installed, running,
	// non-adopted engines — readEngineCapacity answers the adopted path with
	// an empty sample, and the sweep samples a stopped engine without reading
	// — so PAIR's managed state states ON for every sample this produces. It
	// does not depend on the engine answering, like the ceiling below.
	sample.Enabled = boolPtr(true)

	// The ceiling and the per-slot context first: they do not depend on the
	// engine answering. Both are PAIR's own claim, and only while st.proc !=
	// nil is that claim honest (--max-num-seqs is the process pool; the rows
	// carry it as their allocation, --max-model-len as their per-slot window).
	var modelLen *int
	if args, ok := e.launchArgsIfOurs(engine); ok {
		if value, found := launchFlagValue(args, "--max-num-seqs"); found {
			if maxSeqs, err := strconv.Atoi(value); err == nil {
				sample.SlotsTotal = intPtr(maxSeqs)
			}
		}
		if value, found := launchFlagValue(args, "--max-model-len"); found {
			if parsed, err := strconv.Atoi(value); err == nil {
				modelLen = intPtr(parsed)
			}
		}
	}

	// The inventory: Models stays nil until /v1/models has answered with at
	// least one nameable row, because an empty non-nil map is the claim "the
	// inventory was read and this engine serves nothing", which a failing
	// read — or an empty or nameless list — has no right to make.
	var inventory vllmModelsDoc
	if err := e.readEngineState(ctx, port, "/v1/models", &inventory); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr // the sweep fails and publishes nothing
		}
		slog.Debug("vLLM model inventory unreadable", "engine", engine, "error", err)
	} else {
		rows := map[string]modelCapacity{}
		for _, row := range inventory.Data {
			if row.ID == "" {
				// A nameless row is not a claim anything can route to.
				continue
			}
			// The engine's own surface states the model it serves: the
			// inventory id IS the served model, stamped on the row the id
			// names. One model per process means today the stamp always
			// equals the row's key; the stamp is the row's ownership claim
			// stating itself, and the wire carries it for consumers that
			// must not guess.
			serving := row.ID
			rows[row.ID] = modelCapacity{
				Loaded:         true, // the process is serving it
				SlotsShare:     sample.SlotsTotal,
				ContextPerSlot: modelLen,
				ServingModel:   &serving,
			}
		}
		if len(rows) > 0 {
			sample.Models = rows
		}
	}

	// The usage is the engine's own. An unreadable /metrics leaves the
	// counters — and the rows' in-flight counts — unknown, while the
	// launch-derived ceiling and the rows stand.
	body, err := e.fetchEngine(ctx, port, "/metrics")
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr
		}
		slog.Debug("vLLM capacity surface unreadable", "engine", engine, "error", err)
		return sample, nil
	}
	if value, found := scanGauge(body, vllmMetricRequestsRunning); found {
		running := intPtr(int(value))
		sample.SlotsInUse = running
		// One model per process: the running gauge is the row's count.
		for name, model := range sample.Models {
			model.InFlightEngine = running
			sample.Models[name] = model
		}
	}
	if value, found := scanGauge(body, vllmMetricRequestsWaiting); found {
		sample.QueueLength = intPtr(int(value))
	}
	if pct, found := scanKVCachePct(body); found {
		// One model per process: the KV gauge is the row's figure, stated
		// only when exactly one series answered with a real percentage.
		for name, model := range sample.Models {
			model.KVCachePct = intPtr(pct)
			sample.Models[name] = model
		}
	}
	return sample, nil
}

// scanKVCachePct reads vLLM's KV-cache-usage gauge out of a /metrics body and
// returns it as a whole percent. The gauge is a fraction in [0, 1] where 1
// means 100 percent — the live capture's own HELP text — and exactly one
// series must match: vLLM is one model per process, and a percentage never
// sums the way a count does, so scanGauge's every-series-counts rule would
// invent a figure no single worker stated. No match, more than one match, or
// a sample that is not a fraction in [0, 1] states nothing: found=false,
// which keeps the counter nil rather than zero — the same hostility to
// not-a-percentage figures statedContext states for context lengths. The
// range test is stated positively (value >= 0 && value <= 1) because the
// Prometheus format explicitly allows NaN samples: NaN fails every
// comparison, so the positive form rejects it by construction, while an
// exclusion-form guard (value < 0 || value > 1) states it. A stated 0.0 is
// a fact and reports found=true.
func scanKVCachePct(body []byte) (pct int, found bool) {
	var value float64
	matches := 0
	for line := range bytes.Lines(body) {
		trimmed := strings.TrimSpace(string(line))
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		fields := strings.Fields(trimmed)
		if len(fields) < 2 {
			continue
		}
		metric := fields[0]
		if brace := strings.IndexByte(metric, '{'); brace >= 0 {
			metric = metric[:brace]
		}
		if metric != vllmMetricKVCacheUsage {
			continue
		}
		parsed, err := strconv.ParseFloat(fields[len(fields)-1], 64)
		if err != nil {
			continue
		}
		matches++
		value = parsed
	}
	if matches != 1 || !(value >= 0 && value <= 1) {
		return 0, false
	}
	return int(math.Round(value * 100)), true
}
