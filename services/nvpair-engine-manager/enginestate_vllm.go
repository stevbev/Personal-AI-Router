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
// vllm:gpu_cache_usage_perc is deliberately not read: VRAM occupancy never
// ranks anything (spec), and a number nothing may use would be dead code.

package main

import (
	"context"
	"log/slog"
	"strconv"
	"time"
)

// The recorded vLLM gauge names. num_requests_running becomes the in-use
// count and num_requests_waiting the queue — the same two facts llama.cpp
// expresses as busy rows and deferred, read from the only surface vLLM has.
const (
	vllmMetricRequestsRunning = "vllm:num_requests_running"
	vllmMetricRequestsWaiting = "vllm:num_requests_waiting"
)

func (e *Executor) readVLLMCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	sample := engineCapacitySample{ObservedAt: time.Now()}

	// The ceiling first: it does not depend on the engine answering.
	if args, ok := e.launchArgsIfOurs(engine); ok {
		if value, found := launchFlagValue(args, "--max-num-seqs"); found {
			if maxSeqs, err := strconv.Atoi(value); err == nil {
				sample.SlotsTotal = intPtr(maxSeqs)
			}
		}
	}

	body, err := e.fetchEngine(ctx, port, "/metrics")
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr
		}
		slog.Debug("vLLM capacity surface unreadable", "engine", engine, "error", err)
		return sample, nil // usage unknown; the launch-derived ceiling stands
	}
	if value, found := scanGauge(body, vllmMetricRequestsRunning); found {
		sample.SlotsInUse = intPtr(int(value))
	}
	if value, found := scanGauge(body, vllmMetricRequestsWaiting); found {
		sample.QueueLength = intPtr(int(value))
	}
	return sample, nil
}
