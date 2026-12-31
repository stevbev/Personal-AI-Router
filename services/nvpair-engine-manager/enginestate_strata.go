// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The Strata capacity reader. Strata states its capacity on four surfaces
// of the serving process, all keyless when the operator starts it with
// --no-api-key (the spelling PAIR's own manifest fixes):
//
//   - /health answers which model the instance owns and whether it is
//     resident. Strata serves exactly one model per instance; the unloading
//     is real (the model is evicted from RAM/GPU when idle), so residency
//     is a load-bearing fact, not decoration.
//   - /slots answers one object per materialized slot with a busy flag and
//     the slot's configured context. The list is elastic: empty before the
//     pool materializes and after eviction, full while the engine runs the
//     model. An empty list is therefore "no pool right now", never "a pool
//     of zero" — the latter would make a working engine look at capacity to
//     downstream consumers that honor stated ceilings.
//   - /metrics' live block answers the queue depth. It is the garnish
//     fact: a read failure here voids only the queue.
//   - /v1/status answers the engine's own fitted slot ceiling
//     (concurrency.serving), the live in-flight count (activity.in_flight),
//     and the model's context window (context.native). It is keyed like
//     /slots: the same bearer, keyless answers when the engine is unkeyed.
//     A read failure here voids only the stated ceiling, never the sample.
//
// The authority pair is health+slots: either failing fails the whole read,
// because without residency an empty slot list cannot be told from
// "unmaterialized" and without the list no pool fact has grounding.
// /v1/status stands outside the pair, and is asked only of a loaded
// instance: while the model is evicted a stated ceiling describes a pool
// that is not there. The queue stays with /metrics: observed in the fleet,
// the engine's unversioned /status surface (not the /v1/status read above)
// serves stale phase and token fields after an unload, so the queue keeps
// coming from the surface that proves it lives.
//
// Key policy of these surfaces: /health is served keyless by Strata's own
// design, so it is always read without a credential. /slots, /metrics, and
// /v1/status answer keyless for console-started instances (and for any
// instance whose operator chose the keyless sentinel); a GUI-launched
// instance gates them behind a key the GUI generated, and a 401 there
// resolves that key from the instance config once per sweep
// (enginestate_strata_key.go) — the /v1/status read then rides the bearer
// the /slots retry settled. The key is a credential: never logged, never
// wrapped into an error, loopback-only.

package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"time"
)

// strataHealthDoc is the /health shape the reader reads.
type strataHealthDoc struct {
	Model  string `json:"model"`
	Loaded bool   `json:"loaded"`
}

// strataSlotDoc is one /slots entry. n_prompt_tokens is read and ignored:
// it is a live token count, and no record field wants it.
type strataSlotDoc struct {
	NCTX         int  `json:"n_ctx"`
	IsProcessing bool `json:"is_processing"`
}

// strataMetricsDoc is the /metrics slice the reader reads.
type strataMetricsDoc struct {
	Live struct {
		Queued *int `json:"queued"`
	} `json:"live"`
}

// strataStatusDoc is the /v1/status slice the reader reads (#465): the
// engine's own fitted slot ceiling and the live in-flight count. serving
// is a pointer so "engine too old for the surface" (404) and "engine
// states 1" stay distinguishable; a stated ceiling ≤ 0 is treated as
// absent — a running engine cannot state one (its own floor is 1).
// in_flight is a pointer for the same reason at the other end: "engine
// states no activity counter" and "engine states 0" are different facts,
// and only the stated zero may publish.
type strataStatusDoc struct {
	Activity struct {
		InFlight *int `json:"in_flight"`
	} `json:"activity"`
	Concurrency struct {
		Serving *int `json:"serving"`
	} `json:"concurrency"`
	Context struct {
		Native int `json:"native"`
	} `json:"context"`
}

// readStrataCapacity reads one Strata instance's capacity per the design's
// state table: a loaded engine with a materialized pool states ceiling,
// usage, queue, and per-slot context; a loaded engine with an empty pool
// states residency and queue, and publishes the pool counters the engine
// itself states in that window — its ceiling, its in-flight usage when it
// stated one (an unstated counter stays absent, never zero), and the
// window through the engine-stated context — whenever the engine states a
// ceiling, while an engine that states no ceiling keeps the pool counters
// withheld; an evicted model is listed with Loaded false and no capacity
// claims; a refusal or a nameless health answer fails the read so the
// sweep publishes the honest all-unknown sample.
func (e *Executor) readStrataCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	sample := engineCapacitySample{ObservedAt: time.Now()}

	var health strataHealthDoc
	if err := e.readEngineState(ctx, port, "/health", &health); err != nil {
		return sample, fmt.Errorf("strata health: %w", err)
	}
	if health.Model == "" {
		// A Strata instance without a named model is a shape the fleet must
		// never show: an empty-string row would pose an inventory claim the
		// engine did not make, and dropping the row would silently shrink a
		// routing entry. Failing the read lands the all-unknown sample.
		return sample, fmt.Errorf("strata health states no model name")
	}

	var slots []strataSlotDoc
	bearer := ""
	slotsErr := e.readEngineStateAuth(ctx, port, "/slots", bearer, &slots)
	if slotsErr != nil {
		var st *engineHTTPStatusError
		if errors.As(slotsErr, &st) && st.code == http.StatusUnauthorized {
			// A GUI-launched instance gates this surface behind a key it
			// generated. Resolve it once, inside this sweep, and retry once:
			// an engine that still refuses after that is a stranger again,
			// and the read lands the honest all-unknown sample.
			if key, ok := e.strataKeyForPort(ctx, port); ok {
				if retryErr := e.readEngineStateAuth(ctx, port, "/slots", key, &slots); retryErr == nil {
					slotsErr = nil
					bearer = key
					slog.Debug("strata capacity read with instance-config key", "engine", engine, "port", port)
				} else {
					slotsErr = retryErr
				}
			}
		}
	}
	if slotsErr != nil {
		return sample, fmt.Errorf("strata slots: %w", slotsErr)
	}

	// Garnish fact: an absent or unreadable /metrics voids the queue alone.
	var metrics strataMetricsDoc
	if err := e.readEngineStateAuth(ctx, port, "/metrics", bearer, &metrics); err != nil {
		slog.Debug("strata metrics unreadable", "engine", engine, "err", err)
	} else {
		sample.QueueLength = metrics.Live.Queued
	}

	// A stated ceiling is only asked of a loaded instance: while the model
	// is evicted the ceiling describes a pool that is not there, and the
	// residency fact from /health stays the only capacity claim. A read
	// failure of any kind voids the ceiling alone, never the sample.
	var status strataStatusDoc
	statusOK := false
	if health.Loaded {
		if err := e.readEngineStateAuth(ctx, port, "/v1/status", bearer, &status); err != nil {
			slog.Debug("strata status unreadable", "engine", engine, "err", err)
		} else if status.Concurrency.Serving != nil && *status.Concurrency.Serving > 0 {
			statusOK = true
		}
	}

	row := modelCapacity{
		Loaded:       health.Loaded,
		ServingModel: &health.Model,
	}
	busy := 0
	for _, slot := range slots {
		if slot.IsProcessing {
			busy++
		}
	}
	total := len(slots)
	inUse := busy
	// Usage needs a source: a materialized pool (busy is the measured
	// floor) or a stated in-flight counter. An empty pool with no stated
	// activity has no usage fact to make, and zero would be a guess.
	usageStated := len(slots) > 0
	// One model per instance means one slot sizing; the first entry's
	// window is that model's. A future multi-sizing build would need a
	// unanimity rule like llama.cpp's, not this line.
	ctxPerSlot := 0
	if len(slots) > 0 {
		ctxPerSlot = slots[0].NCTX
	}
	if statusOK {
		serving := *status.Concurrency.Serving
		if serving < len(slots) {
			slog.Debug("strata states a smaller pool than materialized",
				"engine", engine, "port", port, "serving", serving, "materialized", len(slots))
		}
		if serving > total {
			total = serving
		}
		if status.Activity.InFlight != nil {
			usageStated = true
			if *status.Activity.InFlight > inUse {
				inUse = *status.Activity.InFlight
			}
		}
		if ctxPerSlot == 0 && status.Context.Native > 0 {
			ctxPerSlot = status.Context.Native
		}
	}
	if total > 0 {
		sample.SlotsTotal = &total
		if ctxPerSlot > 0 {
			row.ContextPerSlot = &ctxPerSlot
		}
	}
	if usageStated {
		sample.SlotsInUse = &inUse
		// The same pointer serves both counters deliberately: for Strata the
		// engine-level and row-level usage figures are one fact — one model
		// per instance — so they share one number, and nothing downstream
		// mutates a sample's pointers, only copies them into fresh wire
		// values.
		row.InFlightEngine = &inUse
	}
	sample.Models = map[string]modelCapacity{health.Model: row}

	slog.Debug("read strata capacity",
		"engine", engine, "port", port,
		"loaded", health.Loaded, "pool", len(slots),
	)
	return sample, nil
}
