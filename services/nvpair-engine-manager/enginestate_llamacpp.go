// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// llama.cpp capacity reading for the pinned build b11146.
//
// PAIR starts llama-server without a model, and a llama-server with no model
// is a ROUTER (server.cpp:138-141): it owns the port, serves one child
// process per loaded model, and proxies the per-model surfaces. The shapes
// this decoder reads were recorded from that tag's source:
//
//   - GET /models (router): {"data":[{"id",...,"status":{"value",...}}]}
//     (server-models.cpp:2037-2110). status.value spellings: "loading",
//     "loaded", "sleeping", "downloaded", "downloading", "unloaded"
//     (server-models.h:52-62). Only loaded and sleeping children answer.
//     Every listed model still gets a capacity row (R41): the six known
//     statuses are read as residency plus on-disk, and only loaded and
//     sleeping ones are queried further — a cold row is filled from this
//     document alone, because any child-scoped query can start the child.
//   - GET /slots?model=<name> (proxied to the child, server.cpp:237): a BARE
//     ARRAY of rows (server-task.cpp:1513-1515), each at minimum
//     {"id","n_ctx","speculative","is_processing"} (server-context.cpp:
//     686-694). len(rows) is that model's slot pool; is_processing is the
//     engine's own non-idle test, state != SLOT_STATE_IDLE
//     (server-context.cpp:466-468) — R14 is already the engine's rule, and
//     no string spelling exists to get wrong. Rows name no model: the
//     per-model fan-out query is the attribution.
//   - GET /props?model=<name>: the child's {"total_slots",
//     "default_generation_settings":{"n_ctx"}} plus facts
//     (server-context.cpp:4599-4644). A sleeping model still passes the
//     router's is_running() gate (server-models.h:94-96; "child is
//     sleeping but still running", server-models.cpp:1460), and props is
//     built from meta and params alone — "do NOT use ctx_server here,
//     otherwise it's not possible to use this during sleep"
//     (server-context.cpp:4599-4643) — answered from cached_props
//     (server-context.cpp:4804-4814). GET /metrics likewise branches on
//     queue_tasks.is_sleeping() and renders cached_metrics without
//     enqueueing a task (server-context.cpp:4674-4689). GET /slots does
//     neither: its task queues until the child wakes
//     (server-context.cpp:4729-4769) — which is why a sleeping model is
//     read through props and metrics only and never woken for a capacity
//     read.
//   - GET /metrics?model=<name>: Prometheus text with the "llamacpp:"
//     prefix; "llamacpp:requests_deferred" is the deferred count
//     (server-task.cpp:1568-1603). Per R13 this decoder reads nothing else
//     from it: the ceiling and the in-use count are /slots row counts.
//
// No surface of this build reports a process-wide context pool or a
// kv_unified flag, so engine-level ContextPool is always nil for llama.cpp
// and the context fact is the per-slot figure, reported per model.

package main

import (
	"context"
	"log/slog"
	"net/url"
	"slices"
	"strconv"
	"time"
)

// llamaMetricRequestsDeferred is the recorded gauge for the deferred count.
const llamaMetricRequestsDeferred = "llamacpp:requests_deferred"

// capacityReadTimeout bounds one proxied per-model capacity read — /slots,
// /props or /metrics carrying a model parameter — inside a llama.cpp sweep
// (ruling R44; amendment 1(i)). The bound is per read, not per sweep:
// capacitySweepTimeout (loadedwatch.go) still backs the whole sweep, but a
// single hung read must not run the sweep out to its deadline and poison the
// siblings' rows — and /slots is the read that queues in the child until the
// model wakes (server-context.cpp:4729-4769), which is exactly the read that
// must not park a sweep. The router's own /models is not a proxied read and
// keeps the sweep's context: a connection-level failure still fails the whole
// sweep and publishes nothing (the stage-1 contract).
const capacityReadTimeout = 2 * time.Second

// llamaModelStatuses are the status.value spellings the pinned build emits
// (server-models.h:52-62). Anything outside the set is a model the reader
// cannot classify — a version bump renaming "loaded", say: its row is skipped
// AND the engine-wide usage sums are withheld, because an unclassifiable
// model is neither proven running nor proven idle.
var llamaModelStatuses = []string{"loading", "loaded", "sleeping", "downloaded", "downloading", "unloaded"}

// llamaRouterModelsDoc is the router's GET /models answer, to the extent this
// reader trusts it: one id and one status spelling per row.
type llamaRouterModelsDoc struct {
	Data []struct {
		ID     string `json:"id"`
		Status struct {
			Value string `json:"value"`
		} `json:"status"`
	} `json:"data"`
}

// llamaSlotRow is one row of the child's bare /slots array. Unknown task keys
// on occupied rows are deliberately not modeled.
type llamaSlotRow struct {
	ID           int  `json:"id"`
	Nctx         int  `json:"n_ctx"`
	IsProcessing bool `json:"is_processing"`
}

// llamaChildProps is the child's /props, to the extent this reader trusts it.
type llamaChildProps struct {
	TotalSlots                int `json:"total_slots"`
	DefaultGenerationSettings struct {
		Nctx int `json:"n_ctx"`
	} `json:"default_generation_settings"`
}

func (e *Executor) readLlamaCppCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	// Models starts nil and is allocated only once /models has answered: an
	// empty non-nil map is the claim "the inventory was read and this engine
	// serves nothing", which a failing read has no right to make. Publishing []
	// on a transport blip would make a real owner of a model look like it serves
	// nothing to anything gating on that record.
	sample := engineCapacitySample{ObservedAt: time.Now()}

	var models llamaRouterModelsDoc
	if err := e.readEngineState(ctx, port, "/models", &models); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr // the sweep fails and publishes nothing
		}
		slog.Debug("llama.cpp capacity surface unreadable", "engine", engine, "error", err)
		// An engine that answers nothing reports nothing — and "nothing" here is
		// the unread state (nil Models), not an empty inventory.
		return sample, nil
	}
	sample.Models = map[string]modelCapacity{}

	var pools, slotContexts []int
	running, inUseReported, deferredReported := 0, 0, 0
	unrecognized := false
	inUse, deferred := 0, 0.0
	for _, row := range models.Data {
		sleeping := row.Status.Value == "sleeping"
		resident := row.Status.Value == "loaded" || sleeping
		if !resident {
			if !slices.Contains(llamaModelStatuses, row.Status.Value) {
				// The engine's vocabulary moved under us. Name the spelling
				// once so a bump reads as "engine reports nothing I
				// understand", and mark the sweep: a model we cannot
				// classify must never be silently reclassified as not
				// running, or a saturated engine would publish itself idle.
				// An unclassifiable model also gets no row at all: unlike the
				// six recorded statuses below, nothing about it is read, so
				// there is nothing to state (R41 lists what the engine
				// states, not what we guess).
				slog.Debug("llama.cpp model status unrecognized",
					"engine", engine, "model", row.ID, "status_value", row.Status.Value)
				unrecognized = true
				continue
			}
			// R41: the engine lists this model and has no child for it. It still
			// gets a row, because downstream a row IS the ownership claim, and a
			// model that is on disk is served by this engine — llama.cpp loads a
			// requested model on demand, which is the whole point of its managed
			// cache mode and of --sleep-idle-seconds evicting a child. The row
			// carries exactly the two facts this one document states: not
			// resident, and whether the file is on disk. "downloading" is the one
			// listed status that is honestly not yet on disk.
			//
			// Nothing else may be asked of it. /slots, /props and /metrics are all
			// child-scoped proxies, and a query through the router can START the
			// child; this sweep runs on a timer, so waking a model to fill in its
			// row would leave every downloaded model permanently resident. The nil
			// counters are therefore not a gap to close — they are the model not
			// having been woken, which is the better answer.
			sample.Models[row.ID] = modelCapacity{
				Downloaded: boolPtr(row.Status.Value != "downloading"),
			}
			continue
		}
		running++
		query := "?" + url.Values{"model": []string{row.ID}}.Encode()
		var entry modelCapacity
		entry.Loaded = true
		// A resident model is trivially on disk; stated rather than left nil so
		// every row of this reader answers the same question.
		entry.Downloaded = boolPtr(true)

		if sleeping {
			// Cached props: the allocation without waking the model. Sleep
			// is reached only through idleness (that is what
			// --sleep-idle-seconds does), so the engine's own report implies
			// zero in flight.
			var props llamaChildProps
			readCtx, cancel := context.WithTimeout(ctx, capacityReadTimeout)
			err := e.readEngineState(readCtx, port, "/props"+query, &props)
			boundErr := readCtx.Err() // the bound's own verdict, read before cancel overwrites it
			cancel()
			switch {
			case err == nil:
				entry.SlotsShare = intPtr(props.TotalSlots)
				entry.ContextPerSlot = intPtr(props.DefaultGenerationSettings.Nctx)
				entry.InFlightEngine = intPtr(0)
				e.noteCapacityInFlight(engine, row.ID, 0)
				pools = append(pools, props.TotalSlots)
				slotContexts = append(slotContexts, props.DefaultGenerationSettings.Nctx)
				inUseReported++
			case ctx.Err() != nil:
				return sample, ctx.Err() // the sweep itself died; it publishes nothing
			case boundErr != nil:
				// Amendment 1(i): this model's read timed out on its own bound
				// while the sweep lives on. The row keeps its last observed
				// in-flight count with the age of that observation — never
				// reset or restamped by the failed read — and the engine-wide
				// sums stay incomplete without it.
				kept, age := e.retainedCapacityInFlight(engine, row.ID)
				entry.InFlightEngine = kept
				slog.Debug("llama.cpp model props read timed out; the row ages with its last observed in-flight count",
					"engine", engine, "model", row.ID, "timeout", capacityReadTimeout, "in_flight_age", age)
			default:
				// The engine answered with a transport-level failure: the row
				// states what the inventory said and every slot fact stays
				// nil, as it always has.
			}
		} else {
			var rows []llamaSlotRow
			readCtx, cancel := context.WithTimeout(ctx, capacityReadTimeout)
			err := e.readEngineState(readCtx, port, "/slots"+query, &rows)
			boundErr := readCtx.Err() // the bound's own verdict, read before cancel overwrites it
			cancel()
			switch {
			case err == nil:
				busy := 0
				for _, r := range rows {
					if r.IsProcessing {
						busy++
					}
				}
				entry.SlotsShare = intPtr(len(rows))
				entry.InFlightEngine = intPtr(busy)
				if len(rows) > 0 {
					// Every slot of a child is sized alike; the row carries
					// that per-slot context.
					entry.ContextPerSlot = intPtr(rows[0].Nctx)
					slotContexts = append(slotContexts, rows[0].Nctx)
				}
				e.noteCapacityInFlight(engine, row.ID, busy)
				pools = append(pools, len(rows))
				inUse += busy
				inUseReported++
			case ctx.Err() != nil:
				return sample, ctx.Err() // the sweep itself died; it publishes nothing
			case boundErr != nil:
				// Amendment 1(i): the model's slots read timed out on its own
				// bound — the read that queues in the child until the model
				// wakes is exactly the one that must not run the sweep out.
				// The row keeps its last observed in-flight count with the age
				// of that observation (never reset or restamped by the failed
				// read), its slot facts stay unknown, and the busy sum — which
				// this model undercounts — stays unreported.
				kept, age := e.retainedCapacityInFlight(engine, row.ID)
				entry.InFlightEngine = kept
				slog.Debug("llama.cpp model slots read timed out; the row ages with its last observed in-flight count",
					"engine", engine, "model", row.ID, "timeout", capacityReadTimeout, "in_flight_age", age)
			default:
				// The engine answered with a transport-level failure: the row
				// states what the inventory said and every slot fact stays
				// nil, as it always has.
			}
		}

		// The deferred count is the one fact /metrics contributes (R13).
		// A sleeping child answers it without being woken: get_metrics
		// branches on queue_tasks.is_sleeping() and renders cached_metrics
		// with no task enqueued (server-context.cpp:4674-4689). The read
		// carries the same per-read bound as the model's other surfaces; a
		// /metrics cut short by it leaves the queue sum incomplete exactly as
		// any failed metrics read does, and changes nothing else on the row.
		metricsCtx, cancelMetrics := context.WithTimeout(ctx, capacityReadTimeout)
		body, metricsErr := e.fetchEngine(metricsCtx, port, "/metrics"+query)
		metricsBoundErr := metricsCtx.Err() // the bound's own verdict, read before cancel overwrites it
		cancelMetrics()
		if metricsErr == nil {
			if value, ok := scanGauge(body, llamaMetricRequestsDeferred); ok {
				deferred += value
				deferredReported++
			}
		} else if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr // the sweep itself died; it publishes nothing
		} else if metricsBoundErr != nil {
			slog.Debug("llama.cpp model metrics read timed out; the queue sum stays incomplete",
				"engine", engine, "model", row.ID, "timeout", capacityReadTimeout)
		}
		sample.Models[row.ID] = entry
	}

	// Engine-level facts need unanimity. Children that disagree have no
	// honest single ceiling, and a sum would be a merge done in the dark.
	// Unrecognized statuses need no extra guard on this pair: SlotsTotal and
	// ContextPerSlot are per-model config facts stated by the models that
	// spoke — never a sum — so an unclassifiable row only reports less, it
	// cannot hide usage behind a smaller number. Usage sums are the ones
	// that must see the whole model set.
	sample.SlotsTotal = unanimousValue(pools)
	if len(pools) > 1 && sample.SlotsTotal == nil {
		slog.Debug("llama.cpp slot ceilings disagree across models", "engine", engine, "slots_total_pools", pools)
	}
	// Engine-wide usage is all-or-nothing over the WHOLE model set: zero
	// running models (empty list, or statuses the reader could not classify)
	// would sum nothing at all, and an unrecognized status among running
	// ones — or a model whose own read timed out on capacityReadTimeout —
	// would omit that model's rows: either way publishing "0 in use" or a
	// partial sum on an engine that may be saturated. A busy-row sum with a
	// hung model is an undercount, and unknown beats wrong. QueueLength
	// follows the identical rule; the symmetry is the point.
	if running > 0 && !unrecognized && inUseReported == running {
		sample.SlotsInUse = intPtr(inUse)
	}
	if running > 0 && !unrecognized && deferredReported == running {
		sample.QueueLength = intPtr(int(deferred))
	}
	sample.ContextPerSlot = unanimousValue(slotContexts)
	// ContextPool deliberately stays nil: no b11146 surface reports a
	// process-wide context pool (see the recording in this file's header),
	// and a per-slot figure multiplied up into a pool would be our number,
	// not the engine's.

	// Corroboration only. The remembered argv answers --parallel when the
	// process is PAIR's; whatever it says goes to SlotsTotalArgs and one
	// debug line names both figures. Nothing downstream reads it.
	if args, ok := e.launchArgsIfOurs(engine); ok {
		if value, found := launchFlagValue(args, "--parallel"); found {
			if fromArgs, err := strconv.Atoi(value); err == nil {
				sample.SlotsTotalArgs = intPtr(fromArgs)
				var reported any = "not reported"
				if sample.SlotsTotal != nil {
					reported = *sample.SlotsTotal
				}
				slog.Debug("llama.cpp slot ceiling read from engine and launch args",
					"engine", engine, "slots_total", reported, "slots_total_args", fromArgs)
			}
		}
	}
	return sample, nil
}

// unanimousValue is the engine-level value of a per-model fact: nil unless at
// least one model reported it and every reported value agrees.
func unanimousValue(values []int) *int {
	if len(values) == 0 {
		return nil
	}
	for _, v := range values {
		if v != values[0] {
			return nil
		}
	}
	return intPtr(values[0])
}
