// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// LM Studio capacity reading.
//
// LM Studio is managed in command mode (manifests/lmstudio.json runtime
// mode "command"): PAIR starts it through the lms CLI, so st.proc is nil and
// argv is off the table — there is no launch record to corroborate anything
// with. Every fact therefore comes from the engine's own HTTP surface: the
// reader is HTTP-only against GET /api/v1/models on the engine port. That is
// deliberate — a read is kill-safe (there is no child process to wake, no
// queue to park in) and testable against the fake engine's recorded shape.
// The `lms ps --json` CLI exec is deliberately NOT used from the daemon.
//
// The decode is lenient because LM Studio builds differ in what they state.
// A row carries {id, loaded, parallel, queued, contextLength, running}, and
// anything the build omits stays nil — unknown, never zero:
//
//   - SlotsTotal is the engine-level parallel: the value the models that
//     state one agree on. LM Studio's "Max Concurrent Predictions" is a
//     per-model load parameter, so a disagreement between models has no
//     honest single ceiling and the engine figure stays nil (the per-model
//     SlotsShare still stands).
//   - QueueLength is the sum of the queued counts the models state. A build
//     that states none leaves it nil rather than claiming an empty queue.
//   - SlotsInUse deliberately stays nil: no stated surface gives an
//     engine-wide usage figure, and summing per-model running counts would
//     be a derivation this reader has no ruling for. Unknown never
//     constrains, which is the honest answer here.
//
// An older build that answers the list without the capacity fields still
// gets rows — the list is the engine's inventory and a row is the ownership
// claim — carrying Name and Loaded, with every capacity fact nil. An
// unreadable surface leaves Models nil, never the empty list that would
// claim "serves nothing".

package main

import (
	"context"
	"log/slog"
	"time"
)

// lmStudioModelRow is one model's row of GET /api/v1/models, decoded
// leniently: every capacity fact is a pointer, so a build that omits one
// leaves it nil — unknown, never zero. "running" is the model's in-flight
// count where the build states one.
type lmStudioModelRow struct {
	ID            string `json:"id"`
	Loaded        *bool  `json:"loaded"`
	Parallel      *int   `json:"parallel"`
	Queued        *int   `json:"queued"`
	ContextLength *int   `json:"contextLength"`
	Running       *int   `json:"running"`
}

// lmStudioModelsDoc is the answer envelope, leniently across builds: the
// native {"models":[…]} list, or the OpenAI-shaped {"data":[…]} list an
// older build answers. Both decode into the same lenient rows.
type lmStudioModelsDoc struct {
	Models []lmStudioModelRow `json:"models"`
	Data   []lmStudioModelRow `json:"data"`
}

func (e *Executor) readLMStudioCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	// Models starts nil and is allocated only once the list has answered: an
	// empty non-nil map is the claim "the inventory was read and this engine
	// serves nothing", which a failing read has no right to make.
	sample := engineCapacitySample{ObservedAt: time.Now()}

	var doc lmStudioModelsDoc
	if err := e.readEngineState(ctx, port, "/api/v1/models", &doc); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr // the sweep fails and publishes nothing
		}
		slog.Debug("LM Studio capacity surface unreadable", "engine", engine, "error", err)
		return sample, nil // unknown, not empty
	}

	rows := doc.Models
	if rows == nil {
		rows = doc.Data // an older build's OpenAI-shaped list
	}
	sample.Models = map[string]modelCapacity{}

	var parallels []int
	queued, queueReported := 0, false
	for _, row := range rows {
		if row.ID == "" {
			// A nameless row is not a claim anything can route to.
			continue
		}
		entry := modelCapacity{}
		if row.Loaded != nil {
			entry.Loaded = *row.Loaded
		}
		if row.Parallel != nil {
			entry.SlotsShare = row.Parallel
			parallels = append(parallels, *row.Parallel)
		}
		if row.ContextLength != nil {
			entry.ContextPerSlot = row.ContextLength
		}
		if row.Running != nil {
			entry.InFlightEngine = row.Running
		}
		if row.Queued != nil {
			queued += *row.Queued
			queueReported = true
		}
		sample.Models[row.ID] = entry
	}

	// The engine-level ceiling needs unanimity, like llama.cpp's: the models
	// that state a parallel agree on it, or there is no honest single figure.
	sample.SlotsTotal = unanimousValue(parallels)
	if queueReported {
		sample.QueueLength = intPtr(queued)
	}
	// SlotsInUse, ContextPool and the engine-level ContextPerSlot stay nil:
	// the rows carry what the engine stated, and a derivation the brief does
	// not rule on would be PAIR's number, not the engine's.
	return sample, nil
}
