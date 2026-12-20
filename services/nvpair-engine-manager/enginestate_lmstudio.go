// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// LM Studio capacity reading.
//
// LM Studio is managed in command mode (manifests/lmstudio.json runtime
// mode "command"): PAIR starts it through the lms CLI, so st.proc is nil
// and argv is off the table. Every fact therefore comes from the engine's
// own HTTP surface — GET /api/v1/models on the engine port, and nothing
// else: the `lms ps --json` CLI exec is deliberately not used from the
// daemon (a read is kill-safe; there is no child process to wake).
//
// The decode is exactly the shape this repo records for that endpoint, and
// nothing more. The recording is the repo's own registry knowledge, not an
// independent capture of a real LM Studio build:
//
//   - manifests/lmstudio.json lists the engine's models with
//     {"array":"models","field":"key"} and filters residency with a
//     nonempty models[].loaded_instances row match (MANIFEST.md's
//     loaded_models section records both).
//   - registry.go's ActionResult/ResultMatch and models.go's matchRow hold
//     the same recording: the row name is "key", residency is a nonempty
//     loaded_instances array, and a row whose path is missing or
//     wrong-typed is excluded rather than counted as loaded.
//   - The fake engine's default /api/v1/models handler renders that shape
//     (key, type, loaded_instances) from the repo's model registry — the
//     registry knowledge rendered over HTTP for tests to read.
//
// So a row is {Name: key, Loaded: loaded_instances nonempty} and nothing
// more. The recorded shape states no parallel, no context length, no queue,
// no running count and no row-level loaded flag, and under the HTTP-only
// rule there is no sanctioned source for those facts either; SlotsTotal,
// SlotsShare, ContextPerSlot, QueueLength and InFlightEngine all stay nil.
// Unknown never constrains, and a name+loaded row already satisfies the
// coverage requirement — a row is the ownership claim.
//
// Three-state truth, with the ruling this reader is built to: Models stays
// nil unless the answer is the recorded shape AND carries at least one
// nameable row. {models:null}, an empty list, and rows without a key all
// leave Models nil — the empty non-nil map is the wire's "inventory read,
// this engine serves nothing", and a response the reader cannot decode
// into names has no right to make that claim. A real LM Studio names rows
// by key; a reader that looked for some other field would publish every
// real engine as serving nothing, permanently.

package main

import (
	"context"
	"encoding/json"
	"log/slog"
	"time"
)

// lmStudioModelRow is one model's row of GET /api/v1/models in the shape
// this repo records (file comment): the name is "key" and the residency
// fact is the loaded_instances array. The array is kept raw so one row's
// missing or wrong-typed value cannot fail the whole inventory —
// matchRow's per-row doctrine applies.
type lmStudioModelRow struct {
	Key             string          `json:"key"`
	LoadedInstances json.RawMessage `json:"loaded_instances"`
}

// lmStudioModelsDoc is the recorded envelope: a top-level "models" array.
// Any other answer is unknown, not a partial fact.
type lmStudioModelsDoc struct {
	Models []lmStudioModelRow `json:"models"`
}

func (e *Executor) readLMStudioCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	// Models starts nil and is allocated only once at least one row is
	// nameable (below): an empty non-nil map is the claim "the inventory was
	// read and this engine serves nothing", which a shapeless, empty or
	// keyless answer has no right to make.
	sample := engineCapacitySample{ObservedAt: time.Now()}

	var doc lmStudioModelsDoc
	if err := e.readEngineState(ctx, port, "/api/v1/models", &doc); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr // the sweep fails and publishes nothing
		}
		slog.Debug("LM Studio capacity surface unreadable", "engine", engine, "error", err)
		return sample, nil // unknown, not empty
	}

	rows := map[string]modelCapacity{}
	for _, listed := range doc.Models {
		if listed.Key == "" {
			// A row without a key cannot be named, so nothing can route to it.
			continue
		}
		rows[listed.Key] = modelCapacity{Loaded: lmStudioRowLoaded(listed.LoadedInstances)}
	}
	if len(rows) == 0 {
		return sample, nil // nil Models: never the serves-nothing list
	}
	sample.Models = rows
	// Every other fact stays nil: the recorded shape states none (file
	// comment), and a figure the engine did not state would be PAIR's
	// number, not the engine's.
	return sample, nil
}

// lmStudioRowLoaded reports residency the way the manifest's row filter
// reads it: a nonempty loaded_instances array. A missing or wrong-typed
// value is not residency — matchRow's doctrine excludes the row from
// "loaded" rather than guessing.
func lmStudioRowLoaded(instances json.RawMessage) bool {
	var arr []json.RawMessage
	if err := json.Unmarshal(instances, &arr); err != nil {
		return false
	}
	return len(arr) > 0
}
