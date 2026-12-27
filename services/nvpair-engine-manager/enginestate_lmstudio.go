// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// LM Studio capacity reading.
//
// LM Studio is managed in command mode (manifests/lmstudio.json runtime
// mode "command"): PAIR starts it through the lms CLI, so st.proc is nil
// and argv is off the table. Every fact therefore comes from the engine's
// own HTTP surface — GET /api/v1/models on the engine port, and nothing
// else: the `lms ps --json` CLI exec is deliberately not used from the
// daemon (a read is kill-safe; there is no child process to wake), and
// nothing here wakes an engine.
//
// The decode is pinned to the LIVE CAPTURE of the real build on the hub
// (2026-12-25, recorded in the stage-2 ledger), which supersedes the
// recorded-shape reasoning this reader started from: the repo's recording
// of the endpoint stated only key and loaded_instances, and the capture
// proved the recording thinner than reality. The captured rows carry:
//
//   - {key, type, max_context_length, loaded_instances}: the name is
//     "key", the residency fact is a nonempty loaded_instances array (the
//     manifest's row filter reads it the same way), and max_context_length
//     is the row's STATIC context ceiling (32768 in the capture).
//   - Each loaded_instances entry is {engine, config}: the engine kind
//     that loaded the model ("mlx-llm" in the capture), and the config it
//     loaded it with — config.context_length (8192 observed) and
//     config.parallel (4 observed) on the running MLX model.
//   - NO QUEUE FIELD ANYWHERE. The real build states no queue field;
//     unknown never constrains, so QueueLength stays unknown and the
//     decode must not invent or default a queue figure (R64).
//
// So a row publishes: Loaded from the array's nonemptiness; SlotsShare
// only under R64's single-instance rule — exactly one loaded entry, and
// that entry decodes stating a positive config.parallel (entries decode
// whole: one wrong-typed field drops that entry's facts, not just the
// field), else slots stay absent and engine facts are never summed across
// instances; ContextPerSlot from the first instance
// that states a config.context_length, else the row's static
// max_context_length, else nil. A wrong-typed or missing figure is that
// FACT's absence — never a zero and never a failed row: the row still
// publishes, under the same per-row hostility doctrine this reader has
// always held.
//
// No slot-source tag is needed: LM Studio's only slot source is the
// engine's own statement, so there is no ladder to label, and the
// provenance the availability endpoint needs (mlx versus another engine
// kind) is derived from the engine kind at that layer. SlotsSource stays
// empty; only the Ollama ladder writes tags.
//
// Three-state truth, unchanged from the reader's first shape: Models stays
// nil unless the answer is the captured envelope AND carries at least one
// nameable row. {models:null}, an empty list, and rows without a key all
// leave Models nil — the empty non-nil map is the wire's "inventory read,
// this engine serves nothing", and a response the reader cannot decode
// into names has no right to make that claim. Engine-level counters stay
// nil too: the captured surface states no process-wide fact, and a figure
// the engine did not state would be PAIR's number, not the engine's.

package main

import (
	"context"
	"encoding/json"
	"log/slog"
	"time"
)

// lmStudioModelRow is one model's row of GET /api/v1/models in the live-
// captured shape (file comment): the name is "key", residency is the
// loaded_instances array, and max_context_length is the row's static
// context ceiling. Both fact fields are kept raw so one row's missing or
// wrong-typed value cannot fail the whole inventory — the per-row doctrine
// applies to every field.
type lmStudioModelRow struct {
	Key              string          `json:"key"`
	LoadedInstances  json.RawMessage `json:"loaded_instances"`
	MaxContextLength json.RawMessage `json:"max_context_length"`
}

// lmStudioLoadedInstance is one entry of a loaded row's loaded_instances:
// the engine kind that loaded the model and the config it loaded it with.
// A wrong-typed entry drops its facts, never the row (file comment).
type lmStudioLoadedInstance struct {
	Engine string                 `json:"engine"`
	Config lmStudioInstanceConfig `json:"config"`
}

// lmStudioInstanceConfig is the config a loaded instance states. The
// pointers keep an absent figure unstated, never zero; a wrong-typed figure
// fails the entry's decode and stays absent with it.
type lmStudioInstanceConfig struct {
	ContextLength *int `json:"context_length"`
	Parallel      *int `json:"parallel"`
}

// lmStudioModelsDoc is the captured envelope: a top-level "models" array.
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
		rows[listed.Key] = lmStudioRowCapacity(listed)
	}
	if len(rows) == 0 {
		return sample, nil // nil Models: never the serves-nothing list
	}
	sample.Models = rows
	// Every engine-level counter stays nil: the captured surface states no
	// process-wide fact (file comment), and a figure the engine did not
	// state would be PAIR's number, not the engine's.
	return sample, nil
}

// lmStudioRowCapacity decodes one row into its published facts: residency
// from the array's nonemptiness; slots only under R64's single-instance
// rule; context from the first instance that states a config.context_length,
// else the row's static max_context_length. Every figure the row does not
// state stays nil — absent is never zero, and a dropped fact never drops
// the row.
func lmStudioRowCapacity(listed lmStudioModelRow) modelCapacity {
	instances := lmStudioRawInstances(listed.LoadedInstances)
	row := modelCapacity{Loaded: len(instances) > 0}
	// R64's context rule: scan the instances in order and use the first one
	// that states a positive config.context_length — the positive-only rule
	// is statedContext's, defined in enginestate_ollama.go (same package,
	// cross-file). A wrong-typed entry states nothing and the scan moves on;
	// none stating one leaves the fact nil here for the row's static ceiling
	// to answer below.
	for _, raw := range instances {
		var instance lmStudioLoadedInstance
		if err := json.Unmarshal(raw, &instance); err != nil {
			continue
		}
		if stated := statedContext(instance.Config.ContextLength); stated != nil {
			row.ContextPerSlot = stated
			break
		}
	}
	// R64's slot rule: slots only when exactly one instance is loaded and
	// states them — never a sum across instances.
	if len(instances) == 1 {
		var only lmStudioLoadedInstance
		if err := json.Unmarshal(instances[0], &only); err == nil && only.Config.Parallel != nil && *only.Config.Parallel > 0 {
			row.SlotsShare = intPtr(*only.Config.Parallel)
		}
	}
	if row.ContextPerSlot == nil {
		row.ContextPerSlot = lmStudioStatedInt(listed.MaxContextLength)
	}
	return row
}

// lmStudioRawInstances decodes a row's loaded_instances into raw elements.
// The array's nonemptiness is the residency fact the manifest's row filter
// reads: a missing or wrong-typed array is not residency at all. Each
// element stays raw so one wrong-typed entry drops only that entry's
// facts, never the row.
func lmStudioRawInstances(raw json.RawMessage) []json.RawMessage {
	var arr []json.RawMessage
	if err := json.Unmarshal(raw, &arr); err != nil {
		return nil
	}
	return arr
}

// lmStudioStatedInt decodes a raw JSON figure the way statedContext reads a
// decoded one: absent, wrong-typed, zero, or less is not a statement, and
// the fact stays unknown rather than a zero.
func lmStudioStatedInt(raw json.RawMessage) *int {
	var v *int
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil
	}
	return statedContext(v)
}
