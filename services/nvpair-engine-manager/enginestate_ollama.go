// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Ollama capacity reading.
//
// Every fact comes from the engine's own HTTP surface, and the two reads are
// the whole reader: GET /api/tags (the inventory) and GET /api/ps (the
// residency overlay). Nothing here wakes an engine — no /api/generate, no
// load, no CLI exec — because the sweep runs every 5 s against engines real
// users are inference on, and both endpoints are pure metadata reads of the
// engine's own state.
//
// The decode is pinned to the LIVE CAPTURE of Ollama 0.40.25 on the
// PAIR-managed engine (2026-12-26, the hub; the capture is the normative
// truth — the LM Studio lesson: recorded shapes lie):
//
//   - /api/tags answers {"models":[...]}: every row is a model whose file is
//     on disk, named by "name" (the capture also carries "model" duplicating
//     it, and the manifest's list_models action reads "name" too, so "name"
//     is the one canonical spelling), and the model's STATIC context nests
//     under details.context_length — it is not a row field.
//   - /api/ps answers {"models":[...]}: every row is a RESIDENT model, and
//     the row states its actual context as a top-level context_length — the
//     row's own details object carries none, the capture's asymmetry with the
//     tags row — plus size_vram and the runner.
//
// So a tags row is Downloaded *true with the static context where stated, a
// ps row marks residency and stamps the actual context over the static, and a
// ps model the tags list omits still carries its row — residency is the
// stronger fact — with Downloaded nil, because the tags listing is the only
// download statement this reader sees.
//
// Three-state truth, the LM Studio doctrine: Models stays nil unless at least
// one row is nameable, and a row's Loaded comes ONLY from /api/ps. The reader
// therefore fails as a pair: a failure of either surface leaves Models nil —
// a tags failure would publish a partial inventory the row list has no right
// to be (an omitted row reads as "this machine does not serve that"), and a
// ps failure would publish rows whose residency fact no engine stated. The
// nil state is the safe one: consumers read nil as "inventory not read" and
// fall back, never as "serves nothing". A row that cannot be named is dropped
// and the rest publish; a context stated as zero or less is not a context a
// model serves anything in and stays unknown. A canceled context is the one
// error this reader returns: the sweep must not publish a timed-out "nothing
// anywhere".
//
// The slot ladder, and what stays nil. A loaded row's SlotsShare comes from
// the engine's own statement of it: a `parallel` figure stated on the /api/ps
// row wins for that row (forward-compatibility — the live 0.40.25 capture
// states none), else the supervised `ollama serve`'s runner children agree on
// one figure for every loaded row (their argv carries `-np N`, the Ollama.app
// bundle's llama-server, observed live). Both statements are the engine's own,
// both carry the runner-argv tag, and a short of full agreement — an unflagged
// runner, a disagreement, a failed enumeration — leaves slots absent rather
// than zero. The declared-env and derived-default rungs apply to unloaded
// models and are Task 4's. InFlightEngine and every engine-level counter stay
// nil: the capture states none of them, and inventing any would be PAIR's
// number, not the engine's.

package main

import (
	"context"
	"log/slog"
	"time"

	"nvpair-shared/noderec"
)

// ollamaTagsDoc is the live-captured envelope of GET /api/tags: one row per
// model whose file is on disk.
type ollamaTagsDoc struct {
	Models []ollamaTagsRow `json:"models"`
}

type ollamaTagsRow struct {
	Name    string            `json:"name"`
	Details ollamaTagsDetails `json:"details"`
}

// ollamaTagsDetails holds the static context the capture nests under the
// row's details. The pointer keeps an absent figure unstated, never zero.
type ollamaTagsDetails struct {
	ContextLength *int `json:"context_length"`
}

// ollamaPsDoc is the live-captured envelope of GET /api/ps: one row per
// RESIDENT model, the actual context stated at the row's top level.
type ollamaPsDoc struct {
	Models []ollamaPsRow `json:"models"`
}

type ollamaPsRow struct {
	Name          string `json:"name"`
	ContextLength *int   `json:"context_length"`
	// Parallel is the forward-compatibility rung: a future Ollama build may
	// state the loaded model's effective slot count here. The live 0.40.25
	// capture states no such field on either surface (file comment), so it is
	// nil on this build's surfaces and the runner-argv rung decides instead.
	Parallel *int `json:"parallel"`
}

// statedContext returns a context figure for publication, or nil when the
// engine stated none it could serve: an absent figure is unknown, and a
// figure of zero or less is not a context a model serves anything in —
// publishing it would put a number where unknown belongs and let an
// exclusion-shaped value masquerade as a stated fact.
func statedContext(v *int) *int {
	if v == nil || *v <= 0 {
		return nil
	}
	return v
}

func (e *Executor) readOllamaCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	// Models starts nil and is allocated only once at least one row is
	// nameable (below): an empty non-nil map is the claim "the inventory was
	// read and this engine serves nothing", which an unreadable or unnameable
	// answer has no right to make.
	sample := engineCapacitySample{ObservedAt: time.Now()}

	// The inventory first: its failure ends the reads, because the residency
	// surface alone cannot ground a complete row list — a ps-only row would
	// omit every downloaded-but-cold model the tags list would have named.
	var tags ollamaTagsDoc
	if err := e.readEngineState(ctx, port, "/api/tags", &tags); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr // the sweep fails and publishes nothing
		}
		slog.Debug("Ollama inventory unreadable", "engine", engine, "error", err)
		return sample, nil // unknown, not empty
	}

	rows := map[string]modelCapacity{}
	for _, listed := range tags.Models {
		if listed.Name == "" {
			// A row that cannot be named is dropped; the rest publish.
			continue
		}
		rows[listed.Name] = modelCapacity{
			Downloaded:     boolPtr(true), // the engine lists the file as on disk
			ContextPerSlot: statedContext(listed.Details.ContextLength),
		}
	}

	// The residency overlay: every /api/ps row is a resident model, and its
	// context_length is the actual context, over the tags row's static one.
	// Its failure also nils the answer: a row's Loaded comes only from here,
	// and publishing rows this sweep could not ground residency for would be
	// exactly the ungrounded-fact claim this reader exists to avoid.
	var ps ollamaPsDoc
	if err := e.readEngineState(ctx, port, "/api/ps", &ps); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return sample, ctxErr // the sweep fails and publishes nothing
		}
		slog.Debug("Ollama residency surface unreadable", "engine", engine, "error", err)
		return sample, nil // unknown, not empty
	}
	// Forward-compat rung 4: a future build may state the loaded model's
	// effective slot count on the ps row as "parallel". Remember it per row
	// (positive only — a stated zero is not a count a model serves anything
	// in, the same doctrine as a context); it wins over the runner argv below.
	psSlots := map[string]*int{}
	for _, loaded := range ps.Models {
		if loaded.Name == "" {
			continue // the same per-row hostility on this surface
		}
		// The zero value when tags never listed the model: Downloaded stays
		// nil — only the tags listing states download — and the rest of the
		// row is what this surface stated.
		row := rows[loaded.Name]
		row.Loaded = true
		if stated := statedContext(loaded.ContextLength); stated != nil {
			row.ContextPerSlot = stated
		}
		if loaded.Parallel != nil && *loaded.Parallel > 0 {
			psSlots[loaded.Name] = loaded.Parallel
		}
		rows[loaded.Name] = row
	}

	if len(rows) == 0 {
		return sample, nil // nil Models: never the serves-nothing list
	}

	// Rung 1: the supervised engine's runner children state the effective slot
	// count in their argv. Enumerate once per sweep — process-table work, never
	// an engine HTTP read — and decode the count they agree on. The seam
	// defaults to the real enumeration; the application tests stub it so they
	// never touch the process table.
	runnerArgvs, _ := supervisedRunnerArgvs(e, engine)
	runnerSlots, runnerStated := ollamaRunnerSlots(runnerArgvs)

	// One debug line names the engine, the runner count, and the decoded figure
	// — never argv contents, which embed the user's model blob paths.
	var slotsReported any = "not reported"
	if runnerStated {
		slotsReported = runnerSlots
	}
	slog.Debug("ollama slot figure decoded from supervised runner argv",
		"engine", engine, "runners", len(runnerArgvs), "slots", slotsReported)

	// Apply the ladder to the loaded rows: the ps-stated parallel wins per row;
	// else the agreeing runners set every loaded row. Both facts are the
	// engine's own, so both carry the runner-argv tag (Task 6 maps either to
	// engine-stated). An unloaded row keeps slots absent — the declared-env and
	// derived rungs are Task 4's.
	for name, row := range rows {
		if !row.Loaded {
			continue
		}
		if stated := psSlots[name]; stated != nil {
			row.SlotsShare = stated
			row.SlotsSource = noderec.SlotsSourceRunnerArgv
		} else if runnerStated {
			row.SlotsShare = intPtr(runnerSlots)
			row.SlotsSource = noderec.SlotsSourceRunnerArgv
		}
		rows[name] = row
	}

	sample.Models = rows
	// InFlightEngine and every engine-level counter stay nil: the capture
	// states none of them (file comment), and a figure the engine did not state
	// would be PAIR's number, not the engine's.
	return sample, nil
}
