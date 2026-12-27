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
// The slot ladder — four statements in precedence order under three rung
// labels — and what stays nil.
//
// Rung 1, the engine's own statements, two decodes:
//
//  1. A `parallel` figure stated on the /api/ps row wins for that row
//     (forward-compatibility — the live 0.40.25 capture states none).
//  2. Else the supervised `ollama serve`'s runner children agree on one
//     figure for every loaded row (their argv carries `-np N`, the
//     Ollama.app bundle's llama-server, observed live). Both decodes carry
//     the runner-argv tag, and a short of full agreement — an unflagged
//     runner, a disagreement, a failed enumeration — leaves the row
//     unstated rather than zero.
//
// Rung 2, the operator's declaration:
//
//  3. OLLAMA_NUM_PARALLEL in the recorded launch environment of PAIR's own
//     launch states a slot figure for every row rung 1 left unstated —
//     loaded or not, an operator declaration is still an operator
//     declaration — tagged launch-env. A recorded value of zero, less, or
//     unparseable is treated as UNSET, the vendor FAQ's own semantics for
//     those values: an unusable figure falls through to the rungs below
//     instead of publishing as a count, and the one debug line that says
//     so names the engine and the key, never the value.
//
// Rung 3, the derived default:
//
//  4. Unloaded rows only: a model whose LAST STATED runner — the kind the
//     engine reported on some earlier readable /api/ps sweep, which a
//     later sweep that says nothing about the model never retracts — was
//     `runner: "llamacpp"` derives slots 1, tagged derived-default. A
//     model that never appeared loaded, or whose last stated runner was
//     anything else (mlx above all), states nothing. The runner memory is
//     Executor state (ollamaRunners), pruned to the tags listing each
//     sweep, and empty after a restart: nothing observed, nothing derived.
//
// The derived rung is the ONLY non-stated number this reader emits, and it
// carries its tag precisely so it can be falsified: demotion of a
// derived-default row happens in the proxy's endpoint projection, resolution
// 4.1 — this file only states the class. A row no rung reached keeps slots
// absent: absent is never zero. InFlightEngine and every engine-level
// counter stay nil: the capture states none of them, and inventing any
// would be PAIR's number, not the engine's.

package main

import (
	"context"
	"log/slog"
	"strconv"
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
	// Runner is the engine's stated runner kind for the resident model — the
	// live capture states "llamacpp" on the PAIR-managed hub. The reader
	// remembers it per model in Executor.ollamaRunners; the derived-default
	// rung keys off that memory and never off anything one sweep alone can
	// see, so a model that never appeared loaded derives nothing.
	Runner string `json:"runner"`
}

// ollamaNumParallelEnv is the launch-environment variable through which an
// operator declares ollama serve's slot-count figure (the vendor's own knob).
// The recorded value is the rung-2 statement; Task 7's launch-settings path
// is what puts it on the process record launchEnvIfOurs reads.
const ollamaNumParallelEnv = "OLLAMA_NUM_PARALLEL"

// ollamaRunnerLlamaCpp is the runner kind the derived-default rung gates on:
// only a model the engine last stated ran under this runner derives.
const ollamaRunnerLlamaCpp = "llamacpp"

// recordOllamaRunnerObservations updates Executor.ollamaRunners from one
// readable /api/ps sweep and prunes the cache to the current tags listing.
// A row whose runner the engine did not state leaves the model's last stated
// kind untouched — absence is never a retraction — and a model the inventory
// no longer lists loses its entry: the tags listing is the row list's only
// source, so a cache entry for an unlisted model could only ever state slots
// for a row that does not exist. The mutex is a leaf (file comment on the
// field): it is never taken under an engine's mu.
func (e *Executor) recordOllamaRunnerObservations(models []ollamaPsRow, listed map[string]bool) {
	e.ollamaRunnersMu.Lock()
	defer e.ollamaRunnersMu.Unlock()
	if e.ollamaRunners == nil {
		e.ollamaRunners = map[string]string{}
	}
	for _, row := range models {
		if row.Name == "" || row.Runner == "" {
			continue // an unnameable or unstated row states no runner kind
		}
		e.ollamaRunners[row.Name] = row.Runner
	}
	for name := range e.ollamaRunners {
		if !listed[name] {
			delete(e.ollamaRunners, name)
		}
	}
}

// lastStatedOllamaRunner returns the runner kind the engine last stated for
// this model on a readable /api/ps sweep, or "" when it never did. The
// derived-default rung states slots 1 only when this returns llamacpp.
func (e *Executor) lastStatedOllamaRunner(model string) string {
	e.ollamaRunnersMu.Lock()
	defer e.ollamaRunnersMu.Unlock()
	return e.ollamaRunners[model]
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
	listed := map[string]bool{}
	for _, listedRow := range tags.Models {
		if listedRow.Name == "" {
			// A row that cannot be named is dropped; the rest publish.
			continue
		}
		listed[listedRow.Name] = true
		rows[listedRow.Name] = modelCapacity{
			Downloaded:     boolPtr(true), // the engine lists the file as on disk
			ContextPerSlot: statedContext(listedRow.Details.ContextLength),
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
	// The ladder's first statement (file comment): a future build may state
	// the loaded model's effective slot count on the ps row as "parallel".
	// Remember it per row (positive only — a stated zero is not a count a
	// model serves anything in, the same doctrine as a context); it wins over
	// the runner argv below.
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

	// Every readable ps sweep updates the runner memory: the kinds stated
	// here gate the derived rung for models that unload later, and the cache
	// is pruned to this sweep's tags listing — a model the inventory no longer
	// lists has no row for its cached kind to state slots for.
	e.recordOllamaRunnerObservations(ps.Models, listed)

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

	// Rung 2: the operator's declaration. OLLAMA_NUM_PARALLEL in the
	// remembered launch environment of PAIR's own launch states a slot figure
	// for every row rung 1 left unstated — loaded or not, an operator
	// declaration is still an operator declaration. The value is parsed here,
	// at the call site: zero, less, or unparseable is not a declaration the
	// engine honors (the vendor FAQ's own semantics for those values), so it
	// is treated as UNSET, and the one debug line that says so names the
	// engine and the key — never the value.
	var declaredSlots int
	declared := false
	if raw, present := e.launchEnvIfOurs(engine, ollamaNumParallelEnv); present {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			declaredSlots, declared = n, true
		} else {
			slog.Debug("Ollama declared slot figure unusable, treated as unset",
				"engine", engine, "key", ollamaNumParallelEnv)
		}
	}

	// Apply the ladder in precedence order to every row: the ps-stated
	// parallel wins per row; else the agreeing runners; else the declared
	// env; else — unloaded rows only — the derived default for a model the
	// engine last stated ran under llamacpp. Rungs 1 and 2 are statements
	// with a source tag; the derived rung is the one non-stated number this
	// reader emits, and it carries its tag precisely so the endpoint can
	// demote it (file comment). A row no rung reached keeps slots absent —
	// absent is never zero.
	for name, row := range rows {
		switch {
		case row.Loaded:
			if stated := psSlots[name]; stated != nil {
				row.SlotsShare = stated
				row.SlotsSource = noderec.SlotsSourceRunnerArgv
			} else if runnerStated {
				row.SlotsShare = intPtr(runnerSlots)
				row.SlotsSource = noderec.SlotsSourceRunnerArgv
			} else if declared {
				row.SlotsShare = intPtr(declaredSlots)
				row.SlotsSource = noderec.SlotsSourceLaunchEnv
			}
		case declared:
			row.SlotsShare = intPtr(declaredSlots)
			row.SlotsSource = noderec.SlotsSourceLaunchEnv
		case e.lastStatedOllamaRunner(name) == ollamaRunnerLlamaCpp:
			// Rung 3: the derived default. The engine last stated this model
			// ran under llamacpp and it is not resident now, so the figure
			// this rung states is a derivation, not a statement — which is
			// exactly what its tag is for: the proxy's endpoint projection
			// demotes it once observed reality contradicts it (resolution
			// 4.1), while the scheduler still sees a conservative floor.
			row.SlotsShare = intPtr(1)
			row.SlotsSource = noderec.SlotsSourceDerivedDefault
		}
		rows[name] = row
	}

	sample.Models = rows
	// InFlightEngine and every engine-level counter stay nil: the capture
	// states none of them (file comment), and a figure the engine did not state
	// would be PAIR's number, not the engine's.
	return sample, nil
}
