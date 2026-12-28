// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// Drive-5 c8 ladder replay fixture (task 18, ruling R2A-23). Drive 5 is the
// drive where the occupancy feed died: its per-request grading state
// (transient free slots {llamacpp 1, ollama 0, vllm 28} at dispatch —
// task-10-report §13.8) is not the engines' stated capacity, and the old
// shape priced whatever occupancy happened to state at dispatch. Against a
// 4-wave ladder ollama's F=0 guard priced no wait at all (−47.9% mean);
// llamacpp's F=1 priced 4.5× for a release the stated ceiling of 4 covers
// in two waves (+241.7%). This fixture replays drive-5's c8 arms through
// the re-sourced wait and attributes each arm's shift to the two changes
// R2A-23 makes: the release divisor (free slots → the TOTAL-slot ceiling)
// and the joiner set (N = I+1 competitors → q+1 joiners).
//
// Method — ARITHMETIC replay, no synthesized surface. Drive 5 ran against
// live engines whose fitted surfaces this repo does not carry as a fixture,
// so the execution term is anchored in the MEASURED no-wait realization:
// the mean of the wave-1 walls (rows whose TTFB carries no slot wait). The
// wait term is the production factor over the level's queue truth, and
// price = anchor × f(InFlightPair = 8, Ceiling) — the dispatch ledger
// counts the full burst, the same wave-membership convention drive-4's
// replay pins. An earlier attempt synthesized an observation surface to
// price through the full estimator and failed the anchor check (the
// synthesized fit did not reproduce the measured no-wait realization); the
// arithmetic replay isolates the wait term — the term under test — and
// pins it against the walls.
//
// Wave membership is derived from the walls themselves: TTFB carries the
// slot wait, so a row's wave is visible in its TTFB before its wall is
// read.
//
//	llamacpp (ceiling 4, slotsTotal in the run's capacity record):
//	  wave 1 waits 0 — seq 29/31/35/36, ttfb 64–105 ms (prefill only),
//	    walls 1.511/1.549/1.506/1.506;
//	  wave 2 waits 1τ — seq 30/32/33/34, ttfb 1545–1556 ms ≈ the whole
//	    wall: the request IS slot wait. Depth over time: 8 dispatched,
//	    4 queued → 0 after wave 1. Ledger 8 against ceiling 4: q = 4.
//	ollama (ceiling 2, slotsShare in the run's capacity record):
//	  four waves of two — ttfb 10–15 ms (seq 61/62, wait 0), ~1040 (seq
//	    63/65, 1τ), ~2070 (seq 66/67, 2τ), ~3100 (seq 64/68, 3τ). Depth
//	    6 → 4 → 2 → 0. Ledger 8 against ceiling 2: q = 6.
//	vllm (ceiling 32, slotsTotal in the run's capacity record):
//	  every row ttfb 44–61 ms — no wait anywhere, one wave, depth 0.
//	  Ledger 8 against ceiling 32: q = 0.
//
// The anchors are the wave-1 means: llamacpp (1.511+1.549+1.506+1.506)/4 =
// 1.518, ollama (1.033+1.029)/2 = 1.031, vllm — all eight rows wait-free —
// (3.938×3 + 3.939×5)/8 = 3.938625.
var (
	// drive-5 c8 walls, verbatim from cp2rerun-graded.ndjson (kind=level,
	// concurrency=8), in dispatch order.
	drive5LlamaC8Walls  = []float64{1.511, 2.935, 1.549, 2.926, 2.926, 2.925, 1.506, 1.506}
	drive5OllamaC8Walls = []float64{1.033, 1.029, 2.058, 4.116, 2.063, 3.085, 3.090, 4.120}
	drive5VLLMC8Walls   = []float64{3.938, 3.938, 3.938, 3.939, 3.939, 3.939, 3.939, 3.939}
)

// retiredWaitFactor is the OLD shape's arithmetic — N competitors against a
// divisor it was handed — kept here ONLY as the attribution counterfactual:
// column A (the retired occupancy feed at its grading state) and column B
// (the same joiner set given the TRUE divisor) differ only in the divisor,
// and B versus the production factor isolates the joiner-set swap. It is
// not a pricing path: R2A-23 retired the occupancy feed, and
// expectedJoinerWaitFactor is the only wait the scheduler prices. A
// non-positive divisor is the old shape's no-statement guard (ollama's F=0
// priced nothing at all — the failure the five drives ended).
func retiredWaitFactor(competitors, divisor int) float64 {
	if divisor < 1 {
		return 1
	}
	waitQuanta := 0
	for p := 1; p <= competitors; p++ {
		waitQuanta += (p+divisor-1)/divisor - 1 // ⌈p/divisor⌉ − 1
	}
	return 1 + float64(waitQuanta)/float64(competitors)
}

// TestPredictedSeconds_Drive5C8ReplayGradesOnMeanError replays drive-5's
// c8 arms under the re-sourced wait. The gate is R2A-20's unchanged one —
// the MEAN relative error within ±25% (drive4ArmBar) — and the three
// columns' means are pinned to the derivation below so the attribution
// table is live arithmetic, not documentation.
//
// The columns, under identical true facts (ledger 8, ceiling C):
//
//	A — old shape at the grading state: N = I+1 = 8 competitors, divisor
//	    the transient free slots at dispatch. The retired feed's numbers.
//	B — divisor alone: the same N = 8, divisor the TRUE ceiling. A→B is
//	    the divisor change by itself.
//	C — new shape at the queue truth: the production factor, q+1 joiners,
//	    divisor C. B→C is the joiner-set swap.
//
// Attribution (the report's table): on drive 4 the rest-state free slots
// EQUAL the ceiling, so divisor-alone ≡ old there and the entire shift is
// the input swap. Drive 5 is where the divisor correction matters — the
// grading state was transient occupancy, not capacity: llamacpp's A→B
// drops +241.7% → +13.9% (the divisor alone rescues it), ollama's B→C
// drops +30.3% → +19.1% (the joiner-set swap is what brings ollama inside
// the bar — the full re-source, both changes together).
func TestPredictedSeconds_Drive5C8ReplayGradesOnMeanError(t *testing.T) {
	const bar = drive4ArmBar

	for _, level := range []struct {
		engine   string
		walls    []float64
		wave1    []float64 // the zero-wait rows, TTFB-derived (see the fixture doc)
		ceiling  int       // engine-stated capacity in the run's capacity record
		gradingF int       // transient free slots at dispatch (task-10-report §13.8)
		wantA    float64   // old shape @ grading state — the retired feed's mean
		wantB    float64   // divisor alone — old joiner set, true divisor
		wantC    float64   // new shape @ queue truth — the production factor
	}{
		{
			engine: "llamacpp", walls: drive5LlamaC8Walls,
			wave1: []float64{1.511, 1.549, 1.506, 1.506}, ceiling: 4, gradingF: 1,
			wantA: 2.41681091, wantB: 0.13893697, wantC: -0.08885042,
		},
		{
			engine: "ollama", walls: drive5OllamaC8Walls,
			wave1: []float64{1.033, 1.029}, ceiling: 2, gradingF: 0,
			wantA: -0.47883496, wantB: 0.30291259, wantC: 0.19123437,
		},
		{
			engine: "vllm", walls: drive5VLLMC8Walls,
			wave1: drive5VLLMC8Walls, ceiling: 32, gradingF: 28,
			wantA: 0.0, wantB: 0.0, wantC: 0.0,
		},
	} {
		// The anchor: the measured no-wait realization — the mean of the
		// wave-1 walls. Pinned to the derivation (exact rationals on the
		// recorded walls) so the arithmetic replay cannot drift.
		anchor := 0.0
		for _, w := range level.wave1 {
			anchor += w
		}
		anchor /= float64(len(level.wave1))
		switch level.engine {
		case "llamacpp":
			assert.InDelta(t, 1.518, anchor, 1e-9, "llamacpp's wave-1 mean is the no-wait realization")
		case "ollama":
			assert.InDelta(t, 1.031, anchor, 1e-9, "ollama's wave-1 mean is the no-wait realization")
		case "vllm":
			assert.InDelta(t, 3.938625, anchor, 1e-9, "vllm waited nowhere: every wall is a wave-1 realization")
		}

		// The three columns over identical true facts (ledger 8).
		ceiling := level.ceiling
		fA := retiredWaitFactor(8, level.gradingF)
		fB := retiredWaitFactor(8, ceiling)
		fC := expectedJoinerWaitFactor(8, &ceiling)

		meanOf := func(f float64) float64 {
			prices := make([]float64, len(level.walls))
			for i := range prices {
				prices[i] = anchor * f
			}
			return meanError(rowErrors(prices, level.walls))
		}
		meanA, meanB, meanC := meanOf(fA), meanOf(fB), meanOf(fC)

		t.Logf("%-9s c8: A old@grading f=%.4f %+8.3f%% | B divisor-alone f=%.4f %+8.3f%% | C new f=%.4f %+8.3f%% GATES ±25%%",
			level.engine, fA, meanA*100, fB, meanB*100, fC, meanC*100)

		// The attribution table is live arithmetic: all three columns pinned.
		assert.InDelta(t, level.wantA, meanA, 1e-6, "%s: the old shape at its grading state prices %+.3f%%", level.engine, level.wantA*100)
		assert.InDelta(t, level.wantB, meanB, 1e-6, "%s: divisor alone moves it to %+.3f%%", level.engine, level.wantB*100)
		assert.InDelta(t, level.wantC, meanC, 1e-6, "%s: the re-sourced wait prices %+.3f%%", level.engine, level.wantC*100)

		// The gate: the shipped shape, mean relative error within ±25%.
		assert.InDelta(t, 0.0, meanC, bar, "%s: the re-sourced wait's mean within ±25%%", level.engine)
	}
}
