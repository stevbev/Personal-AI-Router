// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// TestLoadedWatch_ModelsChangedCoalescesImmediateSweep pins Class A's event
// wake: a residency change that no engine action announced — a JIT auto-load, a
// TTL eviction, a manual flip — has to reach the capacity cache inside one
// sweep trigger, not wait for the next capacity tick.
//
// The residency watcher is the only component that ever sees such a change,
// because the engines push nothing; the nudge therefore has to ride on its
// models-changed detection. The test makes the capacity cache's own tick
// impossible (capacityPollInterval is an hour), so the ONLY thing that can move
// the ceiling is the nudge the watcher's detection sends — which is exactly the
// behavior under test. Without it the ceiling never moves and this times out.
//
// The fake engine keeps the resident set (/testctl/loaded) and the capacity
// surface (/testctl/state) on separate controls, while a real load/unload moves
// both together. So the test first moves the capacity surface to a new ceiling
// (what the next sweep will read) and then flips the resident set (the event the
// watcher must notice). The capacity sweep is engine-global, so it is the
// engine's whole capacity state — not the evicted model's row — that the nudge
// refreshes. The new ceiling must be published well inside
// defaultCapacityPollSeconds.
func TestLoadedWatch_ModelsChangedCoalescesImmediateSweep(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ex.capacityPollInterval = time.Hour           // only the nudge can move the cache
	h.ex.loadedPollInterval = 20 * time.Millisecond // the residency watcher notices fast

	setCapacityCeiling(t, h, 8)
	go h.ex.watchLoaded(ctx)
	go h.ex.watchCapacity(ctx)

	// Seed both watches before the flip. The capacity cache seeds on the watch's
	// bring-up; the residency watcher seeds on its first sweep, and until it has
	// a baseline the flip would be seeded rather than detected (the first sweep
	// emits nothing). A residency sweep reads /api/ps, so that hit is the
	// baseline's fingerprint.
	waitForCapacity(t, "the capacity cache and the residency baseline to seed", func() bool {
		got := capacityCeiling(h)
		return got != nil && *got == 8 && h.gate.hitCount("/api/ps") > 0
	})

	flipAt := time.Now()
	setCapacityCeiling(t, h, 4) // what the next sweep reads
	setResident(t, h)           // evict the resident set: the event to detect

	// The flip must reach the cache well inside the default cadence. Two seconds
	// is ~20x the expected latency (one residency tick plus one sweep) and is
	// itself well under defaultCapacityPollSeconds; with the capacity tick an
	// hour off, nothing but the nudge can get here in time.
	deadline := flipAt.Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if got := capacityCeiling(h); got != nil && *got == 4 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	got := capacityCeiling(h)
	require.NotNil(t, got, "the nudged sweep must publish a sample")
	require.Equal(t, 4, *got,
		"a residency flip must move the capacity cache inside one sweep trigger, not the next tick")
	require.Less(t, time.Since(flipAt), defaultCapacityPollSeconds*time.Second,
		"Class A event-wake is event-driven: the flip must land well inside the 5 s poll cadence")
}

// TestLoadedWatch_DuringSweepPokeRefiresExactlyOnce pins the completion path
// of the capacity watch's single-flight rule: a flip the residency watcher
// detects while a capacity sweep is already in flight must still reach the
// cache inside one more sweep trigger, not the next tick. The sweep that is
// running read the engines before the flip, so dropping its trigger (the old
// behavior) leaves the flip invisible until the cadence catches up; the
// pending flag must re-fire exactly one follow-up when the running sweep
// completes — and a burst of flips during that sweep must collapse into that
// one follow-up, not one per flip.
//
// The observable is a new inventory row, not a ceiling move, and that is
// deliberate: the gate parks the sweep at its per-model /slots read, but the
// fake answers /slots at request time, so a parked sweep's per-model reads
// would pick a ceiling move up after release. The one surface frozen at the
// park is the /models inventory — a row painted into the inventory after the
// park can only be published by a sweep that reads the inventory after the
// repaint, which is exactly the follow-up under test. Without one, the row
// never reaches the cache (the capacity tick is an hour away) and this test
// times out at it.
func TestLoadedWatch_DuringSweepPokeRefiresExactlyOnce(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ex.capacityPollInterval = time.Hour           // only the nudge can move the cache
	h.ex.loadedPollInterval = 20 * time.Millisecond // the residency watcher notices fast

	setCapacityCeiling(t, h, 8)
	go h.ex.watchLoaded(ctx)
	go h.ex.watchCapacity(ctx)

	// Seed both watches before anything moves, in the same order the
	// coalescing pin relies on: the capacity cache seeds on the watch's
	// bring-up, and the residency watcher seeds its baseline on its first
	// sweep — until it has one, a flip is seeded rather than detected (the
	// /api/ps hit is the baseline's fingerprint).
	waitForCapacity(t, "the capacity cache and the residency baseline to seed", func() bool {
		got := capacityCeiling(h)
		return got != nil && *got == 8 && h.gate.hitCount("/api/ps") > 0
	})
	// The seeding sweep publishes before it releases the single-flight flag;
	// wait the flag out so the sweep started below is deterministically the
	// one that parks.
	waitForCapacity(t, "the seeding sweep to release the single-flight flag", func() bool {
		return !h.ex.capacitySweeping.Load()
	})

	// Park one capacity sweep mid-flight: its inventory read is done (the
	// sample it can publish is fixed at the one-model inventory), its
	// per-model read is parked.
	h.gate.gateOn("/slots", false)
	sweepsBefore := h.gate.hitCount("/models")
	slotsBefore := h.gate.hitCount("/slots")
	h.ex.startCapacitySweep(ctx)
	waitForCapacity(t, "the sweep to park at /slots", func() bool {
		return h.gate.hitCount("/slots") > slotsBefore
	})

	// The observable payload, painted before the flips: a second model in the
	// engine's inventory. The parked sweep's inventory read already happened,
	// so only a sweep that reads the inventory after this repaint — the
	// follow-up — can publish the row. (The residency surfaces are untouched
	// by the repaint: the fake renders /api/tags and /api/ps from their own
	// state, so the flips below stay the only detections.)
	setEngineState(t, h.ex, "llamacpp", map[string]any{
		"known":   true,
		"metrics": true,
		"models": []map[string]any{
			{"name": llamaQwen, "status": "loaded", "slots": 8, "busy": 0, "n_ctx": 4096, "deferred": 0},
			{"name": "mixtral:8x7b", "status": "downloaded", "slots": 0, "busy": 0, "n_ctx": 4096, "deferred": 0},
		},
	})

	// Flip 1: evict the resident set — the watcher detects it within a
	// residency tick and spends the poke on the parked sweep's single-flight
	// gate.
	emittedBefore := h.emitted(modelsChangedMethod)
	setResident(t, h)
	waitForCapacity(t, "the eviction to be detected", func() bool {
		return h.emitted(modelsChangedMethod) > emittedBefore
	})
	// The detection pokes before it notifies, so at the emission above the
	// token is already queued; this margin covers the watch consuming it and
	// spending it on the gate (a wake-and-select, microseconds) by a wide
	// factor.
	time.Sleep(50 * time.Millisecond)

	// Flip 2: reload — a second mid-sweep poke. The pending flag is a bool,
	// so both flips must collapse into exactly ONE follow-up sweep.
	setResident(t, h, llamaCache)
	waitForCapacity(t, "the reload to be detected", func() bool {
		return h.emitted(modelsChangedMethod) > emittedBefore+1
	})
	time.Sleep(50 * time.Millisecond)

	// Let the parked sweep through: gate off first so the follow-up's reads
	// are free, then release. The parked sweep publishes its frozen
	// one-model sample; the deferred triggers re-fire one follow-up, which
	// reads the repainted inventory and publishes the new row.
	h.gate.gateOff()
	h.gate.releaseAll()

	// The row must reach the cache well inside the cadence the tick would
	// have made it wait: two seconds is orders of magnitude past the
	// follow-up's expected latency (one sweep completion plus one fast read)
	// and itself well under defaultCapacityPollSeconds.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if sample, ok := h.ex.capacitySnapshot()["llamacpp"]; ok {
			if _, found := sample.Models["mixtral:8x7b"]; found {
				break
			}
		}
		time.Sleep(5 * time.Millisecond)
	}
	sample, found := h.ex.capacitySnapshot()["llamacpp"]
	require.True(t, found, "the cached sample must exist")
	_, rowFound := sample.Models["mixtral:8x7b"]
	require.True(t, rowFound,
		"a flip detected mid-sweep must reach the cache via the follow-up sweep's inventory read, not the next tick")

	// Exactly one follow-up for the whole burst: settle well past any
	// plausible follow-up latency (and far short of the hour-long tick), then
	// count sweeps by their inventory reads — the parked sweep plus the one
	// follow-up, never one per flip.
	time.Sleep(300 * time.Millisecond)
	sweeps := h.gate.hitCount("/models") - sweepsBefore
	require.Equal(t, 2, sweeps,
		"the parked sweep plus exactly one follow-up for the two mid-sweep flips, got %d sweeps", sweeps)
}
