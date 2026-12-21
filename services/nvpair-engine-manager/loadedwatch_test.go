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
