// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"fmt"
	"io"
	"net"
	"net/http"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// applySnapshot delivers a ranking the way the broker does: with a fresh
// generation, always greater than the last applied.
//
// Generation 0 is rejected rather than defaulted, because an unversioned
// snapshot that cleared reservations without advancing the epoch would let a
// reservation taken before it release one taken after. Tests that care about a
// specific generation set it themselves and this leaves it alone.
func applySnapshot(p *Proxy, priority schedulerwire.Priority) int {
	if priority.Generation == 0 {
		p.priorityMu.RLock()
		priority.Generation = p.appliedPriorityGeneration + 1
		p.priorityMu.RUnlock()
	}
	return p.SetPrioritySnapshot(priority)
}

func reservationCandidates(ids ...string) []candidate {
	out := make([]candidate, 0, len(ids))
	for _, id := range ids {
		out = append(out, candidate{id: id})
	}
	return out
}

func reservedID(p *Proxy, candidates []candidate) string {
	candidates = append([]candidate(nil), candidates...)
	ordered, _ := p.reserveCandidate(p.soleFacade(), "", candidates)
	return ordered[0].id
}

func TestReserveCandidate_ConcurrentEqualLoadHasAtMostOneSkew(t *testing.T) {
	p := prProxy(t)
	ids := []string{"a", "b", "c", "d"}
	ranks := make([]schedulerwire.NodeRank, 0, len(ids))
	for _, id := range ids {
		ranks = append(ranks, schedulerwire.NodeRank{ID: id})
	}
	applySnapshot(p, schedulerwire.Priority{Nodes: ids, Ranks: ranks})
	candidates := reservationCandidates(ids...)

	const requests = 100
	chosen := make(chan string, requests)
	var wg sync.WaitGroup
	for range requests {
		wg.Go(func() {
			chosen <- reservedID(p, candidates)
		})
	}
	wg.Wait()
	close(chosen)

	counts := make(map[string]int, len(ids))
	for id := range chosen {
		counts[id]++
	}
	min, max := requests, 0
	for _, id := range ids {
		if counts[id] < min {
			min = counts[id]
		}
		if counts[id] > max {
			max = counts[id]
		}
	}
	require.LessOrEqual(t, max-min, 1, "100 equal-load reservations are imbalanced (%v)", counts)
}

func TestReserveCandidate_ConvergesUnequalPendingDepths(t *testing.T) {
	p := prProxy(t)
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"a", "b", "c"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "a", Pending: 0},
			{ID: "b", Pending: 2},
			{ID: "c", Pending: 4},
		},
	})
	candidates := reservationCandidates("a", "b", "c")
	assigned := map[string]int{}
	for range 6 {
		assigned[reservedID(p, candidates)]++
	}

	total := map[string]int{
		"a": assigned["a"],
		"b": 2 + assigned["b"],
		"c": 4 + assigned["c"],
	}
	require.Equal(t, map[string]int{"a": 4, "b": 4, "c": 4}, total, "unequal depths did not converge: assigned %v", assigned)
}

func TestReserveCandidate_CombinesPendingPressureAndReservations(t *testing.T) {
	p := prProxy(t)
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"a", "b", "c"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "a", Pending: 0, GPUPressure: 3},
			{ID: "b", Pending: 1, GPUPressure: 0},
			{ID: "c", Pending: 0, GPUPressure: 2},
		},
	})
	candidates := reservationCandidates("a", "b", "c")
	got := []string{
		reservedID(p, candidates),
		reservedID(p, candidates),
		reservedID(p, candidates),
	}
	require.Equal(t, []string{"b", "b", "c"}, got, "GPU-aware reservations")
}

func TestSetPrioritySnapshot_ClampsGPUPressure(t *testing.T) {
	p := prProxy(t)
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"low", "high"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "low", GPUPressure: -1},
			{ID: "high", GPUPressure: schedulerwire.MaxGPUPressure + 1},
		},
	})
	p.priorityMu.RLock()
	low := p.priorityGPUPressure["low"]
	high := p.priorityGPUPressure["high"]
	p.priorityMu.RUnlock()
	require.Equal(t, 0, low, "clamped GPU pressure = low (%v, %v)", low, high)
	require.Equal(t, schedulerwire.MaxGPUPressure, high, "clamped GPU pressure = low (%v, %v)", low, high)
}

// A node/set-priority call can time out after the proxy already applied it, so
// the broker may redeliver a generation. Applying a snapshot clears the
// optimistic reservations — that is its purpose, since the new pending counts
// already include those dispatches — so a redelivery must not clear them a
// second time, or it discards precisely the dispatches the scheduler has not
// seen yet and two concurrent bursts converge on one node.
func TestSetPrioritySnapshot_RedeliveredGenerationKeepsReservations(t *testing.T) {
	p := prProxy(t)
	snapshot := schedulerwire.Priority{
		Generation: 7,
		Nodes:      []string{"a", "b"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "a", Pending: 0},
			{ID: "b", Pending: 0},
		},
	}
	p.SetPrioritySnapshot(snapshot)

	candidates := reservationCandidates("a", "b")
	first := reservedID(p, candidates)

	// The same generation arriving again is an acknowledged no-op.
	p.SetPrioritySnapshot(snapshot)
	p.priorityMu.RLock()
	kept := p.priorityReservations[first]
	p.priorityMu.RUnlock()
	require.Equal(t, 1, kept, "reservation on (%v, %v)", first, kept)

	// An older generation is stale and must not roll the baseline back either.
	applySnapshot(p, schedulerwire.Priority{Generation: 6, Nodes: []string{"only-stale"}})
	p.priorityMu.RLock()
	order := append([]string(nil), p.priority...)
	p.priorityMu.RUnlock()
	require.Len(t, order, 2, "priority after a stale generation")
	require.Equal(t, "a", order[0], "priority after a stale generation (%v)", order)

	// A newer generation applies and clears, which is the behavior the
	// idempotency must not have broken.
	applySnapshot(p, schedulerwire.Priority{
		Generation: 8,
		Nodes:      []string{"a", "b"},
		Ranks:      []schedulerwire.NodeRank{{ID: "a", Pending: 0}, {ID: "b", Pending: 0}},
	})
	p.priorityMu.RLock()
	assert.Empty(t, p.priorityReservations, "reservations after a newer generation")
	p.priorityMu.RUnlock()
}

func TestReserveCandidate_LegacyNodesOnlyUsesZeroBaseline(t *testing.T) {
	p := prProxy(t)
	p.SetPriority([]string{"a", "b", "c"})
	candidates := reservationCandidates("a", "b", "c")
	counts := map[string]int{}
	for range 5 {
		counts[reservedID(p, candidates)]++
	}
	want := map[string]int{"a": 2, "b": 2, "c": 1}
	for id, n := range want {
		require.Equal(t, n, counts[id], "legacy nodes-only assignments (%v, %v)", counts, want)
	}
}

func TestReserveCandidate_UsesEligibleCandidates(t *testing.T) {
	p := prProxy(t)
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"missing", "owner-a", "owner-b", "unknown"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "missing", Pending: 0},
			{ID: "owner-a", Pending: 4},
			{ID: "owner-b", Pending: 5},
			{ID: "unknown", Pending: 0},
		},
	})
	candidates := reservationCandidates("owner-a", "owner-b")

	for range 8 {
		got := reservedID(p, candidates)
		require.Contains(t, []string{"owner-a", "owner-b"}, got, "reservation escaped eligible candidates")
	}
}

func TestReserveCandidate_ManualPinBypassesReservations(t *testing.T) {
	p := prProxy(t)
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"a", "b"},
		Ranks: []schedulerwire.NodeRank{{ID: "a"}, {ID: "b"}},
	})
	p.soleFacade().SetSelected("b")
	candidates := reservationCandidates("b", "a") // resolveCandidates puts the pin first
	require.Equal(t, "b", reservedID(p, candidates), "manual pin resolved to")
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	require.Empty(t, p.priorityReservations, "manual pin created optimistic reservations")
}

func TestReserveCandidate_IneligibleManualPinDoesNotBypassReservations(t *testing.T) {
	p := prProxy(t)
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"owner-b", "owner-a"},
		Ranks: []schedulerwire.NodeRank{{ID: "owner-b"}, {ID: "owner-a"}},
	})
	p.soleFacade().SetSelected("missing")
	require.Equal(t, "owner-b", reservedID(p, reservationCandidates("owner-a", "owner-b")), "reservation with ineligible pin")
}

func TestReserveCandidate_PreservesFailoverAndSnapshotReset(t *testing.T) {
	p := prProxy(t)
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"b", "a", "c"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "b", Pending: 0},
			{ID: "a", Pending: 5},
			{ID: "c", Pending: 6},
		},
	})
	got, _ := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("a", "b", "c"))
	require.Equal(t, []string{"b", "a", "c"}, candidateIDsFrom(got), "reserved failover order")

	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"a", "b", "c"},
		Ranks: []schedulerwire.NodeRank{{ID: "a"}, {ID: "b"}, {ID: "c"}},
	})
	require.Equal(t, "a", reservedID(p, reservationCandidates("a", "b", "c")), "new snapshot did not reset reservations")
}

func candidateIDsFrom(candidates []candidate) []string {
	out := make([]string, 0, len(candidates))
	for _, candidate := range candidates {
		out = append(out, candidate.id)
	}
	return out
}

// flatPriority makes every listed node equally loaded, so reservations are the
// only thing that can break the tie and dispatch is observable.
func flatPriority(p *Proxy, generation uint64, ids ...string) {
	ranks := make([]schedulerwire.NodeRank, 0, len(ids))
	for _, id := range ids {
		ranks = append(ranks, schedulerwire.NodeRank{ID: id})
	}
	applySnapshot(p, schedulerwire.Priority{
		Generation: generation,
		Nodes:      ids,
		Ranks:      ranks,
	})
}

func reservationCount(p *Proxy, id string) int {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	return p.priorityReservations[id]
}

// A reservation is a claim on capacity for one in-flight request. Releasing it
// when the request ends is what keeps a node from looking loaded until the next
// snapshot: without it a steady trickle of short requests drives dispatch away
// from a node that is actually idle.
func TestReleasedReservation_StopsCountingAsLoad(t *testing.T) {
	p := prProxy(t)
	flatPriority(p, 1, "a", "b")

	_, held := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("a", "b"))
	require.True(t, held.held, "no reservation was taken on a flat snapshot")
	require.Equal(t, 1, reservationCount(p, held.nodeID), "reservation count for")

	p.releaseReservation(held)
	require.Equal(t, 0, reservationCount(p, held.nodeID), "reservation count for")
	// The entry is deleted rather than left at zero, so the map cannot grow one
	// key per node ever dispatched to.
	p.priorityMu.RLock()
	assert.NotContains(t, p.priorityReservations, held.nodeID, "released reservation left a zero entry for")
	p.priorityMu.RUnlock()
}

// A snapshot supersedes every reservation taken before it, because its pending
// counts already include that work. A late release must therefore be dropped:
// applying it would double-count the completion and leave the node reading as
// permanently idle.
func TestReleaseFromBeforeASnapshot_IsIgnored(t *testing.T) {
	p := prProxy(t)
	flatPriority(p, 1, "a", "b")

	_, stale := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("a", "b"))
	require.True(t, stale.held, "no reservation was taken")

	// A new snapshot arrives, resetting reservations, and another request
	// reserves against it.
	flatPriority(p, 2, "a", "b")
	_, fresh := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("a", "b"))
	freshCount := reservationCount(p, fresh.nodeID)

	// The first request now finishes.
	p.releaseReservation(stale)

	require.Equal(t, freshCount, reservationCount(p, fresh.nodeID), "release from generation %d must preserve the generation-%d count for %q", stale.generation, fresh.generation, fresh.nodeID)
	require.GreaterOrEqual(t, reservationCount(p, "a"), 0, "reservation count must not be negative")
	require.GreaterOrEqual(t, reservationCount(p, "b"), 0, "reservation count must not be negative")
}

// Failover moves the claim to the node that actually served. The node that
// refused the request is not doing the work, so leaving its reservation in
// place would steer later dispatch away from it for no reason.
func TestFailover_MovesTheReservationToTheServingNode(t *testing.T) {
	p := prProxy(t)
	flatPriority(p, 1, "a", "b")

	_, held := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("a", "b"))
	from := held.nodeID
	to := "a"
	if from == to {
		to = "b"
	}

	moved := p.moveReservation(held, to)
	require.Equal(t, to, moved.nodeID, "moved reservation node (%v)", to)
	assert.Equal(t, 0, reservationCount(p, from), "refusing node %q must release its reservation", from)
	assert.Equal(t, 1, reservationCount(p, to), "serving node %q must hold the reservation", to)

	// Releasing the moved token clears the serving node, not the original.
	p.releaseReservation(moved)
	assert.Equal(t, 0, reservationCount(p, to), "serving node %q must release the reservation", to)
}

// Two facades in one process compete for the same GPU, so a dispatch through
// either has to be visible to the other. That is the whole reason the map is
// process-wide rather than per facade.
func TestReservations_AreSharedAcrossFacades(t *testing.T) {
	p := prProxy(t)
	flatPriority(p, 1, "a", "b")

	// Same host, so this stands in for a second facade's request.
	_, first := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("a", "b"))
	_, second := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("a", "b"))

	require.NotEqual(t, second.nodeID, first.nodeID, "both dispatches chose")
	assert.Equal(t, 1, reservationCount(p, first.nodeID), "node")
	assert.Equal(t, 1, reservationCount(p, second.nodeID), "node")
}

// pairLedgerCount reads the live in-flight count on one (engine, node, model)
// cell of the dispatch ledger.
func pairLedgerCount(p *Proxy, engine, nodeID, model string) int {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	return p.pairInFlight[dispatchPair{engine: engine, nodeID: nodeID, model: model}]
}

// livePairCells counts the ledger cells holding a live count. A released
// dispatch leaves no cell behind — clearPairDispatchLocked deletes the cell
// at zero — so a drain assertion reads zero here rather than a zero-valued
// entry.
func livePairCells(p *Proxy) int {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	live := 0
	for _, count := range p.pairInFlight {
		if count > 0 {
			live++
		}
	}
	return live
}

// totalPairLedgerCount sums the live counts across every cell of the dispatch
// ledger, so a burst spread over several nodes reads its true total.
func totalPairLedgerCount(p *Proxy) int {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	total := 0
	for _, count := range p.pairInFlight {
		total += count
	}
	return total
}

// CP2 finding A: every request PAIR actually dispatches is counted in the
// per-(engine, node, model) ledger for exactly the duration it is in flight.
// The three paths that used to return without taking anything — the facade's
// selected-node pin, the frameless round, and a round whose candidates the
// scheduler does not list — all dispatch, so all three count. Their
// reservations are count-only: no node claim, no frame scoping, no
// reordering. Release symmetry is the whole risk of the fix (a note without
// a paired release is a permanent phantom in-flight), so each counted path is
// pinned with its release, and a counted-only release is pinned not to
// disturb a framed claim sitting on the same node.
func TestReserveCandidate_CountedPathsReleaseSymmetrically(t *testing.T) {
	t.Run("route pin", func(t *testing.T) {
		p := prProxy(t, "a", "b")
		engine := p.soleFacade().profile.Name
		p.soleFacade().SetSelected("a")

		ordered, held := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
		require.True(t, held.held, "the pin took no reservation")
		assert.Equal(t, []string{"a", "b"}, candidateIDsFrom(ordered), "the pin must not reorder the round")
		assert.Equal(t, "a", held.nodeID, "the pin counts the node the round is pinned to")
		assert.Equal(t, 1, pairLedgerCount(p, engine, "a", "m"), "the pinned dispatch is in flight")
		assert.Zero(t, reservationCount(p, "a"), "the pin must not claim the node-total ledger")

		p.releaseReservation(held)
		assert.Zero(t, pairLedgerCount(p, engine, "a", "m"), "the release retires the count")
		assert.Zero(t, livePairCells(p), "a released dispatch leaves no cell behind")
	})

	t.Run("frameless", func(t *testing.T) {
		p := prProxy(t, "a", "b")
		engine := p.soleFacade().profile.Name
		// No snapshot has ever been applied: the round is frameless, and the
		// loop dispatches its head first.

		ordered, held := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
		require.True(t, held.held, "the frameless round took no reservation")
		assert.Equal(t, []string{"a", "b"}, candidateIDsFrom(ordered), "a frameless round is not reordered")
		assert.Equal(t, "a", held.nodeID, "the frameless count sits on the round's head")
		assert.Equal(t, 1, pairLedgerCount(p, engine, "a", "m"), "the frameless dispatch is in flight")
		assert.Zero(t, reservationCount(p, "a"), "a frameless round claims nothing")

		p.releaseReservation(held)
		assert.Zero(t, pairLedgerCount(p, engine, "a", "m"), "the release retires the count")
		assert.Zero(t, livePairCells(p), "a released dispatch leaves no cell behind")
	})

	t.Run("unlisted candidates", func(t *testing.T) {
		p := prProxy(t, "a", "b")
		engine := p.soleFacade().profile.Name
		// The scheduler lists a node that is not among the candidates (manual
		// owners only): stage 1 finds nothing to reserve against, but the
		// round still dispatches to its head.
		applySnapshot(p, schedulerwire.Priority{
			Nodes: []string{"z"},
			Ranks: []schedulerwire.NodeRank{{ID: "z"}},
		})

		ordered, held := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
		require.True(t, held.held, "the unlisted round took no reservation")
		assert.Equal(t, []string{"a", "b"}, candidateIDsFrom(ordered), "an unlisted round is not reordered")
		assert.Equal(t, "a", held.nodeID, "the count sits on the round's head")
		assert.Equal(t, 1, pairLedgerCount(p, engine, "a", "m"), "the unlisted dispatch is in flight")
		assert.Zero(t, reservationCount(p, "a"), "an unlisted round claims nothing")

		p.releaseReservation(held)
		assert.Zero(t, pairLedgerCount(p, engine, "a", "m"), "the release retires the count")
		assert.Zero(t, livePairCells(p), "a released dispatch leaves no cell behind")
	})

	t.Run("counted release leaves a framed claim alone", func(t *testing.T) {
		p := prProxy(t, "a", "b")
		engine := p.soleFacade().profile.Name
		flatPriority(p, 1, "a", "b")
		applyModelFrame(t, p, engine, "m-frame", 1, "a")
		_, framed := p.reserveCandidate(p.soleFacade(), "m-frame", frameCandidates(prNode("a"), prNode("b")))
		require.True(t, framed.held, "the frame took no claim")
		require.Equal(t, 1, reservationCount(p, "a"), "the framed node claim")
		require.Equal(t, 1, pairLedgerCount(p, engine, "a", "m-frame"), "the framed dispatch is in flight")

		// A pinned request lands on the same node while the framed one is
		// still in flight.
		p.soleFacade().SetSelected("a")
		_, pinned := p.reserveCandidate(p.soleFacade(), "m-pin", reservationCandidates("a", "b"))
		require.True(t, pinned.held, "the pin took no reservation")

		p.releaseReservation(pinned)

		assert.Zero(t, pairLedgerCount(p, engine, "a", "m-pin"), "the counted dispatch retired")
		assert.Equal(t, 1, reservationCount(p, "a"), "a counted release must not touch the framed node claim")
		assert.Equal(t, 1, modelReservationCount(p, "a", modelKeyFor(engine, "m-frame")), "a counted release must not touch the framed per-key claim")
		assert.Equal(t, 1, pairLedgerCount(p, engine, "a", "m-frame"), "the framed dispatch is still in flight")
	})
}

// CP2 finding A, failover chains: a request that moves between nodes must not
// strand the node it left. The move is atomic under the ledger lock — the old
// cell clears and the new one notes in one critical section — so a single
// request never shows on two cells at once, which is stricter than a transient
// both-read-one. Two concurrent requests on two cells read one each, which is
// true load, and each release clears only its own cell.
func TestReserveCandidate_FailoverChainFollowsTheServingNode(t *testing.T) {
	p := prProxy(t, "a", "b")
	engine := p.soleFacade().profile.Name

	// One request fails over from a to b: the frameless round counts on the
	// head, and the move relocates the count to the node that serves.
	_, held := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
	require.True(t, held.held, "the frameless round took no reservation")
	require.Equal(t, 1, pairLedgerCount(p, engine, "a", "m"), "the first attempt is in flight on a")

	moved := p.moveReservation(held, "b")
	assert.Equal(t, "b", moved.nodeID, "the move re-points the reservation")
	assert.Zero(t, pairLedgerCount(p, engine, "a", "m"), "the refusing node must not keep the count")
	assert.Equal(t, 1, pairLedgerCount(p, engine, "b", "m"), "the serving node holds the count")
	assert.Zero(t, reservationCount(p, "a"), "a counted move claims nothing on the refusing node")
	assert.Zero(t, reservationCount(p, "b"), "a counted move claims nothing on the serving node")

	p.releaseReservation(moved)
	assert.Zero(t, pairLedgerCount(p, engine, "b", "m"), "the release retires the serving cell")
	assert.Zero(t, livePairCells(p), "the chain leaves nothing behind")

	// Two requests, two cells, one each: true load, and each release clears
	// only its own cell.
	_, first := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
	require.True(t, first.held, "the first request took no reservation")
	_, second := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("b"))
	require.True(t, second.held, "the second request took no reservation")
	assert.Equal(t, 1, pairLedgerCount(p, engine, "a", "m"), "the first request is in flight on a")
	assert.Equal(t, 1, pairLedgerCount(p, engine, "b", "m"), "the second request is in flight on b")

	p.releaseReservation(first)
	assert.Zero(t, pairLedgerCount(p, engine, "a", "m"), "the first request's cell clears on its release")
	assert.Equal(t, 1, pairLedgerCount(p, engine, "b", "m"), "the second request keeps its cell")

	p.releaseReservation(second)
	assert.Zero(t, livePairCells(p), "both cells drain")
}

// TestReserveCandidate_MidSnapshotBurstDrainsToZero is R2A-15's no-phantom
// pin. Now that a snapshot no longer wipes the ledger, the only thing keeping
// it bounded is note/clear symmetry: every dispatch's note must be retired by
// exactly one release. Fire a concurrent burst, land snapshots mid-burst (the
// live hub applies them ~2/s, so a multi-second request straddles many), and
// check two things: the live counts survive the snapshots — the old wipe would
// have zeroed them — and they drain to zero once the burst completes, leaving
// no phantom cell the removed wipe used to paper over.
func TestReserveCandidate_MidSnapshotBurstDrainsToZero(t *testing.T) {
	p := prProxy(t, "a", "b")
	flatPriority(p, 1, "a", "b")

	const burst = 8
	held := make([]reservation, burst)
	var wg sync.WaitGroup
	for i := range burst {
		// Each goroutine writes its own slot, so the slice needs no lock.
		wg.Go(func() {
			_, held[i] = p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
		})
	}
	wg.Wait()
	for _, r := range held {
		require.True(t, r.held, "every burst member reserved a dispatch")
	}

	// Snapshots land mid-burst: they replace the claims, but the ledger is the
	// dispatcher's own measurement and keeps every live count.
	flatPriority(p, 2, "a", "b")
	flatPriority(p, 3, "a", "b")
	assert.Equal(t, burst, totalPairLedgerCount(p),
		"the ledger counts every live dispatch; mid-burst snapshots must not wipe it")

	// Every request completes and releases its dispatch.
	for _, r := range held {
		p.releaseReservation(r)
	}
	assert.Zero(t, livePairCells(p),
		"note/clear symmetry drains the ledger: the removed wipe was a phantom backstop for a class that cannot arise")
}

// TestRelease_AcrossASnapshotDecrementsTheLedgerExactlyOnce is R2A-15's
// generation-independence pin. A request that outlives a snapshot is the normal
// case — requests run seconds, snapshots arrive ~2x/s — so its release must
// still retire its ledger cell exactly once even though the snapshot already
// retired its claim. Two dispatches share one cell, so a release that decremented
// twice, or not at all, is visible in the count the other dispatch leaves behind.
func TestRelease_AcrossASnapshotDecrementsTheLedgerExactlyOnce(t *testing.T) {
	t.Run("claimed dispatch", func(t *testing.T) {
		p := prProxy(t, "a")
		engine := p.soleFacade().profile.Name
		flatPriority(p, 1, "a")

		_, first := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a"))
		_, second := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a"))
		require.True(t, first.held && second.held, "both dispatches reserved")
		require.Equal(t, 2, pairLedgerCount(p, engine, "a", "m"), "both dispatches are in flight")
		require.Equal(t, 2, reservationCount(p, "a"), "both dispatches claim the node")

		// A newer snapshot retires the claims and leaves the ledger alone.
		flatPriority(p, 2, "a")
		require.Equal(t, 2, pairLedgerCount(p, engine, "a", "m"), "the snapshot does not wipe the ledger")
		require.Zero(t, reservationCount(p, "a"), "the snapshot clears the claims")

		// The first request finishes after the snapshot: its release retires its
		// ledger cell exactly once and retires no claim, because the epoch guard
		// drops the stale claim.
		p.releaseReservation(first)
		assert.Equal(t, 1, pairLedgerCount(p, engine, "a", "m"),
			"the stale release decrements the ledger exactly once, leaving the still-live dispatch")
		assert.Zero(t, reservationCount(p, "a"), "the stale release retires no claim")

		// The second request finishes too: the cell drains.
		p.releaseReservation(second)
		assert.Zero(t, pairLedgerCount(p, engine, "a", "m"), "the last dispatch drains the cell")
		assert.Zero(t, livePairCells(p), "no phantom cell is left behind")
	})

	t.Run("counted-only dispatch", func(t *testing.T) {
		p := prProxy(t, "a", "b")
		engine := p.soleFacade().profile.Name
		p.soleFacade().SetSelected("a")

		_, first := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
		_, second := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
		require.True(t, first.held && second.held, "both pinned dispatches reserved")
		require.True(t, first.countedOnly && second.countedOnly, "the pin counts without claiming")
		require.Equal(t, 2, pairLedgerCount(p, engine, "a", "m"), "both dispatches are in flight")

		// A snapshot lands mid-flight.
		flatPriority(p, 2, "a", "b")
		require.Equal(t, 2, pairLedgerCount(p, engine, "a", "m"), "the snapshot does not wipe the ledger")

		// A counted-only release under a stale generation still clears the ledger
		// and touches neither claims nor totals.
		p.releaseReservation(first)
		assert.Equal(t, 1, pairLedgerCount(p, engine, "a", "m"),
			"the stale counted-only release decrements the ledger exactly once")
		assert.Zero(t, reservationCount(p, "a"), "the counted-only release touches no node-total claim")

		p.releaseReservation(second)
		assert.Zero(t, pairLedgerCount(p, engine, "a", "m"), "the last dispatch drains the cell")
		assert.Zero(t, livePairCells(p), "no phantom cell is left behind")
	})
}

// TestMoveReservation_CountFollowsTheServingNodeAcrossASnapshot is R2A-15's
// failover pin. Failover moves a dispatch to the node that actually served it.
// When an intervening snapshot retired the dispatch's claim, the ledger count
// must still follow the server — the old cell clears and the new one notes —
// because the ledger is a measurement, not a claim.
func TestMoveReservation_CountFollowsTheServingNodeAcrossASnapshot(t *testing.T) {
	p := prProxy(t, "a", "b")
	engine := p.soleFacade().profile.Name
	flatPriority(p, 1, "a", "b")

	_, held := p.reserveCandidate(p.soleFacade(), "m", reservationCandidates("a", "b"))
	require.True(t, held.held, "the dispatch reserved")
	from := held.nodeID
	to := "a"
	if from == to {
		to = "b"
	}
	require.Equal(t, 1, pairLedgerCount(p, engine, from, "m"), "the dispatch is in flight on the chosen node")

	// A snapshot retires the claim but leaves the live count alone.
	flatPriority(p, 2, "a", "b")
	require.Zero(t, reservationCount(p, from), "the snapshot clears the claim")
	require.Equal(t, 1, pairLedgerCount(p, engine, from, "m"), "the snapshot does not wipe the ledger")

	// Failover moves the dispatch. The count follows the server even though the
	// claim was retired by the snapshot.
	moved := p.moveReservation(held, to)
	require.Equal(t, to, moved.nodeID, "the move re-points the dispatch")
	assert.Zero(t, pairLedgerCount(p, engine, from, "m"), "the refusing node must not keep the count")
	assert.Equal(t, 1, pairLedgerCount(p, engine, to, "m"), "the serving node holds the count")

	// Releasing the moved dispatch drains the serving cell.
	p.releaseReservation(moved)
	assert.Zero(t, pairLedgerCount(p, engine, to, "m"), "the release retires the serving cell")
	assert.Zero(t, livePairCells(p), "the chain leaves nothing behind")
}

// CP2 finding A, abort paths: a pinned dispatch whose upstream dies
// mid-stream unwinds the handler with panic(http.ErrAbortHandler) — the one
// abort no in-process call can reach, because ReverseProxy only panics when
// the server context says it may. The count must be live while the request is
// genuinely in flight, and the release the handler's defer owns must clear it
// immediately on the unwind: no sweep, no phantom. The reap stays a backstop
// of last resort. Snapshots no longer reseed anything — under R2A-15 the
// release itself is the guarantee.
func TestHandleHTTP_AbortedPinnedRequestLeavesNoLedgerEntry(t *testing.T) {
	// A raw listener rather than httptest, so the abrupt close is exact: a
	// chunked response that stops without its terminating zero-length chunk,
	// which is what the proxy sees when an engine is killed mid-generation.
	upLn, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err, "listen upstream")
	defer upLn.Close()
	// arrived fires once the partial chunk is out; proceed releases the
	// abrupt close. Holding between them is what lets the test read the
	// ledger while the request is in flight.
	arrived := make(chan struct{}, 1)
	proceed := make(chan struct{})
	go func() {
		for {
			conn, err := upLn.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				req, err := http.ReadRequest(bufio.NewReader(c))
				if err != nil {
					c.Close()
					return
				}
				_, err = io.Copy(io.Discard, req.Body)
				assert.NoError(t, err)
				_, err = io.WriteString(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n")
				assert.NoError(t, err)
				chunk := `{"response":"partial tokens","done":false}`
				_, err = fmt.Fprintf(c, "%x\r\n%s\r\n", len(chunk), chunk)
				assert.NoError(t, err)
				select {
				case arrived <- struct{}{}:
				default:
				}
				<-proceed
				c.Close()
			}(conn)
		}
	}()

	tc := anyCase(t)
	rec := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "node-a", "http://"+upLn.Addr().String(), tc.advertisedModel))
	p := newTestProxy(tc.profile, NewCodec(rec), disc, tc.profile.FacadePort)
	// The hub's dominant shape: the facade's client is pinned to the node,
	// with no scheduler baseline and no frame in play.
	p.soleFacade().SetSelected("node-a")

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err, "listen proxy")
	srv := &http.Server{Handler: http.HandlerFunc(p.soleFacade().handleHTTP)}
	go func() { _ = srv.Serve(ln) }()
	defer srv.Close()

	conn, err := net.Dial("tcp", ln.Addr().String())
	require.NoError(t, err, "dial proxy")
	defer conn.Close()

	body := tc.inferenceBody()
	reqText := fmt.Sprintf("POST %s HTTP/1.1\r\n", tc.inferencePath) +
		"Host: localhost\r\n" +
		"Content-Type: application/json\r\n" +
		fmt.Sprintf("Content-Length: %d\r\n", len(body)) +
		"\r\n" + body
	_, err = conn.Write([]byte(reqText))
	require.NoError(t, err, "write request")

	// Keep the client healthy: a failed write would cancel the context and
	// cover the abort path this test is about.
	go func() { _, _ = io.Copy(io.Discard, conn) }()

	select {
	case <-arrived:
	case <-time.After(5 * time.Second):
		require.FailNow(t, "the request never reached the upstream")
	}
	// The request is in flight at the upstream and the handler has not
	// unwound: the pinned dispatch must be counted right now, not merely
	// after the abort.
	assert.Equal(t, 1, livePairCells(p), "the pinned dispatch is counted while in flight")

	close(proceed)

	// The partial chunk closes without its terminating chunk: ReverseProxy
	// unwinds the handler with panic(http.ErrAbortHandler), and the release
	// the handler's defer owns runs on the way out.
	waitForCond(t, 5*time.Second, "the aborted pinned request's ledger entry to clear", func() bool {
		return livePairCells(p) == 0
	})
	// A truncated stream that had already committed a 2xx terminates as a
	// completion — which is what proves the abort path ran, not a normal end.
	require.Equal(t, 1, rec.count("workload:completed"), "the aborted request reported its terminal event")
}
