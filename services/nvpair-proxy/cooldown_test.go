// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// snapshotProxy returns a proxy whose discovery holds ids and whose scheduler
// snapshot ranks them in the order given, so the least-loaded pick is
// deterministic. Each test builds its own: reserveCandidate increments a
// reservation, so reusing one proxy across assertions would let accumulated load
// decide the second answer and the test would pass for the wrong reason.
func snapshotProxy(t *testing.T, ids ...string) *Proxy {
	t.Helper()
	p := prProxy(t, ids...)
	ranks := make([]schedulerwire.NodeRank, 0, len(ids))
	for _, id := range ids {
		ranks = append(ranks, schedulerwire.NodeRank{ID: id})
	}
	applySnapshot(p, schedulerwire.Priority{Nodes: ids, Ranks: ranks})
	return p
}

// TestResolveCandidates_CoolingGoesLast: a node that spent a full first-byte
// deadline without producing content is ordered behind the rest, overriding the
// priority list it would otherwise head.
func TestResolveCandidates_CoolingGoesLast(t *testing.T) {
	p := prProxy(t, "a", "b", "c")
	p.SetPriority([]string{"a", "b", "c"})
	assertOrder(t, candidateIDs(p), []string{"a", "b", "c"})

	p.noteNoFirstByte("a", time.Now())
	assertOrder(t, candidateIDs(p), []string{"b", "c", "a"})
}

// TestResolveCandidates_CoolingKeepsRelativeOrder: demotion is a stable
// partition, not a sort. The scheduler's ranking still decides within each group,
// so two cooling nodes stay in their own relative order at the back.
func TestResolveCandidates_CoolingKeepsRelativeOrder(t *testing.T) {
	p := prProxy(t, "a", "b", "c", "d")
	p.SetPriority([]string{"a", "b", "c", "d"})

	now := time.Now()
	p.noteNoFirstByte("a", now)
	p.noteNoFirstByte("c", now)
	assertOrder(t, candidateIDs(p), []string{"b", "d", "a", "c"})
}

// TestResolveCandidates_SoleCoolingCandidateStays: demotion never becomes
// exclusion. With one candidate the back is also the front, so a single-node
// cluster is unaffected by its own cooldown.
func TestResolveCandidates_SoleCoolingCandidateStays(t *testing.T) {
	p := prProxy(t, "a")
	p.noteNoFirstByte("a", time.Now())
	assertOrder(t, candidateIDs(p), []string{"a"})
}

// TestResolveCandidates_CooldownExpiresOnTime: the stamp lapses on its own, with
// no success required. A peer that went quiet and was never dispatched to again
// must not be held at the back forever, which is what would happen if only a
// first byte could clear it.
func TestResolveCandidates_CooldownExpiresOnTime(t *testing.T) {
	setForTest(t, &candidateCooldown, 50*time.Millisecond)

	p := prProxy(t, "a", "b")
	p.SetPriority([]string{"a", "b"})
	p.noteNoFirstByte("a", time.Now())
	assertOrder(t, candidateIDs(p), []string{"b", "a"})

	time.Sleep(100 * time.Millisecond)
	assertOrder(t, candidateIDs(p), []string{"a", "b"})
}

// TestResolveCandidates_FirstByteClearsCooldownEarly: a node that serves again
// is restored immediately rather than sitting out the rest of its window. A byte
// from the node is direct evidence about that node.
func TestResolveCandidates_FirstByteClearsCooldownEarly(t *testing.T) {
	p := prProxy(t, "a", "b")
	p.SetPriority([]string{"a", "b"})
	p.noteNoFirstByte("a", time.Now())
	assertOrder(t, candidateIDs(p), []string{"b", "a"})

	p.noteFirstByte("a")
	assertOrder(t, candidateIDs(p), []string{"a", "b"})
}

// TestResolveCandidates_ExplicitSelectionIsAlsoDemoted documents a deliberate
// choice rather than an accident: the demotion runs after all three ordering
// passes, so it also applies to an explicitly selected node.
//
// The selection is "this node first", not "this node only" — the rest of the
// list is still appended — so a demoted selection is still dispatched to once
// the healthy candidates are exhausted.
func TestResolveCandidates_ExplicitSelectionIsAlsoDemoted(t *testing.T) {
	p := prProxy(t, "a", "b")
	p.soleFacade().SetSelected("a")
	assertOrder(t, candidateIDs(p), []string{"a", "b"})

	p.noteNoFirstByte("a", time.Now())
	assertOrder(t, candidateIDs(p), []string{"b", "a"})
}

// TestReserveCandidate_UnchangedWithoutCooling pins the fast path: with nothing
// cooling, the least-loaded pick is exactly what it was. The balance invariants
// in reservation_test.go depend on this.
func TestReserveCandidate_UnchangedWithoutCooling(t *testing.T) {
	p := snapshotProxy(t, "a", "b")
	if got := reservedID(p, reservationCandidates("a", "b")); got != "a" {
		t.Fatalf("reserved %q, want the top-ranked %q with nothing cooling", got, "a")
	}
}

// TestReserveCandidate_SkipsCooling is why the demotion needs a second hook. The
// reserved head is chosen by load, not by list position, so the ordering in
// resolveCandidates does not reach it: without this skip a cooling node is put
// straight back at the front of the round it was just demoted from.
func TestReserveCandidate_SkipsCooling(t *testing.T) {
	p := snapshotProxy(t, "a", "b")
	p.noteNoFirstByte("a", time.Now())
	if got := reservedID(p, reservationCandidates("a", "b")); got != "b" {
		t.Fatalf("reserved %q, want %q: the cooling node was chosen as the head anyway", got, "b")
	}
}

// TestReserveCandidate_AllCoolingStillReserves: when every listed candidate is
// cooling there is nothing to prefer, and leaving the round unreserved would
// turn demotion into exclusion. The ordinary least-loaded pick takes over.
func TestReserveCandidate_AllCoolingStillReserves(t *testing.T) {
	p := snapshotProxy(t, "a", "b")
	now := time.Now()
	p.noteNoFirstByte("a", now)
	p.noteNoFirstByte("b", now)
	if got := reservedID(p, reservationCandidates("a", "b")); got != "a" {
		t.Fatalf("reserved %q, want the top-ranked %q when everything is cooling", got, "a")
	}
}

// TestHandleHTTP_StalledNodeIsNotPaidForTwice is the point of the whole change,
// and the assertion is the dispatch count rather than the candidate order: a
// reordering that still sent the next request into the same stall would pass an
// order-only test while costing the caller a second full first-byte deadline.
//
// The first request pays the stall once and fails over. The second must not
// reach the staller at all, so its hit count stays at one.
func TestHandleHTTP_StalledNodeIsNotPaidForTwice(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	forEachEngine(t, func(t *testing.T, tc engineCase) {
		stalled := newStalledEngine(t)
		var goodHits int
		good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			goodHits++
			_, _ = io.ReadAll(r.Body)
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"done":true}`)
		}))
		defer good.Close()

		disc := NewDiscovery()
		disc.AddManual(nodeForModel(t, "stalled", stalled.url, tc.advertisedModel))
		disc.AddManual(nodeForModel(t, "good", good.URL, tc.advertisedModel))
		p := testProxy(tc.profile, disc, tc.profile.FacadePort)
		// Priority rather than an explicit selection: this test is about the
		// cooldown, not about how a pin interacts with it.
		p.SetPriority([]string{"stalled", "good"})

		first := httptest.NewRecorder()
		p.soleFacade().handleHTTP(first, tc.inferenceRequest())
		if first.Code != http.StatusOK {
			t.Fatalf("first request status = %d, want 200 after failing over", first.Code)
		}
		if stalled.hits() != 1 {
			t.Fatalf("staller hits after the first request = %d, want 1", stalled.hits())
		}
		if got := candidateIDs(p); got[len(got)-1] != "stalled" {
			t.Fatalf("candidate order after the stall = %v, want the staller last", got)
		}

		second := httptest.NewRecorder()
		p.soleFacade().handleHTTP(second, tc.inferenceRequest())
		if second.Code != http.StatusOK {
			t.Fatalf("second request status = %d, want 200", second.Code)
		}
		if stalled.hits() != 1 {
			t.Errorf("staller hits after the second request = %d, want 1: the cooldown did not hold and the caller paid the stall twice", stalled.hits())
		}
		if goodHits != 2 {
			t.Errorf("healthy node served %d requests, want 2", goodHits)
		}
	})
}

// TestHandleHTTP_ClientHangupDoesNotCoolNode: the wait for headers has no cap,
// so a node can still be generating when the client gives up past the first-byte
// budget. That ends the attempt on the client's patience, which says nothing
// about the node, so it must not be demoted.
func TestHandleHTTP_ClientHangupDoesNotCoolNode(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	tc := anyCase(t)
	withhold := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		<-r.Context().Done() // never sends headers on its own
	}))
	defer withhold.Close()

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "withhold", withhold.URL, tc.advertisedModel))
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	time.AfterFunc(3*testFirstBodyTimeout, cancel)
	p.soleFacade().handleHTTP(httptest.NewRecorder(), tc.inferenceRequest().WithContext(ctx))

	if cooling := p.coolingSet(time.Now()); cooling["withhold"] {
		t.Errorf("cooling set = %v after a client hangup, want the node not cooled", cooling)
	}
}

// The three tests below are the cooldown half of §6.11(1), whose 429 half
// lives in dispatch_test.go: a first-content timeout must not cool a node for
// the crime of being honestly full. The stamp site is the post-attempt guard
// in handleHTTP — every path that spends a first-content budget without
// content reaches it, the full-timeout path and the silence-bound trip alike.

// TestFirstContentTimeout_KnownSaturatedSkipsDemotion: a busy-but-healthy
// owner — a fresh record stating its ceiling fully in use — that times out
// behind its own queue is not a broken node. The wait ended on the node's
// stated ceiling, which is the node telling the truth about itself, so no
// demotion stamp may ride away with it: the next request's candidate set
// still heads the busy owner.
func TestFirstContentTimeout_KnownSaturatedSkipsDemotion(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	tc := anyCase(t)
	stalled := newStalledEngine(t)
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer good.Close()

	disc := NewDiscovery()
	busy := nodeForModel(t, "busy", stalled.url, tc.advertisedModel)
	// One slot, both in use, stamped now: the owner states it is full.
	busy.Capacity = freshCapacity(1, 1)
	disc.AddManual(busy)
	disc.AddManual(nodeForModel(t, "good", good.URL, tc.advertisedModel))
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	// Priority rather than an explicit selection: this test is about the
	// cooldown, not about how a pin interacts with it.
	p.SetPriority([]string{"busy", "good"})

	first := httptest.NewRecorder()
	p.soleFacade().handleHTTP(first, tc.inferenceRequest())
	if first.Code != http.StatusOK {
		t.Fatalf("first request status = %d, want 200 after failing over to the healthy owner", first.Code)
	}
	if stalled.hits() != 1 {
		t.Fatalf("busy owner hits = %d, want 1: the timeout the stamp site reads never happened", stalled.hits())
	}

	if cooling := p.coolingSet(time.Now()); cooling["busy"] {
		t.Errorf("cooling set = %v after a first-content timeout on a known-full owner, want no stamp: saturation is a capacity fact, not a broken node", cooling)
	}

	// The next request's candidate set still heads the busy owner; a stamp
	// would have demoted it behind the healthy peer.
	assertOrder(t, candidateIDs(p), []string{"busy", "good"})
}

// TestFirstContentTimeout_UnknownCeilingStillDemotes pins the stage-1
// behavior unchanged: a ceiling that was never stated is no opinion about
// saturation, so a timeout on an unknown-ceiling node still takes the
// demotion stamp — unknown never skips (Review Focus 2).
func TestFirstContentTimeout_UnknownCeilingStillDemotes(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	tc := anyCase(t)
	stalled := newStalledEngine(t)
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer good.Close()

	disc := NewDiscovery()
	quiet := nodeForModel(t, "quiet", stalled.url, tc.advertisedModel)
	// A fresh record that states usage but no ceiling: unknown, never
	// saturated. (Fresh so the only unknown is the missing ceiling, not age.)
	quiet.Capacity = &noderec.EngineCapacity{
		Engine:         tc.profile.Name,
		SlotsInUse:     capacityInt(1),
		ObservedAtUnix: time.Now().Unix(),
	}
	disc.AddManual(quiet)
	disc.AddManual(nodeForModel(t, "good", good.URL, tc.advertisedModel))
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"quiet", "good"})

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	if rec.Code != http.StatusOK {
		t.Fatalf("request status = %d, want 200 after failing over to the healthy owner", rec.Code)
	}
	if stalled.hits() != 1 {
		t.Fatalf("quiet owner hits = %d, want 1: the timeout the stamp site reads never happened", stalled.hits())
	}

	// The stamp stands: an unknown ceiling earns no exemption.
	assertOrder(t, candidateIDs(p), []string{"good", "quiet"})
}

// TestStaleSaturatedRecord_StillDemotes is Review Focus 2's mirror on the
// stamp side: a record that stated full but aged past capacityFreshness
// reads as unknown at stamp time, so the exemption never fires on a stale
// opinion and the timeout still takes the demotion stamp.
func TestStaleSaturatedRecord_StillDemotes(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	tc := anyCase(t)
	stalled := newStalledEngine(t)
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer good.Close()

	disc := NewDiscovery()
	aged := nodeForModel(t, "aged", stalled.url, tc.advertisedModel)
	// Stated full, but the receipt stamp is old enough that the record no
	// longer says anything believable.
	aged.Capacity = freshCapacity(1, 1)
	aged.Capacity.ObservedAtUnix = time.Now().Add(-capacityFreshness - time.Second).Unix()
	disc.AddManual(aged)
	disc.AddManual(nodeForModel(t, "good", good.URL, tc.advertisedModel))
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"aged", "good"})

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	if rec.Code != http.StatusOK {
		t.Fatalf("request status = %d, want 200 after failing over to the healthy owner", rec.Code)
	}
	if stalled.hits() != 1 {
		t.Fatalf("aged owner hits = %d, want 1: the timeout the stamp site reads never happened", stalled.hits())
	}

	// Unknown at stamp time ⇒ stamp as stage 1 did.
	assertOrder(t, candidateIDs(p), []string{"good", "aged"})
}

// The three tests below are the discriminating pins for the stamp site's
// record source: the exemption must judge the node's LIVE record, read from
// discovery at stamp time — not the candidate's resolve-time snapshot, which
// a full-budget attempt has usually aged past belief. Each pin flips the live
// record mid-attempt (from the engine's own request handler, so the swap
// lands deterministically after resolution and before the stamp guard), which
// makes the pins fail under a frozen-record reading at ANY timing regime.

// TestFirstContentTimeout_LiveFullRecordSkipsDemotionWhenFrozenSaidFree:
// the resolve-time record says FREE — one slot, none in use — but the
// engine's next honest sample, stored while the attempt is in flight, says
// FULL. Saturation at demotion time is a fact about the node now, so the
// skip follows the live record: no stamp, and the owner stays at the head of
// the next request's candidate set.
func TestFirstContentTimeout_LiveFullRecordSkipsDemotionWhenFrozenSaidFree(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	tc := anyCase(t)
	disc := NewDiscovery()
	var attempts atomic.Int32
	var stalling *httptest.Server
	var swapRecord func()
	stalling = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts.Add(1)
		_, _ = io.ReadAll(r.Body)
		if swapRecord != nil {
			swapRecord() // the engine's next directory sample lands mid-attempt
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if f, ok := w.(http.Flusher); ok {
			f.Flush() // headers on the wire, body still empty
		}
		<-r.Context().Done()
	}))
	defer stalling.Close()

	busy := nodeForModel(t, "busy", stalling.URL, tc.advertisedModel)
	// The resolve-time record: a free slot.
	busy.Capacity = freshCapacity(1, 0)
	disc.AddManual(busy)

	full := nodeForModel(t, "busy", stalling.URL, tc.advertisedModel)
	full.Capacity = freshCapacity(1, 1)
	swapRecord = func() { disc.AddManual(full) }

	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer good.Close()
	disc.AddManual(nodeForModel(t, "good", good.URL, tc.advertisedModel))

	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"busy", "good"})

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	if rec.Code != http.StatusOK {
		t.Fatalf("request status = %d, want 200 after failing over to the healthy owner", rec.Code)
	}
	if got := attempts.Load(); got != 1 {
		t.Fatalf("busy owner attempts = %d, want 1: the timeout the stamp site reads never happened", got)
	}

	// The live record at stamp time stated FULL: saturation is a capacity
	// fact, so no stamp — whatever the resolve-time record said.
	if cooling := p.coolingSet(time.Now()); cooling["busy"] {
		t.Errorf("cooling set = %v, want no stamp: the live record stated full at stamp time", cooling)
	}
	assertOrder(t, candidateIDs(p), []string{"busy", "good"})
}

// TestFirstContentTimeout_LiveFreeRecordStillTakesStampWhenFrozenSaidFull
// is the other side of the source question: the resolve-time record says
// FULL, but the engine's next honest sample says FREE. The exemption is only
// for a node saturated NOW, so the first-content timeout takes the demotion
// stamp as stage 1 did.
func TestFirstContentTimeout_LiveFreeRecordStillTakesStampWhenFrozenSaidFull(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	tc := anyCase(t)
	disc := NewDiscovery()
	var attempts atomic.Int32
	var stalling *httptest.Server
	var swapRecord func()
	stalling = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts.Add(1)
		_, _ = io.ReadAll(r.Body)
		if swapRecord != nil {
			swapRecord()
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		<-r.Context().Done()
	}))
	defer stalling.Close()

	busy := nodeForModel(t, "busy", stalling.URL, tc.advertisedModel)
	// The resolve-time record: full.
	busy.Capacity = freshCapacity(1, 1)
	disc.AddManual(busy)

	free := nodeForModel(t, "busy", stalling.URL, tc.advertisedModel)
	free.Capacity = freshCapacity(1, 0)
	swapRecord = func() { disc.AddManual(free) }

	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer good.Close()
	disc.AddManual(nodeForModel(t, "good", good.URL, tc.advertisedModel))

	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"busy", "good"})

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	if rec.Code != http.StatusOK {
		t.Fatalf("request status = %d, want 200 after failing over to the healthy owner", rec.Code)
	}
	if got := attempts.Load(); got != 1 {
		t.Fatalf("busy owner attempts = %d, want 1: the timeout the stamp site reads never happened", got)
	}

	// The live record at stamp time read FREE: the exemption does not apply,
	// and the stamp stands.
	if cooling := p.coolingSet(time.Now()); !cooling["busy"] {
		t.Errorf("cooling set = %v, want a stamp: the live record read free at stamp time", cooling)
	}
	assertOrder(t, candidateIDs(p), []string{"good", "busy"})
}

// TestFirstContentTimeout_NodeGoneAtStampTimeStillTakesStamp: the node
// leaves discovery while its attempt is in flight, so at stamp time there is
// no record to read. Absence is unknown, never an exemption: the stamp stands
// for the timeout as stage 1 did.
func TestFirstContentTimeout_NodeGoneAtStampTimeStillTakesStamp(t *testing.T) {
	setForTest(t, &firstBodyTimeout, testFirstBodyTimeout)

	tc := anyCase(t)
	disc := NewDiscovery()
	var attempts atomic.Int32
	var stalling *httptest.Server
	var swapRecord func()
	stalling = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts.Add(1)
		_, _ = io.ReadAll(r.Body)
		if swapRecord != nil {
			swapRecord()
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		<-r.Context().Done()
	}))
	defer stalling.Close()

	busy := nodeForModel(t, "busy", stalling.URL, tc.advertisedModel)
	// The resolve-time record: full — a frozen reading would hand this node
	// the exemption.
	busy.Capacity = freshCapacity(1, 1)
	disc.AddManual(busy)

	swapRecord = func() { disc.RemoveManual("busy") }

	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer good.Close()
	disc.AddManual(nodeForModel(t, "good", good.URL, tc.advertisedModel))

	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"busy", "good"})

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	if rec.Code != http.StatusOK {
		t.Fatalf("request status = %d, want 200 after failing over to the healthy owner", rec.Code)
	}
	if got := attempts.Load(); got != 1 {
		t.Fatalf("busy owner attempts = %d, want 1: the timeout the stamp site reads never happened", got)
	}

	// Gone at stamp time: unknown ⇒ stamp as stage 1 did.
	if cooling := p.coolingSet(time.Now()); !cooling["busy"] {
		t.Errorf("cooling set = %v, want a stamp: a node gone from discovery reads as unknown", cooling)
	}
}
