// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The bounded-in-flight suite (§6.9.1's load-bearing fifth): a candidate
// whose fresh capacity record states a ceiling holds PAIR's own dispatches
// for that (node, model) at the ceiling — waiting, never rejecting — while
// an unknown ceiling never holds at all. The 429 verdict (Task 7) fires
// before any of this: a known-saturated owner never reaches the wait.

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The core of the bounded fifth: a ceiling-1 owner admits one dispatch at a
// time. The second request is held on the ledger — not rejected, nothing is
// written to it while held — and the release of the first lets it through.
// The deadlock ruling is what makes this work: the wait counts the ledger
// before this request takes its own reservation, so a ceiling-1 owner is
// never held against itself.
func TestAwaitLocalSlot_HoldsThirdDispatchUntilRelease(t *testing.T) {
	tc := anyCase(t)
	setForTest(t, &slotWaitPollInterval, 2*time.Millisecond)
	// Short enough that a wait which never ends fails the test quickly
	// instead of idling for the production ten minutes.
	setForTest(t, &jobDeadline, 10*time.Second)

	// The fake engine states one slot and holds every request it receives
	// until released, so the first request keeps the single slot while the
	// second one starts.
	release := make(chan struct{})
	var unblock sync.Once
	unblockRequests := func() { unblock.Do(func() { close(release) }) }
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		<-release
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"done":true}`))
	}))
	t.Cleanup(srv.Close)
	// Registered after srv.Close so cleanup unblocks the handlers first
	// (cleanups run in reverse order); a blocked handler would hang Close.
	t.Cleanup(unblockRequests)

	disc := NewDiscovery()
	node := nodeForModel(t, "ceiling-one", srv.URL, tc.advertisedModel)
	// One slot, nothing in use: loaded, not saturated — the 429 verdict
	// passes and the request reaches the wait.
	node.Capacity = freshCapacity(1, 0)
	disc.AddManual(node)
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	// A scheduler baseline, so reservations — and with them the bounded
	// ledger — exist at all, and a frame so the claim lands in both the
	// per-key and the in-flight ledgers.
	p.SetPriority([]string{"ceiling-one"})
	applyModelFrame(t, p, tc.profile.Name, tc.requestedModel, 1, "ceiling-one")

	// Request one: dispatched, in flight, holding the single slot.
	rec1 := httptest.NewRecorder()
	done1 := make(chan struct{})
	go func() {
		defer close(done1)
		p.soleFacade().handleHTTP(rec1, tc.inferenceRequest())
	}()
	waitForCond(t, 2*time.Second, "the first dispatch to reach the engine", func() bool {
		return hits.Load() == 1
	})

	// Request two: starts against the same ceiling-1 owner and must be
	// held — the engine has received exactly one request, and the second
	// handler has written nothing.
	rec2 := httptest.NewRecorder()
	done2 := make(chan struct{})
	go func() {
		defer close(done2)
		p.soleFacade().handleHTTP(rec2, tc.inferenceRequest())
	}()
	// Wide enough for many poll cycles to (wrongly) proceed.
	time.Sleep(200 * time.Millisecond)
	assert.Equal(t, int32(1), hits.Load(), "the second dispatch must be held at the ceiling")
	select {
	case <-done2:
		require.Fail(t, "the second request ended while the first still held the slot")
	default:
	}

	// Release the first: its reservations retire, the wait sees a free
	// slot, and the second request is dispatched and completes.
	unblockRequests()
	<-done1
	<-done2
	assert.Equal(t, http.StatusOK, rec1.Code, "the first request completed")
	assert.Equal(t, http.StatusOK, rec2.Code, "the held request completed")
	assert.Equal(t, int32(2), hits.Load(), "releasing the first lets the second through")

	// Both requests ended: the ledgers drained, nothing left claimed.
	assert.Zero(t, reservationCount(p, "ceiling-one"), "node-total ledger")
	p.priorityMu.RLock()
	modelLeft := len(p.modelReservations)
	pairLeft := len(p.pairInFlight)
	p.priorityMu.RUnlock()
	assert.Zero(t, modelLeft, "per-key ledger")
	assert.Zero(t, pairLeft, "in-flight ledger")
}

// An unknown ceiling never holds: the wait primitive itself treats a
// ceiling of zero or less as "no stated bound" and returns at once, even
// with the ledger full. (The call site does not call this at all for an
// unstated ceiling; this is the backstop for every other caller.)
func TestAwaitLocalSlot_UnknownCeilingNeverHolds(t *testing.T) {
	tc := anyCase(t)
	p := prProxy(t, "a")
	key := modelKeyFor(tc.profile.Name, "m")
	// The ledger stands full: the only thing that can keep a call here from
	// returning at once is a stated bound, and there is none.
	seedModelReservation(p, "a", key, 5)

	neverHolds := func(name string, ceiling int) {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			result := make(chan error, 1)
			go func() { result <- p.awaitLocalSlot(ctx, "a", key, ceiling) }()
			select {
			case err := <-result:
				assert.NoError(t, err, "an unknown ceiling is never a bound")
			case <-time.After(2 * time.Second):
				require.FailNow(t, "awaitLocalSlot held against an unknown ceiling")
			}
		})
	}
	neverHolds("zero", 0)
	neverHolds("negative", -1)
}

// A client that has gone aborts the wait: the error ends the wait and the
// caller proceeds without dispatching — an abandoned request is not ours to
// answer. The ledger is full, so the context is the only thing that can end
// the wait.
func TestAwaitLocalSlot_CtxCancelAbortsWait(t *testing.T) {
	tc := anyCase(t)
	p := prProxy(t, "a")
	key := modelKeyFor(tc.profile.Name, "m")
	seedModelReservation(p, "a", key, 1)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := p.awaitLocalSlot(ctx, "a", key, 1)
	require.Error(t, err, "a cancelled context ends the wait")
	require.ErrorIs(t, err, context.Canceled)
}

// The call-site gate: a ceiling aged past capacityFreshness is unknown —
// the request dispatches straight through even with the ledger full above
// any ceiling a dead producer might have frozen (a dead producer must cost
// an opinion, not freeze one).
func TestBoundedInFlight_StaleCeilingNeverHolds(t *testing.T) {
	tc := anyCase(t)
	// A wrong wait would end at the deadline; keep that failure fast
	// instead of idling for the production ten minutes.
	setForTest(t, &jobDeadline, 2*time.Second)
	setForTest(t, &slotWaitPollInterval, 2*time.Millisecond)

	engineURL, hits := newCountingServer(t, http.StatusOK, `{"done":true}`)

	disc := NewDiscovery()
	node := nodeForModel(t, "aged", engineURL, tc.advertisedModel)
	node.Capacity = freshCapacity(1, 0)
	node.Capacity.ObservedAtUnix = time.Now().Add(-capacityFreshness - time.Second).Unix()
	disc.AddManual(node)
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"aged"})
	applyModelFrame(t, p, tc.profile.Name, tc.requestedModel, 1, "aged")
	// The ledger stands full above the (aged, unknown) ceiling: only the
	// freshness gate can keep this request from waiting.
	seedModelReservation(p, "aged", modelKeyFor(tc.profile.Name, tc.requestedModel), 5)

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())

	require.Equal(t, http.StatusOK, rec.Code, "status")
	require.Equal(t, 1, hits(), "the request dispatched without waiting on an unknown ceiling")
}
