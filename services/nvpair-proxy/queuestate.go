// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// Admission-queue truth upstream (spec §6.9; ruling R2A-22).
//
// The estimator cannot infer queue state from engine occupancy — five live
// drives proved that (the checkpoint-2 drive-5 record). The queue's real
// owner is this process: the pairInFlight ledger counts every dispatch,
// freshSlotCeiling is the bound the node states, and awaitLocalSlot is where
// a wait is actually imposed. This file publishes that trio to the scheduler
// as scheduler:queue-state notifications, one per (engine, node, model).
//
// What is never true here:
//
//   - Emission never perturbs a request. Ledger writers only ping a
//     coalescing channel; all reading, sequencing, and writing happen on the
//     emitter goroutine, a failed codec write is logged and retried on a
//     tick, and no request path calls into this file except to record a
//     measured wait (a µs of map surgery under a lock it already knows).
//   - Absent is not zero (R2A-22). No fresh stated ceiling ⇒ no ceiling key;
//     no wait observed inside queueWaitStatementWindow ⇒ no waitEmaMs key.
//     Only the drained pair's final inFlightPair 0 is spoken as a zero, and
//     it is the last statement of its pair — the consumer reads silence
//     after it as absent once its own window closes.
//   - Facts, not events. The pass reads the live truth, so a dropped wake
//     defers a statement to the heartbeat; nothing is lost, because nothing
//     rides on counting the edges.
//   - The two new stores are bounded by the same reaper as the other ledgers
//     (see reapLedgers): a pair idle past ledgerIdleTTL rotates its wait EMA
//     and its emission bookkeeping out.

import (
	"cmp"
	"context"
	"log/slog"
	"slices"
	"time"

	"nvpair-shared/schedulerwire"
)

const (
	// queueWaitEmaAlpha smooths measured admission waits: 0.3, so one wait
	// sample moves the number by less than a third. The TTFB EMA (silence
	// bound) deliberately moves by half a sample per sample because a
	// stalling engine must widen its bound within a request or two; this
	// number feeds a scheduler price for joining a queue, where a single
	// unusual wave must not swing the estimate — and with α = 0.3 the last
	// ~5 samples still carry the signal, which is the whole point of the
	// "recent" in R2A-22's WaitEmaMs.
	// P-B9-adjacent: like every other fact this process reports upstream,
	// the wait is a duration alone — no request identity, no content, and
	// nothing a queued request contained.
	queueWaitEmaAlpha = 0.3
)

var (
	// queueStateEmitFloor is P-B10's throttle: the minimum interval between
	// two statements of one pair. The quantum is slotWaitPollInterval's own
	// 250 ms — how fast this proxy's admission loop re-reads the ledger —
	// so the emitter never states facts faster than the waiters beside it
	// can observe them. Against the drives' dispatch cadence: a ladder
	// request lives ~1–5 s, the queue peak the scheduler must see to price a
	// joining request lives at least as long as one in-flight request, and
	// 250 ms samples that peak 4–20× over. The floor coalesces edges; a
	// held statement is owed and goes out when the floor passes, so the
	// floor bounds write volume and never truth.
	//
	// It is a var (not a const) only so a test can shorten it; production
	// never reassigns it.
	queueStateEmitFloor = 250 * time.Millisecond

	// queueStateHeartbeat is P-B10's other half: how often every live pair
	// is re-stated even when nothing moved. Edges carry facts; the heartbeat
	// keeps them believed. It re-opens the consumer's freshness window for a
	// pair whose single long request never moves the count, and it self-heals
	// a statement lost on the best-effort link. At 5 s it is 20 floors apart
	// from the edge path — churn costs edges, not heartbeats — and it lets
	// the consumer anchor its window to heartbeat + slack with room for two
	// missed beats (P-B11, on the scheduler's side of that contract).
	//
	// It is a var (not a const) only so a test can lengthen it; production
	// never reassigns it.
	queueStateHeartbeat = 5 * time.Second

	// queueWaitStatementWindow is the "over the recent window" of R2A-22's
	// WaitEmaMs: a wait sample older than this, with nothing newer behind
	// it, describes a queue that has since been drained or re-shaped — so
	// the key goes absent, never frozen at the last number. Two minutes is
	// ~20–40 ladder request lives: a pair still admitting rounds re-measures
	// far inside it (every wave that overflows a ceiling folds a sample per
	// waiting request), while a pair that has been wait-silent for minutes
	// is not described by a minutes-old wait. The evidence itself is kept —
	// the ledger reap owns rotation — only the statement goes quiet.
	queueWaitStatementWindow = 2 * time.Minute
)

// slotWaitEma is one pair's smoothed measured admission wait: how long this
// proxy held a request at awaitLocalSlot before letting it dispatch, over the
// samples the bound actually imposed. The first sample seeds the mean; each
// later one moves it by queueWaitEmaAlpha. Only waits that LED to admission
// are folded — a wait that ended in the request's deadline was bounded by
// that deadline, not by this pair's queue, and pricing a joiner on it would
// blame the queue for the client leaving.
//
// A measured wait overshoots the true one by at most one poll interval (the
// release is noticed on the next read, never at the instant): the number is
// an upper bound on what a waiter paid, which is the direction a wait price
// must err in.
type slotWaitEma struct {
	meanMs  float64
	samples int
	// lastAt is the newest sample's instant; it decides whether the pair may
	// still STATE the wait (queueWaitStatementWindow).
	lastAt time.Time
}

// noteSlotWait folds one admitted wait into the pair's EMA. It is called
// from awaitLocalSlot's admit return — a request path, by design: two map
// writes under the ledger lock it just read, so the measurement lands
// beside the ledger it measures and cannot perturb anything else.
func (p *Proxy) noteSlotWait(key dispatchPair, waited time.Duration) {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.slotWaits == nil {
		p.slotWaits = make(map[dispatchPair]slotWaitEma)
	}
	p.stampPairTouchLocked(key)
	ema := p.slotWaits[key]
	ms := float64(waited) / float64(time.Millisecond)
	if ema.samples == 0 {
		ema.meanMs = ms
	} else {
		ema.meanMs += queueWaitEmaAlpha * (ms - ema.meanMs)
	}
	ema.samples++
	ema.lastAt = time.Now()
	p.slotWaits[key] = ema
}

// queueEmitState is the emitter's own memory of one pair: how far its
// sequence has run, what the last statement said, and whether the final
// drain zero has already gone out. Change detection against the remembered
// statement is what keeps a heartbeat honest (an unchanged pair restates on
// the heartbeat, not per wake) and a drained pair silent.
//
// It is written only by emitQueueStates (the emitter goroutine) under
// priorityMu; the ledger writers merely wake the emitter.
type queueEmitState struct {
	seq        uint64
	lastEmitAt time.Time

	lastInFlight int
	ceilingKnown bool
	ceiling      int
	waitKnown    bool
	waitMs       float64

	// drained records "the final zero has been stated"; a fresh dispatch
	// clears it and the pair's live epoch is sequenced on.
	drained bool
}

// signalQueueEmitter pings the emitter after anything that could change a
// pair's statement — a ledger note or clear, or a node's capacity record
// landing. The send is non-blocking by construction: the pass re-reads live
// truth on every wake, so a coalesced ping cannot drop a fact, and the
// callers (dispatch paths among them) never wait on the emitter.
func (p *Proxy) signalQueueEmitter() {
	select {
	case p.queueWake <- struct{}{}:
	default:
	}
}

// queueCeilingsAt reads the stated slot ceiling for each candidate pair's
// node, once per (engine, node). Discovery is read outside the ledger lock,
// exactly as every other discovery read is done (reapLedgers' doctrine), and
// an engine with no facade left in this process states nothing.
func (p *Proxy) queueCeilingsAt(candidates []dispatchPair, now time.Time) map[dispatchPair]*int {
	ceilings := make(map[dispatchPair]*int, len(candidates))
	byNode := make(map[[2]string]*int, len(candidates))
	for _, key := range candidates {
		id := [2]string{key.engine, key.nodeID}
		ceiling, read := byNode[id]
		if !read {
			ceiling = nil
			if f := p.facadeFor(key.engine); f != nil {
				if node, ok := f.discovery.Get(key.nodeID); ok {
					if slots, known := freshSlotCeiling(node, now); known {
						kept := slots
						ceiling = &kept
					}
				}
			}
			byNode[id] = ceiling
		}
		ceilings[key] = ceiling
	}
	return ceilings
}

// emitQueueStates runs one emission pass and reports the delay after which a
// held statement is owed (0 when nothing was deferred). A statement is owed
// when its facts changed inside queueStateEmitFloor — held, not dropped; the
// retry tick restates it — or when a write failed, because a drained pair's
// final zero especially must not be lost to one closed pipe: the consumer
// cannot tell "still queued" from "quiet" until that zero arrives or its own
// window closes.
//
// The pass reads live truth, never events: candidates are the pairs with a
// ledger count now plus the drained-but-not-yet-silent ones still owed
// their final zero. It decides every payload under one lock cycle (so per-key Seq
// is monotonic by construction), commits the bookkeeping, and only then
// writes, outside the lock.
func (p *Proxy) emitQueueStates(now time.Time) (retryIn time.Duration) {
	// Phase 1 (ledger lock): who has live state, and which drained pairs are
	// still owed a final zero.
	p.priorityMu.RLock()
	candidates := make([]dispatchPair, 0, len(p.pairInFlight))
	for key, count := range p.pairInFlight {
		if count > 0 {
			candidates = append(candidates, key)
		}
	}
	for key, state := range p.queueEmit {
		if state.lastInFlight > 0 && !state.drained && p.pairInFlight[key] == 0 {
			candidates = append(candidates, key)
		}
	}
	p.priorityMu.RUnlock()
	if len(candidates) == 0 {
		return 0
	}
	slices.SortFunc(candidates, func(a, b dispatchPair) int {
		return cmp.Or(
			cmp.Compare(a.engine, b.engine),
			cmp.Compare(a.nodeID, b.nodeID),
			cmp.Compare(a.model, b.model),
		)
	})
	candidates = slices.Compact(candidates)

	// Phase 2 (no ledger lock): the ceilings, discovery-first.
	ceilings := p.queueCeilingsAt(candidates, now)

	// Phase 3 (ledger lock): decide, sequence, and commit; the writes come
	// after, never holding the lock across a codec.
	type pending struct {
		key     dispatchPair
		prev    queueEmitState
		next    queueEmitState
		payload schedulerwire.QueueState
	}
	out := make([]pending, 0, len(candidates))
	p.priorityMu.Lock()
	if p.queueEmit == nil {
		p.queueEmit = make(map[dispatchPair]queueEmitState)
	}
	for _, key := range candidates {
		count := p.pairInFlight[key]
		state, existed := p.queueEmit[key]
		if count == 0 && (!existed || state.lastInFlight == 0 || state.drained) {
			// Nothing live and nothing owed: the pair is not in this
			// conversation (anymore).
			continue
		}
		waitKnown, waitMs := false, 0.0
		if ema, ok := p.slotWaits[key]; ok && ema.samples > 0 && now.Sub(ema.lastAt) <= queueWaitStatementWindow {
			waitKnown, waitMs = true, ema.meanMs
		}
		ceiling := ceilings[key]
		if count > 0 && state.drained {
			// A drained pair went live again before its silence was booked:
			// the live epoch is stated on, not suppressed as "already quiet".
			state.drained = false
		}
		ceilingStated := ceiling != nil
		changed := count != state.lastInFlight ||
			ceilingStated != state.ceilingKnown ||
			(ceilingStated && *ceiling != state.ceiling) ||
			waitKnown != state.waitKnown ||
			(waitKnown && waitMs != state.waitMs)
		if existed && !changed && now.Sub(state.lastEmitAt) < queueStateHeartbeat {
			continue
		}
		if existed && now.Sub(state.lastEmitAt) < queueStateEmitFloor {
			owed := queueStateEmitFloor - now.Sub(state.lastEmitAt)
			if retryIn == 0 || owed < retryIn {
				retryIn = owed
			}
			continue
		}

		state.seq++
		next := state
		next.lastEmitAt = now
		next.lastInFlight = count
		next.ceilingKnown, next.ceiling = ceiling != nil, 0
		if ceiling != nil {
			next.ceiling = *ceiling
		}
		next.waitKnown, next.waitMs = waitKnown, waitMs
		next.drained = count == 0

		payload := schedulerwire.QueueState{
			Engine:          key.engine,
			Model:           key.model,
			HostUUID:        key.nodeID,
			InFlightPair:    count,
			Ceiling:         ceiling,
			Seq:             state.seq,
			EmittedAtUnixMs: now.UnixMilli(),
		}
		if waitKnown {
			ms := waitMs
			payload.WaitEmaMs = &ms
		}
		out = append(out, pending{key: key, prev: p.queueEmit[key], next: next, payload: payload})
		p.queueEmit[key] = next
	}
	p.priorityMu.Unlock()

	for _, item := range out {
		// Best-effort on the broker link, like every other notification this
		// process emits: a proxy that cannot state its queue still runs it.
		if err := p.codec.Notify(schedulerwire.MethodQueueState, item.payload); err != nil {
			slog.Debug("failed to report queue state",
				"engine", item.payload.Engine, "model", item.payload.Model,
				"node_id", item.payload.HostUUID, "in_flight_pair", item.payload.InFlightPair,
				"seq", item.payload.Seq, "err", err)
			// Un-book the failed statement so the retry tick restates it.
			// Within this one emitter goroutine nothing newer can have
			// landed since the commit, but the identity check keeps that
			// reasoning local instead of load-bearing.
			p.priorityMu.Lock()
			if live, ok := p.queueEmit[item.key]; ok && live.seq == item.next.seq {
				p.queueEmit[item.key] = item.prev
			}
			p.priorityMu.Unlock()
			if retryIn == 0 || queueStateEmitFloor < retryIn {
				retryIn = queueStateEmitFloor
			}
		}
	}
	return retryIn
}

// reapSlotWaitsLocked rotates out wait EMAs and emission bookkeeping for
// pairs the ledger has already forgotten. Caller holds priorityMu and has
// run the ledger sweep, so `idle` here means exactly what it means for the
// TTFB EMAs: no live count and no touch within ledgerIdleTTL. A live pair's
// state never rotates out — the consumer is still being told about it.
func (p *Proxy) reapSlotWaitsLocked(now time.Time) {
	idle := func(key dispatchPair) bool {
		if p.pairInFlight[key] > 0 {
			return false
		}
		touch, ok := p.pairTouch[key]
		return !ok || now.Sub(touch) >= ledgerIdleTTL
	}
	for key := range p.slotWaits {
		if idle(key) {
			delete(p.slotWaits, key)
		}
	}
	for key := range p.queueEmit {
		if idle(key) {
			delete(p.queueEmit, key)
		}
	}
}

// keepsPairTouchLocked reports whether a pair's remaining measurement stores
// still need its touch stamp — the stamp is what the idle rule above reads.
// Caller holds priorityMu.
func (p *Proxy) keepsPairTouchLocked(key dispatchPair) bool {
	if _, live := p.pairInFlight[key]; live {
		return true
	}
	if _, peak := p.observedPeakPair[key]; peak {
		return true
	}
	if _, ema := p.ttfbEmas[key]; ema {
		return true
	}
	if _, wait := p.slotWaits[key]; wait {
		return true
	}
	_, queued := p.queueEmit[key]
	return queued
}

// runQueueStateEmitter drives the emission passes until ctx is cancelled:
// the heartbeat, an edge wake, or a owed-statement retry tick. The passes are
// serialized on this goroutine, which is what makes per-key Seq monotonic
// without a second lock.
func (p *Proxy) runQueueStateEmitter(ctx context.Context) {
	beat := time.NewTicker(queueStateHeartbeat)
	defer beat.Stop()
	retry := time.NewTimer(time.Hour)
	defer retry.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-beat.C:
		case <-p.queueWake:
		case <-retry.C:
		}
		owed := p.emitQueueStates(time.Now())
		if !retry.Stop() {
			select {
			case <-retry.C:
			default:
			}
		}
		if owed > 0 {
			retry.Reset(owed)
		}
	}
}
