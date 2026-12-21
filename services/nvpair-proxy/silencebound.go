// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The silence bound (amendment 1(ii)): a request dispatched to a node that
// STATES free slots for a LOADED model does not wait the full first-byte
// timeout when the engine goes silent. Silence on a node that claims capacity
// is evidence of trouble — the node has a slot for the request and produced
// nothing — so the attempt's first-content wait is bounded by
// max(silenceBoundFloor, silenceBoundEmaFactor × the pair's TTFB EMA).
// Everywhere else the full firstBodyTimeout is preserved: a cold load is real
// work rather than a stall and cannot be told apart from a queue wait from
// outside the engine, and an unknown ceiling gets no opinion — absent is never
// zero.
//
// The bound and its sampler are advisory and proxy-local, like the ledgers
// they sit beside: they never become a scheduler input.

import (
	"time"

	"nvpair-shared/noderec"
)

// silenceBoundFloor is the shortest silence bound a known-free loaded owner
// gets, whatever its observed TTFB says (ruling R44: the floor of 45 s stands
// when no samples exist). It is set on its own, not derived from
// firstBodyTimeout.
//
// It is a var (not a const) only so a test can shorten it; production never
// reassigns it.
var silenceBoundFloor = 45 * time.Second

// silenceBoundEmaFactor is how many samples' worth of the observed TTFB EMA
// the bound allows (ruling R44: max(45 s, 4 × TTFB EMA)).
const silenceBoundEmaFactor = 4

// ttfbEmaAlpha is how far each new sample moves the mean toward the new
// observation: 0.5, one sample's half-life, so an engine that slows down
// widens its bound within a couple of requests rather than lagging behind a
// full average.
const ttfbEmaAlpha = 0.5

// ttfbEma is the observed time-to-first-byte exponential moving average for
// one (engine, node, model) triple, with the number of samples behind it. The
// first sample seeds the mean; each later sample moves it halfway toward the
// new observation (ttfbEmaAlpha). Samples are recorded at each successful
// first content (notePairTtfb) and read by the silence bound and the
// Retry-After computations.
type ttfbEma struct {
	meanMs  float64
	samples int
}

// notePairTtfb records one successful first-content sample on
// (engine, nodeID, model). The commit point in the attempt loop is the only
// place a real TTFB exists, so it is where the sampler is fed. It is the
// write side of the same ledger notePairDispatchLocked maintains — same
// dispatchPair key, same lock — and feeds both the silence bound and the
// Retry-After computations.
func (p *Proxy) notePairTtfb(engine, nodeID, model string, sampleMs float64) {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.ttfbEmas == nil {
		p.ttfbEmas = make(map[dispatchPair]ttfbEma)
	}
	key := dispatchPair{engine: engine, nodeID: nodeID, model: model}
	p.stampPairTouchLocked(key)
	ema := p.ttfbEmas[key]
	if ema.samples == 0 {
		ema.meanMs = sampleMs
	} else {
		ema.meanMs += ttfbEmaAlpha * (sampleMs - ema.meanMs)
	}
	ema.samples++
	p.ttfbEmas[key] = ema
}

// silenceBound returns the first-content budget for one inference attempt,
// reporting ok=false for every case where the full firstBodyTimeout stands.
//
// A bound applies only when the record is fresh enough to be believed — the
// nodeKnownFull/freshSlotCeiling discipline: an aged record reads as unknown,
// never as a frozen opinion — the ceiling is known, free slots are stated and
// positive (a nil SlotsInUse is free-unknown, not free), and the model's row
// says Loaded: a load in progress is real work, not silence (Review Focus 4).
//
// With a bound the budget is max(silenceBoundFloor, silenceBoundEmaFactor ×
// the pair's TTFB EMA); with no samples the floor stands alone (ruling R44).
func (p *Proxy) silenceBound(engine, nodeID, model string, row noderec.ModelEntry, cap *noderec.EngineCapacity) (time.Duration, bool) {
	now := time.Now()
	if cap == nil || cap.SlotsTotal == nil || cap.SlotsInUse == nil || cap.ObservedAtUnix <= 0 {
		return 0, false
	}
	if now.Sub(time.Unix(cap.ObservedAtUnix, 0)) > capacityFreshness {
		return 0, false
	}
	if *cap.SlotsTotal <= 0 {
		// A stated zero is no bound: the same unknown as an unstated one
		// (freshSlotCeiling's rule).
		return 0, false
	}
	if *cap.SlotsInUse >= *cap.SlotsTotal {
		// At or over the ceiling: no free slot, so silence here is a queue
		// wait, which §6.9 says to wait on.
		return 0, false
	}
	if !row.Loaded {
		// A cold load is not silence: it cannot be told from a queue wait
		// from outside the engine, so the full budget stands.
		return 0, false
	}
	ema := p.ttfbEMA(engine, nodeID, model)
	return max(silenceBoundFloor, silenceBoundEmaFactor*ema), true
}

// capacityModelRow returns the node's capacity record row for one model under
// the profile's normalization, the same matching rule the ownership gate
// (nodeAdvertisesModel) applies to its rows: the request's spelling and the
// engine's spelling of one model must find each other.
func capacityModelRow(profile engineProfile, n Node, model string) (noderec.ModelEntry, bool) {
	requested := profile.normalizeModel(model)
	if requested == "" {
		return noderec.ModelEntry{}, false
	}
	for _, entry := range capacityRows(n) {
		if profile.normalizeModel(entry.Name) == requested {
			return entry, true
		}
	}
	return noderec.ModelEntry{}, false
}
