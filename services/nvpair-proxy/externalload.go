// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// §6.7: detecting traffic that bypasses PAIR, in aggregate only.
//
// PAIR sees only its own dispatches. Traffic that reaches a node without
// passing through PAIR is invisible to every ledger here — but it is not
// invisible to the engine, which states its in-flight count per model, nor
// to PAIR's own requests to that node, whose TTFB rises while the node is
// busy with work that is not PAIR's. This file measures the bypass with two
// signals per (engine, node) and reports them as one operator-visible verdict:
//
//   - the gap: the engine's stated in_flight_engine minus PAIR's own
//     pairInFlight, per model the engine reports, sampled on the sweep and
//     windowed. A mean gap of at least one, sustained across at least 60 s of
//     samples, is the gap signal.
//   - the divergence: PAIR's own TTFB on the node — the sample-count-weighted
//     mean of the per-(engine, node, model) ttfbEmas, aggregated honestly
//     across models — rising at least 50% over a one-hour baseline EMA while
//     PAIR's own in-flight count on the node stays low. That is the TTFB
//     signal.
//
// Both must agree for "likely-external". Either input absent reads as unknown,
// never as zero: an engine that states no counter contributes no gap sample,
// and a node with no TTFB samples contributes no divergence. One signal alone
// never flags.
//
// Privacy is structural: the store is keyed by (engine, node) and holds only
// windowed gap samples and TTFB accumulators — no request id, no per-request
// model, no content. The diagnostics payload carries the two figures and the
// verdict and nothing else
// (TestExternalLoad_AggregatesNeverCarryRequestIdentity pins the shape).
//
// Advisory only: the verdict feeds NO dispatch decision in this block. The
// design's consequence for the signal — §6.7's "lower the effective ceiling" —
// is deferred: a falsifier for ceiling lowering is not in scope here, and
// nothing outside this file and the routing/diagnostics dump reads the store.
// A dispatch path that starts reading these verdicts is changing what this
// block decided, and must come with its own evidence.
//
// The sweep reads stored state only — discovery's node records and the
// measurement ledgers — and never dials an engine, so it can never wake a
// sleeping one. It rides the ledger reap tick (reapLedgers): discovery is read
// before priorityMu is taken, because the ledger lock is never held across a
// read of another component's state.

import "time"

const (
	// externalGapWindow is how long gap samples are kept. The sweep rides the
	// ledger reap tick (five minutes), so the window holds the last two or
	// three samples — enough to tell a sustained gap from a single reading.
	externalGapWindow = 10 * time.Minute

	// externalSustainMin is the span the gap signal must cover to count as
	// sustained: samples at least this far apart prove the gap persisted
	// across an observation window rather than one instant of the engine's
	// counter. A single sample spans zero and cannot fire.
	externalSustainMin = 60 * time.Second

	// externalGapFloor is the gap mean that counts as the signal: at least
	// one request the engine counts and PAIR does not, on average over the
	// window, is traffic bypassing PAIR.
	externalGapFloor = 1.0

	// externalDivergencePct is the TTFB rise over the baseline that counts as
	// the signal: PAIR's own requests at least half again slower than the
	// node's one-hour baseline while PAIR's own count stays low.
	externalDivergencePct = 50.0

	// externalBaselineWindow is the one-hour window the TTFB baseline is an
	// EMA over. It sets both the fold step (elapsed time over the window, so
	// the time constant is an hour whatever the sweep cadence) and the
	// baseline's own life: an hour without a TTFB observation resets it, so
	// the figure the divergence is measured against is always about the last
	// hour of observations, never a frozen opinion from longer ago.
	externalBaselineWindow = time.Hour

	// externalOwnCountLow is PAIR's own in-flight total on the node that
	// keeps the TTFB signal honest: at one request or fewer in flight, a
	// slowdown is not PAIR loading the node itself.
	externalOwnCountLow = 1
)

// The verdict strings are the diagnostics wire contract.
const (
	externalVerdictLikely  = "likely-external"
	externalVerdictClean   = "clean"
	externalVerdictUnknown = "unknown"
)

// externalNodeKey identifies one (engine, node) cell of the detector store —
// the only keying the detector has. No model and no request identity enters
// the key or the entry: that is the privacy shape, not an omission.
type externalNodeKey struct {
	engine string
	nodeID string
}

// externalGapSample is one instant's reading of the gap: what the engine
// stated beyond what PAIR itself had in flight, summed over the models the
// engine reported, stamped with the sweep that read it.
type externalGapSample struct {
	at  time.Time
	gap int
}

// externalLoadEntry is one (engine, node)'s detector state: the windowed gap
// samples, the one-hour TTFB baseline, and the figures and verdict the last
// sweep computed for the diagnostics dump to read. Every field is written and
// read under Proxy.priorityMu, by the sweep alone.
type externalLoadEntry struct {
	gaps []externalGapSample

	// baselineMs and baselineSeeded are the TTFB baseline EMA. The first
	// observation seeds it; each later one folds the current aggregate in
	// with a step of elapsed-over-window, so the baseline tracks roughly an
	// hour of observations whatever the sweep cadence. The divergence is
	// read BEFORE the fold, so a rise registers in full instead of being
	// absorbed by the baseline it is measured against.
	baselineMs     float64
	baselineSeeded bool
	// lastTtfbAt is when the TTFB input was last observable. A baseline
	// untouched for longer than externalBaselineWindow is no baseline: it
	// resets, and the next observation seeds a fresh one.
	lastTtfbAt time.Time
	// lastSwept is when the sweep last folded this entry, the elapsed the
	// fold's step size is derived from.
	lastSwept time.Time

	// gapMean and divergencePct are the payload figures as of the last sweep:
	// the mean gap over the windowed samples, and the TTFB rise over the
	// baseline in percent. Both are zero when their input was absent — the
	// verdict is the honesty carrier for those numbers, never the numbers.
	gapMean       float64
	divergencePct float64
	verdict       string
}

// externalDeclaredModel is one model the engine's fresh capacity record states
// an in-flight counter for, under the engine's normalized naming.
type externalDeclaredModel struct {
	model  string
	engine int
}

// externalEngineFacts is what the sweep's discovery read found: every
// (engine, node) present in a facade's discovery (seen, the store's pruning
// source of truth) and, per node, the in-flight counters its fresh capacity
// record states (declared; empty where the engine states nothing — absence,
// never zero).
type externalEngineFacts struct {
	seen     map[externalNodeKey]bool
	declared map[externalNodeKey][]externalDeclaredModel
}

// sweepExternalLoad is §6.7's sweep. It rides the ledger reap tick: one pass
// samples the gap from stored discovery state, folds the TTFB baseline,
// recomputes each tracked node's verdict, and prunes entries whose node has
// left discovery. It takes priorityMu itself and reads discovery before it
// does, so the ledger lock is never held across a discovery read.
func (p *Proxy) sweepExternalLoad(now time.Time) {
	facts, profiles := p.readExternalEngineFacts(now)

	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.externalLoads == nil {
		p.externalLoads = make(map[externalNodeKey]*externalLoadEntry)
	}
	// A node that left discovery (or a facade that went away with it) takes
	// its entry with it: the store is bounded by what discovery holds, and a
	// verdict about a node this proxy can no longer see is noise.
	for key := range p.externalLoads {
		if _, seen := facts.seen[key]; !seen {
			delete(p.externalLoads, key)
		}
	}
	// Every discovered node is tracked, whether or not its engine states a
	// counter: a node the detector cannot measure keeps an unknown entry,
	// which is the claim, and its TTFB accumulator still folds so the
	// divergence figure exists for the operator even when the verdict cannot
	// rise above unknown.
	for key := range facts.seen {
		entry, ok := p.externalLoads[key]
		if !ok {
			entry = &externalLoadEntry{}
			p.externalLoads[key] = entry
		}
		p.foldExternalLoadLocked(entry, key, facts.declared[key], profiles[key.engine], now)
	}
}

// readExternalEngineFacts reads the engine statements out of every facade's
// discovery overlay. Pure read of stored state: no dial, no fetch. A record
// aged past capacityFreshness states nothing — its counters are a stale
// opinion — and a row stating no counter contributes no gap, the absent ≠ zero
// rule the whole detector runs on.
func (p *Proxy) readExternalEngineFacts(now time.Time) (externalEngineFacts, map[string]engineProfile) {
	facts := externalEngineFacts{
		seen:     make(map[externalNodeKey]bool),
		declared: make(map[externalNodeKey][]externalDeclaredModel),
	}
	profiles := make(map[string]engineProfile)
	for _, f := range p.enabledFacades() {
		profiles[f.profile.Name] = f.profile
		for _, n := range f.discovery.Nodes() {
			key := externalNodeKey{engine: f.profile.Name, nodeID: n.ID}
			facts.seen[key] = true
			record := n.Capacity
			if record == nil || record.ObservedAtUnix <= 0 ||
				now.Sub(time.Unix(record.ObservedAtUnix, 0)) > capacityFreshness {
				continue
			}
			for _, row := range capacityRows(n) {
				if row.InFlightEngine == nil {
					continue
				}
				name := f.profile.normalizeModel(row.Name)
				if name == "" {
					continue
				}
				facts.declared[key] = append(facts.declared[key],
					externalDeclaredModel{model: name, engine: *row.InFlightEngine})
			}
		}
	}
	return facts, profiles
}

// foldExternalLoadLocked folds one sweep's readings into an entry and
// recomputes its verdict. Caller holds priorityMu.
//
// The gap is per model the engine reported: the engine's stated count for a
// model minus this proxy's own dispatches for that same model, so PAIR's own
// traffic on a model the engine does not report never masquerades as (or
// hides) external traffic on the models it does. Model spellings fold through
// the engine's normalization, the same rule capacityPairLedger applies: the
// ledger counts under the spelling the client asked for, the engine states
// its own, and one model must find itself on both sides.
func (p *Proxy) foldExternalLoadLocked(entry *externalLoadEntry, key externalNodeKey,
	declared []externalDeclaredModel, profile engineProfile, now time.Time) {
	// Prune samples outside the window; the remainder keep their order.
	kept := entry.gaps[:0]
	for _, s := range entry.gaps {
		if now.Sub(s.at) < externalGapWindow {
			kept = append(kept, s)
		}
	}
	entry.gaps = kept

	// PAIR's own counts on the node: per normalized model for the gap, and
	// the node total for the "own count is low" guard. A cell absent from the
	// ledger is zero in flight — a live count, not an unstated opinion.
	ownByModel := make(map[string]int)
	ownTotal := 0
	for pair, count := range p.pairInFlight {
		if pair.engine != key.engine || pair.nodeID != key.nodeID || count <= 0 {
			continue
		}
		ownTotal += count
		ownByModel[profile.normalizeModel(pair.model)] += count
	}

	// The gap sample: the engine's stated excess over PAIR's own, per
	// normalized model, summed. Rows spelling one model two ways (Ollama's
	// "llama3" and "llama3:latest") fold onto one name before the subtraction,
	// so the ledger is never subtracted twice against one engine figure.
	if len(declared) > 0 {
		statedByModel := make(map[string]int)
		for _, d := range declared {
			statedByModel[d.model] += d.engine
		}
		gap := 0
		for name, stated := range statedByModel {
			// Clamp per model, BEFORE models net: PAIR's dispatch count moves
			// the instant a request lands while the engine's stated record can
			// lag by up to capacityFreshness, so a transient own>stated
			// reading is real and contributes zero — never a negative that
			// drags the window mean below the floor a true sustained gap
			// earned. And PAIR's own traffic on one model must never subtract
			// from another model's genuine external gap.
			if excess := stated - ownByModel[name]; excess > 0 {
				gap += excess
			}
		}
		entry.gaps = append(entry.gaps, externalGapSample{at: now, gap: gap})
	}

	entry.gapMean = 0
	if len(entry.gaps) > 0 {
		sum := 0
		for _, s := range entry.gaps {
			sum += s.gap
		}
		entry.gapMean = float64(sum) / float64(len(entry.gaps))
	}

	// The TTFB aggregate: the sample-count-weighted mean of the node's
	// per-model EMAs, so a model PAIR has sampled heavily counts as heavily as
	// its evidence. No entry, no opinion — absent stays absent.
	ttfbWeighted, ttfbSamples := 0.0, 0.0
	for pair, ema := range p.ttfbEmas {
		if pair.engine != key.engine || pair.nodeID != key.nodeID || ema.samples <= 0 {
			continue
		}
		ttfbWeighted += ema.meanMs * float64(ema.samples)
		ttfbSamples += float64(ema.samples)
	}
	hasTtfb := ttfbSamples > 0

	entry.divergencePct = 0
	if hasTtfb {
		current := ttfbWeighted / ttfbSamples
		if entry.baselineSeeded && now.Sub(entry.lastTtfbAt) > externalBaselineWindow {
			// The baseline is older than the window it claims to summarize:
			// reset it rather than measure a rise against a frozen opinion.
			entry.baselineSeeded = false
		}
		if !entry.baselineSeeded || entry.baselineMs <= 0 {
			// The first observation seeds the baseline; there is no earlier
			// figure to diverge from yet, so the divergence stays zero. A
			// zero baseline is no baseline — percent growth over zero is
			// undefined, and the TTFB ledger itself reads zero as no opinion
			// — so a zero seed is replaced by the first positive observation
			// instead of pinning divergence at zero for the entry's whole
			// life. A rise from a zero seed is therefore re-anchored, never
			// flagged: no fabricated percentage over an undefined base.
			entry.baselineMs = current
			entry.baselineSeeded = true
		} else {
			// Read the rise before the fold absorbs it.
			entry.divergencePct = (current - entry.baselineMs) / entry.baselineMs * 100
			// The fold step is elapsed-over-window, so the baseline's time
			// constant is an hour whatever the sweep cadence.
			alpha := float64(now.Sub(entry.lastSwept)) / float64(externalBaselineWindow)
			if alpha > 1 {
				alpha = 1
			}
			if alpha > 0 {
				entry.baselineMs += alpha * (current - entry.baselineMs)
			}
		}
		entry.lastTtfbAt = now
	}
	entry.lastSwept = now

	// The verdict table: absent input is unknown, never clean; one signal
	// alone never flags; only agreement flags.
	engineInput := len(entry.gaps) > 0
	gapFires := engineInput && entry.gapMean >= externalGapFloor && externalGapSustained(entry.gaps)
	ttfbFires := hasTtfb && entry.divergencePct >= externalDivergencePct && ownTotal <= externalOwnCountLow
	switch {
	case !engineInput || !hasTtfb:
		entry.verdict = externalVerdictUnknown
	case gapFires && ttfbFires:
		entry.verdict = externalVerdictLikely
	default:
		entry.verdict = externalVerdictClean
	}
}

// externalGapSustained reports whether the windowed samples cover at least
// externalSustainMin: the gap was observed across an elapsed span, not at one
// instant. Samples are appended in sweep order, so the oldest is first.
func externalGapSustained(samples []externalGapSample) bool {
	if len(samples) < 2 {
		return false
	}
	return samples[len(samples)-1].at.Sub(samples[0].at) >= externalSustainMin
}
