// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// Completed-request observations (spec §6.6; rulings P-B6, P-B9, R2A-7, R2A-8).
//
// The proxy measures and the scheduler fits. This file is the measuring half:
// one request's record, the exclusions that decide whether it is worth
// reporting, and the single scheduler:observation notification a clean
// completion produces on the proxy's broker link. The broker relays it verbatim
// to the scheduler; the proxy decides nothing about what a sample means.
//
// A record begins at the commit point of the attempt PAIR dispatched — the same
// span that knows about failover and retries, carrying the same attempt id the
// usage tail fires with (ruling R2A-1) — and ends in the request's finalize
// path, which is the only place that knows whether the response reached its end.
//
// Ruling R2A-7: observations come from this origin-side path ONLY. The peer mTLS
// ingress parses usage too (observePeerUsage in ingress.go) and stays capable of
// it, but it registers no record, so its usage is dropped at the seam:
// pair-concurrency is accounted for only where PAIR dispatched, and the ingress
// process does not know its own node id. That is the whole answer to what an
// unattributed observation is worth.
//
// What is never true here:
//
//   - A dropped sample is never discounted (P-B6): there is no low-confidence
//     variant of the notification, the notification is simply not sent.
//   - Nothing on the wire is content (P-B9): integers plus the (engine, model,
//     host) keying tuple. TestObservationCarriesNoContent pins that shape.
//   - A failed report never disturbs a request. The codec write is the last
//     thing done with a record, its error is logged, and nothing upstream of
//     this file sees it.
//   - The per-attempt store is bounded: a record leaves when its request is
//     reported, and reapLedgers sweeps anything whose request span never came
//     back (observationRecordTTL).

import (
	"log/slog"
	"math"
	"time"

	"nvpair-shared/schedulerwire"
)

const (
	// observationBucketCap is the deepest concurrency bucket (ruling P-B1:
	// buckets 1, 2, 3, 4, 5+, the last one meaning "5 or more"). The producer
	// clips, so the scheduler only ever receives a value a clip could produce.
	observationBucketCap = 5

	// observationShortOutputFloorTokens is P-B6's noise floor: an answer of a
	// few tokens divided by a window of a few tens of milliseconds is a rate of
	// anything at all.
	observationShortOutputFloorTokens = 8

	// observationLoadCap is P-B6's "`load_duration` above a threshold", and the
	// number is ours to pick (spec §6.6 gives none). The scheduler prices a cold
	// load at 35 s today — models.go's loadSeconds prior, measured on the hub —
	// so a wait past a minute is not that load: it is a pull, an eviction, or a
	// queue behind a model switch, and no rate taken across it belongs to the
	// model. Below the cap the load is a fact about residency, which the
	// coldLoad label carries into the scheduler's fold.
	observationLoadCap = 60 * time.Second

	// observationRecordTTL bounds a record whose request span never came back.
	// handleHTTP finishes the record it started from the same defer that reports
	// the workload's terminal state, so this is a backstop against a future path
	// that forgets to, and it rides the ledger sweep because that is the tick
	// this kind of state already rotates on.
	observationRecordTTL = time.Hour
)

// requestObservation is one in-flight request's measurement record, from the
// moment its attempt committed to the moment its response ended.
//
// Every field is written and read under Proxy.priorityMu — the same lock the
// pairInFlight ledger it samples is written under, which is what lets a fold
// land in the same critical section as the count change it measures.
type requestObservation struct {
	// attemptID is the process-unique id the attempt's usage tail carries
	// (ruling R2A-1) and the key of Proxy.observing: concurrent requests share
	// an (engine, node, model) triple, and fanning them into one record would
	// give each other's token counts.
	attemptID uint64

	engine string
	nodeID string
	// model is the request's own spelling — the same spelling
	// notePairDispatchLocked keys the ledger with, and the same spelling the
	// workload event for this request carried, which is the key the scheduler
	// builds its constrained frames under.
	model string
	// pair is the cell of the dispatch ledger the concurrency label is read from.
	pair dispatchPair

	// requestStart is when the request was admitted, so wall and ttfb share one
	// clock and the same clock the proxy/request event for this request reports.
	requestStart time.Time
	// committedAt is first content on the node that served: the instant ttfb was
	// sampled, and the start of the window the concurrency is measured over.
	// Measuring from the commit rather than from admission is what keeps a
	// pre-commit wait — for a slot, a re-resolution, a failover — out of a label
	// that describes generation, and a request that waited is excluded anyway.
	committedAt time.Time

	// sampleAt and sampleCount are the running concurrency sum's state: the
	// ledger count in force at sampleAt. Every mutation of that cell folds first
	// (see shiftPairLocked), so sampleCount always equals pairInFlight[pair] as
	// of sampleAt.
	sampleAt    time.Time
	sampleCount int
	// weightedNs is Σ concurrent × elapsed over everything folded so far, in
	// nanoseconds. float64 because it is a mean in waiting: integer products of
	// nanosecond spans and concurrency buy nothing and overflow sooner.
	weightedNs float64

	// usage is the terminal record's counts, nil until the tail parser fires.
	// Absent is not zero: with no counts there is nothing to report.
	usage *usageObservation
}

// startObservation registers one committed attempt's record and returns it. The
// caller — the request span — carries the pointer to its completion; the proxy
// keeps only the map entry that lets the usage hook find it by attempt id.
//
// The concurrency sample is seeded from the live ledger count, which already
// includes this request's own claim (taken at reserveCandidate, before the
// dispatch), so a solo request is measured at one-deep, not zero.
func (p *Proxy) startObservation(attemptID uint64, engine, nodeID, model string, requestStart, committedAt time.Time) *requestObservation {
	obs := &requestObservation{
		attemptID:    attemptID,
		engine:       engine,
		nodeID:       nodeID,
		model:        model,
		pair:         dispatchPair{engine: engine, nodeID: nodeID, model: model},
		requestStart: requestStart,
		committedAt:  committedAt,
	}
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.observing == nil {
		p.observing = make(map[uint64]*requestObservation)
	}
	p.observing[attemptID] = obs
	obs.sampleAt = committedAt
	obs.sampleCount = p.pairInFlight[obs.pair]
	return obs
}

// noteRequestUsage is the seam the usage tail fires the moment a stream's
// terminal usage record is parsed (ruling R2A-1's identity is what makes this
// safe to fan in at all): the counts land on the record the SAME attempt
// registered, so the window they describe belongs to the request that grew them.
//
// A call for an id that registered nothing is dropped. That is how ruling
// R2A-7's peer-ingress path stays out of the emitter (ingress.go's
// observePeerUsage parses and never registers: no pair-concurrency is
// accounted for here for a request PAIR did not route, and this process does
// not know its own node id), and it is how a failed-over attempt's parser —
// which never fires anyway, per the attach site — could never report either.
//
// The tuple arguments are the identity the observer was built with. The record
// carries the same values by construction and is what gets reported, so a
// disagreement between the two cannot reach the wire.
func (p *Proxy) noteRequestUsage(attemptID uint64, engine, nodeID, model string, usage usageObservation) {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	obs, ok := p.observing[attemptID]
	if !ok {
		slog.Debug("request usage had no matching attempt",
			"engine", engine, "model", model, "node_id", nodeID, "attempt_id", attemptID)
		return
	}
	if obs.usage != nil {
		// The parser fires at most once per stream; a second call would mean a
		// stream that reported usage twice, and the first terminal record is the
		// one that ends the request.
		return
	}
	held := usage
	obs.usage = &held
}

// foldLocked folds the interval since this record's last sample into its
// running sum at the count that was in force for that interval, then re-stamps
// it at `at`. A backwards or equal `at` folds nothing: the sum measures elapsed
// time, never its opposite.
func (obs *requestObservation) foldLocked(at time.Time) {
	if !at.After(obs.sampleAt) {
		return
	}
	obs.weightedNs += float64(obs.sampleCount) * float64(at.Sub(obs.sampleAt).Nanoseconds())
	obs.sampleAt = at
}

// shiftPairLocked folds every live record of `key` and re-stamps it at the
// cell's count after a delta of ±1. Callers hold priorityMu and call it at the
// exact sites where pairInFlight moves, which is what keeps a record's
// concurrency label a mean over its own life rather than a count read whenever
// someone looked (spec §6.6: concurrency labeling is the part that must not be
// wrong).
//
// Live records are bounded by this proxy's in-flight requests, so scanning them
// costs less than the bookkeeping a second, per-pair index of them would.
func (p *Proxy) shiftPairLocked(key dispatchPair, delta int, at time.Time) {
	for _, obs := range p.observing {
		if obs.pair != key {
			continue
		}
		obs.foldLocked(at)
		if obs.sampleCount += delta; obs.sampleCount < 0 {
			// The ledger itself never goes below zero — its decrement deletes the
			// cell instead — so a negative count here would mean an unpaired
			// event. Measuring zero of something is honest; measuring -1 is not.
			obs.sampleCount = 0
		}
	}
}

// reseedObservationsLocked re-anchors every live record to the dispatch ledger
// after a snapshot replaced that ledger wholesale (setPriorityLocked). The
// snapshot has already counted the dispatches it drops in its own pending
// numbers, so a record that went on carrying them would report a concurrency no
// reader of in_flight_pair can see — including the §6.7 comparison against
// in_flight_engine. Folding first keeps everything it measured while the ledger
// still described the request.
func (p *Proxy) reseedObservationsLocked(at time.Time) {
	for _, obs := range p.observing {
		obs.foldLocked(at)
		obs.sampleCount = p.pairInFlight[obs.pair]
	}
}

// reapObservationsLocked drops records whose request span has not come back
// within observationRecordTTL. A record has no lifetime past its request: a
// finish arriving after the sweep is dropped rather than reported, because its
// window would then straddle the gap that reaped it.
func (p *Proxy) reapObservationsLocked(now time.Time) {
	for id, obs := range p.observing {
		age := now.Sub(obs.requestStart)
		if age < observationRecordTTL {
			continue
		}
		delete(p.observing, id)
		slog.Warn("dropping a request observation whose request span never finished",
			"engine", obs.engine, "model", obs.model, "node_id", obs.nodeID,
			"attempt_id", obs.attemptID, "age_ms", age.Milliseconds())
	}
}

// abandonObservation retires a record whose request will never close it. An
// attempt that committed and then failed over has no completion of its own to
// report — the request it belonged to is excluded from reporting the moment it
// finishes, because its wall and ttfb straddle two nodes — so its record has
// nothing left to do but take up room. Retiring it here keeps the store
// proportional to the requests this proxy is serving right now; the ledger reap
// stays as the backstop for a request span that never came back at all.
func (p *Proxy) abandonObservation(attemptID uint64) {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	delete(p.observing, attemptID)
}

// observationOutcome is what the request span knows when its stream ends. Each
// field answers one P-B6 exclusion, and they are handed over from the dispatch
// loop and the outcome classification in handleHTTP, where those facts live,
// rather than being reconstructed from timings here.
type observationOutcome struct {
	// failed: the response errored, truncated, was cancelled, or answered a
	// status that is not a success. Its token counts are not a whole answer.
	failed bool
	// failover: the attempt span covered more than one dispatch — a failover, a
	// retry round, or both — so wall and ttfb straddle more than one node.
	failover bool
	// moved: this request's capacity claim moved to a different node after its
	// attempt committed, so the window labels a node the request left.
	moved bool
	// cold: the request paid, or waited behind, a model load; load is how long
	// that took. A load past observationLoadCap is an exclusion, and a smaller
	// one is a label.
	cold bool
	load time.Duration
	// swapped: this facade's prepared model was invalidated during the request —
	// P-B6's model swap — so the engine the numbers came from is not the engine
	// the sample would describe.
	swapped bool
}

// observationReceipt is what the serving node's record says about itself when
// the request ends. It is read before the record closes and outside the ledger's
// lock, because discovery has its own lock and the ledger's is never held across
// a read of another component's state.
type observationReceipt struct {
	// known: the node is still in this proxy's discovery set at receipt. A host
	// this proxy can no longer see cannot be attributed a sample.
	known bool
	// telemetryStale: the node DID state a capacity record and that record's
	// receipt stamp is missing or aged past capacityFreshness — invalid or stale
	// telemetry, which is P-B6's exclusion. A node that states no record at all
	// is not stale: a manual entry or a pre-capacity peer says nothing, and
	// silence is not a contradiction. Its concurrency then rests on this proxy's
	// own ledger alone, which is what the rule's own subject is.
	telemetryStale bool
	// inFlightEngine is the per-model in-flight count the engine stated, nil
	// where the engine reports no such counter.
	inFlightEngine *int
}

// observationReceiptFor reads that evidence for one record's serving node.
func (p *Proxy) observationReceiptFor(f *facade, obs *requestObservation, at time.Time) observationReceipt {
	node, ok := f.discovery.Get(obs.nodeID)
	if !ok {
		return observationReceipt{}
	}
	receipt := observationReceipt{known: true}
	if capacity := node.Capacity; capacity != nil {
		if capacity.ObservedAtUnix <= 0 || at.Sub(time.Unix(capacity.ObservedAtUnix, 0)) > capacityFreshness {
			receipt.telemetryStale = true
		}
	}
	// The row is matched under the engine's own normalization, the same rule the
	// owner gate and the silence bound use, so the request's spelling and the
	// engine's find each other here too.
	if row, found := capacityModelRow(f.profile, node, obs.model); found {
		receipt.inFlightEngine = row.InFlightEngine
	}
	return receipt
}

// observationSample is the whole measurement, read under the ledger's lock so
// the exclusions and the payload are decided from one consistent instant.
type observationSample struct {
	wallMs int64
	ttfbMs int64
	// weightedNs and window are the concurrency sum and the life it was taken
	// over; their quotient is the bucket.
	weightedNs float64
	window     time.Duration
	// inFlightPair is the ledger's live count for the triple at receipt, this
	// request's own dispatch included — the value P-B6 compares against
	// in_flight_engine.
	inFlightPair int
	usage        *usageObservation
}

// dropReason names the first exclusion this sample fails, or "" when it passes
// every one of them (P-B6: each is a drop, not a discount). What is certain and
// cheap is asked first; the two readings of the engine's and the scheduler's
// views of concurrency come last, because they are the only ones that can be
// wrong about a request that otherwise ran clean.
func (s observationSample) dropReason(outcome observationOutcome, receipt observationReceipt) string {
	switch {
	case outcome.failed:
		return "errored or truncated"
	case outcome.failover:
		return "spanned a failover or retry"
	case outcome.moved:
		return "reservation moved node"
	case outcome.swapped:
		return "model changed during the request"
	case outcome.cold && outcome.load > observationLoadCap:
		return "model load past the cap"
	case s.usage == nil:
		return "no usage reported"
	case s.usage.CompletionTokens < observationShortOutputFloorTokens:
		return "output below the floor"
	case !receipt.known:
		return "node absent from discovery"
	case receipt.telemetryStale:
		return "node telemetry stale at receipt"
	}
	// Ruling R2A-8: wall − ttfb is the decode window the scheduler divides its
	// token counts by. Zero or less means the response arrived as one buffered
	// write — the request-side gate (R2A-6) tries to prevent that, and an engine
	// that does it anyway must not be measured through.
	if s.wallMs-s.ttfbMs <= 0 {
		return "no decode window"
	}
	if s.window <= 0 {
		return "no measured concurrency window"
	}
	if receipt.inFlightEngine != nil {
		gap := *receipt.inFlightEngine - s.inFlightPair
		if gap < 0 {
			gap = -gap
		}
		if gap > 1 {
			return "engine and PAIR disagree about in-flight requests"
		}
	}
	return ""
}

// bucket is the sample's mean concurrency over its own life, rounded to the
// nearest whole request and clipped into P-B1's 1..5 (5 meaning "5+"). The
// floor of one is not a guess: the sample includes the request it describes,
// so a measurement that came out below one is a ledger that had forgotten it.
func (s observationSample) bucket() int {
	return min(max(int(math.Round(s.weightedNs/float64(s.window.Nanoseconds()))), 1), observationBucketCap)
}

// finishObservation closes one record and reports its sample if it survives the
// exclusions. It returns ok=false — and nothing is sent — for a record the
// ledger reap already swept, a record whose stream never reported counts, and
// every P-B6 exclusion.
func (p *Proxy) finishObservation(obs *requestObservation, outcome observationOutcome, receipt observationReceipt, at time.Time) (schedulerwire.Observation, bool) {
	p.priorityMu.Lock()
	live, registered := p.observing[obs.attemptID]
	if !registered || live != obs {
		p.priorityMu.Unlock()
		return schedulerwire.Observation{}, false
	}
	delete(p.observing, obs.attemptID)
	obs.foldLocked(at)
	sample := observationSample{
		wallMs:       at.Sub(obs.requestStart).Milliseconds(),
		ttfbMs:       obs.committedAt.Sub(obs.requestStart).Milliseconds(),
		weightedNs:   obs.weightedNs,
		window:       at.Sub(obs.committedAt),
		inFlightPair: p.pairInFlight[obs.pair],
		usage:        obs.usage,
	}
	p.priorityMu.Unlock()

	if reason := sample.dropReason(outcome, receipt); reason != "" {
		slog.Debug("request observation dropped",
			"reason", reason, "engine", obs.engine, "model", obs.model,
			"node_id", obs.nodeID, "attempt_id", obs.attemptID)
		return schedulerwire.Observation{}, false
	}
	// Reaching here means the sample passed every exclusion, and the "no usage
	// reported" one sits among them: the counts below are read from a record
	// that is therefore non-nil. The gate ordering is load-bearing, not
	// incidental — a sample that stated no token counts must be dropped rather
	// than reported as zero counts (absent is not zero), so this cannot be
	// checked here instead.
	return schedulerwire.Observation{
		Engine:       obs.engine,
		Model:        obs.model,
		HostUUID:     obs.nodeID,
		Bucket:       sample.bucket(),
		WallMs:       sample.wallMs,
		TTFBMs:       sample.ttfbMs,
		PromptTokens: sample.usage.PromptTokens,
		OutputTokens: sample.usage.CompletionTokens,
		CachedTokens: sample.usage.CachedTokens,
		ColdLoad:     outcome.cold,
	}, true
}

// reportObservation closes the record a request's span started and sends the one
// notification a clean completion earns. It is called from handleHTTP's finalize
// path — the only place that knows how the response ended — and returns nothing
// on purpose: reporting is never the request's outcome. A nil record (a request
// that was never observable: not inference, no model, or a route whose dialect
// the parser cannot read) is the common case and costs nothing.
func (p *Proxy) reportObservation(f *facade, obs *requestObservation, outcome observationOutcome, at time.Time) {
	if obs == nil {
		return
	}
	payload, ok := p.finishObservation(obs, outcome, p.observationReceiptFor(f, obs, at), at)
	if !ok {
		return
	}
	// Best-effort on the broker link, like every other notification this process
	// emits: a proxy that cannot report a finished request still finished it.
	if err := p.codec.Notify(schedulerwire.MethodObservation, payload); err != nil {
		slog.Debug("failed to report request observation",
			"engine", payload.Engine, "model", payload.Model,
			"node_id", payload.HostUUID, "bucket", payload.Bucket, "err", err)
	}
}
