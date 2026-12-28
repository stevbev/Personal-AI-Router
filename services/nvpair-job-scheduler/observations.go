// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"log/slog"
	"time"

	"nvpair-shared/schedulerwire"
)

// The observation store is the scheduler's memory of completed inference,
// fed by scheduler:observation notifications relayed from the proxies. It is
// in-memory only: a scheduler (re)start begins with no opinions and earns
// them from the samples it sees from then on, with no replay baseline — the
// fresh-start-is-unknowns doctrine.

const (
	// observationFreshness is how long a stored sample set is believed
	// (ruling P-B3). Past it, observationEstimates reports the host simply
	// absent — never a zero rate. This is the capacityFreshness doctrine
	// scaled to the observation cadence: completed requests, not a 2 s poll.
	observationFreshness = 10 * time.Minute

	// observationIdleTTL bounds memory for keys nothing feeds any more
	// (ruling P-B8): freshness has already made them unreadable, so this is
	// the outright drop, swept on the emit pass a key's newest sample has
	// aged past.
	observationIdleTTL = time.Hour

	// observationEWMAAlpha smooths per-sample rates and token counts with
	// the same constant as GPU telemetry (ruling P-B1).
	observationEWMAAlpha = gpuEWMAAlpha

	// The wire bucket is a mean concurrency the proxy clipped to 1..5
	// (ruling P-B1), and bucket 5 means "5+". A six therefore cannot lie
	// about being at least five-deep: it is genuinely inside the top
	// bucket's range and is stored clipped — the trace an off-by-one
	// producer leaves, and a starved top bucket is the worse failure.
	// Seven and past cannot even claim to be a clipped reading, because no
	// clip path reaches past five, so it reads as corruption and is
	// rejected unchanged: a mislabeled concurrency poisons its bucket and
	// mispredicts at every higher concurrency.
	observationBucketLow   = 1
	observationBucketHigh  = 6
	observationBucketCount = 5

	// estimateBucketMinSamples is the per-bucket floor (ruling P-B1: an
	// estimate for one (engine, node, model, bucket) is usable at ≥3
	// samples). Bucket 1's floor is the anchor gate for the whole key; the
	// same floor makes a deeper bucket fit-eligible for the contention fit.
	estimateBucketMinSamples = 3

	// estimateContentionMinSamples is the total-sample floor below which
	// the contention fit does not run at all (ruling P-B2), alongside the
	// requirement that at least two buckets hold estimateBucketMinSamples
	// samples each. Below the gates contention reads 0: every concurrency
	// prices at the solo rate, so thin data never predicts better than solo.
	estimateContentionMinSamples = 8

	// estimateStalenessGrowthStart and estimateStalenessPenaltyCap define
	// the degradation toward the unknown band (ruling P-B4): a still-known
	// estimate with no samples older than the growth start is multiplied by
	// 1 + 0.25 × (age − 5 min)/(5 min), reaching ×1.25 exactly as the
	// freshness window closes.
	estimateStalenessGrowthStart = 5 * time.Minute
	estimateStalenessPenaltyCap  = 0.25
)

// obsKey identifies one host's observation stream for one (engine, model).
// The full tuple is identity: a missing term belongs to no key, and folding
// it would attribute load to a phantom host or model no ranking can name.
type obsKey struct {
	engine string
	host   string
	model  string
}

// obsBucket accumulates one concurrency bucket's statistics. The sums let a
// later fit pool the samples' decode rates (output tokens over decode
// milliseconds) and — from the solo bucket — the prefill rate (prompt tokens
// over time-to-first-token), and rateEma keeps an online smoothed rate per
// sample for surfaces that want recency over aggregation.
type obsBucket struct {
	samples         int
	sumDecodeMs     int64
	sumOutputTokens int64
	sumTTFBMs       int64
	sumPromptTokens int64
	rateEma         float64
	rateKnown       bool
}

// obsBuckets is one key's whole stored state: per-bucket accumulators, where
// index 0 is bucket 1, stamped with when the newest sample folded in.
type obsBuckets struct {
	buckets  [observationBucketCount]obsBucket
	lastSeen time.Time
}

// obsTokenPriors holds the per-(engine, model) EMAs of the token counts the
// observation stream reports — request-size priors for a key whose requests
// nobody has fit yet. They summarize stored samples, so they are swept with
// them: an hour without a single completed request is a model the scheduler
// should again have no opinion about.
type obsTokenPriors struct {
	prompt float64
	output float64
	known  bool
}

// modelEstimate is one host's stored observation state for one (engine,
// model), shaped for the estimator's reads and produced whole by
// fitObservationEstimate. rateTps is the pooled decode rate over every
// sample — an aggregate observation, not a prediction. soloRate is the
// bucket-1 anchor and contention the fitted per-extra-concurrency penalty
// (rulings P-B1, P-B2); both are populated exactly when usable says they
// may be read, and a zero where usable is false means "no fit yet" — which
// must never be read as "zero rate". fitted records whether the P-B2 gate
// let the contention fit run at all: a zero contention with fitted false is
// "fit off, every concurrency prices at the solo rate", not a measured
// zero-penalty curve, and R2A-17/R2A-20 read the difference.
type modelEstimate struct {
	rateTps      float64
	soloRate     float64
	contention   float64
	fitted       bool
	samples      int
	bucketCounts [observationBucketCount]int
	lastSeen     time.Time
	usable       bool
}

func (m *Manager) applyObservation(params json.RawMessage) bool {
	var observed schedulerwire.Observation
	if err := json.Unmarshal(params, &observed); err != nil {
		slog.Warn("invalid scheduler observation", "err", err)
		return false
	}
	return m.applyObservationAt(observed, time.Now())
}

// applyObservationAt folds one completed-request sample into the key's store
// and reports whether it was stored. Nothing here moves a ranking-relevant
// value — the comparator learns to read the store later — so "stored" is the
// honest trigger for the recompute it gates: that pass carries the store's
// idle sweep, keeping the sweep on the observations' own cadence as well as
// the schedule loop's. Cold-load samples arrive already filtered by the
// proxy's P-B6 exclusions — a labeled cold sample crossed that gate as a
// within-threshold load — so intake folds them like any other; a fit that
// later wants them treated differently extends this fold.
func (m *Manager) applyObservationAt(observed schedulerwire.Observation, seenAt time.Time) bool {
	if observed.Engine == "" || observed.Model == "" || observed.HostUUID == "" {
		return false
	}
	if observed.Bucket < observationBucketLow || observed.Bucket > observationBucketHigh {
		return false
	}
	bucket := min(observed.Bucket, observationBucketCount)
	decodeMs := max(observed.WallMs-observed.TTFBMs, 0)
	ttfbMs := max(observed.TTFBMs, 0)

	m.mu.Lock()
	defer m.mu.Unlock()

	key := obsKey{engine: observed.Engine, host: observed.HostUUID, model: observed.Model}
	stored := m.observations[key]
	observedBucket := &stored.buckets[bucket-1]
	observedBucket.samples++
	observedBucket.sumDecodeMs += decodeMs
	observedBucket.sumOutputTokens += int64(observed.OutputTokens)
	// The prefill sums stay paired: a sample that stated no time-to-first-
	// token contributes no prompt tokens either, so the pair's quotient can
	// only be computed over samples that actually measured prompt time.
	// Folding their tokens without their time would inflate the derived
	// rate, and a prediction may be pessimistic but never optimistic.
	if ttfbMs > 0 {
		observedBucket.sumTTFBMs += ttfbMs
		observedBucket.sumPromptTokens += int64(max(observed.PromptTokens, 0))
	}
	if decodeMs > 0 {
		rate := float64(observed.OutputTokens) * 1000 / float64(decodeMs)
		if observedBucket.rateKnown {
			observedBucket.rateEma = observationEWMAAlpha*rate + (1-observationEWMAAlpha)*observedBucket.rateEma
		} else {
			observedBucket.rateEma = rate
			observedBucket.rateKnown = true
		}
	}
	stored.lastSeen = seenAt
	m.observations[key] = stored

	model := schedulerwire.ModelKey{Engine: observed.Engine, Model: observed.Model}
	priors := m.obsTokenPriors[model]
	if priors.known {
		priors.prompt = observationEWMAAlpha*float64(observed.PromptTokens) + (1-observationEWMAAlpha)*priors.prompt
		priors.output = observationEWMAAlpha*float64(observed.OutputTokens) + (1-observationEWMAAlpha)*priors.output
	} else {
		priors.prompt = float64(observed.PromptTokens)
		priors.output = float64(observed.OutputTokens)
		priors.known = true
	}
	m.obsTokenPriors[model] = priors
	return true
}

// observationEstimates returns one entry per host with samples for the
// (engine, model) key that are still fresh at now, fit whole by
// fitObservationEstimate. Absent and stale are deliberately
// indistinguishable (ruling P-B3): a host whose newest sample is older than
// observationFreshness is simply not in the map — never a zero rate read as
// an idle opinion. The comparison is strictly-greater, so the boundary
// belongs to the window's end: a newest sample exactly one
// observationFreshness old is still believed, and only the first instant
// past it drops the host. predictedSecondsAt cuts one instant earlier, at
// the boundary P-B4 rules for its own read.
func (m *Manager) observationEstimates(engine, model string, now time.Time) map[string]modelEstimate {
	m.mu.Lock()
	defer m.mu.Unlock()
	estimates := make(map[string]modelEstimate)
	for key, stored := range m.observations {
		if key.engine != engine || key.model != model {
			continue
		}
		if now.Sub(stored.lastSeen) > observationFreshness {
			continue
		}
		estimates[key.host] = fitObservationEstimate(stored)
	}
	return estimates
}

// fitObservationEstimate turns one stored key into what the scheduler
// believes about it: the raw sample counts, the pooled rate, the P-B1 solo
// anchor, and the P-B2 contention parameter — zero while the fit's gates are
// unmet, which means "every concurrency reads the solo rate", not "no
// contention". A pure read of the stored sums: the fit keeps no state.
func fitObservationEstimate(stored obsBuckets) modelEstimate {
	estimate := modelEstimate{lastSeen: stored.lastSeen}
	var totalDecodeMs, totalOutputTokens int64
	for i, bucket := range stored.buckets {
		estimate.samples += bucket.samples
		estimate.bucketCounts[i] = bucket.samples
		totalDecodeMs += bucket.sumDecodeMs
		totalOutputTokens += bucket.sumOutputTokens
	}
	if totalDecodeMs > 0 && totalOutputTokens > 0 {
		estimate.rateTps = float64(totalOutputTokens) * 1000 / float64(totalDecodeMs)
	}
	if solo, ok := estimateSoloRate(stored.buckets); ok {
		estimate.soloRate = solo
		estimate.contention, estimate.fitted = estimateContention(stored.buckets, solo)
		estimate.usable = true
	}
	return estimate
}

// pooledDecodeRate is the bucket's aggregate tokens per second — summed
// output over summed decoded milliseconds — the form that weighs each
// sample by the time it actually spent generating. ok=false means the
// bucket cannot state a rate: without samples, or without any that measured
// decode, the honest answer is unknown, not zero.
func (b obsBucket) pooledDecodeRate() (float64, bool) {
	if b.samples == 0 || b.sumDecodeMs <= 0 || b.sumOutputTokens <= 0 {
		return 0, false
	}
	return float64(b.sumOutputTokens) * 1000 / float64(b.sumDecodeMs), true
}

// estimateSoloRate is the anchor every other rate is measured against: the
// pooled decode rate of bucket 1, the concurrency-1 samples. Decode rate is
// derived as summed output tokens over summed decode time, where decode
// time is wall minus time-to-first-token — the window the intake already
// folds, spanning generation exactly (prompt processing precedes the first
// token). P-B1 requires at least estimateBucketMinSamples samples there
// before the anchor exists; deeper buckets' data cannot stand in, because
// there would be nothing left to attribute the contention to. Without the
// anchor there is no estimate at all — absent, never a zero rate.
func estimateSoloRate(buckets [observationBucketCount]obsBucket) (tps float64, ok bool) {
	if buckets[observationBucketLow-1].samples < estimateBucketMinSamples {
		return 0, false
	}
	return buckets[observationBucketLow-1].pooledDecodeRate()
}

// estimateContention fits the single contention parameter P-B2 rules: a
// least-squares line through the origin of y = decode_solo/observed − 1
// against x = concurrency − 1, pooled over every bucket that clears
// estimateBucketMinSamples samples and can state a rate — and only once
// estimateContentionMinSamples samples total are spread across at least two
// such buckets. Below the gates it returns 0 with fitted false: the solo
// rate serves every concurrency, so thin data never predicts better than
// solo — and R2A-17/R2A-20 must not read the gated zero as a measured
// curve. A fitted slope below zero — deeper concurrency measured faster
// than solo, which is noise rather than physics — clamps up to the ruled
// c_fit ≥ 0 for the same reason. The anchor bucket sits at x = 0 and
// contributes nothing to the slope; it still counts toward the two-bucket
// spread and the sample total.
func estimateContention(buckets [observationBucketCount]obsBucket, soloRate float64) (contention float64, fitted bool) {
	if soloRate <= 0 {
		return 0, false
	}
	var totalSamples, fitEligible int
	var sumXY, sumXX float64
	for i, bucket := range buckets {
		totalSamples += bucket.samples
		rate, ok := bucket.pooledDecodeRate()
		if !ok || bucket.samples < estimateBucketMinSamples {
			continue
		}
		fitEligible++
		if i == 0 {
			continue
		}
		x := float64(i) // bucket index i means concurrency i+1, so x = c − 1.
		y := soloRate/rate - 1
		sumXY += x * y
		sumXX += x * x
	}
	if totalSamples < estimateContentionMinSamples || fitEligible < 2 {
		return 0, false
	}
	return max(sumXY/sumXX, 0), true
}

// contentionMultiplier returns the decode-rate divisor at the request's
// concurrency for ruling R2A-17: 1 while the P-B2 gate keeps the fit off
// (thin data prices every concurrency at the solo rate), and otherwise the
// populated buckets' measured multipliers joined piecewise-linearly —
// monotone by construction, because a running max keeps a deeper bucket
// that happens to measure faster than its predecessor from pulling the
// curve below what an earlier bucket already measured, and never below
// solo. Outside the populated range the curve CLAMPS to the nearest
// populated bucket's multiplier: the linear term's habit of extrapolating
// off the end in either direction is exactly the vLLM +0.432 over-prediction
// (a c=8 request priced at x=7 against a fit whose deepest samples sat at
// x=4), and the clamp is direction-honest — pricing 7-deep on a mild curve
// never exceeds the last populated bucket's penalty.
//
// Bucket i populates under the existing P-B2 sample discipline — at least
// estimateBucketMinSamples samples and a stateable pooled rate — and sits at
// x = i, the same convention the fit itself uses (bucket 5 is the "5+"
// bucket, clipped). Bucket 1 is the anchor by definition: x = 0, multiplier
// 1, the solo rate measured against itself.
func contentionMultiplier(buckets [observationBucketCount]obsBucket, soloRate float64, fitted bool, concurrency int) float64 {
	if !fitted || soloRate <= 0 {
		return 1
	}
	x := float64(max(concurrency, 1) - 1)
	prevX, prevMultiplier := 0.0, 1.0 // the bucket-1 anchor
	running := 1.0
	for i, bucket := range buckets {
		if i == 0 {
			continue
		}
		rate, ok := bucket.pooledDecodeRate()
		if !ok || bucket.samples < estimateBucketMinSamples {
			continue
		}
		if m := soloRate / rate; m > running {
			running = m
		}
		at := float64(i)
		if x <= at {
			// The query sits between the previous populated anchor and this
			// one: interpolate; exactly on an anchor, take it.
			fraction := (x - prevX) / (at - prevX)
			return prevMultiplier + fraction*(running-prevMultiplier)
		}
		prevX, prevMultiplier = at, running
	}
	return running // clamped above the last populated bucket
}

// expectedJoinerWaitFactor is R2A-20's expected-joiner admission wait. When
// the proxy's ledger overflows the stated slot ceiling, a joining request does
// not pay the deepest position's worst case (R2A-16's k·τ); it pays the
// EXPECTED wait of a competitor whose queue position the wire never states —
// re-parameterized (rulings R2A-23/24) onto the proxy's queue-state truth.
//
// Five live drives proved engine occupancy cannot serve as queue state (the
// checkpoint-2 drive-5 record: occupancy collapses to a deepest-position zero,
// misfires ×4.5 on a transient stated-full slot, and never fires on the 2.5x
// overflow it exists to price), so the wait's inputs now come from what the
// proxies state about their admission queues: the live per-pair dispatch count
// InFlightPair and the stated slot Ceiling, read from a FRESH stored QueueState
// for the same (engine, node, model) key. The SHAPE is unchanged — R2A-20's
// N-uniform FIFO expectation, proven right when given the true wave structure —
// only the inputs change.
//
// q = max(0, InFlightPair − Ceiling) is the queue depth: the requests already
// past the stated ceiling. The joiner queues behind them, its position unknown
// and uniform over the N = q + 1 joiners (the q already queued plus the joining
// request). The engine releases in waves of Ceiling parallel servers — the
// TOTAL-slot rate, the wave-release physics R2A-23 names: the shipped shape's
// freeSlots divisor was itself an occupancy compromise. A competitor at
// position p is released in wave ⌈p/Ceiling⌉ and waits (⌈p/Ceiling⌉−1)·τ; with
// no position statement the expected wait is the mean of those quanta over the
// N joiners. Drive 4 measured exactly this release (llama c8 waits 0/1τ at a
// ceiling of 4, ollama c8 waits 0/1/2/3τ at a ceiling of 2 — task-10-report
// §12.5/§12.7), and drive 5 confirmed the expectation matches the measured means
// when given the true ledger rather than an inferred one.
//
// The factor is bounded [1, 1+q]: never below the no-wait price, and never above
// R2A-16's old k·τ worst case with k = q — the deepest queued joiner's wait,
// which the mean over positions never reaches because the earlier joiners'
// shorter waits balance it (at Ceiling 1, q 1 the deepest position waits 1τ
// against k = 1τ, and the mean is exactly k). It stays 1 until the load
// overflows the ceiling by at least one wave (q + 1 ≤ Ceiling ⇒ every joiner
// waits 0), then is strictly increasing in q and non-increasing in Ceiling, so
// ranking never sees a deeper queue price cheaper.
//
// Ceiling is the store's statement shape: a nil ceiling — or one below one,
// which the store normalizes away (queuestate.go rejects a non-positive stated
// ceiling as no statement) — is no statement, and the factor stays 1: never a
// division by zero, never a guessed wait from assumed capacity. The guard sits
// here, where every caller is covered, as defense in depth over the store's own
// normalization. A stated-zero InFlightPair is a present fact, not an absence:
// q = 0, factor 1. waitEmaMs is NEVER a pricing input — one canonical source,
// the formula — it is the drive-6 engagement diagnostic and cross-check only
// (documented at the store's readers in queuestate.go).
func expectedJoinerWaitFactor(inFlightPair int, ceiling *int) float64 {
	if ceiling == nil || *ceiling < 1 {
		return 1
	}
	c := *ceiling
	queued := inFlightPair - c
	if queued < 0 {
		queued = 0
	}
	if queued == 0 {
		return 1
	}
	joiners := queued + 1
	waitQuanta := 0
	for position := 1; position <= joiners; position++ {
		waitQuanta += (position+c-1)/c - 1 // ⌈p/C⌉ − 1, integer ceil division
	}
	return 1 + float64(waitQuanta)/float64(joiners)
}

// estimatePrefillRate derives the key's prompt-processing rate from the
// solo bucket's paired sums: prompt tokens per time-to-first-token. An
// engine emits the first token only after processing the prompt, so ttfb is
// an upper bound on prompt time — it also carries queueing and scheduling —
// and the quotient is a lower bound on the prefill rate: predictions may be
// pessimistic about prompt work but never optimistic. Deeper buckets are
// deliberately excluded: their time-to-first-token is mostly waiting for a
// slot, which is contention's parameter to carry, not prefill's.
func estimatePrefillRate(buckets [observationBucketCount]obsBucket) (tps float64, ok bool) {
	solo := buckets[observationBucketLow-1]
	if solo.sumTTFBMs <= 0 || solo.sumPromptTokens <= 0 {
		return 0, false
	}
	return float64(solo.sumPromptTokens) * 1000 / float64(solo.sumTTFBMs), true
}

// predictedSeconds prices one request at (engine, model) on one host with
// §6.5's decode math over the fit, plus the R2A-23/24 expected-joiner admission
// wait:
//
//	execution = max(prompt_est − cache_est, 0)/prefill
//	           + output_est/decode_rate(expected_concurrency + 1)
//
//	decode_rate(c) = soloRate/contention_multiplier(c)
//
//	predicted = execution × expected_joiner_wait_factor(in_flight_pair, ceiling)
//
// The multiplier is R2A-17's clamped curve — the populated buckets' measured
// multipliers joined piecewise-linearly, clamped outside the populated range
// — not the linear line extrapolated off the end. The wait factor is sourced
// from the proxy's queue-state truth (R2A-23): this function reads a FRESH
// stored QueueState for the same (engine, node, model) key and prices the
// EXPECTED wait of an unknown-position joiner in the FIFO wave release (the mean
// of ⌈p/Ceiling⌉−1 wave quanta over the q+1 joiners behind a queue of depth
// q = max(0, InFlightPair − Ceiling)), not the deepest position's k·τ — drive 4
// priced every overflow row at k and missed the zero-wait wave-1 rows by up to
// +513%, while this expectation matches the measured wave waits exactly. No
// fresh QueueState — absent, expired, or tuple-mismatched — is no statement:
// the factor stays 1 and the price is the execution alone, never a guessed wait
// from engine occupancy (the five-drive finding that retired the occupancy feed)
// and never a stale-count wait. A surface that never cleared the P-B2 fit gate
// also keeps the factor at 1: the wait term only rides a known, fitted estimate.
// The load penalty of §6.5 is zero here — its C1–C4 terms live in the
// comparator (coldLoadPenaltySeconds and the C4 strict penalty in models.go)
// and layer on top of this value. The result is degraded but ordered toward
// the unknown band per P-B4, and never negative: every term is non-negative
// by construction (cached work discounts at most to zero, counts clamp at
// zero, the multiplier never drops below the solo anchor, and the wait
// factor is ≥ 1). ok=false is the unknown verdict: no key, no solo anchor,
// no prefill rate where uncached prompt work needs one, or age past the
// P-B4 boundary — unknowns rank after estimated hosts and must never read
// as zero seconds.
func (m *Manager) predictedSeconds(engine, model string, host string, expectedConcurrency int, promptEst, cacheEst, outputEst int) (secs float64, ok bool) {
	return m.predictedSecondsAt(engine, model, host, expectedConcurrency, promptEst, cacheEst, outputEst, time.Now())
}

// predictedSecondsAt exists so the staleness curve can be tested without
// wall-clock sleeps, the applyObservationAt pattern.
func (m *Manager) predictedSecondsAt(engine, model string, host string, expectedConcurrency int, promptEst, cacheEst, outputEst int, now time.Time) (secs float64, ok bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.predictedSecondsLocked(engine, model, host, expectedConcurrency, promptEst, cacheEst, outputEst, now)
}

// predictedSecondsLocked is predictedSecondsAt for a caller that already
// holds m.mu — the §6.5 comparator's situation, since the store and the
// ranking live behind the one mutex. The store's obsBuckets is a value
// struct: the key's state is copied under the lock and the fit runs from
// the copy, so a fold landing mid-read cannot be observed half-stored.
func (m *Manager) predictedSecondsLocked(engine, model string, host string, expectedConcurrency int, promptEst, cacheEst, outputEst int, now time.Time) (secs float64, ok bool) {
	stored, found := m.observations[obsKey{engine: engine, host: host, model: model}]
	if !found {
		return 0, false
	}
	age := now.Sub(stored.lastSeen)
	// P-B4's boundary, named: the ruling says the owner is unknown AT ten
	// minutes, so this read cuts at age ≥ observationFreshness — one instant
	// earlier than observationEstimates' strict >, because a ranking
	// decision must not price a sample whose whole window it has consumed.
	if age >= observationFreshness {
		return 0, false
	}
	estimate := fitObservationEstimate(stored)
	if !estimate.usable {
		return 0, false // P-B1: no solo anchor, no estimate — never a guessed price.
	}
	uncached := max(promptEst-cacheEst, 0)
	if uncached > 0 {
		prefill, ok := estimatePrefillRate(stored.buckets)
		if !ok {
			return 0, false // Absent ≠ zero: uncached prompt work cannot predict as free.
		}
		secs = float64(uncached) / prefill
	}
	decodeConcurrency := max(expectedConcurrency, 0) + 1
	// R2A-17: the divisor comes from the populated buckets' measured
	// multipliers — piecewise-linear between them, clamped outside — never
	// from the linear term extrapolated past the fit's range.
	decodeRate := estimate.soloRate / contentionMultiplier(stored.buckets, estimate.soloRate, estimate.fitted, decodeConcurrency)
	secs += float64(max(outputEst, 0)) / decodeRate
	// R2A-23/24: the admission wait, expected-value priced from the proxy's
	// queue-state truth. The execution priced above is the request's own
	// window; when it joins a queue the proxy states as deep, it pays the
	// EXPECTED wait of a joiner at an unknown position — the mean of the FIFO
	// wave waits the batched release actually produces (drive 4's measured
	// means), not the deepest position's k·τ worst case. The term reads the
	// SAME freshness window as everything else here: one `now` governs the
	// observation's age and the queue statement's freshness, so a ranking can
	// never pair a stale fit with a stale queue or vice versa. It fires only
	// on a fitted surface WITH a fresh QueueState: no statement — absent,
	// expired, or tuple-mismatched — is no wait, never zero-slots-full from
	// engine occupancy (the five-drive finding), and an unfitted surface has
	// no curve for the wait to ride. Both stay at the execution alone. The
	// stated-zero InFlightPair is a present fact that prices q = 0 — no wait —
	// which is a statement, not the absence this branch guards. Staleness
	// stays last and scales the whole: the curve degrades execution×wait
	// together, the product the task-14 review banked.
	if estimate.fitted {
		if queue, queued := m.freshQueueStateLocked(engine, host, model, now); queued {
			secs *= expectedJoinerWaitFactor(queue.inFlightPair, queue.ceiling)
		}
	}
	if age > estimateStalenessGrowthStart {
		secs *= 1 + estimateStalenessPenaltyCap*float64(age-estimateStalenessGrowthStart)/float64(estimateStalenessGrowthStart)
	}
	return secs, true
}

// modelTokenPriors returns the (engine, model) request-size EMAs folded from
// the observation stream's token counts — P-B5's frame-time priors for a
// request whose size nobody estimated yet. They read through the same
// freshness window as the samples they summarize: with no sample inside it
// the scheduler has no honest basis for a request size, and the answer is
// ok=false — not a stale fold, and never a zero-size request.
func (m *Manager) modelTokenPriors(engine, model string) (promptEMA, outputEMA float64, ok bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.modelTokenPriorsLocked(engine, model, time.Now())
}

// modelTokenPriorsLocked is modelTokenPriors for a caller that already holds
// m.mu — the §6.5 comparator's situation. R2A-9: the ranking used to carry an
// inline copy of this gate, and one implementation now serves both callers.
// The boundary rule stays the priors gate's own: a sample AT the freshness
// window's edge still believes (<=), one instant earlier than the estimate
// gate's cut — predictedSecondsLocked cuts at age >= observationFreshness
// because a ranking decision must not price a sample whose whole window it
// has consumed. The asymmetry is deliberate (P-B4) and the extraction
// preserves it.
func (m *Manager) modelTokenPriorsLocked(engine, model string, now time.Time) (promptEMA, outputEMA float64, ok bool) {
	priors, folded := m.obsTokenPriors[schedulerwire.ModelKey{Engine: engine, Model: model}]
	if !folded {
		return 0, 0, false
	}
	for key, stored := range m.observations {
		if key.engine == engine && key.model == model && now.Sub(stored.lastSeen) <= observationFreshness {
			return priors.prompt, priors.output, true
		}
	}
	return 0, 0, false
}

// sweepObservationsAt drops observation state idle past observationIdleTTL
// (ruling P-B8), riding the same emit pass that prunes emittedModels so
// store growth is bounded by time, not by demand. Token priors go with the
// samples they summarize: once a model's last (engine, host) key is dropped,
// the prior is summarizing nothing.
func (m *Manager) sweepObservationsAt(now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for key, stored := range m.observations {
		if now.Sub(stored.lastSeen) > observationIdleTTL {
			delete(m.observations, key)
		}
	}
	for model := range m.obsTokenPriors {
		if !m.storesObservationsForLocked(model) {
			delete(m.obsTokenPriors, model)
		}
	}
}

// storesObservationsForLocked reports whether any observation key remains for
// one (engine, model). Caller holds m.mu. The store is bounded by engines ×
// hosts × models of live traffic, so the scan beats maintaining a reverse
// index that must stay true through every fold and sweep.
func (m *Manager) storesObservationsForLocked(model schedulerwire.ModelKey) bool {
	for key := range m.observations {
		if key.engine == model.Engine && key.model == model.Model {
			return true
		}
	}
	return false
}
