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
	// (ruling P-B1). One value past the top is stored clipped — the request
	// really was at least five-deep, and a bucket-starved top bucket is what
	// an off-by-one producer would leave behind. Anything further
	// contradicts the clip rule outright and is rejected unchanged: a
	// mislabeled concurrency poisons its bucket and mispredicts at every
	// higher concurrency.
	observationBucketLow   = 1
	observationBucketHigh  = 6
	observationBucketCount = 5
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
// milliseconds), and rateEma keeps an online smoothed rate per sample.
type obsBucket struct {
	samples         int
	sumDecodeMs     int64
	sumOutputTokens int64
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
// model), shaped for the estimator's reads. Only counts and lastSeen are
// populated by intake; the rate fields (rateTps, soloRate, contention,
// usable) belong to the fit that consumes the store, and their zero values
// mean exactly "no fit yet" — which must never be read as "zero rate".
type modelEstimate struct {
	rateTps      float64
	soloRate     float64
	contention   float64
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

	m.mu.Lock()
	defer m.mu.Unlock()

	key := obsKey{engine: observed.Engine, host: observed.HostUUID, model: observed.Model}
	stored := m.observations[key]
	observedBucket := &stored.buckets[bucket-1]
	observedBucket.samples++
	observedBucket.sumDecodeMs += decodeMs
	observedBucket.sumOutputTokens += int64(observed.OutputTokens)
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
// (engine, model) key that are still fresh at now. Absent and stale are
// deliberately indistinguishable (ruling P-B3): a host whose newest sample is
// older than observationFreshness is simply not in the map — never a zero
// rate read as an idle opinion.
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
		estimate := modelEstimate{lastSeen: stored.lastSeen}
		for i, bucket := range stored.buckets {
			estimate.samples += bucket.samples
			estimate.bucketCounts[i] = bucket.samples
		}
		estimates[key.host] = estimate
	}
	return estimates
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
