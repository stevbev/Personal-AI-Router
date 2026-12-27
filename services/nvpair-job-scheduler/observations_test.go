// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// observationParams marshals the payload exactly as the proxy's broker link
// sends it, so the intake under test parses wire bytes, not a native struct.
func observationParams(t *testing.T, observed schedulerwire.Observation) json.RawMessage {
	t.Helper()
	params, err := json.Marshal(observed)
	require.NoError(t, err, "marshal observation")
	return params
}

// TestApplyObservation_StoresBucketSamplesForTheKey: clean completions fold
// into per-concurrency-bucket counts keyed by (engine, host, model), and the
// counts read back through the estimator's read path. Samples for a neighbor
// of the keying tuple must not cross.
func TestApplyObservation_StoresBucketSamplesForTheKey(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400,
	}

	for _, bucket := range []int{1, 1, 2} {
		sample := base
		sample.Bucket = bucket
		require.True(t, manager.applyObservation(observationParams(t, sample)), "stored the bucket-%d sample", bucket)
	}

	estimates := manager.observationEstimates("llamacpp", "big.gguf", time.Now())
	require.Len(t, estimates, 1, "one host was observed for the key")
	estimate, ok := estimates["uuid-a"]
	require.True(t, ok, "the observed host reads back (%v)", estimates)
	assert.Equal(t, 3, estimate.samples, "total samples across buckets")
	assert.Equal(t, [5]int{2, 1, 0, 0, 0}, estimate.bucketCounts, "two solo samples and one at concurrency 2")
	assert.False(t, estimate.lastSeen.IsZero(), "lastSeen tracks the newest folded sample")

	assert.Empty(t, manager.observationEstimates("ollama", "big.gguf", time.Now()), "samples crossed the engine term of the key")
	assert.Empty(t, manager.observationEstimates("llamacpp", "other.gguf", time.Now()), "samples crossed the model term of the key")
}

// TestApplyObservation_IgnoresOutOfRangeBucket: the wire bucket is a mean
// concurrency the proxy clipped to 1..5 (ruling P-B1), so anything below 1 —
// or far enough past the top that the clip rule itself was broken — marks a
// mislabeled sample. A wrong concurrency poisons a bucket and mispredicts at
// every higher concurrency, so it is rejected with nothing stored.
func TestApplyObservation_IgnoresOutOfRangeBucket(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	for _, bucket := range []int{0, -3, 7, 100} {
		sample := schedulerwire.Observation{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: bucket,
			WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400,
		}
		assert.False(t, manager.applyObservation(observationParams(t, sample)), "bucket %d was accepted", bucket)
	}
	assert.Empty(t, manager.observationEstimates("llamacpp", "big.gguf", time.Now()), "a rejected bucket stored something")
}

// TestApplyObservation_ClipsBucketsPastTheTopToFive: the single value just
// past the top is stored in bucket 5 rather than rejected — the request
// really was at least five-deep, and dropping it would starve the top bucket
// to an off-by-one producer.
func TestApplyObservation_ClipsBucketsPastTheTopToFive(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	for _, bucket := range []int{5, 6} {
		sample := schedulerwire.Observation{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: bucket,
			WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400,
		}
		require.True(t, manager.applyObservation(observationParams(t, sample)), "bucket %d was rejected", bucket)
	}
	estimate, ok := manager.observationEstimates("llamacpp", "big.gguf", time.Now())["uuid-a"]
	require.True(t, ok, "observed host reads back")
	assert.Equal(t, [5]int{0, 0, 0, 0, 2}, estimate.bucketCounts, "both deep samples land in the top bucket")
}

// TestApplyObservation_RejectsIncompleteKeyTuple: a sample missing any term
// of the (engine, host, model) tuple belongs to no key; folding it would
// attribute the load to a phantom host or model that no ranking can name.
func TestApplyObservation_RejectsIncompleteKeyTuple(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	full := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
		WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400,
	}
	for _, sample := range []schedulerwire.Observation{
		func() schedulerwire.Observation { s := full; s.Engine = ""; return s }(),
		func() schedulerwire.Observation { s := full; s.Model = ""; return s }(),
		func() schedulerwire.Observation { s := full; s.HostUUID = ""; return s }(),
	} {
		assert.False(t, manager.applyObservation(observationParams(t, sample)), "incomplete tuple %+v was accepted", sample)
	}
	assert.False(t, manager.applyObservation(json.RawMessage(`{"engine":`)), "malformed JSON was accepted")
	assert.Empty(t, manager.observationEstimates("llamacpp", "big.gguf", time.Now()), "an incomplete tuple stored something")
}

// TestApplyObservation_FoldsRateAndTokenEMAsAtTelemetryAlpha: each stored
// sample folds into its bucket's decode-time, output-token, time-to-first-
// token, and prompt-token sums plus an EMA of the bucket's tokens-per-second,
// and into the model's token-size EMAs, all at the same alpha as GPU
// telemetry (ruling P-B1). Decode time is wall time minus time-to-first-
// token; the ttfb and prompt sums are what the fit later derives the prefill
// rate from.
func TestApplyObservation_FoldsRateAndTokenEMAsAtTelemetryAlpha(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	first := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
		WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 100, OutputTokens: 400,
	} // decode 4 s at 100 tokens/s
	second := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
		WallMs: 2_100, TTFBMs: 100, PromptTokens: 200, OutputTokens: 100,
	} // decode 2 s at 50 tokens/s
	require.True(t, manager.applyObservation(observationParams(t, first)), "store the first sample")
	require.True(t, manager.applyObservation(observationParams(t, second)), "store the second sample")

	manager.mu.Lock()
	stored := manager.observations[obsKey{engine: "llamacpp", host: "uuid-a", model: "big.gguf"}]
	priors := manager.obsTokenPriors[schedulerwire.ModelKey{Engine: "llamacpp", Model: "big.gguf"}]
	manager.mu.Unlock()

	bucket := stored.buckets[0]
	assert.Equal(t, 2, bucket.samples, "bucket sample count")
	assert.Equal(t, int64(6_000), bucket.sumDecodeMs, "decode time summed: (5000-1000) + (2100-100)")
	assert.Equal(t, int64(500), bucket.sumOutputTokens, "output tokens summed")
	assert.Equal(t, int64(1_100), bucket.sumTTFBMs, "time-to-first-token summed: 1000 + 100")
	assert.Equal(t, int64(300), bucket.sumPromptTokens, "prompt tokens summed: 100 + 200")
	assert.InDelta(t, 82.5, bucket.rateEma, 0.001, "0.35×50 + 0.65×100 tokens/s")
	assert.InDelta(t, 135, priors.prompt, 0.001, "0.35×200 + 0.65×100 prompt tokens")
	assert.InDelta(t, 295, priors.output, 0.001, "0.35×100 + 0.65×400 output tokens")
}

// TestObservationEstimates_StaleAfterTenMinutesReadsAbsent: ruling P-B3 — a
// sample older than the freshness window reads as absent, never as a zero
// rate. Absent and stale stay deliberately indistinguishable, mirroring the
// capacity store's rule.
func TestObservationEstimates_StaleAfterTenMinutesReadsAbsent(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	sample := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
		WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400,
	}
	require.True(t, manager.applyObservationAt(sample, base), "store the sample")

	require.Len(t, manager.observationEstimates("llamacpp", "big.gguf", base.Add(observationFreshness)), 1,
		"a sample exactly one freshness window old is still believed")

	// One millisecond past the window uuid-a is gone; uuid-b, sampled
	// inside it, proves the read is per-host rather than per-(engine, model).
	freshHost := sample
	freshHost.HostUUID = "uuid-b"
	require.True(t, manager.applyObservationAt(freshHost, base.Add(observationFreshness)), "store the second host's sample")
	estimates := manager.observationEstimates("llamacpp", "big.gguf", base.Add(observationFreshness+time.Millisecond))
	assert.Equal(t, []string{"uuid-b"}, slices.Sorted(maps.Keys(estimates)), "only the freshly sampled host reads back")
}

// TestObservationIdleTTLDropsUnseenKeys: ruling P-B8 — freshness only makes
// idle samples unreadable; the sweep on the emit pass frees them an hour
// after their last sample, pruning the store the way liveDemandKeysAt prunes
// emittedModels. A model whose last host is dropped loses its token priors
// too: an hour without a single completed request is a model the scheduler
// should again have no opinion about.
func TestObservationIdleTTLDropsUnseenKeys(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	quiet := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-quiet", Bucket: 1,
		WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400,
	}
	recent := quiet
	recent.HostUUID = "uuid-busy"
	retired := quiet
	retired.Model = "gone.gguf"
	require.True(t, manager.applyObservationAt(quiet, base), "store the host that goes idle")
	require.True(t, manager.applyObservationAt(recent, base.Add(observationIdleTTL)), "store the host sampled inside the TTL")
	require.True(t, manager.applyObservationAt(retired, base), "store the model about to be retired")

	manager.emitModelPriorities(base.Add(observationIdleTTL+time.Millisecond), false)

	manager.mu.Lock()
	var hosts []string
	for key := range manager.observations {
		if key.engine == "llamacpp" && key.model == "big.gguf" {
			hosts = append(hosts, key.host)
		}
	}
	_, retiredPriors := manager.obsTokenPriors[schedulerwire.ModelKey{Engine: "llamacpp", Model: "gone.gguf"}]
	_, keptPriors := manager.obsTokenPriors[schedulerwire.ModelKey{Engine: "llamacpp", Model: "big.gguf"}]
	manager.mu.Unlock()

	assert.Equal(t, []string{"uuid-busy"}, hosts, "only the recently sampled host survived the idle sweep")
	assert.False(t, retiredPriors, "a model with no stored keys left kept its token priors")
	assert.True(t, keptPriors, "a model with a surviving host lost its token priors")
}

// TestHandleMessage_ObservationNotificationStoresAndRecomputesWithoutEmitChurn:
// intake routing mirrors telemetry's — the notification folds into the store
// and its stored verdict triggers a recompute pass. Nothing in this intake
// moves a ranking-relevant value, so the pass must change no emitted frame;
// its trace is the expired demand-window entry it prunes, which only a real
// recompute removes.
func TestHandleMessage_ObservationNotificationStoresAndRecomputesWithoutEmitChurn(t *testing.T) {
	recorder := &capRW{}
	manager := NewManager(NewCodec(recorder), time.Second)
	manager.handleMessage(&Message{
		JSONRPC: "2.0",
		Method:  "discovery:nodes-changed",
		Params:  json.RawMessage(`[{"hostUuid":"uuid-a"},{"hostUuid":"uuid-b"}]`),
	})

	staleKey := schedulerwire.ModelKey{Engine: "llamacpp", Model: "big.gguf"}
	manager.mu.Lock()
	manager.emittedModels[staleKey] = modelFrame{
		frame: schedulerwire.ModelPriority{Engine: "llamacpp", Model: "big.gguf", Nodes: []string{"uuid-a"}},
		at:    time.Now().Add(-demandWindow - time.Second),
	}
	manager.mu.Unlock()

	params := observationParams(t, schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
		WallMs: 4_000, TTFBMs: 500, PromptTokens: 100, OutputTokens: 40,
	})
	manager.handleMessage(&Message{JSONRPC: "2.0", Method: schedulerwire.MethodObservation, Params: params})

	assert.Len(t, manager.observationEstimates("llamacpp", "big.gguf", time.Now()), 1, "the notification was not stored")

	manager.mu.Lock()
	_, stillTracked := manager.emittedModels[staleKey]
	manager.mu.Unlock()
	assert.False(t, stillTracked, "the observation triggered no recompute pass")

	for _, engine := range schedulerEngines {
		require.Len(t, recorder.priorities(t, engine), 1,
			"%s re-emitted its ranking; an observation must not move node-wide ranks", engine)
	}
	assert.Empty(t, recorder.modelFrames(t, "llamacpp", "big.gguf"), "the observation minted a constrained frame")
}

// TestObservationWirePayload_CarriesOnlyTheRuledKeys: privacy pin mirroring
// the proxy's — the marshalled notification holds exactly the ruled P-B9
// keys, and every other wire shape change shows up here. A new key on this
// payload is data crossing a process boundary under a contract that promises
// integers and the keying tuple only. cachedTokens is the one optional key:
// absent means the engine stated no cached-token figure, not zero.
func TestObservationWirePayload_CarriesOnlyTheRuledKeys(t *testing.T) {
	full := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 2,
		WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400, ColdLoad: true,
	}
	cached := 128
	stated := full
	stated.CachedTokens = &cached

	for _, test := range []struct {
		name     string
		observed schedulerwire.Observation
		want     []string
	}{
		{
			name:     "absent cached-token figure omits the key",
			observed: full,
			want: []string{"bucket", "coldLoad", "engine", "hostUuid", "model",
				"outputTokens", "promptTokens", "ttfbMs", "wallMs"},
		},
		{
			name:     "stated cached-token figure adds its key",
			observed: stated,
			want: []string{"bucket", "cachedTokens", "coldLoad", "engine", "hostUuid",
				"model", "outputTokens", "promptTokens", "ttfbMs", "wallMs"},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			var fields map[string]json.RawMessage
			require.NoError(t, json.Unmarshal(observationParams(t, test.observed), &fields), "decode the marshalled payload")
			assert.Equal(t, test.want, slices.Sorted(maps.Keys(fields)), "payload key set")
		})
	}
}

// --- the rate fit (rulings P-B1, P-B2, P-B4) ---

// storeContentionSeries folds one synthetic fit fixture into the manager at
// seenAt for llamacpp/big.gguf/uuid-a. Its nine samples lie exactly on the
// contention model P-B2 fits with coefficient 0.3 over a 100 tokens/s solo:
// bucket 2 runs 400 tokens in 5 200 decoded ms (100/(1+0.3×1) t/s) and bucket
// 4 runs them in 7 600 decoded ms (100/(1+0.3×3) t/s). The bucket-1 samples
// also carry 600 prompt tokens inside 3 000 ms of time-to-first-token, so the
// prefill rate the fit derives is 200 tokens/s.
func storeContentionSeries(t *testing.T, manager *Manager, seenAt time.Time) {
	t.Helper()
	add := func(count int, sample schedulerwire.Observation) {
		t.Helper()
		for range count {
			sample.Engine, sample.Model, sample.HostUUID = "llamacpp", "big.gguf", "uuid-a"
			require.Truef(t, manager.applyObservationAt(sample, seenAt), "store the bucket-%d sample", sample.Bucket)
		}
	}
	add(3, schedulerwire.Observation{Bucket: 1, WallMs: 7_000, TTFBMs: 3_000, PromptTokens: 600, OutputTokens: 400})
	add(3, schedulerwire.Observation{Bucket: 2, WallMs: 5_300, TTFBMs: 100, PromptTokens: 500, OutputTokens: 400})
	add(3, schedulerwire.Observation{Bucket: 4, WallMs: 7_700, TTFBMs: 100, PromptTokens: 500, OutputTokens: 400})
}

// TestEstimateSoloRate_NeedsThreeBucketOneSamples: ruling P-B1's anchor — the
// solo rate exists only once bucket 1 itself holds three samples. Data from
// deeper buckets cannot stand in, because every prediction is measured
// relative to solo.
func TestEstimateSoloRate_NeedsThreeBucketOneSamples(t *testing.T) {
	// Each filled bucket reads 100 tokens per decoded second — 400 tokens per
	// 4 000 ms, times its sample count.
	soloRateBucket := func(samples int) obsBucket {
		return obsBucket{
			samples:         samples,
			sumDecodeMs:     int64(samples) * 4_000,
			sumOutputTokens: int64(samples) * 400,
		}
	}

	noAnchor := func(name string, buckets [observationBucketCount]obsBucket) {
		t.Run(name, func(t *testing.T) {
			tps, ok := estimateSoloRate(buckets)
			assert.False(t, ok)
			assert.Zero(t, tps, "a bucket-1 shortage must read as no rate, not some rate")
		})
	}
	noAnchor("two solo samples are not yet an anchor",
		[observationBucketCount]obsBucket{soloRateBucket(2)})
	noAnchor("deep samples cannot substitute for bucket one",
		[observationBucketCount]obsBucket{soloRateBucket(2), {}, soloRateBucket(5)})

	t.Run("three solo samples anchor the pooled rate", func(t *testing.T) {
		tps, ok := estimateSoloRate([observationBucketCount]obsBucket{soloRateBucket(3)})
		require.True(t, ok)
		assert.InDelta(t, 100, tps, 1e-9, "1 200 output tokens over 12 000 decoded ms")
	})
}

// TestEstimateContention_FitAppliesOnlyAfterEightSamplesTwoBuckets: ruling
// P-B2 — the single contention parameter is a least-squares line through the
// origin of decode_solo/observed − 1 over concurrency − 1, fit only once at
// least eight samples are spread across at least two buckets holding three
// each. Below the gate the fit stays off (contention 0), so every concurrency
// reads the solo rate and thin data can never predict better than solo.
func TestEstimateContention_FitAppliesOnlyAfterEightSamplesTwoBuckets(t *testing.T) {
	// A bucket of `samples` requests each generating `tokens` over
	// `decodeMs`; its pooled rate is tokens×1000/decodeMs tokens per second.
	bucket := func(samples, tokens, decodeMs int) obsBucket {
		return obsBucket{
			samples:         samples,
			sumDecodeMs:     int64(samples) * int64(decodeMs),
			sumOutputTokens: int64(samples) * int64(tokens),
		}
	}

	// The seeded contention is 0.3 over a 100 t/s solo: bucket 2 at
	// 400 tok/5 200 ms and bucket 4 at 400 tok/7 600 ms. Nine samples across
	// three full buckets clear every gate.
	fitted := [observationBucketCount]obsBucket{
		bucket(3, 400, 4_000), bucket(3, 400, 5_200), {}, bucket(3, 400, 7_600),
	}
	solo, ok := estimateSoloRate(fitted)
	require.True(t, ok, "the fixture carries a bucket-1 anchor")
	require.InDelta(t, 100, solo, 1e-9, "the anchor is the bucket-1 pooled rate")
	assert.InDelta(t, 0.3, estimateContention(fitted, solo), 1e-9, "the fit recovers the seeded coefficient")

	noFit := func(name string, buckets [observationBucketCount]obsBucket) {
		t.Run(name, func(t *testing.T) {
			assert.Zero(t, estimateContention(buckets, 100), "below the gate every concurrency must read the solo rate")
		})
	}
	noFit("seven samples across two full buckets keep the fit off",
		[observationBucketCount]obsBucket{bucket(4, 400, 4_000), bucket(3, 400, 5_200)})
	noFit("ten samples with only one full bucket keep the fit off",
		[observationBucketCount]obsBucket{bucket(8, 400, 4_000), bucket(2, 400, 4_400)})
}

// TestPredictedSeconds_MatchesTheSpecFormula: §6.5's decode math on the fit.
// With the fitted fixture (solo 100 t/s, contention 0.3, prefill 200 t/s) a
// request joining two already-running work at concurrency 3, carrying 1 000
// prompt tokens of which 400 are cached and asking for 200 output tokens, is
// hand-computed at three decimals:
//
//	(1000 − 400)/200            = 3.000 s of prompt processing
//	200/(100/(1 + 0.3×2))       = 200/62.5 = 3.200 s of decode
//	total                        = 6.200 s
func TestPredictedSeconds_MatchesTheSpecFormula(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	storeContentionSeries(t, manager, base)

	estimate, ok := manager.observationEstimates("llamacpp", "big.gguf", base)["uuid-a"]
	require.True(t, ok, "the fixture's host reads back")
	require.True(t, estimate.usable, "nine samples with a three-sample solo bucket are usable")
	assert.Equal(t, [5]int{3, 3, 0, 3, 0}, estimate.bucketCounts, "the fixture's per-bucket counts")
	assert.InDelta(t, 100, estimate.soloRate, 1e-9, "the bucket-1 pooled rate")
	assert.InDelta(t, 0.3, estimate.contention, 1e-9, "the fitted contention parameter")

	secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 1_000, 400, 200, base)
	require.True(t, ok, "a fitted, fresh estimate predicts")
	assert.InDelta(t, 6.200, secs, 1e-9, "3.000 s prompt + 3.200 s decode")
}

// TestPredictedSeconds_StaleEstimateDegradesTowardUnknown: ruling P-B4 — a
// known estimate keeps predicting between five and ten minutes without
// samples, degraded linearly from ×1.0 to ×1.25, and then becomes unknown —
// never a degraded-to-zero prediction.
func TestPredictedSeconds_StaleEstimateDegradesTowardUnknown(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	storeContentionSeries(t, manager, base)

	known := func(name string, age time.Duration, want float64, delta float64) {
		t.Run(name, func(t *testing.T) {
			secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 1_000, 400, 200, base.Add(age))
			require.True(t, ok)
			assert.InDelta(t, want, secs, delta)
		})
	}
	unknown := func(name string, age time.Duration) {
		t.Run(name, func(t *testing.T) {
			secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 1_000, 400, 200, base.Add(age))
			assert.False(t, ok, "the owner must read unknown, never a degraded-to-zero prediction")
			assert.Zero(t, secs)
		})
	}

	known("five minutes of quiet still predict undegraded", 5*time.Minute, 6.200, 1e-9)
	// The curve's midpoint: 6.200 × (1 + 0.25×½) = 6.975.
	known("seven and a half minutes carry half the penalty", 7*time.Minute+30*time.Second, 6.975, 1e-9)
	known("the penalty approaches 25% just before the window closes", observationFreshness-time.Millisecond, 7.750, 1e-3)
	// P-B4 states the owner is unknown AT ten minutes, so the boundary cuts
	// at the window's end itself — see predictedSecondsAt's comment.
	unknown("at ten minutes the owner is unknown", observationFreshness)
	unknown("past the window the owner stays unknown", observationFreshness+time.Hour)
}

// TestPredictedSeconds_ThinDataNeverPredictsBetterThanSolo: P-B2's
// conservative arm — until the contention fit may run, deeper concurrency
// prices at exactly the solo rate, and even a bucket that *measures* twice
// solo's rate (noise, not physics) cannot pull a prediction below solo's: a
// negative fitted slope clamps to zero.
func TestPredictedSeconds_ThinDataNeverPredictsBetterThanSolo(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	store := func(count int, sample schedulerwire.Observation) {
		t.Helper()
		for range count {
			sample.Engine, sample.Model, sample.HostUUID = "llamacpp", "big.gguf", "uuid-a"
			require.Truef(t, manager.applyObservationAt(sample, base), "store the bucket-%d sample", sample.Bucket)
		}
	}
	// Three solo samples: 400 tokens over 4 000 decoded ms (100 t/s) with 600
	// prompt tokens inside 3 000 ms of ttfb (200 t/s prefill).
	store(3, schedulerwire.Observation{Bucket: 1, WallMs: 7_000, TTFBMs: 3_000, PromptTokens: 600, OutputTokens: 400})
	// Two bucket-3 samples that look fast — 800 tokens over 4 000 decoded ms
	// — five samples in all, far below the contention gate.
	store(2, schedulerwire.Observation{Bucket: 3, WallMs: 4_100, TTFBMs: 100, PromptTokens: 100, OutputTokens: 800})

	// Hand-computed solo price: 600/200 = 3.000 s prompt + 200/100 = 2.000 s
	// decode = 5.000 s.
	soloPrice, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 0, 600, 0, 200, base)
	require.True(t, ok)
	assert.InDelta(t, 5.000, soloPrice, 1e-9)

	deepPrice, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 3, 600, 0, 200, base)
	require.True(t, ok)
	assert.Equal(t, soloPrice, deepPrice, "unfit data must price concurrency 4 exactly like solo")

	// Three more fast samples clear eight across two full buckets, so the
	// fit finally runs — and measures faster-than-solo, which clamps to zero.
	store(3, schedulerwire.Observation{Bucket: 3, WallMs: 4_100, TTFBMs: 100, PromptTokens: 100, OutputTokens: 800})
	estimate, ok := manager.observationEstimates("llamacpp", "big.gguf", base)["uuid-a"]
	require.True(t, ok)
	assert.True(t, estimate.usable)
	assert.Zero(t, estimate.contention, "a fit slope below zero clamps to the ruled c_fit ≥ 0")

	clampedPrice, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 3, 600, 0, 200, base)
	require.True(t, ok)
	assert.Equal(t, soloPrice, clampedPrice, "the clamped fit still prices concurrency 4 like solo")
}

// TestPredictedSeconds_WithoutSoloAnchorStaysUnknown: ruling P-B1 — deep
// buckets may each hold their own usable estimate, but with fewer than three
// solo samples there is no anchor to measure against, so the prediction is
// unknown. Unknown ranks after every estimated host later; it must never be
// a zero.
func TestPredictedSeconds_WithoutSoloAnchorStaysUnknown(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	for range 8 {
		require.True(t, manager.applyObservationAt(schedulerwire.Observation{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 2,
			WallMs: 4_100, TTFBMs: 100, PromptTokens: 100, OutputTokens: 800,
		}, base), "store the bucket-2 sample")
	}

	estimate, ok := manager.observationEstimates("llamacpp", "big.gguf", base)["uuid-a"]
	require.True(t, ok, "the host's samples are stored and fresh")
	assert.False(t, estimate.usable, "eight deep samples without a solo bucket are not usable")

	secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 1_000, 400, 200, base)
	assert.False(t, ok, "no solo anchor means no prediction, never a guessed one")
	assert.Zero(t, secs)
}

// TestPredictedSeconds_UncachedPromptWithoutPrefillRateStaysUnknown: the
// prefill rate comes from solo samples' prompt tokens over their time-to-
// first-token; an engine that stated no ttfb leaves it underivable. A request
// with uncached prompt must not get the prompt term for free (absent ≠
// zero), while a fully cached prompt — no prompt work at all — predicts on
// the decode half alone.
func TestPredictedSeconds_UncachedPromptWithoutPrefillRateStaysUnknown(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	for range 3 {
		require.True(t, manager.applyObservationAt(schedulerwire.Observation{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
			WallMs: 4_000, TTFBMs: 0, PromptTokens: 600, OutputTokens: 400,
		}, base), "store the ttfb-less solo sample")
	}

	_, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 0, 600, 0, 200, base)
	assert.False(t, ok, "uncached prompt work with no prefill rate must not predict as free")

	// 200 output tokens at 100 t/s decode (wall 4 000 ms, ttfb 0): 2.000 s.
	secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 0, 600, 600, 200, base)
	require.True(t, ok, "a fully cached prompt needs no prefill rate")
	assert.InDelta(t, 2.000, secs, 1e-9)
}

// TestModelTokenPriors_ReportsFreshFoldedSizes: the request-size EMAs folded
// from the observation stream's token counts read back for the frame-time
// priors (P-B5), while a model whose newest sample aged past the freshness
// window has no honest size opinion left — ok=false, not a stale fold.
func TestModelTokenPriors_ReportsFreshFoldedSizes(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	first := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
		WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 100, OutputTokens: 400,
	}
	second := first
	second.PromptTokens, second.OutputTokens = 200, 100
	require.True(t, manager.applyObservation(observationParams(t, first)), "store the first sample")
	require.True(t, manager.applyObservation(observationParams(t, second)), "store the second sample")

	prompt, output, ok := manager.modelTokenPriors("llamacpp", "big.gguf")
	require.True(t, ok, "a freshly sampled model has priors")
	assert.InDelta(t, 135, prompt, 0.001, "0.35×200 + 0.65×100 prompt tokens")
	assert.InDelta(t, 295, output, 0.001, "0.35×100 + 0.65×400 output tokens")

	_, _, ok = manager.modelTokenPriors("llamacpp", "never.gguf")
	assert.False(t, ok, "a model nobody sampled reports priors")

	stale := NewManager(NewCodec(nopRW{}), time.Second)
	require.True(t, stale.applyObservationAt(first, time.Now().Add(-observationFreshness-time.Hour)),
		"store the only sample, an hour past the window")
	_, _, ok = stale.modelTokenPriors("llamacpp", "big.gguf")
	assert.False(t, ok, "samples past the freshness window must not vouch for request sizes")
}

// TestStatus_SurfacesEstimateFitsAndOmitsStaleKeys: the status estimates
// section is the Checkpoint 2 measurement surface — per (engine, model) every
// host with samples inside the freshness window, publishing the stored
// per-bucket counts and the fit's verdict. A believed-but-unfit key shows up
// with usable:false, because what the scheduler believes includes believing
// too little; a key past the window is absent exactly like the capacity
// section treats stale hosts.
func TestStatus_SurfacesEstimateFitsAndOmitsStaleKeys(t *testing.T) {
	rec := &capRW{}
	manager := NewManager(NewCodec(rec), 24*time.Hour)
	base := time.Now()
	store := func(host string, seenAt time.Time, count int, sample schedulerwire.Observation) {
		t.Helper()
		for range count {
			sample.Engine, sample.Model, sample.HostUUID = "llamacpp", "big.gguf", host
			require.Truef(t, manager.applyObservationAt(sample, seenAt), "store the bucket-%d sample for %s", sample.Bucket, host)
		}
	}
	soloSample := schedulerwire.Observation{Bucket: 1, WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400} // decode 4 s → 100 t/s
	store("uuid-fit", base, 3, soloSample)
	store("uuid-thin", base, 3, schedulerwire.Observation{Bucket: 2, WallMs: 5_000, TTFBMs: 1_000, PromptTokens: 200, OutputTokens: 400})
	store("uuid-old", base.Add(-observationFreshness-time.Hour), 1, soloSample)

	id := json.RawMessage(`11`)
	manager.handleMessage(&Message{JSONRPC: "2.0", ID: &id, Method: "scheduler:get-status"})

	var response struct {
		Result struct {
			Estimates map[string]map[string]map[string]ObservationEstimate `json:"estimates"`
		} `json:"result"`
	}
	decoded := false
	for line := range strings.SplitSeq(rec.String(), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || !strings.Contains(line, `"id":11`) {
			continue
		}
		require.NoError(t, json.Unmarshal([]byte(line), &response), "decode scheduler:get-status response")
		decoded = true
	}
	require.True(t, decoded, "scheduler:get-status response frame")

	fit := response.Result.Estimates["llamacpp"]["big.gguf"]["uuid-fit"]
	assert.True(t, fit.Usable, "three solo samples are usable")
	assert.Equal(t, []int{3, 0, 0, 0, 0}, fit.SamplesPerBucket, "per-bucket sample counts")
	assert.InDelta(t, 100, fit.SoloRate, 1e-9, "the bucket-1 pooled rate")
	assert.Zero(t, fit.Contention, "three samples cannot fit contention")
	assert.Greater(t, fit.LastSeen, int64(0), "lastSeen publishes when the newest sample arrived")

	thin := response.Result.Estimates["llamacpp"]["big.gguf"]["uuid-thin"]
	assert.False(t, thin.Usable, "samples without a solo anchor publish as unusable")
	assert.Equal(t, []int{0, 3, 0, 0, 0}, thin.SamplesPerBucket)
	assert.Zero(t, thin.SoloRate, "an unusable key publishes no rate to mistake for one")

	_, stale := response.Result.Estimates["llamacpp"]["big.gguf"]["uuid-old"]
	assert.False(t, stale, "a key past the freshness window reads exactly like an absent one")
}
