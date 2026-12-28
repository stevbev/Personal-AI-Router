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
	contention, fitRan := estimateContention(fitted, solo)
	assert.True(t, fitRan, "nine samples across three full buckets clear the P-B2 gates")
	assert.InDelta(t, 0.3, contention, 1e-9, "the fit recovers the seeded coefficient")

	noFit := func(name string, buckets [observationBucketCount]obsBucket) {
		t.Run(name, func(t *testing.T) {
			contention, fitRan := estimateContention(buckets, 100)
			assert.False(t, fitRan, "below the gate the fit must stay off")
			assert.Zero(t, contention, "below the gate every concurrency must read the solo rate")
		})
	}
	noFit("seven samples across two full buckets keep the fit off",
		[observationBucketCount]obsBucket{bucket(4, 400, 4_000), bucket(3, 400, 5_200)})
	noFit("ten samples with only one full bucket keep the fit off",
		[observationBucketCount]obsBucket{bucket(8, 400, 4_000), bucket(2, 400, 4_400)})
}

// storeGentleContentionSeries folds the vLLM-shaped fit fixture into the
// manager at seenAt for llamacpp/big.gguf/uuid-a through the real intake:
// buckets 1, 2, and 4 each hold three samples on a mild curve — the decode
// multipliers over the 100 tokens/s solo are 1.00, 1.05, and 1.15 (400 output
// tokens over 4 000, 4 200, and 4 600 decoded ms) — and the bucket-1 samples
// carry 400 prompt tokens inside 2 000 ms of time-to-first-token, so the
// prefill rate is 200 tokens/s. The deep buckets state no wait (vLLM's wide
// slot count never makes it wait): their TTFB is prefill only.
func storeGentleContentionSeries(t *testing.T, manager *Manager, seenAt time.Time) {
	t.Helper()
	add := func(count int, sample schedulerwire.Observation) {
		t.Helper()
		for range count {
			sample.Engine, sample.Model, sample.HostUUID = "llamacpp", "big.gguf", "uuid-a"
			require.Truef(t, manager.applyObservationAt(sample, seenAt), "store the bucket-%d sample", sample.Bucket)
		}
	}
	add(3, schedulerwire.Observation{Bucket: 1, WallMs: 6_000, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400})
	add(3, schedulerwire.Observation{Bucket: 2, WallMs: 6_200, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400})
	add(3, schedulerwire.Observation{Bucket: 4, WallMs: 6_600, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400})
}

// TestPredictedSeconds_ClampsContentionPastThePopulatedRange is ruling
// R2A-17 on the vLLM-shaped surface: pricing past the populated bucket range
// clamps to the last populated bucket's multiplier and never extrapolates.
// The drive-3 miss was exactly this extrapolation — vLLM's "5+" samples sit
// at x = 4 yet a c=8 request was priced at x = 7 on the linear line (+0.432).
//
// Hand-computed on the fixture (solo 100 t/s, prefill 200 t/s, 400 prompt and
// 400 output tokens priced): at expectedConcurrency 7 (c=8, x=7) the curve
// clamps to the bucket-4 multiplier 1.15:
//
//	400/200            = 2.000 s of prompt processing
//	400/(100/1.15)     = 4.600 s of decode
//	total              = 6.600 s
//
// The linear model instead extrapolates 1 + 0.05×7 = 1.35 there — 7.400 s —
// so the clamp must land strictly below it, and every deeper concurrency must
// price identically: growth past the populated range never increases the
// estimate.
func TestPredictedSeconds_ClampsContentionPastThePopulatedRange(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	storeGentleContentionSeries(t, manager, base)

	estimate, ok := manager.observationEstimates("llamacpp", "big.gguf", base)["uuid-a"]
	require.True(t, ok, "the fixture's host reads back")
	require.True(t, estimate.usable, "nine samples with a three-sample solo bucket are usable")
	assert.InDelta(t, 0.05, estimate.contention, 1e-9, "the fit ran: the least-squares slope over the gentle buckets")

	// Inside the populated range the curve interpolates piecewise-linearly:
	// c=3 (x=2) sits midway between the bucket-2 multiplier (1.05) and the
	// bucket-4 multiplier (1.15) at 1.10 ⇒ 2.000 + 400/(100/1.10) = 6.400 s.
	inRange, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 400, 0, 400, base)
	require.True(t, ok)
	assert.InDelta(t, 6.400, inRange, 1e-9, "c=3 interpolates between the populated multipliers")

	// Past the range: the bucket-4 clamp, strictly below the 7.400 s the
	// linear extrapolation would charge.
	clamped, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, base)
	require.True(t, ok)
	assert.InDelta(t, 6.600, clamped, 1e-9, "c=8 prices at the bucket-4 multiplier, clamped")
	assert.Less(t, clamped, 7.400, "the clamp must stay strictly below the extrapolated 1.35 multiplier")

	// Growth beyond the populated range never increases the estimate: every
	// concurrency past the last populated bucket clamps to the same 1.15.
	for _, expectedConcurrency := range []int{8, 9, 12} {
		secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", expectedConcurrency, 400, 0, 400, base)
		require.True(t, ok)
		assert.InDelta(t, 6.600, secs, 1e-9, "c=%d clamps to the same populated multiplier", expectedConcurrency+1)
	}
}

// TestPredictedSeconds_BelowTheContentionGatePricesEveryConcurrencyAtSolo
// pins P-B2's letter under the new curve: a surface that does not clear the
// fit's gates (six samples across two buckets, below the eight-sample floor)
// keeps the fit off, and every concurrency — however deep — prices at the
// solo rate. Thin data never predicts contention it never earned.
func TestPredictedSeconds_BelowTheContentionGatePricesEveryConcurrencyAtSolo(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	// The gentle curve's buckets 1 and 4 only: six samples, below the gate.
	solo := schedulerwire.Observation{Bucket: 1, WallMs: 6_000, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400}
	deep := schedulerwire.Observation{Bucket: 4, WallMs: 6_600, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400}
	for _, sample := range []schedulerwire.Observation{solo, deep} {
		for range 3 {
			sample.Engine, sample.Model, sample.HostUUID = "llamacpp", "big.gguf", "uuid-a"
			require.True(t, manager.applyObservationAt(sample, base), "store the bucket-%d sample", sample.Bucket)
		}
	}

	estimate, ok := manager.observationEstimates("llamacpp", "big.gguf", base)["uuid-a"]
	require.True(t, ok)
	require.True(t, estimate.usable, "a solo anchor plus deep samples is still usable")
	assert.Zero(t, estimate.contention, "six samples cannot fit contention")

	// Hand-computed solo price: 400/200 = 2.000 s prompt + 400/100 = 4.000 s
	// decode = 6.000 s, at every concurrency from 1 to 13.
	for _, expectedConcurrency := range []int{0, 3, 7, 12} {
		secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", expectedConcurrency, 400, 0, 400, base)
		require.True(t, ok)
		assert.InDelta(t, 6.000, secs, 1e-9, "c=%d prices at the solo rate while the fit is off", expectedConcurrency+1)
	}
}

// storeOllamaShapeSurface folds the ollama-shaped fit fixture into the
// manager at seenAt for llamacpp/big.gguf/uuid-a through the real intake:
// drive 3's 2-slot ceiling shape — mild decode contention across buckets 1,
// 2, 4, and 5, with the deep buckets' TTFB carrying the slot wait. The
// multipliers over the 100 tokens/s solo are 1.00, 1.10, 1.25, and 1.40
// (400 output tokens over 4 000, 4 400, 5 000, and 5 600 decoded ms); the
// bucket-1 samples carry 400 prompt tokens inside 2 000 ms of
// time-to-first-token, so the prefill rate is 200 tokens/s. The deep
// samples' walls are wait + prefill + decode — bucket 4's TTFB is the
// prefill plus one 7 000 ms wave, bucket 5's (a c=8 sample, clipped) is the
// prefill plus three 7 600 ms waves — so the intake's decode fold
// (wall − ttfb) stays pure generation, exactly the ollama samples whose
// walls rose in ~1.04 s waves while the linear model stayed flat.
func storeOllamaShapeSurface(t *testing.T, manager *Manager, seenAt time.Time) {
	t.Helper()
	add := func(count int, sample schedulerwire.Observation) {
		t.Helper()
		for range count {
			sample.Engine, sample.Model, sample.HostUUID = "llamacpp", "big.gguf", "uuid-a"
			require.Truef(t, manager.applyObservationAt(sample, seenAt), "store the bucket-%d sample", sample.Bucket)
		}
	}
	add(3, schedulerwire.Observation{Bucket: 1, WallMs: 6_000, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400})
	add(3, schedulerwire.Observation{Bucket: 2, WallMs: 6_400, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400})
	add(3, schedulerwire.Observation{Bucket: 4, WallMs: 14_000, TTFBMs: 9_000, PromptTokens: 400, OutputTokens: 400})
	add(3, schedulerwire.Observation{Bucket: 5, WallMs: 30_400, TTFBMs: 24_800, PromptTokens: 400, OutputTokens: 400})
}

// TestPredictedSeconds_PricesAdmissionWaitInWaveQuanta is rulings R2A-23/24 on
// the ollama-shaped surface: when the proxy's ledger states more in-flight
// requests than the stated ceiling, the joining request pays the EXPECTED wait
// of a competitor at an unknown queue position — the mean of the FIFO wave
// waits the engine's batched release produces — not the deepest position's k·τ
// worst case. The wait is still priced in the drive's measured quantum (one
// full execution per wave past the first): drive 4's actuals rose in ~1.04 s
// waves whose period was exactly the request's own priced time, and this
// fixture's N-uniform expectation matches those measured wave waits exactly.
// What changes under R2A-23 is the INPUT: the queue depth q = max(0,
// InFlightPair − Ceiling) and the release divisor Ceiling come from a FRESH
// stored QueueState for the same key, never from engine occupancy.
//
// The fixture: ceiling 2, the ledger stating InFlightPair = c at level c (the
// dispatch-state ledger count — the wave-membership derivation the replay
// fixtures use), expectedConcurrency = c−1 peers pricing the execution, fit
// from the real intake. The factor at each level is 1 + mean(⌈p/Ceiling⌉−1)
// over the q+1 joiners — drive 4's wave physics read as FIFO, the expectation
// that matches the measured means. What the fixture pins is the shape: the wait
// grows strictly with the overflow, stays inside the old k·τ ceiling, and
// vanishes to exactly today's estimate at the boundary, at a stated-zero
// ledger, past the freshness window, and with no queue statement stored.
func TestPredictedSeconds_PricesAdmissionWaitInWaveQuanta(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	storeOllamaShapeSurface(t, manager, base)

	estimate, ok := manager.observationEstimates("llamacpp", "big.gguf", base)["uuid-a"]
	require.True(t, ok, "the fixture's host reads back")
	require.True(t, estimate.usable, "twelve samples across four buckets clear the gates")

	// No queue statement is no wait: with nothing stored the estimate is
	// exactly today's — the execution alone at the same concurrency — never a
	// guessed wait from engine occupancy (R2A-25's absence doctrine).
	unstated, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, base)
	require.True(t, ok)
	assert.InDelta(t, 7.600, unstated, 1e-9, "no stored queue statement prices exactly today's estimate")

	// state stores one proxy queue statement at base with a strictly
	// increasing Seq, the way a live pair re-states.
	seq := uint64(0)
	state := func(inFlightPair int, ceiling *int) {
		seq++
		require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
			InFlightPair: inFlightPair, Ceiling: ceiling, Seq: seq,
			EmittedAtUnixMs: base.UnixMilli(),
		}, base), "store the arm's queue truth")
	}
	two := 2

	// Hand-computed per level (prefill 400/200 = 2.000 s; decode
	// 400/(100/multiplier); the curve anchors are (x=0, 1.0), (1, 1.1),
	// (3, 1.25), (4, 1.4) at x = expectedConcurrency = c − 1, clamped past
	// x = 4; the proxy states ceiling 2 and ledger InFlightPair = c, so the
	// wait is R2A-23's expected-joiner factor 1 + mean(⌈p/2⌉−1) over the
	// q+1 = c−1 joiners — NOT R2A-16's k = I−2:
	//
	//	c=4 (I=3): m=1.25 ⇒ exec  7.000; q=2, f 4/3 ⇒  9.333333…
	//	c=5 (I=4): m=1.40 ⇒ exec  7.600; q=3, f 1.5 ⇒ 11.400
	//	c=6 (I=5): m=1.40 (clamped) ⇒ exec 7.600; q=4, f 1.8 ⇒ 13.680
	//	c=7 (I=6): clamped ⇒ exec 7.600; q=5, f 2.0   ⇒ 15.200
	//	c=8 (I=7): clamped ⇒ exec 7.600; q=6, f 16/7  ⇒ 17.371428…
	for _, test := range []struct {
		expectedConcurrency int
		inFlightPair        int
		want                float64
	}{
		{3, 4, 7.000 * 4.0 / 3.0},
		{4, 5, 11.400},
		{5, 6, 13.680},
		{6, 7, 15.200},
		{7, 8, 7.600 * 16.0 / 7.0},
	} {
		state(test.inFlightPair, &two)
		secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", test.expectedConcurrency, 400, 0, 400, base)
		require.True(t, ok)
		assert.InDelta(t, test.want, secs, 1e-9, "c=%d prices the expected-joiner admission wait", test.expectedConcurrency+1)
	}

	// The trigger boundary: a ledger AT the ceiling states depth zero — the
	// request takes a free slot, no wait. c=3 interpolates between the
	// bucket-2 and bucket-4 multipliers at 1.175 ⇒ exec 6.700. A ledger one
	// past the ceiling (q=1) still prices no wait: the q+1 = 2 joiners both
	// fit the ceiling's wave, so the mean wait is zero — the factor stays 1
	// until the load overflows the ceiling by a full wave.
	state(2, &two)
	atCapacity, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 400, 0, 400, base)
	require.True(t, ok)
	assert.InDelta(t, 6.700, atCapacity, 1e-9, "a ledger at the ceiling earns no wait")
	state(3, &two)
	oneQueued, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 400, 0, 400, base)
	require.True(t, ok)
	assert.InDelta(t, 6.700, oneQueued, 1e-9, "one queued joiner inside the ceiling's wave earns no wait")

	// A stated-zero ledger is a PRESENT fact, not an absence: it stores, it
	// reads back, and it prices q = 0 — the execution alone. The distinction
	// is the store's: queueStateAt confirms the entry exists with a zero
	// count, which no-statement cannot say.
	state(0, &two)
	entry, believed := manager.queueStateAt("llamacpp", "uuid-a", "big.gguf", base)
	require.True(t, believed, "a stated-zero ledger is stored")
	assert.Zero(t, entry.inFlightPair, "the stated zero reads back as a zero, not an absence")
	drained, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, base)
	require.True(t, ok)
	assert.InDelta(t, 7.600, drained, 1e-9, "a stated-empty ledger prices the execution alone")

	// Past the freshness window the statement is absent to the estimator: a
	// stale count must never price a wait. The surface is still fresh (15 s is
	// nothing against the 10-minute observation window), so the arm isolates
	// the queue store's own expiry.
	state(8, &two)
	stale, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 7, 400, 0, 400, base.Add(queueStateFreshness+time.Millisecond))
	require.True(t, ok)
	assert.InDelta(t, 7.600, stale, 1e-9, "an expired queue statement prices no wait")
}

// TestPredictedSeconds_AddsWaitOnTopOfExecutionWithoutReInflating pins
// R2A-23's no-double-count boundary: the decode term prices the request's
// execution window; the wait is charged BEFORE that window, on top of it.
// The fixture's deep samples have walls of wait + prefill + decode (their
// TTFB carries the slot wait, so the intake's decode fold stays pure
// generation); priced back, they produce factor × execution — never execution
// inflated again by the concurrency the wait queues behind.
func TestPredictedSeconds_AddsWaitOnTopOfExecutionWithoutReInflating(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	storeOllamaShapeSurface(t, manager, base)

	// The same request priced twice at c=6: once against a ledger of six
	// behind a ceiling of one (five queued — deep overflow), once against a
	// ledger the ceiling covers (no wait).
	ceiling, roomyCeiling := 1, 5
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 6, Ceiling: &ceiling, Seq: 1, EmittedAtUnixMs: base.UnixMilli(),
	}, base), "store the overflow statement")
	waited, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 5, 400, 0, 400, base)
	require.True(t, ok)
	require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
		InFlightPair: 5, Ceiling: &roomyCeiling, Seq: 2, EmittedAtUnixMs: base.UnixMilli(),
	}, base), "store the roomy statement")
	roomy, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 5, 400, 0, 400, base)
	require.True(t, ok)

	// The roomy price is the execution alone: c=6 clamps to the bucket-5
	// multiplier 1.4 ⇒ 2.000 + 5.600 = 7.600 s. The waited price adds the
	// expected-joiner factor on top: a ceiling of 1 over the q+1 = 6 joiners
	// waits {0,1,2,3,4,5}τ, mean 2.5τ, factor 3.5 ⇒ 7.600 × 3.5 = 26.600 —
	// the decomposition factor × execution, exact.
	assert.InDelta(t, 7.600, roomy, 1e-9, "the roomy price is the execution alone")
	assert.InDelta(t, 26.600, waited, 1e-9, "the wait is the expected-joiner factor of the execution, added on top")
	assert.InDelta(t, 3.5*roomy, waited, 1e-9, "waited = factor × execution: the split, never a re-inflated execution")
}

// TestPredictedSeconds_NonPositiveStatedCeilingsAreNoStatement pins the
// hardening the shape's review demanded, re-homed by R2A-23: a stated ceiling
// below one is not a statement about capacity. The store already normalizes it
// away (queuestate.go rejects a non-positive stated ceiling as no statement —
// the same doctrine models.go's non-positive-free-slots guard reached from the
// occupancy side), and the estimator prices the execution alone. Zero would
// divide by zero inside the wave arithmetic; negative would price the wait as a
// discount that ranks the saturated host FIRST, violating the factor ≥ 1
// invariant. The factor's own guard is defense in depth beneath the store's
// normalization, so no caller can reach a division.
func TestPredictedSeconds_NonPositiveStatedCeilingsAreNoStatement(t *testing.T) {
	manager := NewManager(NewCodec(nopRW{}), time.Second)
	base := time.Unix(1_700_000_000, 0)
	storeOllamaShapeSurface(t, manager, base)

	// c=6 (I=5) on the fitted surface prices the 7.600 s execution alone —
	// the roomy price from the no-double-count pin.
	seq := uint64(0)
	for name, ceiling := range map[string]*int{
		"stated zero":     func() *int { z := 0; return &z }(),
		"stated negative": func() *int { z := -3; return &z }(),
	} {
		seq++
		require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
			InFlightPair: 6, Ceiling: ceiling, Seq: seq, EmittedAtUnixMs: base.UnixMilli(),
		}, base), "store the %s ceiling statement", name)
		entry, believed := manager.queueStateAt("llamacpp", "uuid-a", "big.gguf", base)
		require.True(t, believed, "the entry is present — the ledger count is a statement")
		assert.Nil(t, entry.ceiling, "%s: the store normalizes a non-positive ceiling to no statement", name)

		secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 5, 400, 0, 400, base)
		require.True(t, ok, "a fitted, fresh estimate predicts — a non-positive statement reads as no statement, not unknown")
		assert.InDelta(t, 7.600, secs, 1e-9, "%s prices the execution alone — no panic, no wait", name)
		assert.Greater(t, secs, 0.0, "the saturated host can never price at or below zero and jump the queue")
	}

	// Defense in depth: the factor itself never divides by a non-positive
	// ceiling, whatever caller reaches it with one.
	zero, neg := 0, -3
	assert.Equal(t, 1.0, expectedJoinerWaitFactor(6, nil), "no stated ceiling: no statement, factor 1")
	assert.Equal(t, 1.0, expectedJoinerWaitFactor(6, &zero), "a zero ceiling never divides")
	assert.Equal(t, 1.0, expectedJoinerWaitFactor(6, &neg), "a negative ceiling never discounts")
}

// TestPredictedSeconds_DegradesToTodayWithoutFitOrFacts pins the degradation
// arms: a single-bucket key keeps today's behavior exactly — the fit never
// runs, so neither the curve nor the wait fires, and a proxy stating a deep
// queue earns no phantom wait on an unfitted surface — and an unknown estimate
// stays unknown however deep the stated queue: the wait term only rides known
// estimates and never resurrects one.
func TestPredictedSeconds_DegradesToTodayWithoutFitOrFacts(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)

	// stateQueueTruth stores one overflowing proxy statement (six in flight
	// against a ceiling of one) at base for the key.
	stateQueueTruth := func(manager *Manager) {
		t.Helper()
		ceiling := 1
		require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
			InFlightPair: 6, Ceiling: &ceiling, Seq: 1, EmittedAtUnixMs: base.UnixMilli(),
		}, base), "store the overflow statement")
	}

	t.Run("a single-bucket key prices solo even under stated overflow", func(t *testing.T) {
		manager := NewManager(NewCodec(nopRW{}), time.Second)
		for range 3 {
			require.True(t, manager.applyObservationAt(schedulerwire.Observation{
				Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
				WallMs: 6_000, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400,
			}, base), "store the solo sample")
		}
		stateQueueTruth(manager)
		// Hand-computed solo price: 400/200 = 2.000 s prompt + 400/100 =
		// 4.000 s decode = 6.000 s. With the proxy stating six in flight
		// against a ceiling of one the price must not gain a wait: the P-B2
		// gate never let the fit run, so the queue truth has no curve to ride.
		stated, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 6, 400, 0, 400, base)
		require.True(t, ok)
		assert.InDelta(t, 6.000, stated, 1e-9, "an unfitted key prices solo even under stated queue overflow")
	})

	t.Run("a host with no samples stays unknown under stated overflow", func(t *testing.T) {
		manager := NewManager(NewCodec(nopRW{}), time.Second)
		stateQueueTruth(manager)
		_, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 6, 400, 0, 400, base)
		assert.False(t, ok, "the wait term cannot resurrect an estimate from nothing")
	})

	t.Run("a stale estimate stays unknown under stated overflow", func(t *testing.T) {
		manager := NewManager(NewCodec(nopRW{}), time.Second)
		require.True(t, manager.applyObservationAt(schedulerwire.Observation{
			Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
			WallMs: 6_000, TTFBMs: 2_000, PromptTokens: 400, OutputTokens: 400,
		}, base.Add(-observationFreshness)), "store the stale sample")
		stateQueueTruth(manager)
		_, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 6, 400, 0, 400, base)
		assert.False(t, ok, "the P-B4 boundary holds with the queue stated")
	})

	t.Run("uncached prompt without a prefill rate stays unknown under stated overflow", func(t *testing.T) {
		manager := NewManager(NewCodec(nopRW{}), time.Second)
		for range 3 {
			require.True(t, manager.applyObservationAt(schedulerwire.Observation{
				Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 1,
				WallMs: 4_000, TTFBMs: 0, PromptTokens: 600, OutputTokens: 400,
			}, base), "store the ttfb-less solo sample")
		}
		stateQueueTruth(manager)
		_, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 6, 600, 0, 200, base)
		assert.False(t, ok, "uncached prompt work with no prefill rate must not predict as free, queue stated or not")
	})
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

// TestPredictedSeconds_StalenessScalesExecutionAndWaitTogether pins the
// interaction Task 14's review banked as an unpinned minor: the wait lands
// BEFORE the staleness curve, so the curve scales the whole — execution × wait
// factor — and the two freshness windows are independent. The fit degrades
// from five minutes (×1.0) to ten (×1.25); the queue statement expires at
// fifteen seconds. A stale FIT with a fresh queue therefore prices the product
// exec × factor × penalty, never one term alone; a stale QUEUE with a fresh
// fit prices the undegraded execution alone (the wait never rides a stale
// count). The fixture is the contention series (exec 6.200 at I=2) against a
// ledger of seven behind a ceiling of two (q=5, the six joiners' waits
// {0,0,1,1,2,2}τ, mean 1τ, factor 2.0).
func TestPredictedSeconds_StalenessScalesExecutionAndWaitTogether(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	ceiling := 2

	// priceAt builds a fresh manager with the contention fit at base and one
	// queue statement at the given seenAt, then prices at the given now.
	priceAt := func(t *testing.T, queueSeenAt *time.Time, now time.Time) float64 {
		t.Helper()
		manager := NewManager(NewCodec(nopRW{}), time.Second)
		storeContentionSeries(t, manager, base)
		if queueSeenAt != nil {
			require.True(t, manager.applyQueueStateAt(schedulerwire.QueueState{
				Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
				InFlightPair: 7, Ceiling: &ceiling, Seq: 1,
				EmittedAtUnixMs: queueSeenAt.UnixMilli(),
			}, *queueSeenAt), "store the queue statement")
		}
		secs, ok := manager.predictedSecondsAt("llamacpp", "big.gguf", "uuid-a", 2, 1_000, 400, 200, now)
		require.True(t, ok)
		return secs
	}

	fresh := base
	staleFit := base.Add(7*time.Minute + 30*time.Second) // ×1.125: half the 5→10 min curve

	// Fresh fit × fresh queue: the wait rides at full strength.
	assert.InDelta(t, 12.400, priceAt(t, &fresh, base), 1e-9, "6.200 exec × 2.0 wait factor")
	// Stale fit × fresh queue: the staleness curve scales the WHOLE — the
	// product, which is the pin Task 14 banked.
	product := priceAt(t, &staleFit, staleFit)
	assert.InDelta(t, 13.950, product, 1e-9, "6.200 × 2.0 × 1.125: the curve degrades execution and wait together")
	assert.InDelta(t, 12.400*1.125, product, 1e-9, "the product decomposition: waited price × penalty")
	assert.InDelta(t, 6.975*2.0, product, 1e-9, "and the mirror: degraded execution × factor — order-independent, both pinned")
	// Stale fit × NO queue: the degraded execution alone.
	assert.InDelta(t, 6.975, priceAt(t, nil, staleFit), 1e-9, "without queue truth the staleness curve scales the execution alone")
	// Fresh fit × stale queue (20 s > the 15 s window): the execution alone —
	// a stale count never prices a wait, however fresh the fit.
	assert.InDelta(t, 6.200, priceAt(t, &fresh, base.Add(20*time.Second)), 1e-9, "an expired queue statement prices no wait")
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
