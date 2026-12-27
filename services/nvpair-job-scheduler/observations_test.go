// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"maps"
	"slices"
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
// sample folds into its bucket's decode-time and output-token sums plus an
// EMA of the bucket's tokens-per-second, and into the model's token-size
// EMAs, all at the same alpha as GPU telemetry (ruling P-B1). Decode time is
// wall time minus time-to-first-token.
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
