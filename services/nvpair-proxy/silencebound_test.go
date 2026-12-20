// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The silence bound suite (amendment 1(ii)): a request dispatched to a node
// that STATES free slots for a LOADED model does not wait the full 180 s
// first-byte timeout when the engine goes silent — silence on a node that
// claims capacity is evidence of trouble, bounded by max(45 s, 4 × TTFB EMA).
// Everywhere else the 180 s wait is preserved: a cold load is real work rather
// than a stall, and an unknown ceiling gets no opinion — absent is never zero.

import (
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// TestSilenceBound_AppliesOnlyToLoadedKnownFree: the bound fires only for a
// fresh record stating a known ceiling with free slots and a loaded model row;
// every other shape — full, unstated, cold, aged, absent — keeps the full
// first-byte timeout. Each case states the record explicitly so the one fact
// that qualifies (or disqualifies) the bound is visible in the case.
func TestSilenceBound_AppliesOnlyToLoadedKnownFree(t *testing.T) {
	profile := anyProfile(t)
	p := testProxy(profile, NewDiscovery(), profile.FacadePort)

	loaded := noderec.ModelEntry{Name: "test-model", Loaded: true}
	cold := noderec.ModelEntry{Name: "test-model", Loaded: false}
	free := freshCapacity(4, 1) // three of four slots free
	full := freshCapacity(2, 2) // at the ceiling: no free slot
	aged := freshCapacity(4, 1)
	aged.ObservedAtUnix = time.Now().Add(-capacityFreshness - time.Second).Unix()
	usageOnly := &noderec.EngineCapacity{
		SlotsInUse:     capacityInt(1),
		ObservedAtUnix: time.Now().Unix(),
	}
	ceilingOnly := &noderec.EngineCapacity{
		SlotsTotal:     capacityInt(4),
		ObservedAtUnix: time.Now().Unix(),
	}

	for _, tc := range []struct {
		name   string
		row    noderec.ModelEntry
		record *noderec.EngineCapacity
		want   bool
	}{
		{"loaded with free slots under a known ceiling", loaded, free, true},
		{"loaded but full", loaded, full, false},
		{"loaded but no ceiling stated", loaded, usageOnly, false},
		{"loaded but free count unstated", loaded, ceilingOnly, false},
		{"cold load under a free ceiling", cold, free, false},
		{"loaded and free under an aged record", loaded, aged, false},
		{"no record at all", loaded, nil, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bound, ok := p.silenceBound(profile.Name, "node-a", "test-model", tc.row, tc.record)
			if !tc.want {
				require.False(t, ok, "no bound: the full first-byte timeout stands")
				assert.Zero(t, bound, "no bound, no budget")
				return
			}
			require.True(t, ok, "a bound applies")
			assert.Equal(t, 45*time.Second, bound, "no samples yet: the R44 floor stands alone")
		})
	}
}

// TestSilenceBound_ScalesWithEmaSamples: the bound is four samples' worth of
// the pair's observed TTFB, clamped below by the 45 s floor (ruling R44).
func TestSilenceBound_ScalesWithEmaSamples(t *testing.T) {
	profile := anyProfile(t)
	loaded := noderec.ModelEntry{Name: "test-model", Loaded: true}
	free := freshCapacity(4, 1)

	for _, tc := range []struct {
		name   string
		meanMs float64
		want   time.Duration
	}{
		{"a 10 s mean is floor-clamped", 10_000, 45 * time.Second},
		{"a 30 s mean scales to four samples' worth", 30_000, 120 * time.Second},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := testProxy(profile, NewDiscovery(), profile.FacadePort)
			seedTtfbEma(t, p, profile.Name, "node-a", "test-model", tc.meanMs)

			bound, ok := p.silenceBound(profile.Name, "node-a", "test-model", loaded, free)
			require.True(t, ok, "the record states free slots for a loaded model")
			assert.Equal(t, tc.want, bound)
		})
	}
}

// TestAttempt_SilenceBoundTripsFailsOverAndDemotes: a loaded free-slots owner
// that sends headers and then nothing at all loses the attempt at the silence
// bound — the request fails over to a healthy owner and the silent node is
// demoted for the next request (addendum 4.2: stating free slots is not "known
// saturated", so the stamp stands).
func TestAttempt_SilenceBoundTripsFailsOverAndDemotes(t *testing.T) {
	tc := anyCase(t)
	// The bound is the only budget that can end the stalling attempt: the
	// floor is shrunk to milliseconds while the full first-byte timeout stays
	// seconds out of reach, so a request that finishes fast proves the
	// qualified path applied the bound rather than waiting out 180 s.
	setForTest(t, &silenceBoundFloor, 100*time.Millisecond)
	setForTest(t, &firstBodyTimeout, 3*time.Second)

	stalled := newStalledEngine(t)
	goodURL, goodHits := newCountingServer(t, http.StatusOK, `{"done":true}`)

	disc := NewDiscovery()
	stalling := nodeForModel(t, "stalling", stalled.url, tc.advertisedModel)
	// The exact qualification the bound reads: a fresh record, a known
	// ceiling with free slots, and the model's row loaded.
	stalling.Capacity = &noderec.EngineCapacity{
		Engine:         tc.profile.Name,
		SlotsTotal:     capacityInt(2),
		SlotsInUse:     capacityInt(0),
		Models:         []noderec.ModelEntry{{Name: tc.advertisedModel, Loaded: true}},
		ObservedAtUnix: time.Now().Unix(),
	}
	disc.AddManual(stalling)
	disc.AddManual(nodeForModel(t, "good", goodURL, tc.advertisedModel))
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)
	p.SetPriority([]string{"stalling", "good"})

	rec := httptest.NewRecorder()
	start := time.Now()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	elapsed := time.Since(start)

	require.Equal(t, http.StatusOK, rec.Code, "the second owner served after the failover")
	require.Equal(t, 1, stalled.hits(), "the stalling attempt was made once")
	require.Equal(t, 1, goodHits(), "the healthy owner served the request")
	require.Less(t, elapsed, time.Second, "the attempt ended on the silence bound, not the full first-byte budget")

	// The stamp: a node stating free slots is not "known saturated", so the
	// demotion stands (addendum 4.2 — §6.11(1) exempts only the
	// known-saturated).
	assert.True(t, p.coolingSet(time.Now())["stalling"], "the silent free-slots node is demoted")

	// The demotion holds for the next request: the staller is not paid for
	// twice.
	second := httptest.NewRecorder()
	p.soleFacade().handleHTTP(second, tc.inferenceRequest())
	require.Equal(t, http.StatusOK, second.Code, "second request status")
	require.Equal(t, 1, stalled.hits(), "the demoted staller stayed out of the second request")
	require.Equal(t, 2, goodHits(), "the healthy owner served both requests")
}

// TestNotePairTtfb_UpdatesEmaWithEachSample pins the sampler arithmetic: the
// first sample seeds the mean, each later sample moves it halfway toward the
// new observation, and the sample count grows with them.
func TestNotePairTtfb_UpdatesEmaWithEachSample(t *testing.T) {
	profile := anyProfile(t)
	p := testProxy(profile, NewDiscovery(), profile.FacadePort)
	key := dispatchPair{engine: profile.Name, nodeID: "node-a", model: "test-model"}

	p.notePairTtfb(key.engine, key.nodeID, key.model, 100)
	p.priorityMu.RLock()
	first := p.ttfbEmas[key]
	p.priorityMu.RUnlock()
	assert.Equal(t, ttfbEma{meanMs: 100, samples: 1}, first, "the first sample seeds the mean")

	p.notePairTtfb(key.engine, key.nodeID, key.model, 200)
	p.priorityMu.RLock()
	second := p.ttfbEmas[key]
	p.priorityMu.RUnlock()
	assert.Equal(t, ttfbEma{meanMs: 150, samples: 2}, second, "the second sample moves the mean halfway")
}

// TestTtfbEma_RecordedOnSuccessfulFirstContent: the commit point is the only
// place a real TTFB exists, so it is where the sampler is fed — keyed by the
// engine, the node that served, and the request's model spelling, the same
// dispatchPair the dispatch ledger uses.
func TestTtfbEma_RecordedOnSuccessfulFirstContent(t *testing.T) {
	tc := anyCase(t)
	// A first byte that arrives after a deliberate delay, so the recorded
	// sample is unmistakably the measured time to first byte rather than a
	// rounding of a sub-millisecond loopback response.
	slow := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(120 * time.Millisecond)
		w.WriteHeader(http.StatusOK)
		_, err := io.WriteString(w, `{"done":true}`)
		assert.NoError(t, err)
	}))
	defer slow.Close()

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "good", slow.URL, tc.advertisedModel))
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	require.Equal(t, http.StatusOK, rec.Code, "status")

	p.priorityMu.RLock()
	ema := p.ttfbEmas[dispatchPair{engine: tc.profile.Name, nodeID: "good", model: tc.requestedModel}]
	p.priorityMu.RUnlock()
	assert.Equal(t, 1, ema.samples, "the first content recorded one sample")
	assert.GreaterOrEqual(t, ema.meanMs, 100.0, "the sample is the measured time to first byte")
}

// TestSaturationRetryAfter_UsesTtfbEmaWhenSamplesExist pins the seam Task 7
// left for this task: the Retry-After formula now reads real samples, and the
// engine-default fallback still stands for pairs that never produced content.
func TestSaturationRetryAfter_UsesTtfbEmaWhenSamplesExist(t *testing.T) {
	profile := anyProfile(t)
	p := testProxy(profile, NewDiscovery(), profile.FacadePort)
	seedTtfbEma(t, p, profile.Name, "sampled", "test-model", 5_000) // 5 s mean

	// Two queued × the 5 s observed mean: the sample, not the default.
	assert.Equal(t, 10, p.saturationRetryAfter(profile.Name, "sampled", "test-model", capacityInt(2)),
		"the observed EMA drives the hint")
	// A pair with no samples falls back to the engine's default service
	// time: ollama's 20 s × 2 queued.
	assert.Equal(t, 40, p.saturationRetryAfter(profile.Name, "never-sampled", "test-model", capacityInt(2)),
		"no samples: the R44 fallback stands")
}

// seedTtfbEma plants an EMA sample the way successful first-content updates
// leave it, so a test can set the sampler state a bound computation starts
// from without driving a request.
func seedTtfbEma(t *testing.T, p *Proxy, engine, nodeID, model string, meanMs float64) {
	t.Helper()
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.ttfbEmas == nil {
		p.ttfbEmas = make(map[dispatchPair]ttfbEma)
	}
	p.ttfbEmas[dispatchPair{engine: engine, nodeID: nodeID, model: model}] = ttfbEma{meanMs: meanMs, samples: 1}
}
