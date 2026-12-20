// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The honest-backpressure suite: what the proxy answers when every owner of a
// model states it is full, and what the exhaustion answer says about how long
// to wait. These are the stage-2 replacement for the 10-minute hang (spec
// §6.9, §6.11(2)): a known-saturated cluster answers 429 with a Retry-After
// the client can act on, an unknown ceiling never 429s and waits as stage 1
// did, and no hardcoded "1" survives anywhere.

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// assertNoCooldownStamps pins §6.11(1)'s half of the 429 contract: saturation
// is a capacity fact, not evidence of a broken node, so answering 429 must
// never leave a demotion stamp behind for the next request's ordering to read.
func assertNoCooldownStamps(t *testing.T, p *Proxy) {
	t.Helper()
	p.coolMu.Lock()
	defer p.coolMu.Unlock()
	assert.Empty(t, p.coolUntil, "a 429 must not stamp a cooldown")
}

// oneCompletion is the single proxy/request completion a one-shot handleHTTP
// test must produce, decoded for the fields the checkpoint counts.
func oneCompletion(t *testing.T, events *recRW) map[string]any {
	t.Helper()
	completions := requestEventParams(t, events)
	require.Len(t, completions, 1, "proxy/request events for one request")
	return completions[0]
}

// The scheduler's verdict is the proxy's to trust, not to recompute: a frame
// marked saturated 429s with its hint echoed verbatim, before any attempt,
// even though neither candidate's record states anything. The verdict was
// made where the owner set and the ceilings live.
func TestSaturatedFrame_Answers429WithEchoedRetryAfter(t *testing.T) {
	tc := anyCase(t)
	engineURL, hits := newCountingServer(t, http.StatusOK, `{"done":true}`)

	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "node-a", engineURL, tc.advertisedModel))
	disc.AddManual(nodeForModel(t, "node-b", engineURL, tc.advertisedModel))
	events := &recRW{}
	p := newTestProxy(tc.profile, NewCodec(events), disc, tc.profile.FacadePort)
	p.setModelPriority(schedulerwire.ModelPriority{
		Engine:            tc.profile.Name,
		Model:             tc.requestedModel,
		Nodes:             []string{"node-a", "node-b"},
		Generation:        1,
		Saturated:         true,
		RetryAfterSeconds: 7,
	})

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())

	require.Equal(t, http.StatusTooManyRequests, rec.Code, "status")
	require.Equal(t, "7", rec.Header().Get("Retry-After"), "the scheduler's hint, echoed")
	require.Zero(t, hits(), "the 429 answered before any dispatch attempt")
	assertNoCooldownStamps(t, p)

	// The completion event is what the checkpoint's 429 counts are read
	// from: it must carry the model the request named.
	completion := oneCompletion(t, events)
	assert.Equal(t, tc.requestedModel, completion["model"], "the 429 completion names the model")
	assert.Equal(t, float64(http.StatusTooManyRequests), completion["status"], "the 429 completion reports the status")
}

// An unknown ceiling is not a saturated one: an owner present with usage
// stated and no ceiling never 429s — the request dispatches through the full
// budget and ends the way stage 1 ends it.
func TestUnknownCeiling_Never429s(t *testing.T) {
	tc := anyCase(t)
	brokenURL, hits := newCountingServer(t, http.StatusBadGateway, `{"error":"still loading"}`)

	disc := NewDiscovery()
	node := nodeForModel(t, "unknown-ceiling", brokenURL, tc.advertisedModel)
	// A fresh record that states usage but no ceiling: unknown, never
	// saturated. (Fresh so the only unknown is the missing ceiling, not age.)
	node.Capacity = &noderec.EngineCapacity{
		Engine:         tc.profile.Name,
		SlotsInUse:     capacityInt(5),
		ObservedAtUnix: time.Now().Unix(),
	}
	disc.AddManual(node)
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())

	require.NotEqual(t, http.StatusTooManyRequests, rec.Code, "an unknown ceiling never 429s")
	require.Equal(t, maxDispatchAttempts, hits(), "dispatch proceeded through the full budget")
	// The stage-1 exhaustion shape: the last attempt's own response is what
	// the client gets — no proxy-generated verdict in between.
	require.Equal(t, http.StatusBadGateway, rec.Code, "ends in the stage-1 exhaustion path")
}

// A single owner that states a ceiling it is at answers 429 with the computed
// hint — its own record is the verdict, no frame required (§6.9: a saturated
// single-owner model is a 429, not a 10-minute hang). Saturation is not
// breakage: no cooldown stamp rides along (§6.11(1)).
func TestSingleOwnerKnownSaturated_Answers429(t *testing.T) {
	tc := anyCase(t)
	engineURL, hits := newCountingServer(t, http.StatusOK, `{"done":true}`)

	disc := NewDiscovery()
	node := nodeForModel(t, "sole-owner", engineURL, tc.advertisedModel)
	// One slot, both in use, no queue stated: the hint is
	// (queueDepth ?? 1) × the engine's default service time — ollama's is
	// 20 s and no TTFB samples exist yet, so max(1, ceil(1 × 20s)) = 20.
	node.Capacity = freshCapacity(1, 1)
	disc.AddManual(node)
	events := &recRW{}
	p := newTestProxy(tc.profile, NewCodec(events), disc, tc.profile.FacadePort)

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())

	require.Equal(t, http.StatusTooManyRequests, rec.Code, "status")
	require.Equal(t, "20", rec.Header().Get("Retry-After"), "the computed hint")
	require.Zero(t, hits(), "the 429 answered before any dispatch attempt")
	assertNoCooldownStamps(t, p)

	// The single inspected candidate is named, so the checkpoint can group
	// the 429 by (node, model) — ruling R33 keeps rows without both.
	completion := oneCompletion(t, events)
	assert.Equal(t, tc.requestedModel, completion["model"], "the 429 completion names the model")
	assert.Equal(t, "sole-owner", completion["node_id"], "the inspected candidate is named")
}

// Loaded is not saturated: one slot with nothing in it dispatches exactly as
// stage 1 did — the ceiling controls how many dispatches PAIR has in flight,
// it does not reject a free owner (§6.9).
func TestSingleOwnerLoadedNotSaturated_WaitsLikeStage1(t *testing.T) {
	tc := anyCase(t)
	engineURL, hits := newCountingServer(t, http.StatusOK, `{"done":true}`)

	disc := NewDiscovery()
	node := nodeForModel(t, "sole-owner", engineURL, tc.advertisedModel)
	node.Capacity = freshCapacity(1, 0)
	disc.AddManual(node)
	p := testProxy(tc.profile, disc, tc.profile.FacadePort)

	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())

	require.Equal(t, http.StatusOK, rec.Code, "status")
	require.Equal(t, 1, hits(), "the attempt was dispatched")
}

// The exhaustion answer computes its Retry-After (spec §6.11(2) retires the
// hardcoded "1" here): the queue depth the last inspected node stated, times
// the service time — no samples yet, so llama.cpp's 10 s default. The block
// writes 503; the test name keeps the spec's "502" wording for the path.
func TestExhaustion502_ComputesRetryAfter(t *testing.T) {
	profile, ok := profileFor("llamacpp")
	require.True(t, ok, "llamacpp profile missing")

	// runExhaustion drives one request to the exhaustion block: a stalled
	// engine (headers, no body) holds the attempt past the retry deadline,
	// so the loop ends between attempts with the deadline gone rather than
	// committing an answer. It returns the answer and the attempts made.
	runExhaustion := func(t *testing.T, record *noderec.EngineCapacity) (*httptest.ResponseRecorder, int) {
		t.Helper()
		setForTest(t, &firstBodyTimeout, 300*time.Millisecond)
		setForTest(t, &jobDeadline, 150*time.Millisecond)
		stalled := newStalledEngine(t)

		disc := NewDiscovery()
		node := nodeForModel(t, "busy", stalled.url, "llama-test")
		// Slots stay unstated, so no single-owner verdict can fire and the
		// request must reach the dispatch loop.
		node.Capacity = record
		disc.AddManual(node)
		p := testProxy(profile, disc, profile.FacadePort)

		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(`{"model":"llama-test"}`))
		p.soleFacade().handleHTTP(rec, req)
		return rec, stalled.hits()
	}

	// The hint is the stated queue depth times the service time: 2 queued ×
	// the 10 s llama.cpp default, no TTFB samples existing yet.
	rec, hits := runExhaustion(t, &noderec.EngineCapacity{
		Engine:         profile.Name,
		Models:         []noderec.ModelEntry{{Name: "llama-test"}},
		QueueLength:    capacityInt(2),
		ObservedAtUnix: time.Now().Unix(),
	})
	require.Equal(t, http.StatusServiceUnavailable, rec.Code, "the exhaustion block's status")
	require.Equal(t, "20", rec.Header().Get("Retry-After"), "2 queued × the 10 s llama.cpp default, no samples")
	require.Equal(t, 1, hits, "one attempt, then the deadline ended the loop")

	// The same computation with the record aged past capacityFreshness: the
	// stated depth reads as unknown, and the hint falls to 1 × the default.
	// A stale number never feeds the header — the ceiling check's freshness
	// discipline, one fact down (Review Focus 2).
	aged := time.Now().Add(-capacityFreshness - time.Second).Unix()
	rec, hits = runExhaustion(t, &noderec.EngineCapacity{
		Engine:         profile.Name,
		Models:         []noderec.ModelEntry{{Name: "llama-test"}},
		QueueLength:    capacityInt(2),
		ObservedAtUnix: aged,
	})
	require.Equal(t, http.StatusServiceUnavailable, rec.Code, "the exhaustion block's status")
	require.Equal(t, "10", rec.Header().Get("Retry-After"), "an aged queue depth reads as unknown: 1 × 10 s")
	require.Equal(t, 1, hits, "one attempt, then the deadline ended the loop")
}

// Review Focus 1's pin: with no frame for the request's key — no frame at
// all, or one for another key — the multi-owner 429 verdict never fires, not
// even while a candidate's own record would look saturated to a recount. The
// verdict is the scheduler's to make, and the proxy routes exactly as stage 1.
func Test429_AbsentFrameNeverFires(t *testing.T) {
	tc := anyCase(t)
	engineURL, hits := newCountingServer(t, http.StatusOK, `{"done":true}`)
	// A second, distinct provider: two manual entries on one URL collapse to
	// one candidate (same backend host), which would turn this into the
	// single-owner case.
	otherURL, _ := newCountingServer(t, http.StatusOK, `{"done":true}`)

	disc := NewDiscovery()
	full := nodeForModel(t, "node-a", engineURL, tc.advertisedModel)
	full.Capacity = freshCapacity(1, 1) // looks saturated to a recount
	unknown := nodeForModel(t, "node-b", otherURL, tc.advertisedModel)
	disc.AddManual(full)
	disc.AddManual(unknown)
	events := &recRW{}
	p := newTestProxy(tc.profile, NewCodec(events), disc, tc.profile.FacadePort)

	// Phase 1: no frame at all. Two candidates, one of them full-looking:
	// stage 1 dispatches, it does not vote.
	rec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	require.NotEqual(t, http.StatusTooManyRequests, rec.Code, "no frame: no multi-owner verdict")
	require.NotZero(t, hits(), "stage-1 dispatch proceeded")

	// Phase 2: a saturated frame for a different key — Review Focus 1's
	// other door, the frame whose key matches nothing.
	p.setModelPriority(schedulerwire.ModelPriority{
		Engine:     tc.profile.Name,
		Model:      "another-model",
		Nodes:      []string{"node-a", "node-b"},
		Generation: 1,
		Saturated:  true,
	})
	rec = httptest.NewRecorder()
	p.soleFacade().handleHTTP(rec, tc.inferenceRequest())
	require.NotEqual(t, http.StatusTooManyRequests, rec.Code, "a frame for another key is not this key's frame")
	require.NotZero(t, hits(), "stage-1 dispatch proceeded")
}
