// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The observation emitter: one scheduler:observation notification per clean
// completed request, and nothing at all for anything else (P-B6 drops, it
// never discounts). These tests drive the accumulator through the same calls
// the request span makes, so a wiring mistake shows up here rather than only
// in the field.

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

const (
	// observationNode is the manual node every accumulator case reports
	// against. It carries no capacity record on purpose: a node that states
	// nothing about its capacity is still a node this proxy dispatched to, and
	// its samples must survive — a manually-added node is the most common local
	// shape, and dropping those would starve the estimator.
	observationNode = "host-uuid-1"
	// observationModel is the model those requests ask for.
	observationModel = "qwen3:0.6b"

	// observationTTFB and observationDecodeWindow are the clock of an
	// otherwise clean sample: admitted 260 ms before its first content, which
	// then ran for 120 ms. The second gap is what matters — wall minus ttfb is
	// the decode window the scheduler derives its rate from, so a fixture
	// without one would be dropped for the buffered-response reason before any
	// exclusion under test could speak. Passing `at` explicitly rather than
	// reading the clock is what keeps that gap from depending on how fast the
	// machine running the test is.
	observationTTFB         = 260 * time.Millisecond
	observationDecodeWindow = 120 * time.Millisecond
)

// newObservationProxy builds a proxy whose broker link is recorded, with one
// manual node and no engine: the accumulator measures what the request span
// tells it, so nothing here needs an upstream to answer.
func newObservationProxy(t *testing.T) (*Proxy, *facade, *recRW) {
	t.Helper()
	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(Node{
		ID:        observationNode,
		Addresses: []string{"127.0.0.1"},
		Port:      61434,
		Models:    []string{observationModel},
	})
	proxy := newTestProxy(ollama, NewCodec(link), disc, 61435)
	return proxy, proxy.soleFacade(), link
}

// startCleanObservation registers one attempt's record with its first content
// at `committed`, so the sample has a ttfb and — reported at the returned
// instant — a decode window.
func startCleanObservation(proxy *Proxy, committed time.Time) *requestObservation {
	return proxy.startObservation(1, "ollama", observationNode, observationModel,
		committed.Add(-observationTTFB), committed)
}

// observationFrames decodes every scheduler:observation notification the proxy
// wrote to its broker link, in order.
func observationFrames(t *testing.T, link *recRW) []schedulerwire.Observation {
	t.Helper()
	var out []schedulerwire.Observation
	for line := range bytes.SplitSeq([]byte(link.String()), []byte("\n")) {
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) == 0 {
			continue
		}
		var frame struct {
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		require.NoError(t, json.Unmarshal(trimmed, &frame), "decode frame %q", line)
		if frame.Method != schedulerwire.MethodObservation {
			continue
		}
		var observed schedulerwire.Observation
		require.NoError(t, json.Unmarshal(frame.Params, &observed), "decode observation %q", frame.Params)
		out = append(out, observed)
	}
	return out
}

// pairDispatchOn counts one more in-flight dispatch on the ledger cell, the way
// reserveCandidate does when it claims a node.
func pairDispatchOn(t *testing.T, proxy *Proxy, nodeID, model string) {
	t.Helper()
	proxy.priorityMu.Lock()
	defer proxy.priorityMu.Unlock()
	proxy.notePairDispatchLocked("ollama", nodeID, model)
}

// observeUsage feeds the terminal usage record of one attempt's stream, exactly
// as the tail parser does from the response copy.
func observeUsage(proxy *Proxy, obs *requestObservation, promptTokens, completionTokens int) {
	proxy.noteRequestUsage(obs.attemptID, obs.engine, obs.nodeID, obs.model, usageObservation{
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
	})
}

// TestObservationAccumulator_ReportsMeanConcurrencyOverRequestLife is the
// concurrency-labeling pin (spec §6.6: "Concurrency labeling is the part that
// must not be wrong: ... use the mean concurrency, not the count at
// completion"). One request lives while its ledger cell holds 1 for the first
// half of its life and 3 for the second, so the mean is ≈2.0 and the bucket is
// 2 — the count read at completion would have said 3.
func TestObservationAccumulator_ReportsMeanConcurrencyOverRequestLife(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)

	// The request's own dispatch, claimed before the attempt commits.
	pairDispatchOn(t, proxy, observationNode, observationModel)

	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)

	// Half a window of life at one-deep concurrency, then two more dispatches
	// overlap it for the other half.
	time.Sleep(80 * time.Millisecond)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	time.Sleep(80 * time.Millisecond)

	observeUsage(proxy, obs, 12, 40)
	proxy.reportObservation(facade, obs, observationOutcome{}, time.Now())

	got := observationFrames(t, link)
	require.Len(t, got, 1, "one clean completion reports exactly one observation")
	assert.Equal(t, 2, got[0].Bucket,
		"mean concurrency over the request's life is ≈2.0, not the 3 the ledger held at completion")
	assert.Equal(t, "ollama", got[0].Engine)
	assert.Equal(t, observationModel, got[0].Model)
	assert.Equal(t, observationNode, got[0].HostUUID)
	assert.Greater(t, got[0].WallMs, got[0].TTFBMs, "wall past ttfb is the decode window")
	assert.Equal(t, 12, got[0].PromptTokens)
	assert.Equal(t, 40, got[0].OutputTokens)
	assert.Nil(t, got[0].CachedTokens, "an engine that stated no cached count stays unreported, not zero")
	assert.False(t, got[0].ColdLoad)

	// The record leaves with the notification: the per-attempt store holds
	// nothing for a request that has been reported.
	proxy.priorityMu.Lock()
	live := len(proxy.observing)
	proxy.priorityMu.Unlock()
	assert.Zero(t, live, "a reported request's record is gone")
}

// TestObservationAccumulator_IgnoresConcurrencyOnAnotherTriple proves the
// sample is labeled by ITS OWN (engine, node, model) cell: a busier node
// running another model must not push a solo request into a deeper bucket.
func TestObservationAccumulator_IgnoresConcurrencyOnAnotherTriple(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)

	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)

	// Same node, different model; and a different node, same model.
	pairDispatchOn(t, proxy, observationNode, "other-model")
	pairDispatchOn(t, proxy, "host-uuid-2", observationModel)

	observeUsage(proxy, obs, 12, 40)
	proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

	got := observationFrames(t, link)
	require.Len(t, got, 1)
	assert.Equal(t, 1, got[0].Bucket, "only its own triple's dispatches count toward its bucket")
}

// TestObservationExclusions_DropWithoutDiscounting pins P-B6 verbatim: each
// condition drops the sample entirely. A dropped sample is absent from the
// broker link — there is no discounted, halved, or flag-marked version of it
// still on the wire.
func TestObservationExclusions_DropWithoutDiscounting(t *testing.T) {
	t.Run("the attempt spanned a failover or retry", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		outcome := observationOutcome{failover: true}
		proxy.reportObservation(facade, obs, outcome, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "a failed-over request's wall and ttfb span two nodes")
	})

	t.Run("the reservation moved to another node mid-request", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		outcome := observationOutcome{moved: true}
		proxy.reportObservation(facade, obs, outcome, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "the concurrency label describes a node the request did not finish on")
	})

	t.Run("the request errored or truncated", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		outcome := observationOutcome{failed: true}
		proxy.reportObservation(facade, obs, outcome, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "a truncated stream's token count is not the whole response")
	})

	t.Run("output is below the eight-token floor", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 7)

		proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "seven output tokens over a short window is noise, not a rate")
	})

	t.Run("the engine's in-flight count disagrees with PAIR's ledger", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		// PAIR has one dispatch on the cell — its own — while the engine states
		// three. A gap of more than one means the two views cannot both describe
		// this request's concurrency, so the bucket would be a guess.
		setServingNodeCapacity(t, facade, 3, time.Now())
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "a two-request gap between the counts mislabels the bucket")
	})

	t.Run("the serving node's telemetry is stale at receipt", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		// A frozen sample — the record exists, but its receipt stamp is an hour
		// old — is an opinion a dead producer left behind, not a current fact.
		setServingNodeCapacity(t, facade, 1, time.Now().Add(-time.Hour))
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "an aged capacity record is invalid telemetry, not a fact to label a sample with")
	})

	t.Run("the serving node left discovery", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		require.True(t, facade.discovery.RemoveManual(observationNode), "the node is gone by receipt time")
		proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "a host this proxy can no longer see attributes nothing")
	})

	t.Run("the stream reported no usage", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)

		// No noteRequestUsage call at all: the terminal record never arrived, so
		// the token counts a rate would be taken over are unknown.
		proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "unknown counts are never reported as zero counts")
	})

	t.Run("the model changed under the request", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		outcome := observationOutcome{swapped: true}
		proxy.reportObservation(facade, obs, outcome, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link), "a request whose model was swapped out mid-flight measured a different model")
	})

	t.Run("the model load exceeded the cap", func(t *testing.T) {
		proxy, facade, link := newObservationProxy(t)
		pairDispatchOn(t, proxy, observationNode, observationModel)
		committed := time.Now()
		obs := startCleanObservation(proxy, committed)
		require.NotNil(t, obs)
		observeUsage(proxy, obs, 12, 40)

		outcome := observationOutcome{cold: true, load: observationLoadCap + time.Second}
		proxy.reportObservation(facade, obs, outcome, committed.Add(observationDecodeWindow))

		assert.Empty(t, observationFrames(t, link),
			"past the cap the wait was a pull or an eviction, not a load this model can be measured through")
	})
}

// TestObservationShortOutputFloor_KeepsTheBoundarySample pins where the noise
// floor sits: eight output tokens is a sample, seven is not.
func TestObservationShortOutputFloor_KeepsTheBoundarySample(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	observeUsage(proxy, obs, 12, 8)

	proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

	got := observationFrames(t, link)
	require.Len(t, got, 1, "the floor drops samples SHORTER than eight tokens")
	assert.Equal(t, 8, got[0].OutputTokens)
}

// TestObservationColdLoad_WithinTheCapIsLabeledNotDropped pins the other half
// of P-B6's load clause: a load the request can be measured through survives,
// labeled coldLoad so the scheduler can treat it as what it was.
func TestObservationColdLoad_WithinTheCapIsLabeledNotDropped(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	observeUsage(proxy, obs, 12, 40)

	outcome := observationOutcome{cold: true, load: observationLoadCap - time.Second}
	proxy.reportObservation(facade, obs, outcome, committed.Add(observationDecodeWindow))

	got := observationFrames(t, link)
	require.Len(t, got, 1)
	assert.True(t, got[0].ColdLoad, "the label is how a surviving cold sample says what it paid")
}

// TestObservationInFlightAgreement_KeepsASampleWithinOneOfTheEngineCount pins
// the tolerance of the disagreement rule: the engine's live counter ages by up
// to a scan interval against PAIR's own, so a gap of one is the two views
// agreeing about the same request.
func TestObservationInFlightAgreement_KeepsASampleWithinOneOfTheEngineCount(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	setServingNodeCapacity(t, facade, 3, time.Now())
	pairDispatchOn(t, proxy, observationNode, observationModel)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	observeUsage(proxy, obs, 12, 40)

	proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

	got := observationFrames(t, link)
	require.Len(t, got, 1, "PAIR counts two, the engine three: inside one, so the label stands")
	assert.Equal(t, 2, got[0].Bucket)
}

// TestObservationBufferedResponse_DropsASampleWithNoDecodeWindow pins ruling
// R2A-8: with wallMs − ttfbMs <= 0 there is no decode window, and a rate taken
// over no window says anything the scheduler wants and nothing about this
// model. It complements the merged request-side gate (ruling R2A-6), because an
// engine may still answer a declared stream as one buffered write.
func TestObservationBufferedResponse_DropsASampleWithNoDecodeWindow(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	observeUsage(proxy, obs, 12, 40)

	// Reported at the instant first content arrived: the whole response came in
	// one write, so nothing about generation speed was learned.
	proxy.reportObservation(facade, obs, observationOutcome{}, committed)

	assert.Empty(t, observationFrames(t, link), "wall − ttfb is zero: no decode window, no sample")
}

// TestObservationCarriesNoContent is the privacy pin: the marshalled payload
// carries exactly the P-B9 key set — integers plus the keying tuple — and no
// prompt, response, request id, or any other identifier.
func TestObservationCarriesNoContent(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	cached := 5
	proxy.noteRequestUsage(obs.attemptID, obs.engine, obs.nodeID, obs.model, usageObservation{
		PromptTokens:     12,
		CompletionTokens: 40,
		CachedTokens:     &cached,
	})
	proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))

	// The emitted frame, decoded as the wire sees it rather than as the struct.
	var emitted string
	for line := range bytes.SplitSeq([]byte(link.String()), []byte("\n")) {
		if strings.Contains(string(line), schedulerwire.MethodObservation) {
			emitted = strings.TrimSpace(string(line))
		}
	}
	require.NotEmpty(t, emitted, "the clean completion reached the broker link")
	var frame struct {
		Params map[string]json.RawMessage `json:"params"`
	}
	require.NoError(t, json.Unmarshal([]byte(emitted), &frame))

	// P-B9 verbatim, and nothing else rides the notification.
	want := []string{
		"bucket", "cachedTokens", "coldLoad", "engine", "hostUuid",
		"model", "outputTokens", "promptTokens", "ttfbMs", "wallMs",
	}
	keys := make([]string, 0, len(frame.Params))
	for key := range frame.Params {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	assert.Equal(t, want, keys, "the payload carries exactly the P-B9 fields")

	// The same set derived from the struct, so a field added to
	// schedulerwire.Observation without amending P-B9 fails here too.
	observationType := reflect.TypeOf(schedulerwire.Observation{})
	fromStruct := make([]string, 0, observationType.NumField())
	for _, field := range reflect.VisibleFields(observationType) {
		if tag := strings.Split(field.Tag.Get("json"), ",")[0]; tag != "" && tag != "-" {
			fromStruct = append(fromStruct, tag)
		}
	}
	slices.Sort(fromStruct)
	assert.Equal(t, want, fromStruct, "schedulerwire.Observation is exactly the P-B9 shape")

	// The only strings on the wire are the keying tuple. Content, a request id,
	// a target host:port and a path all arrive as JSON strings, so naming the
	// three allowed ones closes that door outright.
	for key, raw := range frame.Params {
		var value string
		if json.Unmarshal(raw, &value) != nil {
			continue
		}
		assert.Contains(t, []string{"engine", "model", "hostUuid"}, key,
			"%s carries a string, and only the keying tuple may", key)
	}
}

// TestObservationUnregisteredAttempt_ReportsNothing is ruling R2A-7's pin: the
// emitter binds observations to the attempt span PAIR dispatched, and a usage
// record from anywhere else — the peer mTLS ingress, whose nodeID is empty and
// whose pair-concurrency is accounted for by the proxy that actually routed the
// request — is dropped at the seam.
func TestObservationUnregisteredAttempt_ReportsNothing(t *testing.T) {
	proxy, _, link := newObservationProxy(t)

	// The id the peer-ingress observer mints for its own stream: never
	// registered, because this process did not dispatch the request.
	unregistered := proxy.nextUsageAttemptID.Add(1)
	proxy.noteRequestUsage(unregistered, "ollama", "", observationModel, usageObservation{
		PromptTokens:     12,
		CompletionTokens: 40,
	})

	assert.Empty(t, observationFrames(t, link), "an unregistered attempt id has no accumulator to land on")
}

// TestObservationLedgerReap_DropsAnAttemptThatNeverCompletes bounds the
// per-attempt store by time rather than by trust: a record whose request span
// never came back is swept with the dispatch ledgers, and it cannot emit after
// that — a late finish would otherwise report a window measured across a reap.
func TestObservationLedgerReap_DropsAnAttemptThatNeverCompletes(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	neverFinished := startCleanObservation(proxy, committed)
	require.NotNil(t, neverFinished)
	observeUsage(proxy, neverFinished, 12, 40)

	proxy.reapLedgers(time.Now().Add(observationRecordTTL + time.Minute))

	proxy.priorityMu.Lock()
	live := len(proxy.observing)
	proxy.priorityMu.Unlock()
	assert.Zero(t, live, "an attempt that never completed is swept, not kept forever")

	proxy.reportObservation(facade, neverFinished, observationOutcome{}, time.Now())
	assert.Empty(t, observationFrames(t, link), "a swept record is dropped, not reported late")
}

// TestObservationLedgerReap_KeepsALiveAttempt is the other side of that bound:
// a request still inside it is not swept away mid-flight.
func TestObservationLedgerReap_KeepsALiveAttempt(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	observeUsage(proxy, obs, 12, 40)

	proxy.reapLedgers(time.Now().Add(observationRecordTTL / 2))

	proxy.reportObservation(facade, obs, observationOutcome{}, committed.Add(observationDecodeWindow))
	assert.Len(t, observationFrames(t, link), 1, "a request inside the bound keeps its sample")
}

// TestObservation_SnapshotDoesNotReseedLiveObservation is the R2A-15 re-pin of
// the Task-4-era "post-snapshot re-anchor" contract. A scheduler snapshot owns
// ranking inputs and the claim epoch, not the dispatcher's ledger: it no longer
// wipes pairInFlight or re-anchors live records. A record mid-life when a
// snapshot lands keeps the concurrency the ledger actually held — here two
// dispatches, so the mean rounds to bucket 2 — instead of being re-seeded to an
// emptied cell and floored to solo.
func TestObservation_SnapshotDoesNotReseedLiveObservation(t *testing.T) {
	proxy, facade, link := newObservationProxy(t)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	pairDispatchOn(t, proxy, observationNode, observationModel)
	time.Sleep(20 * time.Millisecond)

	// A newer snapshot arrives. Under R2A-15 it clears only the claim epoch;
	// the ledger and this live record are untouched.
	require.Equal(t, 1, proxy.SetPrioritySnapshot(schedulerwire.Priority{Generation: 1, Nodes: []string{observationNode}}))
	time.Sleep(20 * time.Millisecond)

	observeUsage(proxy, obs, 12, 40)
	proxy.reportObservation(facade, obs, observationOutcome{}, time.Now())

	got := observationFrames(t, link)
	require.Len(t, got, 1, "a snapshot boundary does not by itself make a clean request unmeasurable")
	assert.Equal(t, 2, got[0].Bucket,
		"the ledger survives the snapshot, so the mean keeps the concurrency it measured instead of re-anchoring to an emptied cell")
}

// TestObservationBrokerLinkFailure_LeavesTheRequestAlone pins that reporting is
// never in the request's way: a failed write is logged, not raised.
func TestObservationBrokerLinkFailure_LeavesTheRequestAlone(t *testing.T) {
	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	disc := NewDiscovery()
	disc.AddManual(Node{ID: observationNode, Addresses: []string{"127.0.0.1"}, Port: 61434, Models: []string{observationModel}})
	proxy := newTestProxy(ollama, NewCodec(brokenBrokerLink{}), disc, 61435)

	pairDispatchOn(t, proxy, observationNode, observationModel)
	committed := time.Now()
	obs := startCleanObservation(proxy, committed)
	require.NotNil(t, obs)
	observeUsage(proxy, obs, 12, 40)

	require.NotPanics(t, func() {
		proxy.reportObservation(proxy.soleFacade(), obs, observationOutcome{}, committed.Add(observationDecodeWindow))
	}, "a broker link that will not take the notification must not fail the request it reports")
}

// brokenBrokerLink is a codec transport whose writes always fail, the way a
// closing pipe looks to a service mid-report.
type brokenBrokerLink struct{}

func (brokenBrokerLink) Read([]byte) (int, error) { return 0, io.EOF }

func (brokenBrokerLink) Write([]byte) (int, error) { return 0, errors.New("broker link closed") }

// setServingNodeCapacity replaces the accumulator node's discovery record with
// one whose engine states an in-flight count for the model, plus the receipt
// stamp that decides whether the sample is believed at all. AddManual replaces
// an existing entry wholesale, which is the point: the tests change one fact.
func setServingNodeCapacity(t *testing.T, f *facade, inFlightEngine int, observedAt time.Time) {
	t.Helper()
	stamped := observedAt.Unix()
	inFlight := inFlightEngine
	f.discovery.AddManual(Node{
		ID:        observationNode,
		Addresses: []string{"127.0.0.1"},
		Port:      61434,
		Models:    []string{observationModel},
		Capacity: &noderec.EngineCapacity{
			ObservedAtUnix: stamped,
			Models: []noderec.ModelEntry{
				{Name: observationModel, Loaded: true, InFlightEngine: &inFlight},
			},
		},
	})
}

// TestHandleHTTP_CleanStreamingRequest_ReportsOneObservation is the wiring pin:
// a real streaming request through the facade, to a node whose engine states
// its counts, produces exactly one notification carrying them.
func TestHandleHTTP_CleanStreamingRequest_ReportsOneObservation(t *testing.T) {
	engine := ollamaNativeStreamEngine(t, 40*time.Millisecond)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "serving-node", engine.URL, observationModel))
	proxy := newTestProxy(ollama, NewCodec(link), disc, 61435)

	rec := httptest.NewRecorder()
	proxy.soleFacade().handleHTTP(rec, nativeStreamRequest(t, observationModel))
	require.Equal(t, http.StatusOK, rec.Code, "the client's response")

	got := observationFrames(t, link)
	require.Len(t, got, 1, "one clean completion, one observation")
	assert.Equal(t, "ollama", got[0].Engine)
	assert.Equal(t, observationModel, got[0].Model)
	assert.Equal(t, "serving-node", got[0].HostUUID, "the routing id, which is what the scheduler's own keys name")
	assert.Equal(t, 12, got[0].PromptTokens, "counts read off the stream's terminal record")
	assert.Equal(t, 40, got[0].OutputTokens)
	assert.Equal(t, 1, got[0].Bucket, "this request was the only dispatch on its cell")
	// The fake engine answers its headers in well under a millisecond, so ttfb
	// is whatever a truncated millisecond counter makes of it; what the sample
	// has to show is the window the stream itself occupied, which this engine
	// holds open for 40 ms before its terminal record.
	assert.GreaterOrEqual(t, got[0].WallMs, int64(30), "the wall spans the stream, not just the headers")
	assert.Greater(t, got[0].WallMs, got[0].TTFBMs)
	assert.False(t, got[0].ColdLoad)
}

// TestHandleHTTP_FailedOverRequest_ReportsNoObservation pins the failover
// exclusion where it is actually earned: the first node answered 502, the
// second streamed, and the request's wall and ttfb span both nodes.
func TestHandleHTTP_FailedOverRequest_ReportsNoObservation(t *testing.T) {
	engine := ollamaNativeStreamEngine(t, 40*time.Millisecond)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	// Candidate order is by node ID, so a-fail is tried first and b-serve
	// commits — the attempt span covered a failover.
	disc.AddManual(nodeForModel(t, "a-fail", failingEngineURL(t, http.StatusBadGateway), observationModel))
	disc.AddManual(nodeForModel(t, "b-serve", engine.URL, observationModel))
	proxy := newTestProxy(ollama, NewCodec(link), disc, 61435)

	rec := httptest.NewRecorder()
	proxy.soleFacade().handleHTTP(rec, nativeStreamRequest(t, observationModel))
	require.Equal(t, http.StatusOK, rec.Code, "the failover still answered the client")

	assert.Empty(t, observationFrames(t, link), "a request that spanned two nodes measures neither")

	// The dropped attempt's record left with its failover, so the per-attempt
	// store holds nothing for a request that is over.
	proxy.priorityMu.Lock()
	live := len(proxy.observing)
	proxy.priorityMu.Unlock()
	assert.Zero(t, live, "a failed-over attempt's record is retired, not left for the sweep")
}

// CP2 finding A, hazard 4 — the end-to-end pin that was impossible before the
// fix: a concurrent burst through the selected-node pin (selectedID set, no
// frames, no scheduler baseline — the hub's dominant shape) must feed the real
// observation accumulator a live concurrency label. Every member is counted at
// reserveCandidate, so each record seeds at the burst depth and the bucket is
// the burst's mean concurrency, not the solo rate. The barrier upstream holds
// every member until all have arrived, so all are counted before the first
// commit and the label cannot rise one at a time behind the requests.
func TestHandleHTTP_PinnedBurstLabelsConcurrencyInObservations(t *testing.T) {
	const burst = 3

	// A barrier, not a sleep: every request is held at the upstream until the
	// whole burst has arrived, so the cell holds the burst depth before any
	// record opens.
	arrived := make(chan string, burst)
	release := make(chan struct{})
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		arrived <- "serving-node"
		<-release
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		write := func(line string) {
			_, _ = io.WriteString(w, line+"\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		write(`{"model":"` + observationModel + `","done":false}`)
		time.Sleep(40 * time.Millisecond)
		write(`{"model":"` + observationModel + `","done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":40}`)
	}))
	t.Cleanup(engine.Close)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "serving-node", engine.URL, observationModel))
	p := newTestProxy(ollama, NewCodec(link), disc, 61435)
	p.soleFacade().SetSelected("serving-node")

	codes := make(chan int, burst)
	var wg sync.WaitGroup
	for range burst {
		wg.Go(func() {
			rec := httptest.NewRecorder()
			p.soleFacade().handleHTTP(rec, nativeStreamRequest(t, observationModel))
			codes <- rec.Code
		})
	}
	for range burst {
		select {
		case <-arrived:
		case <-time.After(5 * time.Second):
			require.FailNow(t, "the burst never all arrived at the upstream")
		}
	}
	// Every member is reserved and in flight before any commit: the cell
	// holds the burst depth from the first reservation onward.
	assert.Equal(t, burst, pairLedgerCount(p, "ollama", "serving-node", observationModel),
		"the pinned burst is counted in the ledger before the first commit")

	close(release)
	wg.Wait()
	for range burst {
		require.Equal(t, http.StatusOK, <-codes, "burst member status")
	}

	got := observationFrames(t, link)
	require.Len(t, got, burst, "one observation per clean completion")
	for _, obs := range got {
		assert.GreaterOrEqual(t, obs.Bucket, 2, "a %d-deep pinned burst must not label itself solo", burst)
	}
	assert.Zero(t, pairLedgerCount(p, "ollama", "serving-node", observationModel),
		"the ledger drains when the burst ends")
}

// TestObservation_StaggeredLiveTimingLabelsConcurrency is the in-process
// reproduction of the live Checkpoint-2 re-run failure (task-12 H2). It differs
// from TestHandleHTTP_PinnedBurstLabelsConcurrencyInObservations in exactly the
// two ways the live driver differs from that test, and in no others:
//
//  1. NO upstream barrier. The fake engine streams each request independently;
//     nothing holds a member until its peers arrive. This is the live shape —
//     the driver's semaphore fires c requests, but the upstream answers each on
//     its own clock.
//  2. The engine states NO in-flight counter (the ollama profile), so the P-B6
//     gap check is skipped for every sample. That removes the gap check as a
//     confounder: whatever bucket lands here is the seed/fold accumulator's own
//     verdict, not a survivorship filter.
//
// The first content is held ~30 ms so that — as the ~75 ms live TTFB guarantees
// against microsecond reservations — every burst member has reserved before any
// record opens; the seed therefore reads the cell at the burst depth, and the
// decode window that follows is the span over which the ledger's folds must
// keep that depth honest. If a true concurrent burst still labels itself solo
// (bucket 1), the seed/fold gap is real and in-process fixable; if it labels
// the burst depth (>= 2), the live failure is a live-only mechanism and H2 is
// refuted for it.
func TestObservation_StaggeredLiveTimingLabelsConcurrency(t *testing.T) {
	const burst = 4

	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		// No barrier: each request streams on its own. The brief first-content
		// hold only lets peers reserve before any commit, mirroring live.
		time.Sleep(30 * time.Millisecond)
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		write := func(line string) {
			_, _ = io.WriteString(w, line+"\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		write(`{"model":"` + observationModel + `","done":false}`)
		for range 4 {
			time.Sleep(40 * time.Millisecond)
			write(`{"model":"` + observationModel + `","done":false}`)
		}
		write(`{"model":"` + observationModel + `","done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":40}`)
	}))
	t.Cleanup(engine.Close)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "serving-node", engine.URL, observationModel))
	p := newTestProxy(ollama, NewCodec(link), disc, 61435)
	p.soleFacade().SetSelected("serving-node")

	codes := make(chan int, burst)
	var wg sync.WaitGroup
	for range burst {
		wg.Go(func() {
			rec := httptest.NewRecorder()
			p.soleFacade().handleHTTP(rec, nativeStreamRequest(t, observationModel))
			codes <- rec.Code
		})
	}
	wg.Wait()
	for range burst {
		require.Equal(t, http.StatusOK, <-codes, "burst member status")
	}

	got := observationFrames(t, link)
	require.Len(t, got, burst, "one observation per clean completion")
	for i, obs := range got {
		t.Logf("observation %d: bucket=%d wallMs=%d ttfbMs=%d engine=%q model=%q host=%q",
			i, obs.Bucket, obs.WallMs, obs.TTFBMs, obs.Engine, obs.Model, obs.HostUUID)
		// H3 key check: the sample must be keyed on the same cell the ledger
		// counted the dispatch on, or the seed read an empty neighbour.
		assert.Equal(t, "ollama", obs.Engine, "observation engine key")
		assert.Equal(t, "serving-node", obs.HostUUID, "observation host key")
		assert.GreaterOrEqual(t, obs.Bucket, 2,
			"a %d-deep concurrent burst must not label itself solo (H2 seed/fold gap)", burst)
	}
	assert.Zero(t, pairLedgerCount(p, "ollama", "serving-node", observationModel),
		"the ledger drains when the burst ends")
}

// runSlotCeilingBurst is the H2 reproduction with the one live feature the
// no-capacity case above lacks: the node STATES a slot ceiling, so every
// claim-holding request runs the §6.9.1 awaitSlotFor drop-own-claim / retake
// cycle before dispatch. The engine still states no in-flight counter, so the
// P-B6 gap check stays skipped and the bucket is the accumulator's own verdict.
// It reports every surviving sample's bucket so a ceiling-induced labeling
// collapse shows up as a low bucket rather than a silent drop.
func runSlotCeilingBurst(t *testing.T, ceiling, burst int) []int {
	t.Helper()
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		time.Sleep(30 * time.Millisecond)
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		write := func(line string) {
			_, _ = io.WriteString(w, line+"\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		write(`{"model":"` + observationModel + `","done":false}`)
		for range 4 {
			time.Sleep(40 * time.Millisecond)
			write(`{"model":"` + observationModel + `","done":false}`)
		}
		write(`{"model":"` + observationModel + `","done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":40}`)
	}))
	t.Cleanup(engine.Close)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	node := nodeForModel(t, "serving-node", engine.URL, observationModel)
	// State a slot ceiling (fresh, no SlotsInUse so nodeKnownFull cannot 429,
	// no model rows so the gap check stays skipped). This is the live shape:
	// a stated bound, no engine in-flight counter.
	node.Capacity = &noderec.EngineCapacity{
		SlotsTotal:     capacityInt(ceiling),
		ObservedAtUnix: time.Now().Unix(),
	}
	disc.AddManual(node)
	p := newTestProxy(ollama, NewCodec(link), disc, 61435)
	p.soleFacade().SetSelected("serving-node")

	codes := make(chan int, burst)
	var wg sync.WaitGroup
	for range burst {
		wg.Go(func() {
			rec := httptest.NewRecorder()
			p.soleFacade().handleHTTP(rec, nativeStreamRequest(t, observationModel))
			codes <- rec.Code
		})
	}
	wg.Wait()
	for range burst {
		require.Equal(t, http.StatusOK, <-codes, "burst member status")
	}

	got := observationFrames(t, link)
	t.Logf("ceiling=%d burst=%d -> %d observations", ceiling, burst, len(got))
	buckets := make([]int, 0, len(got))
	for i, obs := range got {
		t.Logf("  ceiling=%d observation %d: bucket=%d wallMs=%d ttfbMs=%d",
			ceiling, i, obs.Bucket, obs.WallMs, obs.TTFBMs)
		buckets = append(buckets, obs.Bucket)
	}
	assert.Zero(t, pairLedgerCount(p, "ollama", "serving-node", observationModel),
		"the ledger drains when the burst ends")
	return buckets
}

// TestObservation_SlotCeilingBurstLabelsConcurrency runs the slot-ceiling
// reproduction at a ceiling that admits the whole burst (no §6.9.1 wait) and at
// a ceiling that forces half of it to wait. A true concurrent burst must not
// label itself solo at either ceiling; if the drop-own-claim/retake cycle
// corrupts the seed or the folds, the buckets fall to 1 here.
func TestObservation_SlotCeilingBurstLabelsConcurrency(t *testing.T) {
	t.Run("ceiling_admits_all_no_wait", func(t *testing.T) {
		buckets := runSlotCeilingBurst(t, 4, 4)
		require.Len(t, buckets, 4, "one observation per clean completion")
		for _, b := range buckets {
			assert.GreaterOrEqual(t, b, 2, "a 4-deep burst under a 4-slot ceiling must not label solo")
		}
	})
	t.Run("ceiling_forces_wait", func(t *testing.T) {
		buckets := runSlotCeilingBurst(t, 2, 4)
		require.Len(t, buckets, 4, "one observation per clean completion")
		for _, b := range buckets {
			assert.GreaterOrEqual(t, b, 2, "a 4-deep burst under a 2-slot ceiling must not label solo")
		}
	})
}

// TestObservation_OpenAIPathConcurrentBurstLabelsConcurrency is the H2
// reproduction on the route the live Checkpoint-2 driver actually used:
// /v1/chat/completions (the OpenAI-compatible surface, usageDialectInjectOpenAI)
// rather than the Ollama-native /api/chat. Everything else matches the native
// repro — a true concurrent burst, no upstream barrier, no engine in-flight
// counter — so the only variable is the route. If the OpenAI path's request
// re-encode or usage strip-back perturbs the seed or the ledger key, the buckets
// fall to 1 here while the native repro stays correct.
func TestObservation_OpenAIPathConcurrentBurstLabelsConcurrency(t *testing.T) {
	const burst = 4

	// An OpenAI SSE engine that streams content over a realistic decode span,
	// then a usage chunk (completion_tokens above the noise floor), then DONE.
	// Each request streams on its own clock — no barrier.
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		time.Sleep(30 * time.Millisecond)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		chunk := func(line string) {
			_, _ = io.WriteString(w, line+"\n\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		chunk(sseContentFirst)
		for range 4 {
			time.Sleep(40 * time.Millisecond)
			chunk(`data: {"choices":[{"delta":{"content":"o"}}]}`)
		}
		chunk(sseUsageChunk)
		chunk(sseDoneChunk)
	}))
	t.Cleanup(engine.Close)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "serving-node", engine.URL, observationModel))
	p := newTestProxy(ollama, NewCodec(link), disc, 61435)
	p.soleFacade().SetSelected("serving-node")

	codes := make(chan int, burst)
	var wg sync.WaitGroup
	for range burst {
		wg.Go(func() {
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
				strings.NewReader(`{"model":"`+observationModel+
					`","messages":[{"role":"user","content":"hi"}],"max_tokens":256,`+
					`"temperature":0,"stream":true,"stream_options":{"include_usage":true}}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			p.soleFacade().handleHTTP(rec, req)
			codes <- rec.Code
		})
	}
	wg.Wait()
	for range burst {
		require.Equal(t, http.StatusOK, <-codes, "burst member status")
	}

	got := observationFrames(t, link)
	require.Len(t, got, burst, "one observation per clean completion")
	for i, obs := range got {
		t.Logf("OpenAI-path observation %d: bucket=%d wallMs=%d ttfbMs=%d engine=%q model=%q host=%q",
			i, obs.Bucket, obs.WallMs, obs.TTFBMs, obs.Engine, obs.Model, obs.HostUUID)
		assert.GreaterOrEqual(t, obs.Bucket, 2,
			"a %d-deep concurrent burst on the OpenAI path must not label itself solo", burst)
	}
	assert.Zero(t, pairLedgerCount(p, "ollama", "serving-node", observationModel),
		"the ledger drains when the burst ends")
}

// runBurstWithMidSnapshot fires a 4-deep concurrent burst through real
// handleHTTP and, optionally, applies a scheduler priority snapshot while the
// burst is in flight. It returns every surviving sample's bucket. The snapshot
// is the R2A-15 probe: under the old contract setPriorityLocked wiped
// pairInFlight and reseeded every live observation to the emptied ledger,
// collapsing the concurrency label of requests that were still genuinely
// concurrent. Under R2A-15 a snapshot owns only the claims, so the label must
// survive — this helper is how the anchor proves it.
func runBurstWithMidSnapshot(t *testing.T, withSnapshot bool) []int {
	t.Helper()
	const burst = 4
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		time.Sleep(30 * time.Millisecond)
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		write := func(line string) {
			_, _ = io.WriteString(w, line+"\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		write(`{"model":"` + observationModel + `","done":false}`)
		for range 6 {
			time.Sleep(60 * time.Millisecond)
			write(`{"model":"` + observationModel + `","done":false}`)
		}
		write(`{"model":"` + observationModel + `","done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":40}`)
	}))
	t.Cleanup(engine.Close)

	ollama, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile")
	link := &recRW{}
	disc := NewDiscovery()
	disc.AddManual(nodeForModel(t, "serving-node", engine.URL, observationModel))
	p := newTestProxy(ollama, NewCodec(link), disc, 61435)
	p.soleFacade().SetSelected("serving-node")

	codes := make(chan int, burst)
	var wg sync.WaitGroup
	for range burst {
		wg.Go(func() {
			rec := httptest.NewRecorder()
			p.soleFacade().handleHTTP(rec, nativeStreamRequest(t, observationModel))
			codes <- rec.Code
		})
	}
	if withSnapshot {
		// All four have reserved and committed by now and are mid-stream; the
		// snapshot lands on live dispatches whose counts must survive it.
		time.Sleep(120 * time.Millisecond)
		p.SetPrioritySnapshot(schedulerwire.Priority{
			Generation: 1,
			Nodes:      []string{"serving-node"},
		})
	}
	wg.Wait()
	for range burst {
		require.Equal(t, http.StatusOK, <-codes, "burst member status")
	}

	got := observationFrames(t, link)
	require.Len(t, got, burst, "one observation per clean completion")
	buckets := make([]int, 0, len(got))
	for i, obs := range got {
		t.Logf("withSnapshot=%v observation %d: bucket=%d wallMs=%d ttfbMs=%d",
			withSnapshot, i, obs.Bucket, obs.WallMs, obs.TTFBMs)
		buckets = append(buckets, obs.Bucket)
	}
	return buckets
}

// TestObservation_PrioritySnapshotMidBurstPreservesLabel is the R2A-15 anchor:
// the ledger belongs to the dispatcher, so a scheduler priority snapshot that
// lands mid-burst must NOT rewrite the live dispatch counts or the observations
// measuring them. The same 4-deep concurrent burst labels itself correctly
// (bucket >= 2) with no snapshot, and must keep that label when a snapshot
// lands mid-flight — the live hub applies snapshots on a sub-request cadence
// (the diagnostic log coalesces them to 30 s, but the generation counter
// advances ~2/s), so nearly every request straddles one. This test flipped from
// the Task-12 root-cause repro (which pinned the collapse to bucket 1): it was
// RED against the old wipe-and-reseed contract and is GREEN now that
// setPriorityLocked leaves the ledger and the live observations alone.
func TestObservation_PrioritySnapshotMidBurstPreservesLabel(t *testing.T) {
	without := runBurstWithMidSnapshot(t, false)
	maxWithout := 0
	for _, b := range without {
		maxWithout = max(maxWithout, b)
	}
	require.GreaterOrEqual(t, maxWithout, 2, "baseline: a 4-deep burst must label above solo with no snapshot")

	with := runBurstWithMidSnapshot(t, true)
	maxWith := 0
	for _, b := range with {
		maxWith = max(maxWith, b)
	}
	t.Logf("baseline max bucket=%d, mid-burst-snapshot max bucket=%d", maxWithout, maxWith)
	// R2A-15: the snapshot owns ranking inputs and the claim epoch, not local
	// liveness. A mid-burst snapshot must leave the genuinely-concurrent burst's
	// label intact rather than collapsing it to solo.
	assert.GreaterOrEqual(t, maxWith, 2,
		"a mid-burst priority snapshot must not collapse a genuinely concurrent burst to solo")
	// Per-sample floor, not a cross-burst equality: the two bursts are
	// independent wall-clock runs, and a mean landing on a round-to-bucket
	// boundary (3.5) could flip one way or the other on jitter alone — a false
	// RED here would cost a whole CP2 re-drive. Every with-snapshot sample must
	// clear the solo floor: the old wipe pinned ALL of them at 1, so this stays
	// RED against the defect and immune to burst jitter.
	for i, b := range with {
		assert.GreaterOrEqual(t, b, 2,
			"with-snapshot sample %d: every straddling request must keep its concurrency label", i)
	}
}

// ollamaNativeStreamEngine is a fake Ollama whose streaming answer carries its
// token counts in the terminal done record, with a gap between first content
// and the tail: a stream that arrived in one write would be dropped for having
// no decode window, which is true but is not what these tests measure.
func ollamaNativeStreamEngine(t *testing.T, tailDelay time.Duration) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/x-ndjson")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		write := func(line string) {
			_, _ = io.WriteString(w, line+"\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
		write(`{"model":"` + observationModel + `","done":false}`)
		time.Sleep(tailDelay)
		write(`{"model":"` + observationModel + `","done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":40}`)
	}))
	t.Cleanup(server.Close)
	return server
}

// failingEngineURL starts a fake engine that answers one status and nothing
// else.
func failingEngineURL(t *testing.T, status int) string {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(status)
	}))
	t.Cleanup(server.Close)
	return server.URL
}

// nativeStreamRequest is a streaming Ollama chat call for the model under test.
func nativeStreamRequest(t *testing.T, model string) *http.Request {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/api/chat", strings.NewReader(
		`{"model":"`+model+`","messages":[{"role":"user","content":"hi"}],"stream":true}`))
	req.Header.Set("Content-Type", "application/json")
	return req
}
