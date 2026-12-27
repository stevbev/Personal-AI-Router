// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// externalCapacityNode returns a discovery Node whose engine capacity record
// states one model's in-flight counter, stamped at. The stamp is what the
// sweep's freshness gate reads, so a test that moves time must re-plant the
// record with a newer stamp, exactly as the broker's ~2 s re-push would.
func externalCapacityNode(id, engine, model string, at time.Time, inFlight *int) Node {
	n := prNode(id)
	n.Capacity = &noderec.EngineCapacity{
		Engine:         engine,
		ObservedAtUnix: at.Unix(),
		Models:         []noderec.ModelEntry{{Name: model, InFlightEngine: inFlight}},
	}
	return n
}

// externalLoadEntryOf returns the detector entry the sweep last wrote for one
// (engine, node), failing the test when none exists. The entry is only mutated
// by the sweep, which these tests drive single-threaded, so reading it after
// the lock is released is safe here.
func externalLoadEntryOf(t *testing.T, p *Proxy, engine, nodeID string) *externalLoadEntry {
	t.Helper()
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	entry, ok := p.externalLoads[externalNodeKey{engine: engine, nodeID: nodeID}]
	require.Truef(t, ok, "no external-load entry for %s/%s", engine, nodeID)
	return entry
}

// sortedJSONKeys returns a map's keys sorted, so a payload-shape assertion can
// compare the exact field set rather than a set comparison.
func sortedJSONKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

// TestExternalLoad_BothSignalsAgreeFlagLikely is the positive pin: a sustained
// gap between the engine's stated in-flight count and PAIR's own, agreeing
// with PAIR's own TTFB rising well over half again above its baseline while
// PAIR's own count stays low, is the only combination that flags.
func TestExternalLoad_BothSignalsAgreeFlagLikely(t *testing.T) {
	tc := anyCase(t)
	disc := NewDiscovery()
	t0 := time.Now()
	disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0, capacityInt(4)))
	p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)

	// PAIR has one request in flight on the node; the engine states four for
	// the model, so the gap is three. PAIR's own TTFB so far is 100 ms.
	seedPairDispatch(p, tc.profile.Name, "ext-node", "ext-model", 1)
	seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 100)

	// First sweep: the engine counter is sampled (gap 3) and the TTFB
	// baseline seeds at 100 ms. One sample cannot yet be sustained, so even
	// though both inputs exist the verdict must not flag yet.
	p.sweepExternalLoad(t0)
	assert.NotEqual(t, externalVerdictLikely, externalLoadEntryOf(t, p, tc.profile.Name, "ext-node").verdict,
		"a single gap sample must not flag before the gap is sustained")

	// The engine restates the counter 90 s later (the broker re-pushes every
	// ~2 s in production) and PAIR's own TTFB has risen to 400 ms.
	disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0.Add(90*time.Second), capacityInt(4)))
	seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 400)
	p.sweepExternalLoad(t0.Add(90 * time.Second))

	entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
	assert.Equal(t, externalVerdictLikely, entry.verdict,
		"a sustained gap mean of 3 plus a 300% TTFB rise at a low own count must flag")
	assert.InEpsilon(t, 3.0, entry.gapMean, 1e-9, "gap mean over the window")
	assert.InEpsilon(t, 300.0, entry.divergencePct, 1e-9, "TTFB rise over the seeded baseline")
}

// TestExternalLoad_SingleSignalStaysUnknown proves the agreement rule from
// both sides: each signal alone never flags. With the other input absent the
// verdict stays unknown; with the other input present but unmet it stays
// clean. Only the two signals agreeing reaches likely-external.
func TestExternalLoad_SingleSignalStaysUnknown(t *testing.T) {
	tc := anyCase(t)
	t0 := time.Now()

	t.Run("sustained gap with no TTFB input stays unknown", func(t *testing.T) {
		disc := NewDiscovery()
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0, capacityInt(4)))
		p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
		seedPairDispatch(p, tc.profile.Name, "ext-node", "ext-model", 1)
		// No TTFB sample exists: the gap has nothing to agree with.
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0.Add(90*time.Second), capacityInt(4)))

		p.sweepExternalLoad(t0)
		p.sweepExternalLoad(t0.Add(90 * time.Second))

		entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
		assert.Equal(t, externalVerdictUnknown, entry.verdict,
			"a sustained gap with no TTFB input must not flag")
	})

	t.Run("TTFB divergence with no engine counter stays unknown", func(t *testing.T) {
		disc := NewDiscovery()
		node := prNode("ext-node")
		node.Models = []string{"ext-model"}
		disc.AddManual(node)
		p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
		seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 100)

		p.sweepExternalLoad(t0)
		seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 400)
		p.sweepExternalLoad(t0.Add(90 * time.Second))

		entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
		assert.Equal(t, externalVerdictUnknown, entry.verdict,
			"a 300% TTFB rise with no engine counter must not flag")
	})

	t.Run("gap firing while the TTFB input stays unmet stays clean", func(t *testing.T) {
		disc := NewDiscovery()
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0, capacityInt(4)))
		p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
		seedPairDispatch(p, tc.profile.Name, "ext-node", "ext-model", 1)
		seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 100)
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0.Add(90*time.Second), capacityInt(4)))

		p.sweepExternalLoad(t0)
		p.sweepExternalLoad(t0.Add(90 * time.Second))

		entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
		assert.Equal(t, externalVerdictClean, entry.verdict,
			"one firing signal with the other input present but unmet must not flag")
	})

	t.Run("TTFB firing while the engine counter shows no gap stays clean", func(t *testing.T) {
		disc := NewDiscovery()
		// The engine states exactly what PAIR itself has in flight: no gap.
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0, capacityInt(1)))
		p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
		seedPairDispatch(p, tc.profile.Name, "ext-node", "ext-model", 1)
		seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 100)
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0.Add(90*time.Second), capacityInt(1)))

		p.sweepExternalLoad(t0)
		seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 400)
		p.sweepExternalLoad(t0.Add(90 * time.Second))

		entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
		assert.Equal(t, externalVerdictClean, entry.verdict,
			"a TTFB rise with the engine count matched must not flag")
	})
}

// CP2 finding A, hazard 5 — the false-positive scenario measured on the hub:
// the engine states three in-flight for a model, and all three are PAIR's own
// pinned dispatches. Before the fix the pin counted nothing, the gap read 3,
// and with PAIR's own TTFB rising at a vacuously low own count the detector
// flagged likely-external on PAIR's own traffic. With the pinned dispatches
// counted through the real reserveCandidate path, the gap is zero and the
// verdict cannot rise.
func TestExternalLoad_PinnedOwnTrafficReadsAsZeroGap(t *testing.T) {
	tc := anyCase(t)
	disc := NewDiscovery()
	t0 := time.Now()
	disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0, capacityInt(3)))
	p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
	// The hub's shape: a facade-attached client pinned to the node, with no
	// scheduler baseline and no frame in play. Three requests are in flight
	// through the pin — the own count the detector must see.
	p.soleFacade().SetSelected("ext-node")
	held := make([]reservation, 0, 3)
	for range 3 {
		_, r := p.reserveCandidate(p.soleFacade(), "ext-model", reservationCandidates("ext-node"))
		require.True(t, r.held, "the pin took no reservation")
		held = append(held, r)
	}
	require.Equal(t, 3, pairLedgerCount(p, tc.profile.Name, "ext-node", "ext-model"),
		"the pinned dispatches are counted in the ledger")

	seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 100)
	p.sweepExternalLoad(t0)

	// The engine restates three 90 s later and PAIR's own TTFB has risen to
	// 400 ms — the exact shape that flagged likely-external when the gap read
	// 3 against an empty ledger.
	disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0.Add(90*time.Second), capacityInt(3)))
	seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 400)
	p.sweepExternalLoad(t0.Add(90 * time.Second))

	entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
	assert.Zero(t, entry.gapMean, "the engine's three in-flight are PAIR's own three")
	assert.NotEqual(t, externalVerdictLikely, entry.verdict,
		"PAIR's own pinned traffic must not read as external load")
	assert.Equal(t, externalVerdictClean, entry.verdict,
		"both inputs present and neither signal fires is clean")

	for _, r := range held {
		p.releaseReservation(r)
	}
	assert.Zero(t, livePairCells(p), "the pinned dispatches drain")
}

// TestExternalLoad_AbsentEngineCounterStaysUnknown pins absent ≠ zero through
// the detector: a node whose engine states no in-flight counter — no record, a
// row without the counter, or a record aged past freshness — keeps the verdict
// unknown even when PAIR's own TTFB diverges strongly. Reading the absence as
// zero would fabricate a gap reading and answer clean instead.
func TestExternalLoad_AbsentEngineCounterStaysUnknown(t *testing.T) {
	tc := anyCase(t)
	t0 := time.Now()

	// sweepRisenTtfB drives two sweeps 90 s apart with PAIR's own TTFB rising
	// from 100 ms to 400 ms in between, the shape that fires the TTFB signal
	// on its own, and returns the detector entry for the node.
	sweepRisenTtfB := func(t *testing.T, node Node) *externalLoadEntry {
		t.Helper()
		disc := NewDiscovery()
		disc.AddManual(node)
		p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
		seedTtfbEma(t, p, tc.profile.Name, node.ID, "ext-model", 100)
		p.sweepExternalLoad(t0)
		seedTtfbEma(t, p, tc.profile.Name, node.ID, "ext-model", 400)
		p.sweepExternalLoad(t0.Add(90 * time.Second))
		return externalLoadEntryOf(t, p, tc.profile.Name, node.ID)
	}

	t.Run("node without a capacity record", func(t *testing.T) {
		node := prNode("ext-node")
		node.Models = []string{"ext-model"}
		entry := sweepRisenTtfB(t, node)
		assert.Equal(t, externalVerdictUnknown, entry.verdict,
			"a node stating nothing about capacity must stay unknown, not clean")
	})

	t.Run("record row without the in-flight counter", func(t *testing.T) {
		node := prNode("ext-node")
		node.Capacity = &noderec.EngineCapacity{
			Engine:         tc.profile.Name,
			ObservedAtUnix: t0.Unix(),
			// The row lists the model but states no in-flight counter.
			Models: []noderec.ModelEntry{{Name: "ext-model"}},
		}
		entry := sweepRisenTtfB(t, node)
		assert.Equal(t, externalVerdictUnknown, entry.verdict,
			"an unstated counter is absence, never zero: the verdict must stay unknown")
	})

	t.Run("record aged past freshness", func(t *testing.T) {
		node := externalCapacityNode("ext-node", tc.profile.Name, "ext-model",
			t0.Add(-10*time.Minute), capacityInt(4))
		entry := sweepRisenTtfB(t, node)
		assert.Equal(t, externalVerdictUnknown, entry.verdict,
			"a stale engine statement is no statement: the verdict must stay unknown")
	})
}

// TestExternalLoad_AggregatesNeverCarryRequestIdentity is the §6.7 privacy
// pin: the detector stores and reports aggregates only. A real request whose
// body carries a marker in every content slot must leave behind a diagnostics
// row of exactly {divergenceTtfbPct, inFlightGapMean, verdict} keyed
// "<engine>/<node>" — no model, no request identity, no content anywhere in
// the frame.
func TestExternalLoad_AggregatesNeverCarryRequestIdentity(t *testing.T) {
	const marker = "SECRETCANARY-extload-do-not-store"
	tc := anyCase(t)

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"done":true}`)
	}))
	defer upstream.Close()

	disc := NewDiscovery()
	node := nodeFor(t, "engine", upstream.URL)
	node.Models = []string{"canary-model"}
	node.Capacity = &noderec.EngineCapacity{
		Engine:         tc.profile.Name,
		ObservedAtUnix: time.Now().Unix(),
		Models:         []noderec.ModelEntry{{Name: "canary-model", InFlightEngine: capacityInt(2)}},
	}
	disc.AddManual(node)
	rec := &recRW{}
	p := newTestProxy(tc.profile, NewCodec(rec), disc, tc.profile.FacadePort)
	p.SetPriority([]string{"engine"})

	// A real request, with the marker in every content slot the body carries.
	body := fmt.Sprintf(
		`{"model":"canary-model","prompt":"%s","messages":[{"role":"user","content":"%s"}]}`, marker, marker)
	httpRec := httptest.NewRecorder()
	p.soleFacade().handleHTTP(httpRec, httptest.NewRequest(http.MethodPost, tc.inferencePath, strings.NewReader(body)))
	require.Equal(t, http.StatusOK, httpRec.Code, "routed request status")

	// The sweep runs over the state the request left behind.
	p.sweepExternalLoad(time.Now())

	id := json.RawMessage(`80`)
	p.handleMessage(&Message{JSONRPC: "2.0", ID: &id, Method: "routing/diagnostics"})
	result := lastDiagnosticsResponse(t, rec)

	external, ok := result["externalLoad"].(map[string]any)
	require.True(t, ok, "externalLoad section (%v)", result["externalLoad"])
	row, ok := external[tc.profile.Name+"/engine"].(map[string]any)
	require.Truef(t, ok, "row for the tracked node (%v)", external)

	// Shape pin: exactly the three aggregate fields, keyed by engine and node
	// only — no model field, no request identity, nothing else.
	assert.Equal(t, []string{"divergenceTtfbPct", "inFlightGapMean", "verdict"},
		sortedJSONKeys(row), "the row carries only the aggregate shape")
	assert.Contains(t, []string{externalVerdictLikely, externalVerdictClean, externalVerdictUnknown},
		row["verdict"], "the verdict is one of the three stated values")
	assert.IsType(t, float64(0), row["divergenceTtfbPct"], "the divergence figure is a number")
	assert.IsType(t, float64(0), row["inFlightGapMean"], "the gap mean is a number")

	// The marker — request content — reaches no outbound frame.
	assert.NotContains(t, rec.String(), marker, "an outbound JSON-RPC frame carries request content")
}

// TestExternalLoad_ClampsGapPerModel pins the clamp: each model's contribution
// is floored at zero BEFORE models net, so a transient own>stated reading can
// never drag the window mean negative or below the floor, and PAIR's own
// traffic on one model can never subtract from another model's real gap.
func TestExternalLoad_ClampsGapPerModel(t *testing.T) {
	tc := anyCase(t)
	t0 := time.Now()

	t.Run("transient own above stated contributes zero, never negative", func(t *testing.T) {
		disc := NewDiscovery()
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0, capacityInt(4)))
		p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
		seedPairDispatch(p, tc.profile.Name, "ext-node", "ext-model", 1)

		// First sweep: stated 4 against own 1 — a gap of three.
		p.sweepExternalLoad(t0)

		// The engine's record can lag PAIR's dispatch count by up to
		// capacityFreshness: restated at one while PAIR's burst is at three,
		// the raw reading is −2. Clamped, the sample contributes zero and
		// the window mean stays 1.5; unclamped it reads −2 and drags the
		// mean to 0.5, below the floor a true sustained gap earned.
		disc.AddManual(externalCapacityNode("ext-node", tc.profile.Name, "ext-model", t0.Add(90*time.Second), capacityInt(1)))
		seedPairDispatch(p, tc.profile.Name, "ext-node", "ext-model", 3)
		p.sweepExternalLoad(t0.Add(90 * time.Second))

		entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
		require.Len(t, entry.gaps, 2, "both sweeps sampled the node")
		assert.Equal(t, 0, entry.gaps[1].gap, "a transient own>stated reading contributes zero, never a negative")
		assert.InEpsilon(t, 1.5, entry.gapMean, 1e-9, "the clamped sample leaves the window mean above the floor")
	})

	t.Run("own traffic on one model cannot mask another model's gap", func(t *testing.T) {
		disc := NewDiscovery()
		node := prNode("ext-node")
		node.Capacity = &noderec.EngineCapacity{
			Engine:         tc.profile.Name,
			ObservedAtUnix: t0.Unix(),
			Models: []noderec.ModelEntry{
				{Name: "ext-a", InFlightEngine: capacityInt(5)},
				// A stated zero is a fact: the engine reports no in-flight
				// work on ext-b, while PAIR itself has three there.
				{Name: "ext-b", InFlightEngine: capacityInt(0)},
			},
		}
		disc.AddManual(node)
		p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
		seedPairDispatch(p, tc.profile.Name, "ext-node", "ext-b", 3)

		p.sweepExternalLoad(t0)

		// Netting before clamping would report 5 − 3 = 2, letting PAIR's own
		// traffic on ext-b mask ext-a's real external gap. The clamp reports
		// ext-a's five whole.
		entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
		assert.InEpsilon(t, 5.0, entry.gapMean, 1e-9,
			"one model's own traffic never nets against another model's external gap")
	})
}

// TestExternalLoad_RiseAfterZeroSeedStaysMeasurable pins the zero-baseline
// guard: a baseline seeded at zero TTFB is no valid baseline — percent growth
// over zero is undefined and the TTFB ledger itself reads zero as no opinion —
// so the first positive observation replaces it. The broken shape pinned
// divergence at zero forever, disabling the TTFB signal for the entry.
func TestExternalLoad_RiseAfterZeroSeedStaysMeasurable(t *testing.T) {
	tc := anyCase(t)
	disc := NewDiscovery()
	disc.AddManual(prNode("ext-node"))
	p := newTestProxy(tc.profile, NewCodec(&recRW{}), disc, tc.profile.FacadePort)
	t0 := time.Now()

	// The first observation seeds the baseline at zero (sub-millisecond TTFB
	// truncates to 0 ms), then the node slows in two steps.
	seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 0)
	p.sweepExternalLoad(t0)
	seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 400)
	p.sweepExternalLoad(t0.Add(90 * time.Second))
	seedTtfbEma(t, p, tc.profile.Name, "ext-node", "ext-model", 800)
	p.sweepExternalLoad(t0.Add(180 * time.Second))

	entry := externalLoadEntryOf(t, p, tc.profile.Name, "ext-node")
	assert.InEpsilon(t, 100.0, entry.divergencePct, 1e-9,
		"a genuine rise after a zero seed is measured against the replaced baseline, not pinned at zero")
}
