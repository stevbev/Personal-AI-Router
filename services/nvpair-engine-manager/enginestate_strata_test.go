// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"fmt"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// strataModel is the served model every fixture names; the fleet's real
// instance spells it like this.
const strataModel = "qwen4-35b-a3b-ud-iq4_xs"

// strataHealth is /health: the unauthenticated surface that states which
// model the instance owns and whether it is resident.
func strataHealth(loaded bool) string {
	return `{"status":"ok","model":"` + strataModel + `","max_context":65536,"loaded":` +
		boolJSON(loaded) + `,"api_key":false,"service":"strata"}`
}

// strataSlots is /slots: one object per materialized slot. is_processing is
// the busy flag; n_ctx is the configured window of that slot.
func strataSlots(entries ...string) string {
	return "[" + strings.Join(entries, ",") + "]"
}

const (
	strataSlotIdle = `{"id":0,"n_ctx":65536,"is_processing":false,"n_prompt_tokens":23}`
	strataSlotBusy = `{"id":0,"n_ctx":65536,"is_processing":true,"n_prompt_tokens":5}`
)

// strataMetrics is the /metrics slice the reader reads: the live block's
// queue depth. null spells "the engine states no queue fact".
func strataMetrics(queued *int) string {
	v := "null"
	if queued != nil {
		v = strconv.Itoa(*queued)
	}
	return `{"live":{"queued":` + v + `,"state":"idle"}}`
}

// strataStatus is the /v1/status slice the reader reads: the engine's own
// fitted slot ceiling, its live in-flight count, and the model's native
// context window.
func strataStatus(serving, inFlight int) string {
	return `{"activity":{"in_flight":` + strconv.Itoa(inFlight) +
		`},"concurrency":{"serving":` + strconv.Itoa(serving) +
		`},"context":{"native":65536}}`
}

// strataStatusCeilingOnly is /v1/status stating the fitted ceiling with no
// activity block at all: the spelling of an engine that never reports the
// in-flight counter.
func strataStatusCeilingOnly(serving int) string {
	return `{"concurrency":{"serving":` + strconv.Itoa(serving) +
		`},"context":{"native":65536}}`
}

// strataStatusNullActivity is /v1/status with the activity block present and
// in_flight null: the engine names the counter and states that it is not
// measuring it.
func strataStatusNullActivity(serving int) string {
	return `{"activity":{"in_flight":null},"concurrency":{"serving":` + strconv.Itoa(serving) +
		`},"context":{"native":65536}}`
}

func boolJSON(b bool) string {
	if b {
		return "true"
	}
	return "false"
}

// One loaded pool of two slots, one busy: every figure comes from the
// engine's own list — the ceiling, the usage, the queue — and the elastic
// slot count never enters the config-compared SlotsShare.
func TestReadStrataCapacity_StatesPoolAndBusyFromTheEnginesOwnSlotList(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":  ok(strataHealth(true)),
		"/slots":   ok(strataSlots(strataSlotIdle, strataSlotBusy)),
		"/metrics": ok(strataMetrics(intPtr(3))),
	}, nil)

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 2)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 1)
	requireReported(t, "QueueLength", sample.QueueLength, 3)
	require.Len(t, sample.Models, 1)
	row := sample.Models[strataModel]
	require.True(t, row.Loaded, "health states residency")
	requireReported(t, "Models[...].InFlightEngine", row.InFlightEngine, 1)
	requireReported(t, "Models[...].ContextPerSlot", row.ContextPerSlot, 65536)
	require.NotNil(t, row.ServingModel)
	assert.Equal(t, strataModel, *row.ServingModel)
	assert.Nil(t, row.SlotsShare, "the elastic slot list never enters the config-compared share")
	assert.Nil(t, row.Downloaded, "the Strata surfaces state no download fact")
	assert.Empty(t, row.SlotsSource, "no slot-share figure means no source tag")
}

// A loaded engine whose /slots has not materialized states a residency
// fact, not a zero-capacity fact: pool counters stay nil — "pool of 0"
// would make a working engine look at capacity downstream — while queue,
// inventory, and the served-model claim still publish.
func TestReadStrataCapacity_WithholdsThePoolFromAnEmptySlotList(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":  ok(strataHealth(true)),
		"/slots":   ok(strataSlots()),
		"/metrics": ok(strataMetrics(intPtr(0))),
	}, nil)

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	requireUnknown(t, "SlotsTotal (empty list is unmaterialized, not zero)", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireReported(t, "QueueLength", sample.QueueLength, 0)
	row := sample.Models[strataModel]
	require.True(t, row.Loaded)
	assert.Nil(t, row.InFlightEngine, "no pool means no usage statement")
	assert.Nil(t, row.ContextPerSlot, "no slot entry means no per-slot figure")
	require.NotNil(t, row.ServingModel)
}

// The elastic-pool case: model resident, pool dematerialized, engine
// states its fitted ceiling. Routing must see capacity it could use.
func TestReadStrataCapacity_LoadedIdlePoolPublishesStatedCeiling(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots()),
		"/v1/status": ok(strataStatus(2, 0)),
		"/metrics":   ok(strataMetrics(intPtr(0))),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	require.NotNil(t, sample.SlotsTotal)
	assert.Equal(t, 2, *sample.SlotsTotal, "the engine's stated pool, not the empty materialized one")
	require.NotNil(t, sample.SlotsInUse)
	assert.Equal(t, 0, *sample.SlotsInUse)
	row := sample.Models[strataModel]
	require.NotNil(t, row.ContextPerSlot)
	assert.Equal(t, 65536, *row.ContextPerSlot, "the stated window carries the row across the idle pool")
}

// One idle slot materialized while the engine carries the request outside
// its pool (serving 2, in flight 1): usage is the engine's live count,
// never the slots' polite fiction of idleness.
func TestReadStrataCapacity_SoloPathRequestCountsInUseOnStatedCeiling(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots(strataSlotIdle)),
		"/v1/status": ok(strataStatus(2, 1)),
		"/metrics":   ok(strataMetrics(intPtr(0))),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	require.NotNil(t, sample.SlotsInUse)
	assert.Equal(t, 1, *sample.SlotsInUse)
	require.NotNil(t, sample.Models[strataModel].InFlightEngine)
	assert.Equal(t, 1, *sample.Models[strataModel].InFlightEngine)
}

// Usage needs an engine that states it: with an empty pool and no stated
// activity counter there is no usage fact to publish, and the ceiling the
// engine stated stands alone — a zero there would be a guess, not a reading.
// Absent key and null are the same absence; the third case separates them
// from a stated zero, which is a fact and publishes.
func TestReadStrataCapacity_WithholdsUsageTheEngineNeverStated(t *testing.T) {
	t.Run("an engine with no activity block states no usage", func(t *testing.T) {
		ex := llamaTestExecutor(t, "strata")
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/health":    ok(strataHealth(true)),
			"/slots":     ok(strataSlots()),
			"/v1/status": ok(strataStatusCeilingOnly(2)),
			"/metrics":   ok(strataMetrics(intPtr(0))),
		}, nil)
		sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
		require.NoError(t, err)
		requireReported(t, "SlotsTotal (the engine's stated ceiling)", sample.SlotsTotal, 2)
		requireUnknown(t, "SlotsInUse (an unstated counter is never a zero)", sample.SlotsInUse)
		row := sample.Models[strataModel]
		assert.Nil(t, row.InFlightEngine, "usage the engine never stated is not stamped")
	})
	t.Run("a null in_flight is the engine's not-measuring and states no usage", func(t *testing.T) {
		ex := llamaTestExecutor(t, "strata")
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/health":    ok(strataHealth(true)),
			"/slots":     ok(strataSlots()),
			"/v1/status": ok(strataStatusNullActivity(2)),
			"/metrics":   ok(strataMetrics(intPtr(0))),
		}, nil)
		sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
		require.NoError(t, err)
		requireReported(t, "SlotsTotal (the engine's stated ceiling)", sample.SlotsTotal, 2)
		requireUnknown(t, "SlotsInUse (a null counter is never a zero)", sample.SlotsInUse)
		row := sample.Models[strataModel]
		assert.Nil(t, row.InFlightEngine, "the not-measuring spelling is not stamped either")
	})
	t.Run("a stated zero is a fact and publishes", func(t *testing.T) {
		ex := llamaTestExecutor(t, "strata")
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/health":    ok(strataHealth(true)),
			"/slots":     ok(strataSlots()),
			"/v1/status": ok(strataStatus(2, 0)),
			"/metrics":   ok(strataMetrics(intPtr(0))),
		}, nil)
		sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
		require.NoError(t, err)
		requireReported(t, "SlotsInUse (a stated zero is a fact)", sample.SlotsInUse, 0)
		requireReported(t, "Models[...].InFlightEngine", sample.Models[strataModel].InFlightEngine, 0)
	})
}

// Ceiling and usage publish as the engine states them, each on its own: with
// the pool empty, a stated ceiling of 1, and 2 requests in flight, the row
// keeps the ceiling at 1 and the live usage at 2 rather than clamping —
// an engine at odds with itself is shown at odds.
func TestReadStrataCapacity_UsageIsNeverClampedToTheStatedCeiling(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots()),
		"/v1/status": ok(strataStatus(1, 2)),
		"/metrics":   ok(strataMetrics(intPtr(0))),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal (the stated ceiling stands)", sample.SlotsTotal, 1)
	requireReported(t, "SlotsInUse (usage is never clamped)", sample.SlotsInUse, 2)
	requireReported(t, "Models[...].InFlightEngine", sample.Models[strataModel].InFlightEngine, 2)
}

// The engine contradicting its own live state: a pool that is materialized
// and running beats the lower ceiling the engine states about itself.
func TestReadStrataCapacity_MaterializedPoolOutranksLowerStatedCeiling(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots(strataSlotBusy, strataSlotIdle)),
		"/v1/status": ok(strataStatus(1, 2)),
		"/metrics":   ok(strataMetrics(intPtr(0))),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	require.NotNil(t, sample.SlotsTotal)
	assert.Equal(t, 2, *sample.SlotsTotal, "a pool the engine is running beats its own lower claim")
	require.NotNil(t, sample.SlotsInUse)
	assert.Equal(t, 2, *sample.SlotsInUse)
}

// An unreported slot window (n_ctx 0) is never published as a zero-context
// claim: the engine-stated context.native replaces it while a stated
// ceiling is in play; with no stated context at all it stays unreported.
func TestReadStrataCapacity_UnreportedSlotWindowTakesTheStatedContext(t *testing.T) {
	// The slot is busy, so this also pins usage taken from the slot when
	// busy == in_flight rather than only from the engine's live count.
	const slotWithoutWindow = `{"id":0,"n_ctx":0,"is_processing":true,"n_prompt_tokens":0}`
	t.Run("with a stated context the slot's unreported window is replaced", func(t *testing.T) {
		ex := llamaTestExecutor(t, "strata")
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/health":    ok(strataHealth(true)),
			"/slots":     ok(strataSlots(slotWithoutWindow)),
			"/v1/status": ok(strataStatus(2, 1)),
		}, nil)
		sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
		require.NoError(t, err)
		row := sample.Models[strataModel]
		require.NotNil(t, row.ContextPerSlot)
		assert.Equal(t, 65536, *row.ContextPerSlot, "the stated native window replaces the unreported one, never a zero claim")
		requireReported(t, "SlotsInUse", sample.SlotsInUse, 1)
	})
	t.Run("with no stated context the unreported window stays unreported", func(t *testing.T) {
		ex := llamaTestExecutor(t, "strata")
		ex.client = capacityTransport(t, map[string]capacityRoute{
			"/health": ok(strataHealth(true)),
			"/slots":  ok(strataSlots(slotWithoutWindow)),
		}, nil)
		sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
		require.NoError(t, err)
		row := sample.Models[strataModel]
		assert.Nil(t, row.ContextPerSlot, "an unreported window with nothing stated stays unreported")
	})
}

// A stated ceiling of zero is not a claim a running engine can make, so it
// is treated as absent: the materialized pool speaks for itself — its
// length as the ceiling, the slot's own window as the context, and never
// the status surface's native fallback.
func TestReadStrataCapacity_CeilingNotAboveZeroBehavesAsAbsent(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots(`{"id":0,"n_ctx":4096,"is_processing":false,"n_prompt_tokens":0}`)),
		"/v1/status": ok(strataStatus(0, 0)),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal (the materialized length)", sample.SlotsTotal, 1)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 0)
	row := sample.Models[strataModel]
	require.NotNil(t, row.ContextPerSlot)
	assert.Equal(t, 4096, *row.ContextPerSlot, "the slot's own window, never the native 65536 of an absent ceiling")
}

// An evicted model is a stated cold fact, not free capacity: the row stays
// in the inventory with Loaded false, every slot counter stays nil, and the
// queue — a live fact of the serving process, not of residency — still
// states.
func TestReadStrataCapacity_ListsAnEvictedModelWithoutCapacityClaims(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":  ok(strataHealth(false)),
		"/slots":   ok(strataSlots()),
		"/metrics": ok(strataMetrics(intPtr(1))),
	}, nil)

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	requireReported(t, "QueueLength", sample.QueueLength, 1)
	row := sample.Models[strataModel]
	assert.False(t, row.Loaded, "health states eviction")
	assert.Nil(t, row.InFlightEngine)
	assert.Nil(t, row.ContextPerSlot)
	require.NotNil(t, row.ServingModel)
}

// Residency gates the claim: an instance that says it is not loaded states
// no pool, so its stated ceiling is never even asked for — the eviction's
// honest unknown stays unknown.
func TestReadStrataCapacity_UnloadedInstanceIgnoresTheStatedCeiling(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":  ok(strataHealth(false)),
		"/slots":   ok(strataSlots()),
		"/metrics": ok(strataMetrics(intPtr(0))),
	}, hits)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	assert.Nil(t, sample.SlotsTotal, "residency stays the only capacity claim while unloaded")
	assert.Zero(t, hits["/v1/status"], "an unloaded instance is not asked its status")
}

// A /health that names no model is a shape the fleet must never see from a
// Strata instance: rather than publish an empty-string row (or silently
// state an inventory of nothing), the reader fails the whole read — the
// sweep then publishes the honest all-unknown sample.
func TestReadStrataCapacity_StatesNothingOnAMissingServedModelName(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":  ok(`{"status":"ok","model":"","max_context":65536,"loaded":true}`),
		"/slots":   ok(strataSlots(strataSlotIdle)),
		"/metrics": ok(strataMetrics(intPtr(0))),
	}, nil)

	_, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.Error(t, err, "a nameless engine is a failed read, not an empty inventory")
}

// A key-gated instance answers 401: the read fails and the sweep lands the
// all-unknown sample. A refusal never becomes a loaded:false claim, a zero
// pool, or a partial read of the surfaces that happen to answer.
func TestReadStrataCapacity_PublishesNothingOnARefusedSurface(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health": refused(http.StatusUnauthorized, `{"error":{"message":"missing or wrong API key"}}`),
		"/slots":  ok(strataSlots(strataSlotIdle)),
	}, nil)

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.Error(t, err, "the sweep turns a refusal into its empty sample, not a claim")
	requireUnknown(t, "SlotsTotal", sample.SlotsTotal)
	requireUnknown(t, "SlotsInUse", sample.SlotsInUse)
	assert.Nil(t, sample.Models, "a refused authority states no inventory")
}

// Queue depth is a garnish fact: /metrics answering 404 (an older engine,
// or the route not existing) must not void the pool the authority pair
// stated — the QueueLength alone stays unknown.
func TestReadStrataCapacity_KeepsThePoolWhenTheMetricsSurfaceIsAbsent(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health": ok(strataHealth(true)),
		"/slots":  ok(strataSlots(strataSlotIdle)),
	}, nil)

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 1)
	requireReported(t, "SlotsInUse", sample.SlotsInUse, 0)
	requireUnknown(t, "QueueLength (unlisted path answers 404)", sample.QueueLength)
}

// A GUI-launched Strata gates /slots and /metrics behind a key the GUI
// generated itself. The reader's first attempt is keyless — console and
// sentinel engines answer it — and a 401 resolves the key once, inside this
// sweep: the retry carries it, /metrics inherits it, and /health, which
// Strata always serves keyless, is never asked to carry anything.
func TestReadStrataCapacity_AuthenticatesFromTheInstanceConfigAfterARefusal(t *testing.T) {
	const key = "a-generated-instance-key"
	ex := llamaTestExecutor(t, "strata")
	hits := map[string]int{}
	auth := map[string][]string{}
	ex.client = capacityTransportGuarded(t,
		func(path string) string {
			if path == "/slots" || path == "/metrics" {
				return key
			}
			return ""
		},
		map[string]string{
			"/health":  strataHealth(true),
			"/slots":   strataSlots(strataSlotIdle, strataSlotBusy),
			"/metrics": strataMetrics(intPtr(3)),
		}, hits, auth)
	ex.strataKeyLookup = func(int) (string, bool) { return key, true }

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 2)
	requireReported(t, "QueueLength", sample.QueueLength, 3)
	assert.Equal(t, []string{"", "Bearer " + key}, auth["/slots"], "one keyless attempt, one authenticated retry, never more")
	assert.Equal(t, []string{"Bearer " + key}, auth["/metrics"], "the resolved key carries the rest of the sweep")
	assert.Equal(t, []string{""}, auth["/health"], "/health is the keyless surface even when a key is in play")
}

// The ceiling ride: a keyed GUI instance gates /v1/status behind the same
// key as /slots, so the read that resolved the key on the slot refusal must
// carry it onward — a keyless status read is a refusal, and the stated
// ceiling would never be published. The one materialized slot makes the
// ceiling of 2 proof that the status read actually landed.
func TestReadStrataCapacity_StatusReadCarriesTheResolvedInstanceKey(t *testing.T) {
	const key = "a-generated-instance-key"
	ex := llamaTestExecutor(t, "strata")
	auth := map[string][]string{}
	ex.client = capacityTransportGuarded(t,
		func(path string) string {
			if path == "/slots" || path == "/metrics" || path == "/v1/status" {
				return key
			}
			return ""
		},
		map[string]string{
			"/health":    strataHealth(true),
			"/slots":     strataSlots(strataSlotIdle),
			"/metrics":   strataMetrics(intPtr(0)),
			"/v1/status": strataStatus(2, 0),
		}, nil, auth)
	ex.strataKeyLookup = func(int) (string, bool) { return key, true }

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	assert.Equal(t, []string{"", "Bearer " + key}, auth["/slots"], "one keyless attempt, one authenticated retry")
	assert.Equal(t, []string{"Bearer " + key}, auth["/v1/status"], "the status read rides the same resolved key the /slots retry carried")
	requireReported(t, "SlotsTotal", sample.SlotsTotal, 2)
}

// A refusal whose key cannot be resolved is exactly today's honest unknown:
// the authority pair failed, so the whole read fails with the original
// error and /metrics is never consulted.
func TestReadStrataCapacity_KeepsHonestUnknownWhenNoKeyIsResolvable(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	hits := map[string]int{}
	ex.client = capacityTransportGuarded(t,
		func(path string) string {
			if path == "/slots" || path == "/metrics" {
				return "some-key"
			}
			return ""
		},
		map[string]string{
			"/health": strataHealth(true),
			"/slots":  strataSlots(strataSlotIdle),
		}, hits, nil)
	ex.strataKeyLookup = func(int) (string, bool) { return "", false }

	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.Error(t, err, "a refusal with no key is still a failed authority read")
	assert.Equal(t, "strata slots: GET /slots: HTTP 401", err.Error(), "the reader's own wrap of the untouched status error")
	var st *engineHTTPStatusError
	require.ErrorAs(t, err, &st)
	assert.Equal(t, http.StatusUnauthorized, st.code)
	assert.Nil(t, sample.Models)
	require.Equal(t, 1, hits["/slots"], "one attempt, no retry storm")
	require.NotContains(t, hits, "/metrics", "a failed authority pair ends the reads")
}

// The disk is touched only for engines that refuse: a keyless Strata pays no
// lookup at all, and no read carries a credential it was not refused for.
func TestReadStrataCapacity_NeverLooksUpAKeyAnEngineDidNotRefuse(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	auth := map[string][]string{}
	ex.client = capacityTransportGuarded(t,
		func(string) string { return "" },
		map[string]string{
			"/health":  strataHealth(true),
			"/slots":   strataSlots(strataSlotIdle),
			"/metrics": strataMetrics(intPtr(0)),
		}, nil, auth)
	lookups := 0
	ex.strataKeyLookup = func(int) (string, bool) {
		lookups++
		return "", false
	}

	_, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	assert.Zero(t, lookups, "no refusal, no key lookup")
	for path, headers := range auth {
		for _, h := range headers {
			assert.Empty(t, h, "read of %s carried a credential without being refused for one", path)
		}
	}
}

// A GUI "Load" rotates the key and replaces the config file. Nothing may be
// cached across sweeps: the sweep after the rotation resolves afresh and
// carries the new key.
func TestReadStrataCapacity_ReReadsTheConfigKeyEverySweepAfterRotation(t *testing.T) {
	current := "k1"
	ex := llamaTestExecutor(t, "strata")
	auth := map[string][]string{}
	ex.client = capacityTransportGuarded(t,
		func(path string) string {
			if path == "/slots" || path == "/metrics" {
				return current
			}
			return ""
		},
		map[string]string{
			"/health": strataHealth(true),
			"/slots":  strataSlots(strataSlotIdle),
		}, nil, auth)
	ex.strataKeyLookup = func(int) (string, bool) { return current, true }

	_, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	current = "k2"
	_, err = ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	assert.Equal(t, []string{"", "Bearer k1", "", "Bearer k2"}, auth["/slots"],
		"sweep two re-resolves: the rotation is used immediately and nothing stale is remembered")
}

// The key is a credential: not in the sweep's Debug records, not in the
// published sample, not in the error a wrong key produces.
func TestReadStrataCapacity_KeepsTheKeyOutOfLogsAndErrors(t *testing.T) {
	const key = "sensitive-generated-key"
	ex := llamaTestExecutor(t, "strata")
	bodies := map[string]string{
		"/health": strataHealth(true),
		"/slots":  strataSlots(strataSlotIdle),
	}
	guard := func(path string) string {
		if path == "/slots" || path == "/metrics" {
			return key
		}
		return ""
	}
	captured := &captureDebug{}
	previousLogger := slog.Default()
	slog.SetDefault(slog.New(captured))
	t.Cleanup(func() { slog.SetDefault(previousLogger) })

	ex.client = capacityTransportGuarded(t, guard, bodies, nil, nil)
	ex.strataKeyLookup = func(int) (string, bool) { return key, true }
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 47831)
	require.NoError(t, err)
	require.NotEmpty(t, captured.matching("strata"), "the sweep logged at all — the assertion below would otherwise pass vacuously")
	for _, rec := range captured.matching() {
		require.NotContains(t, rec, key, "a Debug record carried the credential")
	}
	require.NotContains(t, fmt.Sprintf("%+v", sample), key, "the published sample carried the credential")

	// A wrong key keeps failing honestly — and its error stays clean too.
	ex2 := llamaTestExecutor(t, "strata")
	ex2.client = capacityTransportGuarded(t, guard, bodies, nil, nil)
	ex2.strataKeyLookup = func(int) (string, bool) { return "a-stale-key", true }
	_, err = ex2.readStrataCapacity(context.Background(), "strata", 47831)
	require.Error(t, err)
	require.NotContains(t, err.Error(), key)
	require.NotContains(t, err.Error(), "a-stale-key")
}
