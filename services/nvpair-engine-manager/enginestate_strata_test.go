// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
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
