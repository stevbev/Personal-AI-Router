// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package noderec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// capacityPtr builds the reported-counter pointers the capacity records carry.
func capacityPtr(v int) *int { return &v }

// capacityBool builds a reported boolean fact, so a test can keep "not reported"
// (nil) apart from a reported false.
func capacityBool(v bool) *bool { return &v }

// capacityString builds a reported string fact, so a test can keep "not
// reported" (nil) apart from a reported value.
func capacityString(v string) *string { return &v }

func TestEngineCapacity_DecodesAnAbsentCounterAsUnknownRatherThanZero(t *testing.T) {
	// A record whose counters the engine never reported must decode to nil
	// pointers. Nil means unknown; a decoded {} must never read as
	// "eight slots, all idle".
	var record EngineCapacity
	require.NoError(t, json.Unmarshal([]byte(`{"engine":"ollama"}`), &record))
	assert.Nil(t, record.SlotsTotal)
	assert.Nil(t, record.SlotsInUse)
	assert.Nil(t, record.QueueLength)
	assert.Nil(t, record.ContextPool)
	assert.Zero(t, record.ObservedAtUnix)

	var entry ModelEntry
	require.NoError(t, json.Unmarshal([]byte(`{"name":"model-a","loaded":true,"downloaded":true}`), &entry))
	require.NotNil(t, entry.Downloaded, "a reported download fact must not decode as unknown")
	assert.True(t, *entry.Downloaded)
	assert.Nil(t, entry.SlotsShare)
	assert.Nil(t, entry.ContextPerSlot)
	assert.Nil(t, entry.InFlightEngine)

	// A row from a reader that does not report download state carries no key at
	// all, and must not decode as "not on disk": that claim belongs to
	// DirectoryNode.DownloadedByEngine, not to a silence here.
	var silent ModelEntry
	require.NoError(t, json.Unmarshal([]byte(`{"name":"model-a","loaded":true}`), &silent))
	assert.Nil(t, silent.Downloaded, "an absent download fact is unknown, never false")
}

func TestEngineCapacity_DistinguishesAnUnreportedDownloadFactFromReportedFalse(t *testing.T) {
	// Downloaded is a config fact, so a peer that starts reporting it (or stops)
	// is a change worth republishing — and a peer that says nothing must not be
	// compared equal to one that says the model is off disk.
	notReported := EngineCapacity{Engine: "ollama", Models: []ModelEntry{{Name: "model-a", Loaded: true}}}
	offDisk := EngineCapacity{Engine: "ollama", Models: []ModelEntry{{Name: "model-a", Loaded: true, Downloaded: capacityBool(false)}}}
	onDisk := EngineCapacity{Engine: "ollama", Models: []ModelEntry{{Name: "model-a", Loaded: true, Downloaded: capacityBool(true)}}}

	assert.False(t, notReported.EqualConfig(offDisk), `"downloaded" absent is not "downloaded":false`)
	assert.False(t, offDisk.EqualConfig(notReported))
	assert.False(t, notReported.EqualConfig(onDisk))
	assert.False(t, onDisk.EqualConfig(notReported))
	assert.False(t, offDisk.EqualConfig(onDisk), "a model arriving on disk is a config change")
	assert.False(t, onDisk.EqualConfig(offDisk))
	assert.True(t, notReported.EqualConfig(notReported))
}

func TestEngineCapacity_DecodesAReportedZeroAsZero(t *testing.T) {
	// A reported zero is a measurement, not a gap: it must survive decoding as
	// a pointer to zero and stay distinct from an unreported counter.
	var record EngineCapacity
	require.NoError(t, json.Unmarshal(
		[]byte(`{"engine":"ollama","slotsTotal":0,"slotsInUse":0,"queueLength":0,"contextPool":0,"observedAtUnix":1700000000,"models":[{"name":"model-a","loaded":false,"downloaded":true,"slotsShare":0,"contextPerSlot":0,"inFlightEngine":0}]}`),
		&record))
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 0, *record.SlotsTotal)
	require.NotNil(t, record.SlotsInUse)
	assert.Equal(t, 0, *record.SlotsInUse)
	require.NotNil(t, record.QueueLength)
	assert.Equal(t, 0, *record.QueueLength)
	require.NotNil(t, record.ContextPool)
	assert.Equal(t, 0, *record.ContextPool)
	assert.Equal(t, int64(1700000000), record.ObservedAtUnix)
	require.Len(t, record.Models, 1)
	require.NotNil(t, record.Models[0].SlotsShare)
	assert.Equal(t, 0, *record.Models[0].SlotsShare)
	require.NotNil(t, record.Models[0].ContextPerSlot)
	assert.Equal(t, 0, *record.Models[0].ContextPerSlot)
	require.NotNil(t, record.Models[0].InFlightEngine)
	assert.Equal(t, 0, *record.Models[0].InFlightEngine)

	// The all-zero record and a record reporting nothing are different facts.
	unreported := EngineCapacity{Engine: "ollama"}
	assert.False(t, record.EqualConfig(unreported))
	assert.False(t, unreported.EqualConfig(record))
}

func TestEngineCapacity_DistinguishesAnUnreadEngineFromAnEngineServingNothing(t *testing.T) {
	// The map key is the authority on whether an engine's record was read. A
	// present record with an empty Models list means the inventory was read and
	// serves nothing; the scanner names the engine from the key, which is why
	// this document needs no Engine value on the way in.
	var byEngine map[string]EngineCapacity
	require.NoError(t, json.Unmarshal([]byte(`{"ollama":{"models":[]}}`), &byEngine))
	node := DirectoryNode{CapacityByEngine: byEngine}

	record, ok := node.EngineCapacity("ollama")
	assert.True(t, ok)
	require.NotNil(t, record.Models)
	assert.Empty(t, record.Models)
	record.Engine = "ollama"
	assert.True(t, record.Equal(EngineCapacity{Engine: "ollama", Models: []ModelEntry{}}))
	assert.True(t, EngineCapacity{Engine: "ollama", Models: []ModelEntry{}}.Equal(record))

	_, ok = node.EngineCapacity("lmstudio")
	assert.False(t, ok, "a missing engine key means the record was not read")
}

func TestEngineCapacity_EqualConfigIgnoresSlotUsageAndQueueDepthButNotTheCeiling(t *testing.T) {
	// EqualConfig decides whether Equals republishes the directory, so live
	// counters (usage, queue, in-flight, timestamp) must never move it while
	// the ceiling and the context pool always do. busy also reorders the model
	// list, which must not look like a change either.
	idle := EngineCapacity{
		Engine:         "ollama",
		SlotsTotal:     capacityPtr(8),
		SlotsInUse:     capacityPtr(0),
		QueueLength:    capacityPtr(0),
		ContextPool:    capacityPtr(8192),
		ObservedAtUnix: 100,
		Models: []ModelEntry{
			{Name: "model-a", Loaded: true, Downloaded: capacityBool(true), SlotsShare: capacityPtr(4), ContextPerSlot: capacityPtr(2048), InFlightEngine: capacityPtr(0)},
			{Name: "model-b", Loaded: false, Downloaded: capacityBool(true)},
		},
	}
	busy := EngineCapacity{
		Engine:         "ollama",
		SlotsTotal:     capacityPtr(8),
		SlotsInUse:     capacityPtr(8),
		QueueLength:    capacityPtr(5),
		ContextPool:    capacityPtr(8192),
		ObservedAtUnix: 200,
		Models: []ModelEntry{
			{Name: "model-b", Loaded: false, Downloaded: capacityBool(true)},
			{Name: "model-a", Loaded: true, Downloaded: capacityBool(true), SlotsShare: capacityPtr(4), ContextPerSlot: capacityPtr(2048), InFlightEngine: capacityPtr(3)},
		},
	}
	assert.True(t, idle.EqualConfig(busy))
	assert.True(t, busy.EqualConfig(idle))

	ceilingChanged := idle
	ceilingChanged.SlotsTotal = capacityPtr(4)
	assert.False(t, idle.EqualConfig(ceilingChanged))
	assert.False(t, ceilingChanged.EqualConfig(idle))

	unreportedCeiling := idle
	unreportedCeiling.SlotsTotal = nil
	assert.False(t, idle.EqualConfig(unreportedCeiling))
	assert.False(t, unreportedCeiling.EqualConfig(idle))

	poolChanged := idle
	poolChanged.ContextPool = capacityPtr(16384)
	assert.False(t, idle.EqualConfig(poolChanged))
	assert.False(t, poolChanged.EqualConfig(idle))

	residencyChanged := idle
	residencyChanged.Models = []ModelEntry{
		{Name: "model-a", Loaded: false, Downloaded: capacityBool(true), SlotsShare: capacityPtr(4), ContextPerSlot: capacityPtr(2048), InFlightEngine: capacityPtr(0)},
		{Name: "model-b", Loaded: false, Downloaded: capacityBool(true)},
	}
	assert.False(t, idle.EqualConfig(residencyChanged))
	assert.False(t, residencyChanged.EqualConfig(idle))
}

func TestModelEntry_RoundTripsASlotsSourceTag(t *testing.T) {
	// The tag is part of the row's wire contract: the key is "slotsSource",
	// the value travels verbatim, and the round trip gives the row back.
	body, err := json.Marshal(ModelEntry{Name: "model-a", Loaded: true, SlotsSource: SlotsSourceRunnerArgv})
	require.NoError(t, err)

	var decoded map[string]any
	require.NoError(t, json.Unmarshal(body, &decoded))
	assert.Equal(t, SlotsSourceRunnerArgv, decoded["slotsSource"], "the wire key is slotsSource and the value travels verbatim")

	var roundTripped ModelEntry
	require.NoError(t, json.Unmarshal(body, &roundTripped))
	assert.Equal(t, ModelEntry{Name: "model-a", Loaded: true, SlotsSource: SlotsSourceRunnerArgv}, roundTripped)
}

func TestModelEntry_KeepsAnUnstatedSlotsSourceOffTheWire(t *testing.T) {
	// A row that states no tag makes no statement, and omitempty keeps the key
	// off the wire instead of sending an empty string — a peer on an older
	// build sees the same "no statement" the producer had.
	body, err := json.Marshal(ModelEntry{Name: "model-a", Loaded: true})
	require.NoError(t, err)

	var decoded map[string]any
	require.NoError(t, json.Unmarshal(body, &decoded))
	assert.NotContains(t, decoded, "slotsSource", "an unstated tag must not appear on the wire")
}

func TestEngineCapacity_SlotsSourceIsAConfigFact(t *testing.T) {
	// R61: the tag is config, not a counter. Two rows that differ only in the
	// tag are different statements, so EqualConfig — which drives
	// DirectoryNode.Equals — and Equal, which drives the scanner's republish
	// decision, must both see it. A row that states nothing is equal only to
	// another row that also states nothing.
	unstated := EngineCapacity{Engine: "ollama", Models: []ModelEntry{{Name: "model-a", Loaded: true}}}
	runnerArgv := EngineCapacity{Engine: "ollama", Models: []ModelEntry{{Name: "model-a", Loaded: true, SlotsSource: SlotsSourceRunnerArgv}}}
	launchEnv := EngineCapacity{Engine: "ollama", Models: []ModelEntry{{Name: "model-a", Loaded: true, SlotsSource: SlotsSourceLaunchEnv}}}

	assert.True(t, unstated.EqualConfig(unstated), "two rows that both make no statement are equal")
	assert.False(t, unstated.EqualConfig(runnerArgv), "a row starting to state a tag is a config change")
	assert.False(t, runnerArgv.EqualConfig(unstated))
	assert.False(t, runnerArgv.EqualConfig(launchEnv), "two different tags are two different statements")
	assert.False(t, launchEnv.EqualConfig(runnerArgv))

	assert.True(t, unstated.Equal(unstated))
	assert.True(t, runnerArgv.Equal(runnerArgv))
	assert.False(t, unstated.Equal(runnerArgv), "Equal compares every field, the tag included")
	assert.False(t, runnerArgv.Equal(unstated))
}

func TestEngineCapacity_EngineStateFactsRoundTripWithoutInvention(t *testing.T) {
	// The Class-B engine-state facts travel as pointers with omitempty, so a
	// reader that states nothing leaves the keys off the wire and a peer
	// decodes nil — never false, never zero. A stated fact, including a
	// stated false, survives the round trip verbatim.
	stated := EngineCapacity{
		Engine:        "vllm",
		Enabled:       capacityBool(true),
		AwaitingModel: capacityBool(false),
		Models: []ModelEntry{{
			Name:         "svc/qwen",
			Loaded:       true,
			ServingModel: capacityString("svc/qwen"),
			KVCachePct:   capacityPtr(0),
		}},
	}
	body, err := json.Marshal(stated)
	require.NoError(t, err)

	var decoded map[string]any
	require.NoError(t, json.Unmarshal(body, &decoded))
	assert.Equal(t, true, decoded["enabled"], "the wire key is enabled and a stated true travels")
	assert.Equal(t, false, decoded["awaitingModel"], "a stated false is a fact and travels as false")
	assert.Len(t, decoded["models"], 1)
	row := decoded["models"].([]any)[0].(map[string]any)
	assert.Equal(t, "svc/qwen", row["servingModel"], "the wire key is servingModel")
	assert.Equal(t, float64(0), row["kvCachePct"], "a stated zero percent is a fact, not an absence")

	var roundTripped EngineCapacity
	require.NoError(t, json.Unmarshal(body, &roundTripped))
	assert.Equal(t, stated, roundTripped, "every stated engine-state fact survives the round trip")

	// A record that states none of them keeps the keys off the wire: an old
	// peer sees the same "no statement" the producer had.
	var unstated EngineCapacity
	require.NoError(t, json.Unmarshal([]byte(`{"engine":"ollama","models":[{"name":"llama3:8b","loaded":true}]}`), &unstated))
	body, err = json.Marshal(unstated)
	require.NoError(t, err)
	decoded = nil // a fresh map: Unmarshal merges into an existing one
	require.NoError(t, json.Unmarshal(body, &decoded))
	assert.NotContains(t, decoded, "enabled", "an unstated Enabled must not appear on the wire")
	assert.NotContains(t, decoded, "awaitingModel", "an unstated AwaitingModel must not appear on the wire")
	row = decoded["models"].([]any)[0].(map[string]any)
	assert.NotContains(t, row, "servingModel", "an unstated ServingModel must not appear on the wire")
	assert.NotContains(t, row, "kvCachePct", "an unstated KVCachePct must not appear on the wire")
	assert.Nil(t, unstated.Enabled)
	assert.Nil(t, unstated.AwaitingModel)
	assert.Nil(t, unstated.Models[0].ServingModel)
	assert.Nil(t, unstated.Models[0].KVCachePct)
}

func TestEngineCapacity_EngineStateFactsFollowTheConfigAndCounterDoctrine(t *testing.T) {
	// Enabled, AwaitingModel and ServingModel are config facts: EqualConfig —
	// which drives DirectoryNode.Equals — sees them, and a reader that starts
	// (or stops) stating one is a config change. KVCachePct is a live counter
	// like InFlightEngine: EqualConfig ignores it so a KV wobble never
	// republishes the directory through Equals, while Equal counts it so the
	// scanner's fetch republish decision sees it.
	base := EngineCapacity{Engine: "vllm", Models: []ModelEntry{{Name: "svc/qwen", Loaded: true}}}

	enabled := base
	enabled.Enabled = capacityBool(true)
	assert.False(t, base.EqualConfig(enabled), "an engine starting to state its ON state is a config change")
	assert.False(t, base.Equal(enabled))

	off := base
	off.Enabled = capacityBool(false)
	assert.False(t, enabled.EqualConfig(off), "stated ON and stated OFF are two different statements")

	awaiting := base
	awaiting.AwaitingModel = capacityBool(true)
	assert.False(t, base.EqualConfig(awaiting), "an engine starting to state awaiting-model is a config change")
	assert.False(t, base.Equal(awaiting))

	serving := base
	serving.Models = []ModelEntry{{Name: "svc/qwen", Loaded: true, ServingModel: capacityString("other-model")}}
	assert.False(t, base.EqualConfig(serving), "a row starting to state a served model is a config change")
	assert.False(t, base.Equal(serving))

	kvUnstated := base
	kvZero := base
	kvZero.Models = []ModelEntry{{Name: "svc/qwen", Loaded: true, KVCachePct: capacityPtr(0)}}
	kvHalf := base
	kvHalf.Models = []ModelEntry{{Name: "svc/qwen", Loaded: true, KVCachePct: capacityPtr(50)}}
	assert.True(t, kvUnstated.EqualConfig(kvZero), "a KV counter is not config: EqualConfig ignores it")
	assert.True(t, kvUnstated.EqualConfig(kvHalf))
	assert.False(t, kvUnstated.Equal(kvZero), "Equal counts the live counter: unstated differs from stated zero")
	assert.False(t, kvZero.Equal(kvHalf), "a KV movement republishes: Equal sees it")
}
