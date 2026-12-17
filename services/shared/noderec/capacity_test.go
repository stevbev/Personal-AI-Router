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
