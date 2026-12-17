// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

func intPtr(v int) *int    { return &v }
func boolPtr(v bool) *bool { return &v }

// TestApplyNodesChanged_StoresCapacityKeyedByHostUUIDAndReplacesTheWholeEngineSet:
// capacity is stored per hostUuid from the discovery snapshot, and each
// snapshot is that host's whole answer — an engine the second snapshot omits
// is gone, not merged with the previous sweep. Blending two sweeps' rows
// would state a sample no engine ever reported.
func TestApplyNodesChanged_StoresCapacityKeyedByHostUUIDAndReplacesTheWholeEngineSet(t *testing.T) {
	m := NewManager(NewCodec(nopRW{}), time.Second)
	m.applyNodesChanged(json.RawMessage(`[
		{"hostUuid":"uuid-a","capacityByEngine":{
			"llamacpp":{"engine":"llamacpp","slotsTotal":4,"slotsInUse":1,"models":[
				{"name":"big.gguf","loaded":true,"downloaded":true,"slotsShare":4,"contextPerSlot":8192}
			]},
			"ollama":{"engine":"ollama","models":[]}
		}},
		{"hostUuid":"uuid-b"}
	]`))

	capacity := m.engineCapacityFor("uuid-a")
	require.Equal(t, map[string]noderec.EngineCapacity{
		"llamacpp": {
			Engine: "llamacpp", SlotsTotal: intPtr(4), SlotsInUse: intPtr(1),
			Models: []noderec.ModelEntry{{Name: "big.gguf", Loaded: true, Downloaded: boolPtr(true), SlotsShare: intPtr(4), ContextPerSlot: intPtr(8192)}},
		},
		// "models":[] decodes to an empty non-nil list: the engine was read
		// and serves nothing — distinct from a nil list, which means the
		// reader reports no rows at all (vLLM, or a permanently row-less peer).
		"ollama": {Engine: "ollama", Models: []noderec.ModelEntry{}},
	}, capacity)
	assert.Nil(t, m.engineCapacityFor("uuid-b"), "a host the snapshot gave no capacity map to has no stored opinion")

	// The second snapshot omits llamacpp entirely and lets ollama's record
	// state models:null. Neither may blend with the first sweep.
	m.applyNodesChanged(json.RawMessage(`[
		{"hostUuid":"uuid-a","capacityByEngine":{"ollama":{"engine":"ollama","models":null}}}
	]`))
	assert.Equal(t, map[string]noderec.EngineCapacity{"ollama": {Engine: "ollama"}}, m.engineCapacityFor("uuid-a"),
		"the second snapshot replaces the host's engine set wholesale instead of merging")
}

// TestApplyNodesChanged_StoresCapacityEvenWhenTheNodeUniverseIsUnchanged pins
// the store-before-compare discipline: the changed return means "the node
// universe changed" and may gate only the recompute. If the store were gated
// on that verdict, every counter-only peer refresh — which is what a busy
// cluster delivers every two seconds — would be the sample the scheduler threw
// away, freezing the counters at their first-snapshot value.
func TestApplyNodesChanged_StoresCapacityEvenWhenTheNodeUniverseIsUnchanged(t *testing.T) {
	m := NewManager(NewCodec(nopRW{}), time.Second)
	require.True(t, m.applyNodesChanged(json.RawMessage(
		`[{"hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{"engine":"llamacpp","slotsTotal":4,"slotsInUse":1,"models":null}}}]`,
	)), "the first snapshot adds a node to the universe")

	assert.False(t, m.applyNodesChanged(json.RawMessage(
		`[{"hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{"engine":"llamacpp","slotsTotal":4,"slotsInUse":3,"models":null}}}]`,
	)), "a counter-only snapshot must not ask for a recompute")

	capacity := m.engineCapacityFor("uuid-a")
	require.Contains(t, capacity, "llamacpp")
	require.NotNil(t, capacity["llamacpp"].SlotsInUse, "slotsInUse")
	assert.Equal(t, 3, *capacity["llamacpp"].SlotsInUse,
		"the accessor must show the newest counters even though the node universe never changed")
}

// TestApplyNodesChanged_RoundTripsAColdCapacityRowUnchanged proves the stored
// map keeps a ruling R41 cold row exactly as the engine stated it: loaded
// false, downloaded false, and no slot facts at all (unknown, never zero) —
// and that re-marshalling it (scheduler:get-status) cannot drop the
// downloaded:false or the reported zero.
func TestApplyNodesChanged_RoundTripsAColdCapacityRowUnchanged(t *testing.T) {
	m := NewManager(NewCodec(nopRW{}), time.Second)
	require.True(t, m.applyNodesChanged(json.RawMessage(
		`[{"hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{`+
			`"engine":"llamacpp","slotsTotal":2,"slotsInUse":1,"observedAtUnix":1700000000,"models":[`+
			`{"name":"warm.gguf","loaded":true,"downloaded":true,"slotsShare":2,"inFlightEngine":0},`+
			`{"name":"cold.gguf","loaded":false,"downloaded":false}]}}}]`)),
		"apply capacity snapshot")

	want := map[string]noderec.EngineCapacity{"llamacpp": {
		Engine: "llamacpp", SlotsTotal: intPtr(2), SlotsInUse: intPtr(1), ObservedAtUnix: 1700000000,
		Models: []noderec.ModelEntry{
			{Name: "warm.gguf", Loaded: true, Downloaded: boolPtr(true), SlotsShare: intPtr(2), InFlightEngine: intPtr(0)},
			{Name: "cold.gguf", Loaded: false, Downloaded: boolPtr(false)},
		},
	}}
	stored := m.engineCapacityFor("uuid-a")
	require.Equal(t, want, stored)

	reMarshalled, err := json.Marshal(stored)
	require.NoError(t, err, "marshal stored capacity")
	assert.Contains(t, string(reMarshalled), `"downloaded":false`, "re-marshalling must not drop a downloaded:false cold row")
	assert.Contains(t, string(reMarshalled), `"inFlightEngine":0`, "re-marshalling must not collapse a reported zero into not-reported")
	var decoded map[string]noderec.EngineCapacity
	require.NoError(t, json.Unmarshal(reMarshalled, &decoded), "decode re-marshalled capacity")
	assert.Equal(t, want, decoded, "a full marshal/decode round trip preserves every stated state")
}

// TestApplyNodesChanged_DoesNotAskForARecomputeForACapacityOnlyChange: the
// scheduler's recompute trigger stays a node-universe verdict. A snapshot that
// only advances engine counters is not scheduling news.
func TestApplyNodesChanged_DoesNotAskForARecomputeForACapacityOnlyChange(t *testing.T) {
	m := NewManager(NewCodec(nopRW{}), time.Second)
	require.True(t, m.applyNodesChanged(json.RawMessage(
		`[{"hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{"engine":"llamacpp","slotsInUse":0,"models":null}}}]`),
	), "the first snapshot adds a node to the universe")
	assert.False(t, m.applyNodesChanged(json.RawMessage(
		`[{"hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{"engine":"llamacpp","slotsInUse":5,"queueLength":2,"models":null}}}]`),
	), "a snapshot that only advanced engine counters must not ask for a recompute")
}

// TestEngineCapacityFor_TreatsAStaleSampleAsAbsentRatherThanUnbounded: the
// freshness window is measured from the scheduler's own receipt time. A peer's
// observedAtUnix never enters the comparison, so a skewed peer clock can
// neither age a just-received sample out nor hold a dead one open forever.
func TestEngineCapacityFor_TreatsAStaleSampleAsAbsentRatherThanUnbounded(t *testing.T) {
	m := NewManager(NewCodec(nopRW{}), time.Second)
	receipt := time.Now()
	require.True(t, m.applyNodesChanged(json.RawMessage(
		`[{"hostUuid":"uuid-a","capacityByEngine":{"llamacpp":{"engine":"llamacpp","observedAtUnix":1000000000,"models":null}}}]`),
	), "apply capacity snapshot whose peer stamp is years old")

	want := map[string]noderec.EngineCapacity{"llamacpp": {Engine: "llamacpp", ObservedAtUnix: 1000000000}}
	assert.Equal(t, want, m.engineCapacityForAt("uuid-a", receipt.Add(capacityFreshness)),
		"a sample read at the edge of its window since receipt is still fresh despite the old peer stamp")
	assert.Nil(t, m.engineCapacityForAt("uuid-a", receipt.Add(capacityFreshness+time.Millisecond)),
		"the same sample one millisecond past the window is absent, never believed")
	assert.Nil(t, m.engineCapacityForAt("uuid-never-seen", receipt),
		"a host that never reported capacity is absent — the same nil a stale sample returns")
}

// TestApplyNodesChanged_DropsCapacityForNodesThatLeaveTheUniverse: the
// capacity map swaps with the node set, so a removed host cannot outlive its
// node record with a fresh-looking sample.
func TestApplyNodesChanged_DropsCapacityForNodesThatLeaveTheUniverse(t *testing.T) {
	m := NewManager(NewCodec(nopRW{}), time.Second)
	require.True(t, m.applyNodesChanged(json.RawMessage(
		`[{"hostUuid":"uuid-a","capacityByEngine":{"ollama":{"engine":"ollama","models":[]}}}]`)),
		"apply first snapshot")
	require.NotNil(t, m.engineCapacityFor("uuid-a"), "sanity: the first snapshot stored capacity")

	require.True(t, m.applyNodesChanged(json.RawMessage(`[{"hostUuid":"uuid-b"}]`)), "the second snapshot changes the universe")
	assert.Nil(t, m.engineCapacityFor("uuid-a"), "a node removed from the universe must not keep a capacity record")
}
