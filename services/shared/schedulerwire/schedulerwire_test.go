// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package schedulerwire

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPriority_AcceptsLegacyNodesOnlyPayload(t *testing.T) {
	var got Priority
	require.NoError(t, json.Unmarshal([]byte(`{"nodes":["a","b"]}`), &got), "unmarshal nodes-only priority")
	assert.Equal(t, []string{"a", "b"}, got.Nodes)
	require.Empty(t, got.Ranks, "nodes-only ranks")

	encoded, err := json.Marshal(got)
	require.NoError(t, err, "marshal nodes-only priority")
	assert.NotContains(t, string(encoded), `"ranks"`, "nodes-only encoding unexpectedly included ranks")
}

func TestEnginePriority_RoundTripsGPUAwareRanks(t *testing.T) {
	want := EnginePriority{
		Engine: "ollama",
		Nodes:  []string{"b", "a"},
		Ranks: []NodeRank{
			{ID: "b", Pending: 1, GPUPressure: 0},
			{ID: "a", Pending: 4, GPUPressure: 3},
		},
	}
	encoded, err := json.Marshal(want)
	require.NoError(t, err, "marshal engine priority")
	assert.Contains(t, string(encoded), `"gpuPressure":3`, "encoded priority omitted gpuPressure")
	assert.NotContains(t, string(encoded), `"rank"`, "NodeRank carries no position: the order is the contract")

	var got EnginePriority
	require.NoError(t, json.Unmarshal(encoded, &got), "unmarshal engine priority")
	assert.Equal(t, want, got, "round trip")
}

func TestModelPriority_SameFrameIgnoresGeneration(t *testing.T) {
	frame := func() ModelPriority {
		return ModelPriority{
			Engine:            "ollama",
			Model:             "llama3:8b",
			Nodes:             []string{"uuid-b", "uuid-a"},
			Saturated:         true,
			RetryAfterSeconds: 7,
			Generation:        3,
		}
	}

	t.Run("generation-only difference is the same frame", func(t *testing.T) {
		redelivered := frame()
		redelivered.Generation = 4
		assert.True(t, frame().SameFrame(redelivered), "generation is delivery metadata, not frame content")
	})

	t.Run("different node order is a different frame", func(t *testing.T) {
		reordered := frame()
		reordered.Nodes = []string{"uuid-a", "uuid-b"}
		assert.False(t, frame().SameFrame(reordered), "the order is the contract")
	})

	t.Run("different saturated verdict is a different frame", func(t *testing.T) {
		unsaturated := frame()
		unsaturated.Saturated = false
		assert.False(t, frame().SameFrame(unsaturated))
	})

	t.Run("different retry-after is a different frame", func(t *testing.T) {
		longer := frame()
		longer.RetryAfterSeconds = 8
		assert.False(t, frame().SameFrame(longer))
	})

	t.Run("different engine is a different frame", func(t *testing.T) {
		otherEngine := frame()
		otherEngine.Engine = "lmstudio"
		assert.False(t, frame().SameFrame(otherEngine), "a frame belongs to its (engine, model) key")
	})

	t.Run("different model is a different frame", func(t *testing.T) {
		otherModel := frame()
		otherModel.Model = "qwen2.5:7b"
		assert.False(t, frame().SameFrame(otherModel), "a frame belongs to its (engine, model) key")
	})
}

func TestModelPriority_CloneCopiesNodesIndependently(t *testing.T) {
	source := ModelPriority{
		Engine:            "ollama",
		Model:             "llama3:8b",
		Nodes:             []string{"uuid-b", "uuid-a"},
		Saturated:         true,
		RetryAfterSeconds: 7,
		Generation:        3,
	}

	clone := source.Clone()
	source.Nodes[0] = "uuid-mutated"
	source.Generation = 4

	assert.Equal(t, []string{"uuid-b", "uuid-a"}, clone.Nodes, "clone shares the nodes backing array")
	assert.Equal(t, "ollama", clone.Engine)
	assert.Equal(t, "llama3:8b", clone.Model)
	assert.True(t, clone.Saturated)
	assert.Equal(t, 7, clone.RetryAfterSeconds)
	assert.Equal(t, uint64(3), clone.Generation, "clone keeps the frame's generation")
}

func TestModelPriority_KeyProjectsEngineAndModel(t *testing.T) {
	frame := ModelPriority{Engine: "ollama", Model: "llama3:8b", Nodes: []string{"uuid-a"}}
	assert.Equal(t, ModelKey{Engine: "ollama", Model: "llama3:8b"}, frame.Key(), "the broker caches and dedupes frames by this key")
}

func TestModelPriority_JSONRoundTripOmitsZeroSaturationFields(t *testing.T) {
	source := ModelPriority{
		Engine: "ollama",
		Model:  "llama3:8b",
		Nodes:  []string{"uuid-b", "uuid-a"},
	}

	encoded, err := json.Marshal(source)
	require.NoError(t, err, "marshal scheduler-shaped frame")
	assert.JSONEq(t, `{"engine":"ollama","model":"llama3:8b","nodes":["uuid-b","uuid-a"]}`, string(encoded),
		"a zero retryAfterSeconds, a false saturated, and a zero generation must all be absent")

	var got ModelPriority
	require.NoError(t, json.Unmarshal(encoded, &got), "unmarshal encoded frame")
	assert.Equal(t, source, got, "absent fields decode as their zero values")
}

func TestModelPriority_JSONRoundTripPreservesSaturationFacts(t *testing.T) {
	source := ModelPriority{
		Engine:            "ollama",
		Model:             "llama3:8b",
		Nodes:             []string{"uuid-b"},
		Saturated:         true,
		RetryAfterSeconds: 7,
		Generation:        9,
	}

	encoded, err := json.Marshal(source)
	require.NoError(t, err, "marshal broker-delivered frame")
	assert.JSONEq(t, `{"engine":"ollama","model":"llama3:8b","nodes":["uuid-b"],"saturated":true,"retryAfterSeconds":7,"generation":9}`, string(encoded),
		"the broker delivers these field names verbatim")
}

func TestMethodModelPriority_IsTheWireNotificationName(t *testing.T) {
	assert.Equal(t, "schedule:model-priority", MethodModelPriority, "the scheduler, broker, and proxy all address this method by this name")
}

func TestPriorityCopies_DoNotShareBackingSlices(t *testing.T) {
	source := EnginePriority{
		Engine: "ollama",
		Nodes:  []string{"a"},
		Ranks:  []NodeRank{{ID: "a", Pending: 2}},
	}
	snapshot := source.Snapshot()
	clone := snapshot.Clone()

	source.Nodes[0] = "source-mutated"
	snapshot.Nodes[0] = "snapshot-mutated"
	source.Ranks[0].Pending = 9
	snapshot.Ranks[0].Pending = 8

	assert.Equal(t, "a", clone.Nodes[0], "clone changed through an aliased slice")
	assert.Equal(t, 2, clone.Ranks[0].Pending, "clone changed through an aliased slice")
}
