// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package models

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"nvpair-shared/engines"
)

// TestNamingFor_DeclaresOneConventionPerEngine pins the shared engine→naming
// table: only Ollama folds names; every other engine — known or not — compares
// identifiers byte for byte, because that is the one convention that cannot
// invent a match.
func TestNamingFor_DeclaresOneConventionPerEngine(t *testing.T) {
	assert.Equal(t, ImpliedLatestTag, NamingFor(engines.NameOllama), "ollama")
	assert.Equal(t, ExactID, NamingFor(engines.NameLMStudio), "lmstudio")
	assert.Equal(t, ExactID, NamingFor(engines.NameLlamaCPP), "llamacpp")
	assert.Equal(t, ExactID, NamingFor(engines.NameVLLM), "vllm")
	assert.Equal(t, ExactID, NamingFor("some-future-engine"), "an engine the table does not name")
	assert.Equal(t, ExactID, NamingFor(""), "an absent engine id")
}

// TestNormalizeModel_FollowsTheEngineConvention: the Ollama reduction the
// proxy's owner gate has always applied — default registry and library
// namespace dropped, untagged names get :latest, case folded — and exact
// pass-through for every other convention.
func TestNormalizeModel_FollowsTheEngineConvention(t *testing.T) {
	ollama := []struct{ in, want string }{
		{"llama3", "llama3:latest"},
		{"llama3:latest", "llama3:latest"},
		{"llama3:8b", "llama3:8b"},
		{"registry.example/llama3", "registry.example/llama3:latest"},
		{"llama3@sha256:abc", "llama3@sha256:abc"},
		{"library/qwen3:latest", "qwen3:latest"},
		{"registry.ollama.ai/library/qwen3:latest", "qwen3:latest"},
		{"https://registry.ollama.ai/library/qwen3", "qwen3:latest"},
		{"Qwen3", "qwen3:latest"},
		{"hf.co/Org/Model:Q4_K_M", "hf.co/org/model:q4_k_m"},
		{"localhost:5000/ns/m", "localhost:5000/ns/m:latest"},
		{"", ""},
	}
	for _, tc := range ollama {
		assert.Equal(t, tc.want, NormalizeModel(engines.NameOllama, tc.in), "ollama %q", tc.in)
	}

	exact := []struct{ engine, in string }{
		{engines.NameLMStudio, "qwen3-8b"},
		{engines.NameLMStudio, "Qwen3-8B"},
		{engines.NameLlamaCPP, "big.gguf"},
		{engines.NameVLLM, "svc/llama-3.1-8b"},
		{"some-future-engine", "Whatever:Tag"},
	}
	for _, tc := range exact {
		assert.Equal(t, tc.in, NormalizeModel(tc.engine, tc.in), "%s %q passes through", tc.engine, tc.in)
	}
}

// TestSameModelName_MatchesUnderTheEngineConventionAndNeverEmpty: two
// spellings denote the same model exactly when the engine's normalization
// agrees on them, and an empty spelling never matches anything — an absent
// model name is not a model.
func TestSameModelName_MatchesUnderTheEngineConventionAndNeverEmpty(t *testing.T) {
	assert.True(t, SameModelName(engines.NameOllama, "llama3", "llama3:latest"),
		"ollama treats an untagged request as the :latest tag")
	assert.True(t, SameModelName(engines.NameOllama, "registry.ollama.ai/library/qwen3", "Qwen3:latest"))
	assert.False(t, SameModelName(engines.NameLMStudio, "llama3", "llama3:latest"),
		"lmstudio matches identifiers exactly")
	assert.False(t, SameModelName(engines.NameLlamaCPP, "big.gguf", "BIG.GGUF"),
		"llamacpp preserves case")
	assert.False(t, SameModelName(engines.NameOllama, "", "llama3:latest"), "an empty request matches nothing")
	assert.False(t, SameModelName(engines.NameOllama, "llama3", ""), "an empty advertisement matches nothing")
	assert.False(t, SameModelName(engines.NameOllama, "", ""), "an empty spelling is not a model")
}
