// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package models carries the model-name normalization rules every PAIR process
// must agree on. The proxy normalizes a requested model against a node's
// advertised inventory, the scheduler matches capacity rows against demanded
// models, and a constrained order's model name is matched against requests the
// same way. The rule is declared once here so a frame minted for one spelling
// can never be refused by a process that normalized it to another.
package models

import (
	"strings"

	"nvpair-shared/engines"
)

// Naming is how an engine spells model identifiers. It governs the federated
// model list's dedupe key, the proxy's owner gate, and the scheduler's
// capacity-row matching; those must agree, or a process could route a model it
// would then refuse.
type Naming int

const (
	// ImpliedLatestTag is Ollama's convention: an untagged name means the
	// ":latest" tag, so "llama3" and "llama3:latest" are one model.
	ImpliedLatestTag Naming = iota
	// ExactID compares identifiers byte for byte.
	ExactID
)

// Normalize applies the naming convention to a model identifier. Ollama names
// reduce to the shortest form Ollama itself matches on: the default
// registry.ollama.ai host and library namespace are dropped, an untagged name
// gets ":latest", and case is folded. Every other convention passes the
// identifier through trimmed, unchanged.
func (n Naming) Normalize(model string) string {
	model = strings.TrimSpace(model)
	if n != ImpliedLatestTag || model == "" || strings.Contains(model, "@") {
		return model
	}
	rest, tag := model, "latest"
	if i := strings.LastIndex(model, ":"); i > strings.LastIndex(model, "/") {
		rest, tag = model[:i], model[i+1:]
	}
	host, namespace, name := "registry.ollama.ai", "library", rest
	if i := strings.LastIndex(rest, "/"); i >= 0 {
		namespace, name = rest[:i], rest[i+1:]
		if j := strings.LastIndex(namespace, "/"); j >= 0 {
			host, namespace = namespace[:j], namespace[j+1:]
			if _, h, ok := strings.Cut(host, "://"); ok {
				host = h
			}
		}
	}
	if name == "" {
		return model
	}
	prefix := ""
	switch {
	case !strings.EqualFold(host, "registry.ollama.ai"):
		prefix = host + "/" + namespace + "/"
	case !strings.EqualFold(namespace, "library"):
		prefix = namespace + "/"
	}
	return strings.ToLower(prefix + name + ":" + tag)
}

// NamingFor returns the naming convention the named engine spells model
// identifiers under. This table is the single source of truth for the mapping;
// the proxy's profile table declares the same values per profile and a test
// pins their agreement. An engine the table does not name gets ExactID:
// byte-for-byte comparison is the only convention that cannot invent a match.
func NamingFor(engine string) Naming {
	if engine == engines.NameOllama {
		return ImpliedLatestTag
	}
	return ExactID
}

// NormalizeModel applies the engine's naming convention to a model identifier,
// so the federated list's dedupe key, the owner gate, and every constrained
// order agree on what a model name means.
func NormalizeModel(engine, model string) string {
	return NamingFor(engine).Normalize(model)
}

// SameModelName reports whether two spellings denote the same model under the
// engine's naming convention. An empty spelling never matches anything — not
// even another empty spelling: an absent model name is not a model.
func SameModelName(engine, a, b string) bool {
	na, nb := NormalizeModel(engine, a), NormalizeModel(engine, b)
	return na != "" && na == nb
}
