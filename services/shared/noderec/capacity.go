// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package noderec

import (
	"slices"
	"strings"
)

// ModelEntry is one model's row inside an engine's capacity record. Loaded and
// Downloaded deliberately duplicate what loadedByEngine and downloadedByEngine
// say today: EngineCapacity is the eventual home of those three inventories, so
// the fields travel here before anything reads them. A nil pointer means the
// engine did not report that fact — never zero.
type ModelEntry struct {
	Name           string `json:"name"`
	Loaded         bool   `json:"loaded"`
	Downloaded     bool   `json:"downloaded"`
	SlotsShare     *int   `json:"slotsShare,omitempty"`
	ContextPerSlot *int   `json:"contextPerSlot,omitempty"`
	InFlightEngine *int   `json:"inFlightEngine,omitempty"`
}

// EngineCapacity is one engine's capacity as engine-manager reports it and the
// directory carries it. These JSON tags are the single wire definition: the
// producer marshals this type directly and the node-scanner unmarshals
// engine-manager's {"engines":{"<engine-id>":{…}}} document straight into
// map[string]EngineCapacity, so a tag change here is a contract change.
//
// Three states are deliberately distinct: the engine key absent from the map
// means the record was not read; a record present with Models [] means the
// inventory was read and the engine serves nothing; a nil pointer inside a
// present record means that counter was not reported, never zero.
//
// Engine is filled in by engine-manager on the way out, but on the way in the
// map key is the authority and the scanner names each record from its key, so
// nothing may depend on Engine surviving a round trip through a peer that
// leaves it out.
type EngineCapacity struct {
	Engine         string       `json:"engine"`
	SlotsTotal     *int         `json:"slotsTotal,omitempty"`
	SlotsInUse     *int         `json:"slotsInUse,omitempty"`
	QueueLength    *int         `json:"queueLength,omitempty"`
	ContextPool    *int         `json:"contextPool,omitempty"`
	ObservedAtUnix int64        `json:"observedAtUnix,omitempty"`
	Models         []ModelEntry `json:"models,omitempty"`
}

// EqualConfig reports whether two records state the same configuration: which
// engine, the slot ceiling, the context pool, and per model its name,
// residency, download, slot share, and per-slot context. It ignores the live
// counters — SlotsInUse, QueueLength, InFlightEngine — and ObservedAtUnix,
// because DirectoryNode.Equals drives a directory republish over the network
// and a queue-depth wobble on a 2 s fetch must never cause one. Loaded counts
// as config, not as a counter: residency already republishes today through
// LoadedByEngine and routing reads it. Model rows are compared by name in a
// stable order, so a peer that reorders its list is not a change.
func (a EngineCapacity) EqualConfig(b EngineCapacity) bool {
	if a.Engine != b.Engine ||
		!equalIntPtr(a.SlotsTotal, b.SlotsTotal) ||
		!equalIntPtr(a.ContextPool, b.ContextPool) ||
		!equalModelEntrySlice(a.Models, b.Models, equalModelEntryConfig) {
		return false
	}
	return true
}

// Equal reports whether two records are identical in every field, counters and
// observation time included. It exists for tests, which need to assert exact
// decoded values; directory comparison uses EqualConfig.
func (a EngineCapacity) Equal(b EngineCapacity) bool {
	if a.Engine != b.Engine ||
		a.ObservedAtUnix != b.ObservedAtUnix ||
		!equalIntPtr(a.SlotsTotal, b.SlotsTotal) ||
		!equalIntPtr(a.SlotsInUse, b.SlotsInUse) ||
		!equalIntPtr(a.QueueLength, b.QueueLength) ||
		!equalIntPtr(a.ContextPool, b.ContextPool) ||
		!equalModelEntrySlice(a.Models, b.Models, func(x, y ModelEntry) bool {
			return equalModelEntryConfig(x, y) && equalIntPtr(x.InFlightEngine, y.InFlightEngine)
		}) {
		return false
	}
	return true
}

// EngineCapacity returns the node's capacity record for one engine. The bool is
// the presence rule: false means the record was not read or the engine is not
// queryable; a true result with an empty Models list is an engine read as
// serving nothing. Only the node-scanner's capacity fetch writes records,
// replacing the whole record for one engine per sweep.
func (n DirectoryNode) EngineCapacity(engine string) (EngineCapacity, bool) {
	capacity, ok := n.CapacityByEngine[engine]
	return capacity, ok
}

// equalIntPtr compares reported counters, keeping "not reported" (nil) distinct
// from a reported zero.
func equalIntPtr(a, b *int) bool {
	return (a == nil) == (b == nil) && (a == nil || *a == *b)
}

// equalModelEntryConfig compares the config facts of two model rows; InFlightEngine
// is a live counter and deliberately absent here.
func equalModelEntryConfig(a, b ModelEntry) bool {
	return a.Name == b.Name &&
		a.Loaded == b.Loaded &&
		a.Downloaded == b.Downloaded &&
		equalIntPtr(a.SlotsShare, b.SlotsShare) &&
		equalIntPtr(a.ContextPerSlot, b.ContextPerSlot)
}

// equalModelEntrySlice compares two model lists under the given row comparison,
// after sorting both by name so a peer's list order is not state. Like the
// sibling inventories, a nil list differs from an empty one.
func equalModelEntrySlice(a, b []ModelEntry, equalEntry func(ModelEntry, ModelEntry) bool) bool {
	if (a == nil) != (b == nil) {
		return false
	}
	if len(a) != len(b) {
		return false
	}
	sortedA := slices.Clone(a)
	slices.SortFunc(sortedA, func(x, y ModelEntry) int { return strings.Compare(x.Name, y.Name) })
	sortedB := slices.Clone(b)
	slices.SortFunc(sortedB, func(x, y ModelEntry) int { return strings.Compare(x.Name, y.Name) })
	return slices.EqualFunc(sortedA, sortedB, equalEntry)
}
