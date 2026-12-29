// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package noderec

import (
	"slices"
	"strings"
)

// The slot-source tags a capacity row may state — the wire vocabulary for
// where the row's slot figure came from (ruling R60). A row states at most
// one; absent or empty is no statement, and a value outside this set passes
// through the wire unchanged and means unknown downstream.
const (
	// SlotsSourceRunnerArgv: the figure was read from the engine's own
	// supervised runner command line — engine-stated.
	SlotsSourceRunnerArgv = "runner-argv"
	// SlotsSourceLaunchEnv: the figure was declared through the engine's
	// launch environment — operator-declared.
	SlotsSourceLaunchEnv = "launch-env"
	// SlotsSourceDerivedDefault: the figure is a derived default, falsifiable
	// against observed usage — not stated by engine or operator.
	SlotsSourceDerivedDefault = "derived-default"
)

// ModelEntry is one model's row inside an engine's capacity record. What the
// fields carry today: Name and Loaded are read from the engine by
// engine-manager's capacity reader (Loaded is true for its loaded and sleeping
// rows alike); SlotsShare, ContextPerSlot and InFlightEngine are the counters
// that reader takes from /slots, /props and /metrics, nil where the engine
// reported nothing — which is also the whole content of a row for a model the
// engine lists but has no child for, since asking a cold model anything
// child-scoped could wake it (ruling R41). Downloaded is stated by that same
// reader for every model its engine lists, cold included, where it separates a
// file on disk from one still being downloaded; readers whose surface says
// nothing about download leave it nil. A nil pointer means the engine did not
// report that fact — never zero.
type ModelEntry struct {
	Name   string `json:"name"`
	Loaded bool   `json:"loaded"`
	// Downloaded is a fact, not a derivation, and nil means the reader that
	// wrote this row does not report download state at all. It is a pointer so a
	// reader with no download surface (vLLM, Strata, an engine with no capacity
	// surface at all) can say nothing instead of guessing. The llama.cpp
	// router reader fills it for every model that engine lists: true for
	// loading, loaded, sleeping, downloaded and unloaded, and false for
	// downloading, which is the one listed status whose file the engine says is
	// not complete yet (ruling R41). Absence is never evidence a model is off
	// disk: DirectoryNode.DownloadedByEngine is the disk inventory.
	Downloaded *bool `json:"downloaded,omitempty"`
	// SlotsShare is how many slots this model may use — the whole process pool
	// for llama.cpp/vLLM, its own setting for Ollama/LM Studio, never greater
	// than SlotsTotal. It is an allocation, not a count of this model's busy
	// slots; that count is SlotsInUse at the engine level. The distinction is
	// load-bearing: SlotsShare is compared by EqualConfig, so filling it from
	// live usage would republish the directory on every 2 s sweep.
	SlotsShare *int `json:"slotsShare,omitempty"`
	// SlotsSource states where this row's slot figure came from — one of the
	// SlotsSource* tags above — and is a config fact: EqualConfig compares it
	// (ruling R61), so DirectoryNode.Equals sees it too. A row's tag is
	// stable, so it never causes publish churn by itself. The empty string
	// means no statement: a reader that did not tag the row says nothing, and
	// nothing may normalize that silence into a class. Values outside the
	// three known tags pass through the wire unchanged and mean unknown
	// downstream.
	SlotsSource string `json:"slotsSource,omitempty"`
	// ContextPerSlot is the context length one slot of this model is sized for —
	// again an allocation, the configured window, not the tokens currently in
	// use. EqualConfig compares it for the same reason it compares SlotsShare.
	ContextPerSlot *int `json:"contextPerSlot,omitempty"`
	// InFlightEngine is how many of this model's requests the engine has in
	// flight right now, a live counter. EqualConfig ignores it, so it never
	// republishes through DirectoryNode.Equals; the scanner's capacity fetch
	// decides publication with Equal, which counts it, so a model that gains a
	// request does reach subscribers.
	InFlightEngine *int `json:"inFlightEngine,omitempty"`
	// ServingModel is the model this row's engine surface states it is
	// serving — the row's ownership claim on engines whose own surface states
	// it (the vLLM reader stamps the /v1/models id on every row it lists). It
	// is a config fact like Loaded: EqualConfig compares it, so a row starting
	// or changing its served-model statement is a config change. Nil means the
	// reader states no served-model fact at all — never an empty string, which
	// would be a statement.
	ServingModel *string `json:"servingModel,omitempty"`
	// KVCachePct is the engine's KV-cache occupancy as a whole percent
	// (0–100): vLLM's kv_cache_usage_perc gauge × 100 where stated, nil where
	// the engine reports nothing or reports a figure that is not a percentage.
	// A stated zero is a fact — the cache is empty — not an absence. It is a
	// live counter like InFlightEngine: EqualConfig ignores it so a KV wobble
	// never republishes the directory through DirectoryNode.Equals, while
	// Equal counts it so the scanner's fetch republish decision sees it. It
	// carries nothing for ranking (resolution 4.3's KV carriage): the number
	// exists for consumers that show engine state, not for the comparator.
	KVCachePct *int `json:"kvCachePct,omitempty"`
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
//
// Models deliberately carries no omitempty, unlike the counters beside it.
// omitempty drops an empty non-nil slice, so Models [] would vanish from the
// document and a peer would decode nil — one hop over the wire would turn
// "inventory read, engine serves nothing" into "inventory not read", destroying
// a state this type exists to express. Without it: nil marshals to null and
// decodes to nil, [] marshals to [] and decodes to [], and the absent map key
// remains the only marker of an unread engine. The sibling per-engine
// inventories avoid this trap only because their omitempty sits on the map, not
// on a list inside a record. The pointer counters keep omitempty because for a
// pointer it drops only nil, which is exactly "not reported".
type EngineCapacity struct {
	Engine      string `json:"engine"`
	SlotsTotal  *int   `json:"slotsTotal,omitempty"`
	SlotsInUse  *int   `json:"slotsInUse,omitempty"`
	QueueLength *int   `json:"queueLength,omitempty"`
	ContextPool *int   `json:"contextPool,omitempty"`
	// Enabled is the engine's ON state as engine-manager's managed state
	// states it: every capacity reader runs for an installed, running engine,
	// so a reader may state ON from that fact alone — today only the vLLM
	// reader does, and nil from a running engine is no statement, not a
	// denial. A stated false is a statement — the engine is off — and nil
	// otherwise means the reader states no ON fact (a reader that leaves it
	// unstated, an engine with no capacity surface, a read that failed).
	// Absent is never false: the scheduler's gates
	// fire only on stated facts, so a row that says nothing keeps the behavior it had
	// before this field existed.
	Enabled *bool `json:"enabled,omitempty"`
	// AwaitingModel is the engine's ON-intent-without-a-serving-process state
	// (the status wire's awaiting_model): enabled user intent while no serving
	// process runs. Like Enabled it is a stated fact or no statement, never a
	// guess — and no reader states it today, because the capacity sweep only
	// reads running engines and awaiting means none is running. The field
	// exists for carriage: the scheduler's C3 gate (a starting engine is
	// unpenalized-unknown, never cheaply loadable) consumes it the moment a
	// producer can state it.
	AwaitingModel  *bool        `json:"awaitingModel,omitempty"`
	ObservedAtUnix int64        `json:"observedAtUnix,omitempty"`
	Models         []ModelEntry `json:"models"`
}

// EqualConfig reports whether two records state the same configuration: which
// engine, the slot ceiling, the context pool, the ON/awaiting statements, and
// per model its name, residency, download, served model, slot share, per-slot
// context, and slots-source tag. It ignores the live counters — SlotsInUse,
// QueueLength, InFlightEngine, KVCachePct — and ObservedAtUnix, because
// DirectoryNode.Equals drives a change decision that travels over the network
// and a queue-depth or KV-cache wobble on a 2 s fetch must never cause one.
// Loaded counts as config, not as a counter: residency already republishes
// today through LoadedByEngine and routing reads it. Model rows are compared
// by name in a stable order, so a peer that reorders its list is not a change.
//
// This ignores the live numbers; it does not make them invisible. The
// node-scanner's capacity fetch republishes on them using Equal, below. The
// rule every capacity consumer has to keep: store the whole sweep, and let a
// comparison like this one decide only whether to act on the record, never
// whether to keep it.
func (a EngineCapacity) EqualConfig(b EngineCapacity) bool {
	if a.Engine != b.Engine ||
		!equalIntPtr(a.SlotsTotal, b.SlotsTotal) ||
		!equalIntPtr(a.ContextPool, b.ContextPool) ||
		!equalBoolPtr(a.Enabled, b.Enabled) ||
		!equalBoolPtr(a.AwaitingModel, b.AwaitingModel) ||
		!equalModelEntrySlice(a.Models, b.Models, equalModelEntryConfig) {
		return false
	}
	return true
}

// Equal reports whether two records are identical in every field, counters and
// observation time included. Tests use it to assert exact decoded values, and
// the node-scanner's capacity fetch uses it to decide whether a sweep has to
// republish the directory, because that decision has to see the live counters
// and the receipt stamp. DirectoryNode.Equals uses EqualConfig instead — its
// two non-test call sites are promote and the local node-info update, where a
// busy engine must not make the node itself look like it changed.
func (a EngineCapacity) Equal(b EngineCapacity) bool {
	if a.Engine != b.Engine ||
		a.ObservedAtUnix != b.ObservedAtUnix ||
		!equalIntPtr(a.SlotsTotal, b.SlotsTotal) ||
		!equalIntPtr(a.SlotsInUse, b.SlotsInUse) ||
		!equalIntPtr(a.QueueLength, b.QueueLength) ||
		!equalIntPtr(a.ContextPool, b.ContextPool) ||
		!equalBoolPtr(a.Enabled, b.Enabled) ||
		!equalBoolPtr(a.AwaitingModel, b.AwaitingModel) ||
		!equalModelEntrySlice(a.Models, b.Models, func(x, y ModelEntry) bool {
			return equalModelEntryConfig(x, y) &&
				equalIntPtr(x.InFlightEngine, y.InFlightEngine) &&
				equalIntPtr(x.KVCachePct, y.KVCachePct)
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

// equalBoolPtr compares a reported boolean fact, keeping "not reported" (nil)
// distinct from a reported false — the same rule equalIntPtr states for numbers,
// which is what lets a row that says nothing about download sit apart from one
// that says the model is on disk and one that says it is not.
func equalBoolPtr(a, b *bool) bool {
	return (a == nil) == (b == nil) && (a == nil || *a == *b)
}

// equalStringPtr compares a reported string fact, keeping "not reported" (nil)
// distinct from a reported value — the same rule equalBoolPtr states for
// booleans, which is what lets a row that says nothing about a served model sit
// apart from one that names one.
func equalStringPtr(a, b *string) bool {
	return (a == nil) == (b == nil) && (a == nil || *a == *b)
}

// equalModelEntryConfig compares the config facts of two model rows, the
// slots-source tag and the served-model statement included (ruling R61);
// InFlightEngine and KVCachePct are live counters and deliberately absent
// here.
func equalModelEntryConfig(a, b ModelEntry) bool {
	return a.Name == b.Name &&
		a.Loaded == b.Loaded &&
		equalBoolPtr(a.Downloaded, b.Downloaded) &&
		equalStringPtr(a.ServingModel, b.ServingModel) &&
		equalIntPtr(a.SlotsShare, b.SlotsShare) &&
		equalIntPtr(a.ContextPerSlot, b.ContextPerSlot) &&
		a.SlotsSource == b.SlotsSource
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
