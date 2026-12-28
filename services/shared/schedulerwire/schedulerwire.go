// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package schedulerwire defines the shared JSON-RPC payloads used to carry
// scheduler rankings through the broker to the inference proxies.
package schedulerwire

import "slices"

const (
	MethodTelemetry     = "scheduler:telemetry"
	MethodObservation   = "scheduler:observation"
	MethodQueueState    = "scheduler:queue-state"
	MethodModelPriority = "schedule:model-priority"
	MaxGPUPressure      = 3
)

// NodeRank is one node's workload and GPU-pressure state within a node-wide
// ranking. Position is not a field — the order is the contract, carried by
// the surrounding Nodes slice.
type NodeRank struct {
	ID          string `json:"id"`
	Pending     int    `json:"pending"`
	GPUPressure int    `json:"gpuPressure"`
}

// Priority is the payload accepted by a proxy's node/set-priority method.
// Ranks is optional so a newer broker can still drive an older nodes-only
// producer or consumer during a rolling upgrade.
type Priority struct {
	// Generation makes applying a snapshot idempotent, which matters because
	// applying one also clears the proxy's optimistic reservations.
	//
	// A node/set-priority call can time out after the proxy already applied it,
	// so the broker cannot distinguish "never arrived" from "already done" and
	// may redeliver. Without a version the redelivery would clear reservations
	// taken since the first apply — discarding exactly the dispatches the
	// scheduler has not yet seen. The proxy records the last generation it
	// applied and treats an equal one as an acknowledged no-op and an older one
	// as stale.
	//
	// Required, and greater than zero. A producer must mint a monotonic
	// generation per delivery; the proxy rejects zero at the RPC boundary and
	// ignores it thereafter.
	//
	// Zero used to mean "apply unconditionally", which reintroduced the very
	// undercount this field prevents: it cleared the reservations while
	// leaving the applied epoch untouched, so a reservation taken before the
	// snapshot still matched and released one taken after it.
	Generation uint64     `json:"generation,omitempty"`
	Nodes      []string   `json:"nodes"`
	Ranks      []NodeRank `json:"ranks,omitempty"`
}

// Clone returns an independently owned snapshot safe to cache across goroutines.
func (p Priority) Clone() Priority {
	return Priority{
		Generation: p.Generation,
		Nodes:      append([]string(nil), p.Nodes...),
		Ranks:      append([]NodeRank(nil), p.Ranks...),
	}
}

// SameRanking reports whether two snapshots carry the same node-wide ranking,
// ignoring Generation. The broker uses it to drop the scheduler's duplicate
// per-engine emission of one recompute before it mints a generation.
//
// Not reflect.DeepEqual: Snapshot and Clone normalize an empty slice to nil, so
// the two agree on every reachable value here, but DeepEqual would separate
// nil from empty if a producer ever sent one.
func (p Priority) SameRanking(other Priority) bool {
	return slices.Equal(p.Nodes, other.Nodes) && slices.Equal(p.Ranks, other.Ranks)
}

// EnginePriority is the schedule:priority notification emitted by the scheduler.
type EnginePriority struct {
	Engine string     `json:"engine"`
	Nodes  []string   `json:"nodes"`
	Ranks  []NodeRank `json:"ranks,omitempty"`
}

// Snapshot strips the engine routing key and returns an independently owned
// node/set-priority payload for the matching proxy.
func (p EnginePriority) Snapshot() Priority {
	return Priority{
		Nodes: append([]string(nil), p.Nodes...),
		Ranks: append([]NodeRank(nil), p.Ranks...),
	}
}

// ModelKey identifies one constrained order: the engine serving the request
// and the model it is asked for. The broker caches and dedupes delivery
// generations per key.
type ModelKey struct{ Engine, Model string }

// ModelPriority is one (engine, model) constrained order. Generation is
// minted by the broker per key; the scheduler emits without it.
type ModelPriority struct {
	Engine            string   `json:"engine"`
	Model             string   `json:"model"` // capacity-row (native) name
	Nodes             []string `json:"nodes"` // ordered host UUIDs, free-first
	Saturated         bool     `json:"saturated,omitempty"`
	RetryAfterSeconds int      `json:"retryAfterSeconds,omitempty"`
	Generation        uint64   `json:"generation,omitempty"`
}

// Key returns the (engine, model) identity the broker caches frames by.
func (p ModelPriority) Key() ModelKey {
	return ModelKey{Engine: p.Engine, Model: p.Model}
}

// Clone returns an independently owned snapshot safe to cache across goroutines.
func (p ModelPriority) Clone() ModelPriority {
	return ModelPriority{
		Engine:            p.Engine,
		Model:             p.Model,
		Nodes:             append([]string(nil), p.Nodes...),
		Saturated:         p.Saturated,
		RetryAfterSeconds: p.RetryAfterSeconds,
		Generation:        p.Generation,
	}
}

// SameFrame reports whether two frames carry the same constrained order,
// ignoring Generation. The broker uses it to drop the scheduler's duplicate
// per-key emission of one recompute before it mints the next generation.
//
// Not reflect.DeepEqual: Clone normalizes an empty slice to nil, so the two
// agree on every reachable value here, but DeepEqual would separate nil from
// empty if a producer ever sent one.
func (p ModelPriority) SameFrame(o ModelPriority) bool {
	return p.Engine == o.Engine &&
		p.Model == o.Model &&
		slices.Equal(p.Nodes, o.Nodes) &&
		p.Saturated == o.Saturated &&
		p.RetryAfterSeconds == o.RetryAfterSeconds
}

// Observation is the payload of the scheduler:observation notification: one
// clean completed request, as the serving proxy measured it. It is the
// scheduler's only window into what inference actually costs, so the shape
// carries the keying tuple and integers only — no prompt, no response
// content, no request ID, and no identifier beyond hostUuid/engine/model.
//
// Bucket is the mean concurrency the proxy observed over the request's
// lifetime, clipped to 5 by the producer (5 is the "5+" bucket). WallMs is
// the whole request; TTFBMs the time to first token, so wall minus ttfb is
// the decode window the rate is measured over. CachedTokens is a pointer so
// "the engine stated no cached-token figure" stays distinguishable from a
// stated zero. ColdLoad marks a request that paid a model load: the proxy's
// exclusions already dropped requests whose load was too big to measure
// through, so a surviving labeled sample folds like any other at intake.
type Observation struct {
	Engine       string `json:"engine"`
	Model        string `json:"model"` // capacity-row (native) name
	HostUUID     string `json:"hostUuid"`
	Bucket       int    `json:"bucket"`
	WallMs       int64  `json:"wallMs"`
	TTFBMs       int64  `json:"ttfbMs"`
	PromptTokens int    `json:"promptTokens"`
	OutputTokens int    `json:"outputTokens"`
	CachedTokens *int   `json:"cachedTokens,omitempty"`
	ColdLoad     bool   `json:"coldLoad"`
}

// QueueState is the payload of the scheduler:queue-state notification: one
// (engine, node, model) admission queue as the proxy that owns it measured it
// (ruling R2A-22). The proxy is the only component that knows this truth —
// five live drives proved the estimator cannot infer queue state from engine
// occupancy — so the shape carries the ledger reading, the stated bound, and
// the waits the proxy actually imposed, keyed by the same ExactID spellings
// the proxy's dispatch ledger uses.
//
// Absent is not zero through the whole channel, which is what the two
// pointers are for: Ceiling nil means no fresh capacity record stated a slot
// pool (not "a pool of zero"), and WaitEmaMs nil means this proxy has observed
// no admission wait for this pair inside its statement window (not "waits of
// zero"). InFlightPair has no pointer because it is never unknown while an
// entry is being stated: a drained pair's final emission says inFlightPair 0,
// and that stated zero is how the scheduler learns the queue emptied — until
// its own freshness window expires the entry and it reads as absent.
//
// Seq is monotonic per key for the emitting proxy process, so a scheduler
// never applies a delayed duplicate over a newer fact; EmittedAtUnixMs is the
// proxy's wall time at emission, for humans and drive logs — the scheduler's
// freshness verdict uses its own receipt stamp, never this one.
type QueueState struct {
	Engine   string `json:"engine"`
	Model    string `json:"model"` // capacity-row (native) name, ExactID spelling
	HostUUID string `json:"hostUuid"`
	// InFlightPair is this proxy's live per-pair dispatch ledger count, exact
	// at emit.
	InFlightPair int `json:"inFlightPair"`
	// Ceiling is the slot ceiling the node's fresh capacity record stated
	// (SlotsTotal); nil is no statement.
	Ceiling *int `json:"ceiling,omitempty"`
	// WaitEmaMs is the smoothed admission wait this proxy imposed on this
	// pair, in milliseconds; nil is no wait observed (or none recent).
	WaitEmaMs *float64 `json:"waitEmaMs,omitempty"`
	// Seq is monotonic per (engine, node, model) key per emitting proxy
	// process. A restarted proxy restarts at 1; the scheduler's own freshness
	// window bounds how long its predecessor's entries can delay it.
	Seq             uint64 `json:"seq"`
	EmittedAtUnixMs int64  `json:"emittedAtUnixMs"`
}
