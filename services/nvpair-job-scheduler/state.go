// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"log/slog"
	"time"

	"nvpair-shared/noderec"
)

// workload is the subset of the workload-manager Workload object (WM spec §6)
// the scheduler reads. Other fields are ignored. Model is the demanded model
// name — the key half of the per-(engine, model) constrained orders.
type workload struct {
	ID             string `json:"id"`
	Model          string `json:"model"`
	Engine         string `json:"engine"`
	RunID          string `json:"runId"`
	State          string `json:"state"`
	OriginatedFrom string `json:"originatedFrom"`
	ScheduledOn    string `json:"scheduledOn"`
}

// workloadParams is the envelope for workloads:upsert (a single workloadInfo).
type workloadParams struct {
	WorkloadInfo workload `json:"workloadInfo"`
}

// removeParams is the envelope for workloads:remove.
type removeParams struct {
	WorkloadID     string `json:"workloadId"`
	OriginatedFrom string `json:"originatedFrom"`
}

// availableNode mirrors the broker's discovery:* node shape. Ranking keys on
// the stable per-host UUID (hostUuid) so a node's identity — and the
// scheduledOn attribution matched against it — survives a PC rename.
// Every node the broker publishes carries a hostUuid (manual nodes learn theirs
// from node-info), so there is no id fallback.
type availableNode struct {
	ID       string `json:"id"`
	HostUUID string `json:"hostUuid"`
	// CapacityByEngine is the host's per-engine capacity as the scanner's
	// sweep last reported it, arriving on the discovery:nodes-changed feed the
	// scheduler already subscribes to (the broker's scheduling snapshot carries
	// it since Task 8). The scheduler stores it verbatim — an absent engine
	// key, a nil model list, and an empty one are three different wire states
	// and must stay three different states here — and reads nothing out of it
	// yet: nothing ranks on capacity this stage.
	CapacityByEngine map[string]noderec.EngineCapacity `json:"capacityByEngine,omitempty"`
}

// key is the node's operational identity: its hostUuid, matching the value
// proxies stamp as scheduledOn (see subscribedToNode).
func (n availableNode) key() string {
	return n.HostUUID
}

// wlKey uniquely identifies a workload across the cluster — the same global
// identity the broker's store and the workload-manager use. The bare
// (originatedFrom, id) isn't unique: each engine's request counter starts at 1
// and resets on a proxy restart, so two concurrent cross-engine jobs (and
// same-id jobs across restarts) would collide and drop one from the pending
// counts. engine + the proxy's per-process runId keep them distinct.
type wlKey struct {
	origin string
	engine string
	runID  string
	id     string
}

// applyNodesChanged replaces the node universe with the broker's latest
// discovery snapshot (a bare array of nodes). It reports whether the set
// changed, so callers can skip no-op recomputes.
//
// The changed verdict is a node-universe statement only, and it gates just the
// recompute — never the capacity store. Peers refresh their engine counters
// every ~2 s with the node set identical; storing only on a universe change
// would freeze those counters at the snapshot that introduced the host (the
// defect class R38 pins producer-side), while treating a counter refresh as a
// universe change would churn recomputes for a fact nothing ranks on.
//
// Capacity is one sweep's whole answer per host: the new map replaces the old
// wholesale (an engine the snapshot omits is gone, never merged), and the map
// swaps in the same m.mu section as the node set so the two can never
// disagree. A snapshot that carries no capacity map for a host stores nothing:
// "no opinion" and "opinion: no queryable engine" (an empty map) stay
// distinct. ObservedAtUnix is the peer's clock and is never consulted;
// freshness downstream runs against the receipt time stamped here, exactly as
// applyTelemetryAt normalizes age at receipt — a peer's clock is never the
// reference.
func (m *Manager) applyNodesChanged(params json.RawMessage) bool {
	var nodes []availableNode
	if err := json.Unmarshal(params, &nodes); err != nil {
		slog.Warn("bad discovery:nodes-changed payload", "err", err)
		return false
	}
	set := make(map[string]bool, len(nodes))
	capacity := make(map[string]map[string]noderec.EngineCapacity, len(nodes))
	capacityAt := make(map[string]time.Time, len(nodes))
	receivedAt := time.Now()
	for _, n := range nodes {
		k := n.key()
		if k == "" {
			continue
		}
		set[k] = true
		if n.CapacityByEngine != nil {
			capacity[k] = n.CapacityByEngine
			capacityAt[k] = receivedAt
		}
	}
	m.mu.Lock()
	changed := !sameNodeSet(m.nodes, set)
	m.nodes = set
	m.capacity = capacity
	m.capacityAt = capacityAt
	for hostUUID := range m.telemetry {
		if !set[hostUUID] {
			delete(m.telemetry, hostUUID)
		}
	}
	// Hysteresis state follows the same rule: a host that left the universe
	// takes its re-entry holds with it.
	for k := range m.freeSince {
		if !set[k.host] {
			delete(m.freeSince, k)
		}
	}
	m.mu.Unlock()
	slog.Debug("node universe updated", "count", len(set), "withCapacity", len(capacity))
	return changed
}

// applyUpsert records active work and removes terminal work. It reports whether
// the node-wide pending counts changed; queued->running on the same node is a
// catalog update but not a scheduling change.
func (m *Manager) applyUpsert(params json.RawMessage) bool {
	var p workloadParams
	if err := json.Unmarshal(params, &p); err != nil {
		slog.Warn("bad workloads:upsert payload", "err", err)
		return false
	}
	w := p.WorkloadInfo
	if w.ID == "" {
		return false
	}
	key := wlKey{origin: w.OriginatedFrom, engine: w.Engine, runID: w.RunID, id: w.ID}

	m.mu.Lock()
	defer m.mu.Unlock()

	previous, existed := m.catalog[key]
	previousNode := pendingNode(previous)
	if !isPending(w) {
		delete(m.catalog, key)
		return existed && previousNode != ""
	}

	m.catalog[key] = w
	return previousNode != w.ScheduledOn
}

// applyRemove drops a workload from the catalog. The removal wire carries only
// (workloadId, originatedFrom) — no engine/runId — so it drops every composite
// key matching that pair (mirroring the broker store's Remove). It reports
// whether any removed workload contributed to pending load.
func (m *Manager) applyRemove(params json.RawMessage) bool {
	var p removeParams
	if err := json.Unmarshal(params, &p); err != nil {
		slog.Warn("bad workloads:remove payload", "err", err)
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	changed := false
	for k := range m.catalog {
		if k.origin == p.OriginatedFrom && k.id == p.WorkloadID {
			if pendingNode(m.catalog[k]) != "" {
				changed = true
			}
			delete(m.catalog, k)
		}
	}
	return changed
}

func isPending(w workload) bool {
	return w.State == "queued" || w.State == "running"
}

func pendingNode(w workload) string {
	if !isPending(w) {
		return ""
	}
	return w.ScheduledOn
}

func sameNodeSet(a, b map[string]bool) bool {
	if len(a) != len(b) {
		return false
	}
	for id := range a {
		if !b[id] {
			return false
		}
	}
	return true
}
