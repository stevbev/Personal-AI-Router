// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"cmp"
	"context"
	"log/slog"
	"slices"
	"time"

	"nvpair-shared/engines"
	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// schedulerEngines is the set of engine-specific output contracts. Every engine
// receives the same node-wide ranking because their work shares node resources.
var schedulerEngines = engines.Names()

// NodeRank is the scheduler's internal rank record, shared with the broker
// and proxies on the wire. scheduler:get-status surfaces it as EmittedNode.
type NodeRank = schedulerwire.NodeRank

// schedulePriorityParams preserves the local name used by existing scheduler
// tests while the payload itself is now shared across processes.
type schedulePriorityParams = schedulerwire.EnginePriority

// EmittedNode is the scheduler:get-status view of one emitted rank. The wire
// NodeRank carries no position — the order is the contract — but the status
// RPC has always published each node's 0-based position, so status re-derives
// it from the emitted order instead of the wire type.
type EmittedNode struct {
	ID          string `json:"id"`
	Pending     int    `json:"pending"`
	GPUPressure int    `json:"gpuPressure"`
	Rank        int    `json:"rank"`
}

// EngineSchedule is the per-engine view surfaced by scheduler:get-status.
type EngineSchedule struct {
	Engine        string        `json:"engine"`
	Emitted       []EmittedNode `json:"emitted"`
	LastEmittedAt int64         `json:"lastEmittedAt"`
}

// engineState is the last rank snapshot emitted for an engine, kept so the
// scheduler emits only when its order, pending counts, or GPU pressure changes.
type engineState struct {
	ranks         []NodeRank
	lastEmittedAt int64
}

// scheduleLoop provides periodic reconciliation until ctx is cancelled. Workload
// and discovery events recompute directly; this loop also services forced ticks.
// It reads the mutable interval each iteration so scheduler:set-interval takes
// effect on the next periodic pass.
func (m *Manager) scheduleLoop(ctx context.Context) {
	for {
		m.mu.Lock()
		d := m.interval
		m.mu.Unlock()
		timer := time.NewTimer(d)
		select {
		case <-ctx.Done():
			timer.Stop()
			return
		case <-m.tickCh:
			timer.Stop()
			m.recomputeAll(true)
		case <-timer.C:
			m.recomputeAll(false)
		}
	}
}

func (m *Manager) recomputeAll(force bool) {
	m.recomputeMu.Lock()
	defer m.recomputeMu.Unlock()

	order, ranks := m.rank()
	for _, e := range schedulerEngines {
		m.emitIfChanged(e, order, ranks, force)
	}
	// The node-wide ranking keeps §6.5's degenerate form (rulings R42, R2A-3 —
	// estimates never feed it); the per-(engine, model) constrained orders,
	// which do rank on predictions, are emitted after it, for keys with demand
	// and enough fresh owners.
	m.emitModelPriorities(time.Now(), force)
}

// rank computes the workload and GPU-pressure node-wide order (spec §7.2).
func (m *Manager) rank() ([]string, []NodeRank) {
	return m.rankAt(time.Now())
}

// rankAt exists so freshness behavior can be tested without wall-clock sleeps.
// Pending includes queued+running workloads from every engine scheduledOn a
// discovered node. Nodes sort by pending+pressure, then pressure, then stable id.
//
// This sort key is spec §6.5's comparator at its degenerate form: the spec
// keeps node-wide ranking as "the same function with the model terms absent",
// and with no model key there is no predicted-seconds value to price — the
// comparator collapses to exactly this load term (pending + gpuPressure) and
// tie-break chain, which is why the key stays as it is. Ruling R2A-3 holds
// estimates out of node-wide ranking this block entirely; the NodeRank payload
// fields stay for the proxies' unchanged consumption. The model-key scope
// that ranks on predicted seconds is rankModelOwnersLocked.
func (m *Manager) rankAt(now time.Time) ([]string, []NodeRank) {
	m.mu.Lock()
	pending := m.pendingByHostLocked()
	ranks := make([]NodeRank, 0, len(m.nodes))
	for id := range m.nodes {
		state, ok := m.telemetry[id]
		ranks = append(ranks, NodeRank{
			ID:          id,
			Pending:     pending[id],
			GPUPressure: effectiveGPUPressure(state, ok, now),
		})
	}
	m.mu.Unlock()

	slices.SortFunc(ranks, func(a, b NodeRank) int {
		return cmp.Or(
			cmp.Compare(a.Pending+a.GPUPressure, b.Pending+b.GPUPressure),
			cmp.Compare(a.GPUPressure, b.GPUPressure),
			cmp.Compare(a.ID, b.ID),
		)
	})
	order := make([]string, len(ranks))
	for i := range ranks {
		order[i] = ranks[i].ID
	}
	return order, ranks
}

// emitIfChanged publishes a shared ranking through one engine output only when
// its order, pending counts, or pressure differ from the last emission (or when
// forced).
// The notify happens outside the state lock so a slow write never stalls
// ingestion.
func (m *Manager) emitIfChanged(engine string, order []string, ranks []NodeRank, force bool) {
	m.mu.Lock()
	prev := m.emitted[engine]
	changed := force || !slices.Equal(prev.ranks, ranks)
	m.mu.Unlock()

	if !changed {
		return
	}
	payload := schedulerwire.EnginePriority{Engine: engine, Nodes: order, Ranks: ranks}
	if err := m.codec.Notify("schedule:priority", payload); err != nil {
		slog.Warn("emit schedule:priority failed", "engine", engine, "err", err)
		return
	}
	m.mu.Lock()
	m.emitted[engine] = engineState{ranks: ranks, lastEmittedAt: time.Now().UnixMilli()}
	m.mu.Unlock()

	slog.Info("emitted priority", "engine", engine, "nodes", order)
}

// ObservationEstimate is the scheduler:get-status view of one (engine,
// host, model) observation fit — the Checkpoint 2 measurement surface: the
// stored per-bucket counts and the fit's verdict, so a live cluster can be
// checked against the rules without a debugger. A believed-but-unfit key is
// present with usable:false and no rates, because what the scheduler
// believes includes believing too little; stale keys are absent exactly like
// the capacity section's.
type ObservationEstimate struct {
	SamplesPerBucket []int   `json:"samplesPerBucket"`
	SoloRate         float64 `json:"soloRate"`
	Contention       float64 `json:"contention"`
	Usable           bool    `json:"usable"`
	LastSeen         int64   `json:"lastSeen"`
}

// status snapshots the scheduler state for scheduler:get-status.
func (m *Manager) status() statusResult {
	m.mu.Lock()
	defer m.mu.Unlock()
	engines := make(map[string]EngineSchedule, len(schedulerEngines))
	for _, e := range schedulerEngines {
		st := m.emitted[e]
		emitted := make([]EmittedNode, 0, len(st.ranks))
		for i, rank := range st.ranks {
			emitted = append(emitted, EmittedNode{
				ID:          rank.ID,
				Pending:     rank.Pending,
				GPUPressure: rank.GPUPressure,
				Rank:        i,
			})
		}
		engines[e] = EngineSchedule{Engine: e, Emitted: emitted, LastEmittedAt: st.lastEmittedAt}
	}
	// The capacity section mirrors how emitted is surfaced: it shows what the
	// scheduler currently believes, nothing else. Hosts whose sample is stale
	// are absent exactly like absent hosts (the freshCapacityAt rule, the same
	// verdict the accessor gives), and fresh records travel unaltered — nils
	// are not normalized into empties on the way out.
	now := time.Now()
	capacity := make(map[string]map[string]noderec.EngineCapacity, len(m.capacity))
	for hostUUID := range m.capacity {
		if fresh := m.freshCapacityAt(hostUUID, now); fresh != nil {
			capacity[hostUUID] = fresh
		}
	}
	// The estimates section — Checkpoint 2's measurement surface — nests like
	// the store's own key order, engine → model → host, and applies the same
	// freshness verdict the estimator's reads give: a key whose newest sample
	// aged past the window is absent, exactly like the capacity section
	// treats a stale host.
	estimates := make(map[string]map[string]map[string]ObservationEstimate)
	for key, stored := range m.observations {
		if now.Sub(stored.lastSeen) > observationFreshness {
			continue
		}
		fit := fitObservationEstimate(stored)
		byModel := estimates[key.engine]
		if byModel == nil {
			byModel = make(map[string]map[string]ObservationEstimate)
			estimates[key.engine] = byModel
		}
		byHost := byModel[key.model]
		if byHost == nil {
			byHost = make(map[string]ObservationEstimate)
			byModel[key.model] = byHost
		}
		byHost[key.host] = ObservationEstimate{
			SamplesPerBucket: slices.Clone(fit.bucketCounts[:]),
			SoloRate:         fit.soloRate,
			Contention:       fit.contention,
			Usable:           fit.usable,
			LastSeen:         fit.lastSeen.UnixMilli(),
		}
	}
	// The queueStates section — ruling R2A-22's measurement surface — nests
	// exactly like estimates and applies the same freshness verdict: a pair
	// whose newest statement aged past the window is absent, and a still-
	// fresh stated zero stays visible as a zero. Absent and stated-zero must
	// stay distinguishable here or a live drive cannot cite the difference.
	queueStates := m.queueStatesSurfaceLocked(now)
	return statusResult{
		IntervalMs:  m.interval.Milliseconds(),
		Engines:     engines,
		Capacity:    capacity,
		Estimates:   estimates,
		QueueStates: queueStates,
	}
}

// statusResult is the scheduler:get-status response shape.
type statusResult struct {
	IntervalMs  int64                                                `json:"interval_ms"`
	Engines     map[string]EngineSchedule                            `json:"engines"`
	Capacity    map[string]map[string]noderec.EngineCapacity         `json:"capacity"`
	Estimates   map[string]map[string]map[string]ObservationEstimate `json:"estimates"`
	QueueStates map[string]map[string]map[string]QueueStateSurface   `json:"queueStates"`
}
