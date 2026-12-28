// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"log/slog"
	"sync"
	"time"

	"nvpair-shared/applog"
	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// capacityFreshness is how long a stored engine-capacity sample is believed —
// the same window as gpuTelemetryFreshness, because both are refreshed by the
// scanner's 2 s loop and 10 s is that code's judgment about how many missed
// polls to tolerate. A sample older than this reads as absent, never as a
// bound; a dead producer must cost us an opinion, not a frozen one.
const capacityFreshness = 10 * time.Second

// Version is stamped at build time via -ldflags "-X main.Version=...".
// See versions.json at the repo root for the source of truth.
var Version = "dev"

// intervalFloor is the smallest recompute cadence accepted; a shorter request
// is clamped up to this (spec §7.5).
const intervalFloor = 200 * time.Millisecond

// ReadyParams is the payload of the startup "ready" notification.
type ReadyParams struct {
	Version string `json:"version"`
}

// Manager owns the scheduler's in-memory state and the JSON-RPC read loop. It
// speaks only to its parent (the broker) over the codec: it consumes fanned
// discovery/workload notifications, and emits schedule:priority notifications.
// It never originates a request upward.
type Manager struct {
	codec  *Codec
	cancel context.CancelFunc

	// mu guards all in-memory state below: the recompute cadence, the node
	// universe (set of discovered ids), the workload catalog, GPU telemetry,
	// per-host engine capacity with its receipt stamps, the per-key
	// constrained-order hysteresis and emission state, the last-emitted
	// order per engine, the proxy observation store with its per-model
	// token priors, and the proxy queue-state store.
	mu         sync.Mutex
	interval   time.Duration
	nodes      map[string]bool
	catalog    map[wlKey]workload
	telemetry  map[string]gpuTelemetryState
	capacity   map[string]map[string]noderec.EngineCapacity
	capacityAt map[string]time.Time
	emitted    map[string]engineState
	// freeSince records, per (host, engine, model), when the host was last
	// observed busy — the moment its re-entry hold started. A host re-enters
	// the free list only once that stamp is older than freeRecheckWindow; the
	// entry is deleted when the hold expires, so a host never observed busy
	// has no entry and is never held.
	freeSince map[freeKey]time.Time
	// emittedModels is the last constrained order emitted per (engine, model)
	// key with its emission time, for dedupe and the demand window.
	emittedModels map[schedulerwire.ModelKey]modelFrame
	// observations accumulates proxy request-completion samples into
	// per-concurrency buckets per (engine, host, model), for the rate
	// estimator's reads. obsTokenPriors summarizes the token counts those
	// samples carried per (engine, model). Both are swept idle past
	// observationIdleTTL.
	observations   map[obsKey]obsBuckets
	obsTokenPriors map[schedulerwire.ModelKey]obsTokenPriors
	// queueStates stores each proxy's per-triple admission-queue statements
	// (in-flight count, stated ceiling, measured wait EMA) for the freshness
	// window, keyed by (engine, host, model) with a per-key monotonic Seq
	// (see queuestate.go, ruling R2A-22). The estimator's admission-wait term
	// reads it (R2A-23); the status surface and the accessor read it too. The
	// intake stays store-only: a statement prices the next recompute, it never
	// wakes one.
	queueStates map[queueStateKey]queueStateEntry

	// recomputeMu serializes event, timer, and forced recomputes through their
	// notifications. An older timer result therefore cannot be emitted after a
	// newer workload result.
	recomputeMu sync.Mutex

	// tickCh signals a forced recompute (scheduler:tick). Buffered so a tick
	// request never blocks on the loop.
	tickCh chan struct{}
}

// NewManager builds a scheduler manager with the given recompute cadence
// (clamped to the floor).
func NewManager(codec *Codec, interval time.Duration) *Manager {
	if interval < intervalFloor {
		interval = intervalFloor
	}
	return &Manager{
		codec:          codec,
		interval:       interval,
		nodes:          make(map[string]bool),
		catalog:        make(map[wlKey]workload),
		telemetry:      make(map[string]gpuTelemetryState),
		capacity:       make(map[string]map[string]noderec.EngineCapacity),
		capacityAt:     make(map[string]time.Time),
		emitted:        make(map[string]engineState),
		freeSince:      make(map[freeKey]time.Time),
		emittedModels:  make(map[schedulerwire.ModelKey]modelFrame),
		observations:   make(map[obsKey]obsBuckets),
		obsTokenPriors: make(map[schedulerwire.ModelKey]obsTokenPriors),
		queueStates:    make(map[queueStateKey]queueStateEntry),
		tickCh:         make(chan struct{}, 1),
	}
}

// engineCapacityFor returns the host's stored per-engine capacity records, or
// nil when the host is absent or its sample has aged past capacityFreshness.
// The two conditions are deliberately indistinguishable to callers: a stale
// sample must read as "no opinion", never as a bound.
//
// The returned map is the stored one. applyNodesChanged replaces each host's
// map wholesale on every snapshot and never mutates a stored map afterwards,
// so callers may read it without copying — but must not write to it.
func (m *Manager) engineCapacityFor(hostUUID string) map[string]noderec.EngineCapacity {
	return m.engineCapacityForAt(hostUUID, time.Now())
}

// engineCapacityForAt exists so freshness can be tested without wall-clock
// sleeps, like rankAt. Freshness compares against the scheduler's own receipt
// stamp — the peer's observedAtUnix never enters this decision.
func (m *Manager) engineCapacityForAt(hostUUID string, now time.Time) map[string]noderec.EngineCapacity {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.freshCapacityAt(hostUUID, now)
}

// freshCapacityAt answers the same question for a caller that already holds
// m.mu (status). Absent and stale both return nil.
func (m *Manager) freshCapacityAt(hostUUID string, now time.Time) map[string]noderec.EngineCapacity {
	receivedAt, ok := m.capacityAt[hostUUID]
	if !ok || now.Sub(receivedAt) > capacityFreshness {
		return nil
	}
	return m.capacity[hostUUID]
}

// Run emits the ready notification and drives the read loop until the parent
// closes the pipe (stdin EOF) or a shutdown is requested.
func (m *Manager) Run(ctx context.Context) error {
	ctx, cancel := context.WithCancel(ctx)
	m.cancel = cancel
	defer cancel()

	if err := m.codec.Notify("ready", ReadyParams{Version: Version}); err != nil {
		return fmt.Errorf("failed to send ready notification: %w", err)
	}

	go m.scheduleLoop(ctx)

	return m.readLoop(ctx)
}

func (m *Manager) readLoop(ctx context.Context) error {
	for {
		msg, err := m.codec.Read()
		if err != nil {
			if err == io.EOF || ctx.Err() != nil {
				return nil
			}
			log.Printf("JSON-RPC read error: %v", err)
			continue
		}
		m.handleMessage(msg)
		if ctx.Err() != nil {
			return nil
		}
	}
}

func (m *Manager) handleMessage(msg *Message) {
	if msg.Method == applog.SetLevelMethod {
		resolved, err := applog.HandleSetLevelParams(msg.Params)
		if msg.IsRequest() {
			if err != nil {
				m.codec.RespondError(msg.ID, -32602, err.Error())
				return
			}
			m.codec.Respond(msg.ID, map[string]string{"level": resolved})
		}
		if err != nil {
			slog.Warn("log/set-level rejected", "err", err)
		} else {
			slog.Info("log level changed", "level", resolved)
		}
		return
	}

	if !msg.IsRequest() {
		if msg.IsNotification() {
			changed := false
			switch msg.Method {
			case "discovery:nodes-changed":
				changed = m.applyNodesChanged(msg.Params)
			case "workloads:upsert":
				changed = m.applyUpsert(msg.Params)
			case "workloads:remove":
				changed = m.applyRemove(msg.Params)
			case schedulerwire.MethodTelemetry:
				changed = m.applyTelemetry(msg.Params)
			case schedulerwire.MethodObservation:
				changed = m.applyObservation(msg.Params)
			case schedulerwire.MethodQueueState:
				// Store-only intake: the verdict gates nothing and must
				// not even wake a recompute pass — the estimator now
				// READS the store (ruling R2A-23), so a fresh statement
				// prices the next scheduled recompute; waking one per
				// queue heartbeat would put ranking cadence on the
				// proxies' 5 s emit clock (queuestate.go, R2A-22).
				m.applyQueueState(msg.Params)
			default:
				slog.Debug("ignoring notification", "method", msg.Method)
			}
			if changed {
				m.recomputeAll(false)
			}
		}
		return
	}

	switch msg.Method {
	case "scheduler:get-status":
		if err := m.codec.Respond(msg.ID, m.status()); err != nil {
			log.Printf("failed to respond to scheduler:get-status: %v", err)
		}

	case "scheduler:get-interval":
		m.mu.Lock()
		d := m.interval
		m.mu.Unlock()
		if err := m.codec.Respond(msg.ID, map[string]int64{"interval_ms": d.Milliseconds()}); err != nil {
			log.Printf("failed to respond to scheduler:get-interval: %v", err)
		}

	case "scheduler:set-interval":
		var p struct {
			IntervalMs int64 `json:"interval_ms"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil || p.IntervalMs <= 0 {
			m.codec.RespondError(msg.ID, -32602, "invalid params: expected {\"interval_ms\": <positive int>}")
			return
		}
		d := max(time.Duration(p.IntervalMs)*time.Millisecond, intervalFloor)
		m.mu.Lock()
		m.interval = d
		m.mu.Unlock()
		slog.Info("interval changed", "interval_ms", d.Milliseconds())
		if err := m.codec.Respond(msg.ID, map[string]int64{"interval_ms": d.Milliseconds()}); err != nil {
			log.Printf("failed to respond to scheduler:set-interval: %v", err)
		}

	case "scheduler:tick":
		select {
		case m.tickCh <- struct{}{}:
		default:
		}
		if err := m.codec.Respond(msg.ID, map[string]bool{"ticked": true}); err != nil {
			log.Printf("failed to respond to scheduler:tick: %v", err)
		}

	case "shutdown":
		if err := m.codec.Respond(msg.ID, nil); err != nil {
			log.Printf("failed to respond to shutdown: %v", err)
		}
		log.Println("shutdown requested via JSON-RPC")
		m.cancel()
	default:
		if err := m.codec.RespondError(msg.ID, -32601, fmt.Sprintf("method not found: %s", msg.Method)); err != nil {
			log.Printf("failed to send error response: %v", err)
		}
	}
}
