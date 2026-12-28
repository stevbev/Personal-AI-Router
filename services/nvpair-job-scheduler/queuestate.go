// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"log/slog"
	"time"

	"nvpair-shared/schedulerwire"
)

// The queue-state store is the scheduler's memory of what the proxies state
// about their admission queues — per (engine, host, model): the live
// per-pair dispatch count, the stated slot ceiling, and the measured wait
// EMA. It exists because queue truth is proxy-local: five live drives proved
// it cannot be inferred from engine occupancy (the checkpoint-2 drive-5
// record), so the proxies ship it (ruling R2A-22).
//
// The store is DIAGNOSTIC-ONLY (ruling R2A-26): the estimator prices
// execution cost alone — the admission-wait term that briefly read this store
// (R2A-23) was retired after drive 6 proved the factor structurally cannot
// fire under admission control (0 of 36 priced rows; the plan doc's drive-6
// record) — and the admission policy (§6.9.1) owns queue cost. What remains
// is the measurement surface that produced that boundary proof and stays
// ops-visible: the freshness-gated accessor (diagnostic readers and tests
// only — no production pricing reader) and the scheduler:get-status surface.
// The intake remains store-only: it deliberately reports no change so it
// cannot even wake a recompute pass. Frame emission does not read it.
//
// What the pins in queuestate_test.go hold:
//
//   - Absent is not zero through every layer. A nil ceiling or wait EMA on
//     the wire stores no statement and surfaces as an absent key; a drained
//     pair's final zero InFlightPair stores and surfaces as a stated zero
//     until its window closes, and then reads absent.
//   - T2's tuple guard: a payload missing any piece of the key is rejected,
//     never stored under a partial key.
//   - Per-key Seq is monotonic while the entry is believed: an older or
//     duplicate statement never overwrites a newer fact. Past the window the
//     entry is absent to readers, so it stops vetoing too — otherwise an
//     invisible entry could freeze a restarted proxy's low sequences past any
//     documented window.
//   - Bounded by time, not trust: the same emit pass that sweeps
//     observations sweeps this store, on the same strict-> rule.

const (
	// queueStateFreshness is P-B11: how long a stored queue statement is
	// believed. The anchor is the producer's own cadence, not the
	// observations' — a live pair re-states every queueStateHeartbeat (5 s
	// in the proxy, P-B10), so the window must survive a lost heartbeat and
	// its relay jitter while a dead proxy's stated zero must expire fast
	// enough that "no opinion" beats a stale opinion at queue timescales.
	// Heartbeat + two missed beats: 5 s + 10 s = 15 s. The 10 s slack is the
	// scheduler's own capacityFreshness — the same dead-producer doctrine
	// ("a dead producer must cost an opinion, not freeze one") already
	// applied to the 2 s scanner streams, reused here unchanged. It is
	// strictly greater than the heartbeat, so a live pair can never flap
	// into the unknown between two statements.
	queueStateFreshness = 15 * time.Second
)

// queueStateKey identifies one proxy's statement stream for one triple. The
// full tuple is identity, exactly like obsKey: a missing term belongs to no
// key.
type queueStateKey struct {
	engine string
	host   string
	model  string
}

// queueStateEntry is one stored statement. The pointers are the statement
// shape: nil means the proxy stated nothing (never a zeroed opinion). seenAt
// is the scheduler's own receipt stamp and the only freshness anchor — the
// proxy's EmittedAtUnixMs rides for the drive logs and never enters a
// verdict, the engineCapacityForAt doctrine.
type queueStateEntry struct {
	inFlightPair int
	ceiling      *int
	waitEmaMs    *float64
	seq          uint64
	seenAt       time.Time

	emittedAtUnixMs int64
}

func (m *Manager) applyQueueState(params json.RawMessage) bool {
	var state schedulerwire.QueueState
	if err := json.Unmarshal(params, &state); err != nil {
		slog.Warn("invalid scheduler queue state", "err", err)
		return false
	}
	return m.applyQueueStateAt(state, time.Now())
}

// applyQueueStateAt stores one statement and reports whether it was applied
// (a rejected or stale payload says false and changes nothing). The intake
// remains store-only per ruling: nothing here moves a ranking-relevant value
// and it treats the verdict as final rather than as a recompute trigger —
// the store is diagnostic-only (R2A-26): no pricing reader exists, so a
// fresh statement moves no price and the intake never wakes a pass for one.
func (m *Manager) applyQueueStateAt(state schedulerwire.QueueState, seenAt time.Time) bool {
	// T2's guard, verbatim in force: a tuple missing any piece belongs to no
	// key, and folding it would attribute queue truth to a phantom host or
	// model the ranking cannot name.
	if state.Engine == "" || state.Model == "" || state.HostUUID == "" {
		return false
	}
	if state.InFlightPair < 0 {
		// A negative live count cannot be a measurement of anything; it is
		// corruption, and corruption does not become a zero opinion either.
		return false
	}
	entry := queueStateEntry{
		inFlightPair:    state.InFlightPair,
		seq:             state.Seq,
		seenAt:          seenAt,
		emittedAtUnixMs: state.EmittedAtUnixMs,
	}
	// A stated ceiling at or below zero is no statement: it is the unknown
	// the producer side already calls it (the proxy's freshSlotCeiling reads
	// a stated zero as "no bound"). Storing a zero here would publish
	// exactly the phantom bound the five-drive finding retired; the
	// normalization keeps the surface's stated-zero-versus-absent
	// distinction honest at the fact level.
	if state.Ceiling != nil && *state.Ceiling > 0 {
		ceiling := *state.Ceiling
		entry.ceiling = &ceiling
	}
	// A negative wait cannot exist; a stated zero wait is kept, because it
	// says "waits smoothed down to none", which absence cannot say.
	if state.WaitEmaMs != nil && *state.WaitEmaMs >= 0 {
		wait := *state.WaitEmaMs
		entry.waitEmaMs = &wait
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	key := queueStateKey{engine: state.Engine, host: state.HostUUID, model: state.Model}
	if stored, known := m.queueStates[key]; known {
		// Only a still-believed entry carries veto weight. Past the window
		// the entry is absent to every reader, and an absent entry that
		// could still reject Seq would freeze the key past the window that
		// just retired it — which a restarted proxy would pay in silence.
		if seenAt.Sub(stored.seenAt) <= queueStateFreshness && state.Seq <= stored.seq {
			return false
		}
	}
	m.queueStates[key] = entry
	return true
}

// queueStateAt returns the statement for one triple that is still fresh at
// now. Absent and stale are deliberately indistinguishable — never a zero
// read as an idle opinion — the observationEstimates rule at queue cadence.
// Diagnostic only (R2A-26): no production pricing reader exists — the
// estimator owns execution cost alone — and waitEmaMs rides along as the
// drive-engagement diagnostic and wall cross-check, never a pricing input.
func (m *Manager) queueStateAt(engine, host, model string, now time.Time) (queueStateEntry, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.freshQueueStateLocked(engine, host, model, now)
}

// freshQueueStateLocked is queueStateAt for a caller that already holds m.mu.
// R2A-26: no pricing caller exists — the status surface reads the store
// through queueStatesSurfaceLocked, and every other caller is a diagnostic
// reader or a test.
func (m *Manager) freshQueueStateLocked(engine, host, model string, now time.Time) (queueStateEntry, bool) {
	entry, ok := m.queueStates[queueStateKey{engine: engine, host: host, model: model}]
	if !ok || now.Sub(entry.seenAt) > queueStateFreshness {
		return queueStateEntry{}, false
	}
	return entry, true
}

// sweepQueueStatesAt drops queue statements whose window has closed, riding
// the same emit pass that sweeps observations (ruling P-B8's discipline):
// bounded by time, not by demand, and needing no pass of its own. Unlike the
// observation store there is no separate idle-TTL tier — a stale queue
// statement is already unreadable past the window, so keeping it would be
// memory with veto power, and the veto is retired with it.
func (m *Manager) sweepQueueStatesAt(now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for key, entry := range m.queueStates {
		if now.Sub(entry.seenAt) > queueStateFreshness {
			delete(m.queueStates, key)
		}
	}
}

// QueueStateSurface is the scheduler:get-status view of one stored statement
// — the drive-6 measurement surface beside the estimates. The pointers keep
// the distinction the drives were lost over: a present entry with
// inFlightPair 0 is a stated-empty queue, an absent map entry is no
// statement, and an absent ceiling/waitEmaMs key is no statement at the fact
// level. seenAt is this scheduler's receipt time; emittedAtUnixMs the
// proxy's wall time, for cross-checking the two clocks.
type QueueStateSurface struct {
	InFlightPair    int      `json:"inFlightPair"`
	Ceiling         *int     `json:"ceiling,omitempty"`
	WaitEmaMs       *float64 `json:"waitEmaMs,omitempty"`
	Seq             uint64   `json:"seq"`
	SeenAt          int64    `json:"seenAt"`
	EmittedAtUnixMs int64    `json:"emittedAtUnixMs"`
}

// queueStatesSurfaceLocked nests the still-fresh statements like the
// estimates section, engine → model → host, applying the same verdict: past
// the window a pair is absent, exactly like the capacity section treats a
// stale host. Caller holds m.mu.
func (m *Manager) queueStatesSurfaceLocked(now time.Time) map[string]map[string]map[string]QueueStateSurface {
	surface := make(map[string]map[string]map[string]QueueStateSurface)
	for key, entry := range m.queueStates {
		if now.Sub(entry.seenAt) > queueStateFreshness {
			continue
		}
		byModel := surface[key.engine]
		if byModel == nil {
			byModel = make(map[string]map[string]QueueStateSurface)
			surface[key.engine] = byModel
		}
		byHost := byModel[key.model]
		if byHost == nil {
			byHost = make(map[string]QueueStateSurface)
			byModel[key.model] = byHost
		}
		byHost[key.host] = QueueStateSurface{
			InFlightPair:    entry.inFlightPair,
			Ceiling:         entry.ceiling,
			WaitEmaMs:       entry.waitEmaMs,
			Seq:             entry.seq,
			SeenAt:          entry.seenAt.UnixMilli(),
			EmittedAtUnixMs: entry.emittedAtUnixMs,
		}
	}
	return surface
}
