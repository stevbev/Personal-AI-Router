// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"cmp"
	"log/slog"
	"math"
	"slices"
	"strings"
	"time"

	"nvpair-shared/engines"
	"nvpair-shared/models"
	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// freeRecheckWindow is how long a host observed busy stays out of the free
// list: it re-enters only after a full window has passed since that busy
// observation (ruling R44 — equal to capacityFreshness). This is the spec
// §6.5.1 anti-oscillation rule: a node must be reported free for one full
// observation interval before it becomes eligible again.
const freeRecheckWindow = 10 * time.Second

// freeSinceIdleTTL bounds the re-entry holds' memory for rows the capacity
// snapshots no longer carry (ruling P-B8): a hold whose (host, engine, model)
// row vanished is never evaluated again — modelDecisionLocked only reaches
// rows the current snapshots name — so only an idle sweep can free it. One
// hour of silence is the drop; the sweep rides the emit pass, bounded by
// time the way the observation store's sweep is.
const freeSinceIdleTTL = time.Hour

// demandWindow is how long a key keeps being evaluated after its last pending
// sighting: a key with no pending workload still emits while its last emission
// is within this window (ruling R44).
const demandWindow = 60 * time.Second

// minModelOrderOwners is the emission gate: a key emits a constrained frame
// only with at least this many fresh owners, so a single-owner model keeps
// stage-1 behavior and one machine can never be reported saturated by
// counting its own twins twice.
const minModelOrderOwners = 2

// defaultServiceTimeByEngine is the service time per engine for the saturated
// frame's Retry-After hint (ruling R44), until stage 3's observed estimates
// exist. Strata is declared per R44 ahead of the engine joining the shared
// engines table; today it has no capacity surface at all.
var defaultServiceTimeByEngine = map[string]time.Duration{
	engines.NameLlamaCPP: 10 * time.Second,
	engines.NameOllama:   20 * time.Second,
	engines.NameLMStudio: 15 * time.Second,
	engines.NameVLLM:     15 * time.Second,
	"strata":             30 * time.Second,
}

// defaultServiceTime is the service time for an engine the table does not name.
const defaultServiceTime = 30 * time.Second

// freeKey identifies one host's hysteresis state for one (engine, model) key.
type freeKey struct {
	host   string
	engine string
	model  string
}

// modelFrame is the last constrained order emitted for one (engine, model)
// key, with its emission time: SameFrame dedupes re-emission, and at drives
// the demand window.
type modelFrame struct {
	frame schedulerwire.ModelPriority
	at    time.Time
}

// modelOwner is one host's stated position on one (engine, model) key: the
// host's record for the engine, whether that record is fresh, and the model's
// row inside it.
type modelOwner struct {
	host   string
	record noderec.EngineCapacity
	row    noderec.ModelEntry
	fresh  bool
}

// knownBusy reports whether the owner states a ceiling and is at it: a fresh
// record with both counters stated and usage at or above the ceiling.
// Anything else — an unstated counter, a stale sample — is unknown, and
// unknown never constrains and never counts toward saturation.
func (o modelOwner) knownBusy() bool {
	return o.fresh &&
		o.record.SlotsTotal != nil &&
		o.record.SlotsInUse != nil &&
		*o.record.SlotsInUse >= *o.record.SlotsTotal
}

// modelOrderAt decides the constrained order for one (engine, model) key at
// time now. knownSaturated=true only when every owner's record is fresh and
// states a ceiling with usage at it; an unknown ceiling, an absent record, or
// a stale sample forces knownSaturated=false.
func (m *Manager) modelOrderAt(engine, model string, now time.Time) (order []string, knownSaturated bool, retryAfterSeconds int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	order, knownSaturated, retryAfterSeconds, _ = m.modelDecisionLocked(engine, model, now)
	return
}

// modelDecisionLocked decides the constrained order for one (engine, model)
// key at now and reports how many owners have a fresh record — the emission
// gate's ≥ minModelOrderOwners test. Caller holds m.mu.
func (m *Manager) modelDecisionLocked(engine, model string, now time.Time) (order []string, knownSaturated bool, retryAfterSeconds, freshOwners int) {
	owners := m.collectModelOwnersLocked(engine, model, now)
	if len(owners) == 0 {
		return nil, false, 0, 0
	}

	var live []modelOwner
	saturated := true
	for _, o := range owners {
		if o.fresh {
			freshOwners++
		}
		key := freeKey{host: o.host, engine: engine, model: model}
		if o.knownBusy() {
			// The hold starts here: a host observed busy stays out of the
			// free list for one window even once its samples say free.
			m.freeSince[key] = now
			continue
		}
		// Free or unknown ceiling: eligible unless the hold is still active.
		saturated = false
		if held, ok := m.freeSince[key]; ok {
			if now.Sub(held) <= freeRecheckWindow {
				continue
			}
			delete(m.freeSince, key) // the hold expired; the host re-enters
		}
		live = append(live, o)
	}

	if !saturated {
		if len(live) == 0 {
			// Every free-eligible owner is held out by hysteresis. Never
			// publish an empty constrained order — a frame with no nodes
			// would tell the proxies zero candidates, which absence is not
			// (Review Focus 1); the last emitted frame stands until a host
			// re-enters or the verdict turns saturated.
			return nil, false, 0, freshOwners
		}
		return m.rankModelOwnersLocked(live, now), false, 0, freshOwners
	}

	// Never-empty: every owner is known-saturated, so the frame lists all of
	// them ordered by earliest expected slot release, with the queue-derived
	// retry hint.
	return orderSaturatedOwnersLocked(owners), true, retryAfterFor(engine, owners), freshOwners
}

// sweepFreeSinceAt drops re-entry holds orphaned past freeSinceIdleTTL
// (ruling P-B8), riding the same emit pass as the observation sweep: an
// entry is orphaned when the host's current capacity snapshot no longer names
// its model under the engine — the row is gone, or the host stopped reporting
// capacity entirely. A host that left the universe never reaches here:
// applyNodesChanged takes its holds with it, atomically with the universe
// swap. A hold whose row is still collected — however old — is left to
// modelDecisionLocked's expiry: the sweep frees only what no other pass can.
func (m *Manager) sweepFreeSinceAt(now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for key, held := range m.freeSince {
		if now.Sub(held) <= freeSinceIdleTTL {
			continue
		}
		if m.rowStillCollectedLocked(key) {
			continue
		}
		delete(m.freeSince, key)
	}
}

// rowStillCollectedLocked reports whether the host's current capacity
// snapshot still names the key's model under the engine — the ownership test
// collectModelOwnersLocked applies, inverted. Caller holds m.mu.
func (m *Manager) rowStillCollectedLocked(key freeKey) bool {
	record, ok := m.capacity[key.host][key.engine]
	if !ok {
		return false
	}
	_, ok = modelRowFor(record.Models, key.engine, key.model)
	return ok
}

// collectModelOwnersLocked returns every host that states it serves model on
// engine: a capacity record for the engine whose Models list names the model
// under the engine's naming convention — the comparison the proxy's
// nodeAdvertisesModel makes. Ownership does not decay with the record's age
// (a configuration fact, like the proxy's owner gate holds); freshness is
// per-owner data here, not a filter, because a stale sample must read as an
// unknown ceiling, never as an absent owner.
func (m *Manager) collectModelOwnersLocked(engine, model string, now time.Time) []modelOwner {
	var owners []modelOwner
	for host := range m.nodes {
		record, ok := m.capacity[host][engine]
		if !ok {
			continue
		}
		row, ok := modelRowFor(record.Models, engine, model)
		if !ok {
			continue
		}
		owners = append(owners, modelOwner{
			host:   host,
			record: record,
			row:    row,
			fresh:  m.freshCapacityAt(host, now) != nil,
		})
	}
	return owners
}

// modelRowFor returns the capacity row naming model under the engine's naming
// convention. An empty requested model never matches — the same guard the
// proxy's owner gate makes.
func modelRowFor(rows []noderec.ModelEntry, engine, model string) (noderec.ModelEntry, bool) {
	for _, row := range rows {
		if models.SameModelName(engine, row.Name, model) {
			return row, true
		}
	}
	return noderec.ModelEntry{}, false
}

// pendingByHostLocked counts pending workloads per host exactly as the
// node-wide ranking does — engine-agnostic load on the host, with unplaced
// work counting toward no node. Ruling R42 reuses this as the model-keyed
// lists' load term; rankAt is the other caller. Caller holds m.mu.
func (m *Manager) pendingByHostLocked() map[string]int {
	pending := make(map[string]int, len(m.nodes))
	for id := range m.nodes {
		pending[id] = 0
	}
	for _, w := range m.catalog {
		if !isPending(w) {
			continue
		}
		if w.ScheduledOn == "" {
			continue // unplaced work counts toward no node
		}
		if _, ok := m.nodes[w.ScheduledOn]; ok {
			pending[w.ScheduledOn]++
		}
	}
	return pending
}

// rankModelOwnersLocked orders the live list by ruling R42: today's node-wide
// load term (pending + gpuPressure) primary, then free slots descending, then
// gpuPressure, then stable host UUID. An unstated free-slot count never wins
// a position — it ranks after every owner stating one, mirroring the
// unknownGPUPressure doctrine of neutral rather than idle.
func (m *Manager) rankModelOwnersLocked(live []modelOwner, now time.Time) []string {
	pending := m.pendingByHostLocked()
	type scored struct {
		host     string
		load     int // pending + gpuPressure — today's node-wide load term
		pressure int
		free     int // free slots; -1 when the owner states none
	}
	scores := make([]scored, 0, len(live))
	for _, o := range live {
		state, ok := m.telemetry[o.host]
		pressure := effectiveGPUPressure(state, ok, now)
		free := -1
		if o.record.SlotsTotal != nil && o.record.SlotsInUse != nil {
			free = *o.record.SlotsTotal - *o.record.SlotsInUse
		}
		scores = append(scores, scored{
			host:     o.host,
			load:     pending[o.host] + pressure,
			pressure: pressure,
			free:     free,
		})
	}
	slices.SortFunc(scores, func(a, b scored) int {
		return cmp.Or(
			cmp.Compare(a.load, b.load),
			cmp.Compare(b.free, a.free),
			cmp.Compare(a.pressure, b.pressure),
			cmp.Compare(a.host, b.host),
		)
	})
	order := make([]string, len(scores))
	for i := range scores {
		order[i] = scores[i].host
	}
	return order
}

// orderSaturatedOwnersLocked orders the never-empty list by earliest expected
// slot release: queue length ascending, then the model row's in-flight count,
// then host UUID. An unstated counter ranks last — unknown never wins.
func orderSaturatedOwnersLocked(owners []modelOwner) []string {
	sorted := slices.Clone(owners)
	slices.SortFunc(sorted, func(a, b modelOwner) int {
		return cmp.Or(
			compareReported(a.record.QueueLength, b.record.QueueLength),
			compareReported(a.row.InFlightEngine, b.row.InFlightEngine),
			strings.Compare(a.host, b.host),
		)
	})
	order := make([]string, len(sorted))
	for i := range sorted {
		order[i] = sorted[i].host
	}
	return order
}

// compareReported orders two stated counters ascending, keeping "not reported"
// (nil) after every stated value.
func compareReported(a, b *int) int {
	switch {
	case a == nil && b == nil:
		return 0
	case a == nil:
		return 1
	case b == nil:
		return -1
	default:
		return cmp.Compare(*a, *b)
	}
}

// retryAfterFor computes the saturated frame's Retry-After hint: the fresh
// owners' queue depths — an unstated or stale depth counting as 0 — times the
// engine's default service time, in whole seconds, floored at 1.
func retryAfterFor(engine string, owners []modelOwner) int {
	queue := 0
	for _, o := range owners {
		if o.fresh && o.record.QueueLength != nil {
			queue += *o.record.QueueLength
		}
	}
	service := defaultServiceTimeByEngine[engine]
	if service == 0 {
		service = defaultServiceTime
	}
	return max(1, int(math.Ceil(float64(queue)*service.Seconds())))
}

// emitModelPriorities emits the per-(engine, model) constrained orders after
// the node-wide loop has run. A key emits when it has demand — a pending
// catalog workload for it now, or an emission within demandWindow — and at
// least minModelOrderOwners fresh owners, and only when its frame differs
// from the last emitted one (or the tick is forced). The notify happens
// outside the state lock so a slow write never stalls ingestion, mirroring
// emitIfChanged.
func (m *Manager) emitModelPriorities(now time.Time, force bool) {
	// The observation store's idle sweep (ruling P-B8) rides this pass
	// alongside the liveDemandKeysAt prune below: bounded by time, not by
	// demand, and needing no pass of its own.
	m.sweepObservationsAt(now)
	// The re-entry holds' orphan sweep (ruling P-B8) rides the same pass: a
	// hold whose row left the capacity snapshots is never evaluated again,
	// so only this sweep can free it.
	m.sweepFreeSinceAt(now)

	for _, key := range m.liveDemandKeysAt(now) {
		m.mu.Lock()
		order, saturated, retryAfterSeconds, freshOwners := m.modelDecisionLocked(key.Engine, key.Model, now)
		prev, emittedBefore := m.emittedModels[key]
		m.mu.Unlock()

		if freshOwners < minModelOrderOwners || len(order) == 0 {
			continue
		}
		frame := schedulerwire.ModelPriority{
			Engine:            key.Engine,
			Model:             key.Model,
			Nodes:             order,
			Saturated:         saturated,
			RetryAfterSeconds: retryAfterSeconds,
		}
		if !force && emittedBefore && prev.frame.SameFrame(frame) {
			continue
		}
		if err := m.codec.Notify(schedulerwire.MethodModelPriority, frame); err != nil {
			slog.Warn("emit schedule:model-priority failed", "engine", key.Engine, "model", key.Model, "err", err)
			continue
		}
		m.mu.Lock()
		m.emittedModels[key] = modelFrame{frame: frame, at: now}
		m.mu.Unlock()

		slog.Info("emitted model priority", "engine", key.Engine, "model", key.Model, "nodes", order, "saturated", saturated)
	}
}

// liveDemandKeysAt returns the (engine, model) keys with demand at now, in a
// deterministic order: a pending catalog workload for the key, or an emission
// within demandWindow. Window entries that aged out without pending work are
// pruned here, which keeps the map bounded.
func (m *Manager) liveDemandKeysAt(now time.Time) []schedulerwire.ModelKey {
	m.mu.Lock()
	defer m.mu.Unlock()

	pending := make(map[schedulerwire.ModelKey]bool)
	for _, w := range m.catalog {
		if !isPending(w) || w.Engine == "" || w.Model == "" {
			continue
		}
		pending[schedulerwire.ModelKey{Engine: w.Engine, Model: w.Model}] = true
	}

	keys := make([]schedulerwire.ModelKey, 0, len(pending))
	for key := range pending {
		keys = append(keys, key)
	}
	for key, f := range m.emittedModels {
		if pending[key] {
			continue
		}
		if now.Sub(f.at) > demandWindow {
			delete(m.emittedModels, key)
			continue
		}
		keys = append(keys, key)
	}
	slices.SortFunc(keys, func(a, b schedulerwire.ModelKey) int {
		return cmp.Or(cmp.Compare(a.Engine, b.Engine), cmp.Compare(a.Model, b.Model))
	})
	return keys
}
