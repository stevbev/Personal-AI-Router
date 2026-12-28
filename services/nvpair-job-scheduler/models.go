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

// loadSeconds is the cold-load prior the C1 load term charges an owner whose
// capacity row states the model is downloaded but not loaded: the model has
// to be loaded into memory before it can serve, and block one measured that
// first-generation cold load at ≈35 s on the hub (sm_75 — the stage-3
// coverage/availability design cites the same measured rows). It is a prior,
// not a measurement: Task 7 gates it on the Class-B engine-state facts (the
// engine stating the model is loadable here), and the observed
// rate.load_seconds replaces it once the observation wire carries the
// measured figure — that wire does not exist yet, so the gated prior is the
// charge today.
const loadSeconds = 35.0

// defaultOutputEstimate is the P-B5 fallback output-token size the comparator
// prices a representative request at when the model has no fresh token prior
// to read — a guess of last resort, never a read as zero.
const defaultOutputEstimate = 256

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
		return m.rankModelOwnersLocked(engine, model, live, now), false, 0, freshOwners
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

// servingElsewhere reports whether the owner's engine states the C4 hazard:
// ON (Enabled stated true) and serving a different model (ServingModel
// stated and not this key's). Both statements must be present — a
// ServingModel without the ON statement is a mixed-version row the gates must
// not act on, and absent is never a statement (the rule the whole wire lives
// by). Routing to such an owner would evict whatever it serves: vLLM never
// self-evicts, and preparing a not-loaded model drains and replaces the
// loaded one (spec §6.5.2 C4).
func (o modelOwner) servingElsewhere(model string) bool {
	return o.record.Enabled != nil && *o.record.Enabled &&
		o.row.ServingModel != nil && *o.row.ServingModel != model
}

// servingElsewherePenaltyFactor is the C4 strict penalty's factor. Intent
// (spec §6.5.2 C4: "a strict penalty, not a discount"): the penalty must
// exceed any in-model term so the hard order ON-and-already-serving >
// cold-and-empty > ON-but-serving-something-else survives ranking rather than
// luck. An in-model owner's whole term is its own prediction — at most the
// key's slowest — plus its own C1 cold-load prior; five times the slowest
// term is more than the slowest itself, so no estimate or prior combination
// an in-model owner can carry outranks the elsewhere owner, and halving any
// term cannot save it either.
const servingElsewherePenaltyFactor = 5

// penaltyServingElsewhere is the C4 strict penalty charged to an owner whose
// engine states it is ON and serving a different model: the factor times
// slowest, the key's slowest estimated term — the largest predicted-plus-prior
// any owner of this key produced before any C4 penalty. Keying to the key's
// slowest term, not the owner's own estimate, is what makes the penalty
// strict: speed cannot rescue an engine serving another model.
func penaltyServingElsewhere(slowest float64) float64 {
	return servingElsewherePenaltyFactor * slowest
}

// coldLoadPenaltySeconds is the load term's C1/C3 shape on the facts the
// capacity row carries: 0 when the model is loaded; 0 when the engine states
// it is awaiting the model (C3: starting is unpenalized-unknown — never
// discounted, and never charged a cold-load prior for a load already in
// progress); 0 when the row states a served model other than this key's
// without the ON statement that would make it the C4 strict penalty (C1
// requires ServingModel ∈ {nil, model} — a stated elsewhere is a stated
// disqualification, and C4 requires both facts); 0 when the engine states it
// is OFF (the eligibility gate owns OFF engines; the prior must not rank one
// as a warm candidate); the loadSeconds prior when the row states the model
// is downloaded and not loaded; 0 otherwise.
//
// The Class-B gates fire only on stated facts: a row that states nothing
// about ON/awaiting/served-model keeps Task 6's behavior exactly — absent is
// no statement and never a disqualification (absent ≠ zero, end to end). An
// owner with no estimate at all is already ranked in the unknown band below
// every estimated owner, so its cost is carried there, not invented here.
//
// The C4 strict penalty is not charged here: it is keyed to the whole key's
// slowest estimated term (penaltyServingElsewhere) and applied by the
// ranking, which is where that context lives.
func coldLoadPenaltySeconds(o modelOwner, model string) float64 {
	if o.row.Loaded {
		return 0
	}
	if o.record.AwaitingModel != nil && *o.record.AwaitingModel {
		return 0 // C3: starting is unpenalized-unknown, never cheaply loadable
	}
	if o.row.ServingModel != nil && *o.row.ServingModel != model {
		return 0 // stated busy with another model; the ranking charges the strict penalty when the ON statement is present
	}
	if o.record.Enabled != nil && !*o.record.Enabled {
		return 0 // stated OFF: the eligibility gate owns it, the prior must not chase it
	}
	if o.row.Downloaded != nil && *o.row.Downloaded {
		return loadSeconds
	}
	return 0
}

// rankModelOwnersLocked orders the live list by §6.5's predicted seconds. The
// sort key is (knownBand, predictedSeconds + loadPenalty, freeSlots-desc,
// pressure, host):
//
//   - knownBand: every owner with a usable prediction precedes every owner
//     without one — unknown never wins a position, yet is never blackholed
//     (Review Focus 3). Within the unknown band predicted seconds is
//     undefined, so today's load term (pending + gpuPressure) leads and the
//     deterministic prior ranking survives there.
//   - predictedSeconds + loadPenalty: the estimated band's primary. The
//     request is priced with the model's observed token priors (P-B5) and the
//     C1–C4 load penalty — the cold-load prior for a downloadable-not-loaded
//     row, the C4 strict penalty for an engine stated ON and serving another
//     model — and the staleness curve is inside predictedSeconds.
//   - freeSlots-desc, pressure, host: the existing tie-break chain, kept for
//     both bands. An unstated free-slot count never wins a position — it
//     ranks after every owner stating one, mirroring the unknownGPUPressure
//     doctrine of neutral rather than idle.
//
// The retired pending + gpuPressure PRIMARY comparator survives here only as
// the unknown band's lead; its other home is the node-wide degenerate form
// (rankAt), per spec §6.5. Caller holds m.mu.
func (m *Manager) rankModelOwnersLocked(engine, model string, live []modelOwner, now time.Time) []string {
	pending := m.pendingByHostLocked()

	// P-B5's frame-time request size: the model's observed token EMAs price
	// the representative request, believed only while a sample for this
	// (engine, model) is fresh — the gate modelTokenPriorsLocked applies. Read
	// through the locked accessor because this caller holds m.mu (the
	// unlocking accessor would re-lock it); the EMAs are float64 and the
	// formula's inputs are ints, so they round to the nearest whole token.
	// With no fresh prior the request size is unknown: output falls back to
	// the global prior and no prompt term is invented (cache_est stays 0 this
	// block).
	promptEst, outputEst := 0, defaultOutputEstimate
	if prompt, output, folded := m.modelTokenPriorsLocked(engine, model, now); folded {
		promptEst = int(math.Round(prompt))
		outputEst = int(math.Round(output))
	}

	type scored struct {
		host      string
		known     bool    // predictedSeconds produced an estimate for this owner
		secs      float64 // predictedSeconds + loadPenalty (estimated band only)
		elsewhere bool    // the owner states the C4 hazard: ON, serving another model
		load      int     // pending + gpuPressure — the unknown band's lead
		pressure  int
		free      int // free slots; -1 when the owner states none
	}
	scores := make([]scored, 0, len(live))
	// slowest is the key's slowest pre-penalty term — the largest predicted-
	// plus-C1-prior any estimated owner of this key needs before it can serve,
	// never a C4 penalty (an elsewhere owner contributes its raw estimate).
	// The C4 strict penalty is keyed to it, and only the whole list reveals it.
	var slowest float64
	for _, o := range live {
		state, ok := m.telemetry[o.host]
		pressure := effectiveGPUPressure(state, ok, now)
		free := -1
		// R2A-16 reads free slots as a statement or not at all: unstated slots
		// are nil — no statement — never zero-slots-full, so the prediction's
		// admission wait can never fire on an owner that said nothing about
		// capacity. The tie-break's free keeps its -1 unstated sentinel.
		var freeSlots *int
		if o.record.SlotsTotal != nil && o.record.SlotsInUse != nil {
			stated := *o.record.SlotsTotal - *o.record.SlotsInUse
			free = stated
			freeSlots = &stated
		}
		// §6.5's expected_concurrency: the owner's current in-flight count for
		// the model. predictedSeconds prices the request joining that load (it
		// adds the new request's own +1); the proxy layers its reservations on
		// top at dispatch. Unstated reads as no known contention.
		//
		// R2A-10/R2A-20: expectedConcurrency is InFlightEngine alone — proxy
		// state never crosses the wire — and the admission wait rides this same
		// value. When the owner states free slots and this in-flight load
		// overflows them, the priced seconds come back as execution × the
		// expected-joiner wait factor — the mean FIFO wave wait over the I+1
		// competitors, bounded above by the old k·τ worst case — added on top
		// of the execution term, never folded into it. Unstated slots or no
		// overflow price exactly the execution.
		expectedConcurrency := 0
		if o.row.InFlightEngine != nil {
			expectedConcurrency = *o.row.InFlightEngine
		}
		secs, known := m.predictedSecondsLocked(engine, model, o.host, expectedConcurrency, freeSlots, promptEst, 0, outputEst, now)
		elsewhere := o.servingElsewhere(model)
		if known {
			if !elsewhere {
				secs += coldLoadPenaltySeconds(o, model)
			}
			slowest = max(slowest, secs)
		}
		scores = append(scores, scored{
			host:      o.host,
			known:     known,
			secs:      secs,
			elsewhere: elsewhere && known,
			load:      pending[o.host] + pressure,
			pressure:  pressure,
			free:      free,
		})
	}
	// The C4 strict penalty lands after the sweep: every in-model owner's term
	// is at most slowest, so the penalty puts an elsewhere owner behind all of
	// them by construction (servingElsewherePenaltyFactor's intent comment).
	if penalty := penaltyServingElsewhere(slowest); penalty > 0 {
		for i := range scores {
			if scores[i].elsewhere {
				scores[i].secs += penalty
			}
		}
	}
	slices.SortFunc(scores, func(a, b scored) int {
		if a.known != b.known {
			if a.known {
				return -1 // the estimated band precedes the unknown band
			}
			return 1
		}
		primary := cmp.Compare(a.load, b.load)
		if a.known {
			primary = cmp.Compare(a.secs, b.secs)
		}
		return cmp.Or(
			primary,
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
	// The queue-state store sweeps on the same pass and the same rule, with
	// its own shorter window (P-B11): the emit loop is the tick both stores
	// already rotate on (queuestate.go).
	m.sweepQueueStatesAt(now)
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
