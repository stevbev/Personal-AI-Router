// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Stage 1's readability instruments: the proxy's own routing decisions as a
// callable snapshot (routing/diagnostics) and as a coalesced debug line.
// Neither ranks, chooses, or fetches anything — they state what the routing
// path already decided, so a real-cluster run can tabulate placement from a
// log bundle or two RPCs.
package main

import (
	"cmp"
	"encoding/json"
	"log/slog"
	"slices"
	"sync"
	"time"

	"nvpair-shared/noderec"
)

// routingSnapshotInterval is how often the routing snapshot debug line may be
// emitted. The line is stage 1's primary read path — the desktop owns the
// live broker's stdio, so pipe-stdio calls only reach a standalone broker —
// and 30 s is dense enough to catch a busy cluster's placement shifts while
// staying sparse enough not to turn an audit log into a metrics store.
// Routing detail belongs below info regardless (see the spec's logging rule).
const routingSnapshotInterval = 30 * time.Second

// routingSnapshotReporter decides when the routing snapshot line is due. It
// is nodeactivity.Reporter's coalesced-interval shape, not a timer: the
// routing path asks on each resolve, and at most one line per interval gets
// through. A proxy with no traffic logs nothing, which is honest — there are
// no new decisions to read.
type routingSnapshotReporter struct {
	mu       sync.Mutex
	last     time.Time
	interval time.Duration
	// now reads the clock. Overridden in tests.
	now func() time.Time
}

func newRoutingSnapshotReporter(interval time.Duration) *routingSnapshotReporter {
	return &routingSnapshotReporter{interval: interval, now: time.Now}
}

// due reports whether the snapshot line should be emitted now, and records
// the emission when it says yes.
func (r *routingSnapshotReporter) due() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	now := r.now()
	if !r.last.IsZero() && now.Sub(r.last) < r.interval {
		return false
	}
	r.last = now
	return true
}

// routingDiagnosticsResult is the routing/diagnostics response: the proxy's
// own decisions as applied state. generation and appliedAt come from the
// snapshot the broker's cachePrioritySnapshot minted — the same counter the
// reservation epoch uses — never a private one. Fields that noderec does not
// state stay absent; nothing here re-encodes or fills a peer's record.
type routingDiagnosticsResult struct {
	Generation uint64                  `json:"generation"`
	AppliedAt  time.Time               `json:"appliedAt"`
	Engines    []engineRoutingSnapshot `json:"engines"`

	// ExternalLoad is §6.7's operator-visible aggregate: per "<engine>/<node>",
	// the external-load detector's last-swept verdict and figures (see
	// externalload.go). Aggregates only — the keying tuple and two numbers; no
	// model, no request identity, no content. Advisory: it feeds no dispatch
	// decision, and the dump is its only reader.
	ExternalLoad map[string]externalLoadRow `json:"externalLoad"`
}

// externalLoadRow is one "<engine>/<node>" cell of the externalLoad section:
// the two figures the detector measured and the verdict they earned. Both
// numbers are zero when their input was absent — the verdict is the honesty
// carrier for them, "unknown" meaning the figures are not backed by both
// inputs. The field set is the privacy pin's shape: anything else joining it
// fails TestExternalLoad_AggregatesNeverCarryRequestIdentity.
type externalLoadRow struct {
	DivergenceTtfbPct float64 `json:"divergenceTtfbPct"`
	InFlightGapMean   float64 `json:"inFlightGapMean"`
	Verdict           string  `json:"verdict"`
}

// engineRoutingSnapshot is one facade's view: the order it will dispatch in,
// the optimistic reservations against the current snapshot, the per-(engine,
// model) constrained orders applied for it, the per-key claims taken against
// those orders, the cooling stamps in effect, the capacity records its
// discovery copy holds, and the per-(node, model) observed-concurrency peaks.
// order, reservations, and cooling are process-wide state repeated per engine
// on purpose — that is how the proxy actually applies them, two facades
// competing for one GPU.
type engineRoutingSnapshot struct {
	Engine            string            `json:"engine"`
	Order             []string          `json:"order"`
	Reservations      []nodeCount       `json:"reservations"`
	ModelFrames       []modelFrameRow   `json:"modelFrames"`
	ModelReservations []nodeModelCount  `json:"modelReservations"`
	Cooling           []coolingStamp    `json:"cooling"`
	Capacity          []nodeCapacity    `json:"capacity,omitempty"`
	ObservedPeak      []observedPeakRow `json:"observedPeak"`
}

type nodeCount struct {
	NodeID string `json:"nodeId"`
	Count  int    `json:"count"`
}

// modelFrameRow is one applied (engine, model) constrained order: the frame
// the proxy will dispatch under for that key, with the generation and apply
// time the broker's delivery stamped on it. Pure reporting — the order it
// names is what reserveCandidate walks, nothing here re-decides it.
type modelFrameRow struct {
	Model      string    `json:"model"`
	Nodes      []string  `json:"nodes"`
	Generation uint64    `json:"generation"`
	AppliedAt  time.Time `json:"appliedAt"`
}

// nodeModelCount is one (node, key) cell of the per-key reservation ledger:
// the dispatches claimed against a node for one constrained order since that
// order's frame was applied.
type nodeModelCount struct {
	NodeID string `json:"nodeId"`
	Model  string `json:"model"`
	Count  int    `json:"count"`
}

type coolingStamp struct {
	NodeID    string `json:"nodeId"`
	UntilUnix int64  `json:"untilUnix"`
}

// nodeCapacity relays one node's capacity record for this engine unaltered.
// A node that states nothing gets no capacity field at all — absence is the
// claim, never a zero-filled stand-in.
type nodeCapacity struct {
	NodeID   string                  `json:"nodeId"`
	Capacity *noderec.EngineCapacity `json:"capacity,omitempty"`
}

// observedPeakRow is one (node, model) peak: the highest simultaneous
// in-flight count this proxy has itself sent, a measurement and not a
// ceiling.
type observedPeakRow struct {
	NodeID string `json:"nodeId"`
	Model  string `json:"model"`
	Peak   int    `json:"peak"`
}

// routingDiagnostics assembles the current state. It reads only the proxy's
// own locks and maps — no fetch, and it mutates nothing: unlike coolingSet,
// expired stamps are filtered out, not deleted. Lists are sorted so
// back-to-back dumps and log lines compare cleanly.
func (p *Proxy) routingDiagnostics(now time.Time) routingDiagnosticsResult {
	var result routingDiagnosticsResult
	peaksByEngine := make(map[string][]observedPeakRow)
	framesByEngine := make(map[string][]modelFrameRow)
	modelResByEngine := make(map[string][]nodeModelCount)

	p.priorityMu.RLock()
	result.Generation = p.appliedPriorityGeneration
	result.AppliedAt = p.appliedPriorityAt
	order := append([]string(nil), p.priority...)
	reservations := make([]nodeCount, 0, len(p.priorityReservations))
	for nodeID, count := range p.priorityReservations {
		reservations = append(reservations, nodeCount{NodeID: nodeID, Count: count})
	}
	slices.SortFunc(reservations, func(a, b nodeCount) int { return cmp.Compare(a.NodeID, b.NodeID) })
	for key, peak := range p.observedPeakPair {
		peaksByEngine[key.engine] = append(peaksByEngine[key.engine],
			observedPeakRow{NodeID: key.nodeID, Model: key.model, Peak: peak})
	}
	// The per-key layer, filtered to the engine it was applied for. A frame
	// for an engine this proxy does not host stays in the dump of the engine
	// it names — the ledger is keyed by the frame's own key, not by any
	// facade's view of it.
	for key, applied := range p.modelPriorities {
		framesByEngine[key.Engine] = append(framesByEngine[key.Engine], modelFrameRow{
			Model:      applied.frame.Model,
			Nodes:      applied.frame.Nodes,
			Generation: applied.frame.Generation,
			AppliedAt:  applied.appliedAt,
		})
	}
	for res, count := range p.modelReservations {
		modelResByEngine[res.key.Engine] = append(modelResByEngine[res.key.Engine],
			nodeModelCount{NodeID: res.nodeID, Model: res.key.Model, Count: count})
	}
	// §6.7's verdicts, copied out as the dump's only read of the store: the
	// sweep owns the numbers, this only renders them, keyed "<engine>/<node>".
	externalLoad := make(map[string]externalLoadRow, len(p.externalLoads))
	for key, entry := range p.externalLoads {
		externalLoad[key.engine+"/"+key.nodeID] = externalLoadRow{
			DivergenceTtfbPct: entry.divergencePct,
			InFlightGapMean:   entry.gapMean,
			Verdict:           entry.verdict,
		}
	}
	p.priorityMu.RUnlock()
	for _, rows := range peaksByEngine {
		slices.SortFunc(rows, func(a, b observedPeakRow) int {
			if c := cmp.Compare(a.NodeID, b.NodeID); c != 0 {
				return c
			}
			return cmp.Compare(a.Model, b.Model)
		})
	}
	for _, rows := range framesByEngine {
		slices.SortFunc(rows, func(a, b modelFrameRow) int { return cmp.Compare(a.Model, b.Model) })
	}
	for _, rows := range modelResByEngine {
		slices.SortFunc(rows, func(a, b nodeModelCount) int {
			if c := cmp.Compare(a.NodeID, b.NodeID); c != 0 {
				return c
			}
			return cmp.Compare(a.Model, b.Model)
		})
	}

	var cooling []coolingStamp
	p.coolMu.Lock()
	for nodeID, until := range p.coolUntil {
		if until.After(now) {
			cooling = append(cooling, coolingStamp{NodeID: nodeID, UntilUnix: until.Unix()})
		}
	}
	p.coolMu.Unlock()
	slices.SortFunc(cooling, func(a, b coolingStamp) int { return cmp.Compare(a.NodeID, b.NodeID) })

	result.Engines = make([]engineRoutingSnapshot, 0)
	for _, f := range p.enabledFacades() {
		var capacity []nodeCapacity
		for _, n := range f.discovery.Nodes() {
			capacity = append(capacity, nodeCapacity{NodeID: n.ID, Capacity: n.Capacity})
		}
		slices.SortFunc(capacity, func(a, b nodeCapacity) int { return cmp.Compare(a.NodeID, b.NodeID) })
		modelFrames := framesByEngine[f.profile.Name]
		if modelFrames == nil {
			modelFrames = []modelFrameRow{}
		}
		modelReservations := modelResByEngine[f.profile.Name]
		if modelReservations == nil {
			modelReservations = []nodeModelCount{}
		}
		result.Engines = append(result.Engines, engineRoutingSnapshot{
			Engine:            f.profile.Name,
			Order:             order,
			Reservations:      reservations,
			ModelFrames:       modelFrames,
			ModelReservations: modelReservations,
			Cooling:           cooling,
			Capacity:          capacity,
			ObservedPeak:      peaksByEngine[f.profile.Name],
		})
	}
	result.ExternalLoad = externalLoad
	return result
}

// logRoutingSnapshotIfDue emits at most one "proxy routing snapshot" debug
// line per routingSnapshotInterval; resolveCandidates drives it from the
// routing path. The line carries everything a log-bundle tabulation needs:
// generation, per-engine ordered node IDs, reservation counts, cooling node
// IDs, and the observed peaks. Node, engine and model names, counts, and
// timestamps are operational metadata — prompts, messages, and response
// bodies reach neither this line nor any field it reads, by construction:
// the state it dumps is keyed by them and never carries them.
func (p *Proxy) logRoutingSnapshotIfDue() {
	if !p.snapshot.due() {
		return
	}
	diag := p.routingDiagnostics(time.Now())
	// Capacity records ride the RPC, not the periodic line: the line stays
	// greppable across a run, and scheduler:get-status already answers the
	// same records with the scheduler's own freshness view.
	for i := range diag.Engines {
		diag.Engines[i].Capacity = nil
	}
	payload, err := json.Marshal(diag.Engines)
	if err != nil {
		slog.Warn("routing snapshot encoding failed", "err", err)
		return
	}
	slog.Debug("proxy routing snapshot",
		"generation", diag.Generation,
		"appliedAtUnix", diag.AppliedAt.Unix(),
		"engines", string(payload),
	)
}
