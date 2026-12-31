// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GET /v1/capacity is PAIR's own availability endpoint: what the fleet can
// run right now, projected from state the proxy already holds — the capacity
// records the discovery relay delivered and this proxy's own dispatch
// ledgers. It fans out to nothing: no engine, no peer, no fetch, so a caller
// can poll it safely. Loopback-only comes from its placement, not a check:
// only handlePlain reaches handleHTTP, and handlePlain admits loopback
// alone. The cluster mTLS ingress does classify this path —
// handleClusterIngress consults the route table through
// serveLocalAvailableModels — but its local answering is role-gated to the
// OpenAI model list, and the ingress has no capacity branch, so a peer's
// GET /v1/capacity is forwarded verbatim to the loopback engine, which does
// not serve it. Anyone broadening serveLocalAvailableModels' role handling
// is changing what this process answers locally for a peer: do not add
// roleCapacityGET there.
//
// The document keeps the branch's absent≠zero rule end to end: pointers with
// omitempty carry "the engine stated nothing", and cluster.freeSlotsAtLeast
// is absent — never zero — when no owner states a number.
package main

import (
	"cmp"
	"encoding/json"
	"log/slog"
	"net/http"
	"slices"
	"strconv"
	"time"

	"nvpair-shared/engines"
	"nvpair-shared/noderec"
)

// The page-size bounds for the served cursor (ruling R68): a missing or
// non-positive limit gets the default, and no request can ask for more than
// the ceiling. Clamping, never an error: a poller that sends limit=0 gets a
// page, not a 400 to handle.
const (
	capacityDefaultLimit = 50
	capacityMaxLimit     = 200
)

// derivedDefaultFalsifierPeak is resolution 4.1's falsifier threshold: this
// proxy has itself run the pair two-deep at once, which the derived rung
// (slots derived from a vendor default of one) contradicts — so at that
// peak the projection withholds the derived figure. Reading the peak from
// this proxy's own ledger is the point: the contradiction is observed
// traffic, never a model of the engine's behavior. The demotion window is
// bounded by the ledger's idle reaping (an hour without pair traffic, and a
// restart resets the peaks), so a derived row re-appears after that quiet;
// the scheduler floor is unaffected either way.
const derivedDefaultFalsifierPeak = 2

// The provenance classes of a node row's slot figure (ruling R63). These
// strings are wire contract: Task 8's soak recorder keys on them, so a
// rename here is a contract change. "unknown" always pairs with absent slot
// fields — a node whose slots are unknown contributes only to
// unknownOwners, never to the cluster's at-least figure.
const (
	capacityProvenanceEngineStated     = "engine-stated"
	capacityProvenanceOperatorDeclared = "operator-declared"
	capacityProvenanceDerived          = "derived"
	capacityProvenanceUnknown          = "unknown"
)

// capacityDoc is one page of the availability document served by
// GET /v1/capacity. nextCursor is an exclusive resume token — the last model
// name on this page — and null when the walk is done. Models is always an
// array, empty included: an empty store answers a valid document.
type capacityDoc struct {
	Engine     string          `json:"engine"`
	ObservedAt time.Time       `json:"observedAt"`
	NextCursor *string         `json:"nextCursor"`
	Models     []capacityModel `json:"models"`
}

// capacityModel is one model as the fleet states it: the cluster rollup
// across every owner, then each owner's own node row. Name is the engine's
// normalized identifier — Ollama rows spelling one model "llama3" and
// "llama3:latest" share this entry — and it is the token the cursor pages
// over and the model filter matches.
type capacityModel struct {
	Name    string            `json:"model"`
	Cluster capacityCluster   `json:"cluster"`
	Nodes   []capacityNodeRow `json:"nodes"`
}

// capacityCluster rolls the owners up. freeSlotsAtLeast is the sum of the
// per-node free-slot figures and absent when no owner stated a number;
// staleOwners counts owners whose sample aged past capacityFreshness (they
// still count in owners, and their numbers still sum — staleness is a flag
// on a number, not a veto of it); unknownOwners counts owners that stated no
// free-slot number for this model, for any reason: no slots in the record,
// an unknown provenance class, or a projection-local demotion.
type capacityCluster struct {
	FreeSlotsAtLeast *int `json:"freeSlotsAtLeast,omitempty"`
	StaleOwners      int  `json:"staleOwners,omitempty"`
	UnknownOwners    int  `json:"unknownOwners"`
	Owners           int  `json:"owners"`
}

// capacityNodeRow is one owner's statement. The slot fields share one gate:
// they appear only when the provenance is a known class and a pool is
// stated — the record's engine-level pair, or, where the record states
// neither counter, the model row's own share (ruling R62's math over that
// pool) — together, never half. queueLength and contextPerSlot ride their
// sources verbatim and stay independent of that gate; sampleAgeMs and stale
// report the record's stamp unconditionally, because "how old is this
// opinion" is answerable even when the opinion is withheld. A stamp ahead of
// this proxy's clock (a skewed peer, a clock adjustment) reports age 0, not
// a negative duration: "brand new" is the floor of the truth "no older
// than", never a lie about the future.
type capacityNodeRow struct {
	NodeID          string `json:"nodeId"`
	SlotsFree       *int   `json:"slotsFree,omitempty"`
	SlotsTotal      *int   `json:"slotsTotal,omitempty"`
	QueueLength     *int   `json:"queueLength,omitempty"`
	SlotsProvenance string `json:"slotsProvenance"`
	ContextPerSlot  *int   `json:"contextPerSlot,omitempty"`
	SampleAgeMs     int64  `json:"sampleAgeMs"`
	Stale           bool   `json:"stale"`
}

// capacityProvenance names where a row's slot figure came from (ruling R63).
// The falsifier check is folded in for the one falsifiable class: a derived
// figure the proxy's own observed peak contradicts is reported unknown here,
// which is also what tells the projector to withhold the number. The ledger
// itself is never written — the scheduler keeps seeing the derived row as
// the conservative floor it is.
func capacityProvenance(engine string, row noderec.ModelEntry, peak int) string {
	switch engine {
	case engines.NameOllama:
		// Ollama's rows carry the slotsSource tag, so the class is read
		// from it; silence and anything unrecognized both mean unknown
		// (ruling R60 — consumers may not normalize silence into a class).
		switch row.SlotsSource {
		case noderec.SlotsSourceRunnerArgv:
			return capacityProvenanceEngineStated
		case noderec.SlotsSourceLaunchEnv:
			return capacityProvenanceOperatorDeclared
		case noderec.SlotsSourceDerivedDefault:
			if peak >= derivedDefaultFalsifierPeak {
				return capacityProvenanceUnknown
			}
			return capacityProvenanceDerived
		default:
			return capacityProvenanceUnknown
		}
	case engines.NameLlamaCPP:
		// llama.cpp slot figures are always argv-stated, so a row stating
		// slots needs no tag; a row stating none has no source to name.
		if row.SlotsShare == nil {
			return capacityProvenanceUnknown
		}
		return capacityProvenanceEngineStated
	case engines.NameLMStudio:
		// LM Studio's only slot source is the engine itself (ruling R64's
		// decode), so a stated figure needs no tag to be engine-stated.
		return capacityProvenanceEngineStated
	case engines.NameVLLM:
		// vLLM slots come from the operator's launch flags, not from the
		// engine measuring itself.
		return capacityProvenanceOperatorDeclared
	case engines.NameStrata:
		// Strata states capacity on /slots and /v1/status: the reader
		// stamps InFlightEngine exactly when one of them states usage —
		// a materialized (non-empty) pool or a stated activity.in_flight
		// count — so the stamp is the row's slot statement. A stated
		// zero is a fact and stamps; a counter the engine never states
		// does not. Conditional like llama.cpp's nil-share rule rather
		// than LM Studio's unconditional one, because a Strata row
		// legitimately exists for an evicted model or a pool that has
		// not materialized while the engine states no activity, and
		// calling those engine-stated would let downstream consumers
		// honor a capacity figure nobody stated.
		if row.InFlightEngine == nil {
			return capacityProvenanceUnknown
		}
		return capacityProvenanceEngineStated
	default:
		return capacityProvenanceUnknown
	}
}

// capacityPairKey identifies one (node, model) cell of the dispatch ledger
// after the engine's model naming has folded the request's spelling onto
// the row's.
type capacityPairKey struct {
	nodeID string
	model  string
}

// capacityPairLedger snapshots this facade's engine out of the dispatch
// ledgers, folded to the normalized model spelling the document keys on.
// One read of priorityMu per document, because the projector asks per row
// and the ledgers are shared with the routing path.
//
// The fold is load-bearing: notePairDispatchLocked counts under the model
// spelling the client asked for, so an exact-spelling lookup would miss this
// proxy's own Ollama traffic (dispatched as "qwen3", listed by the engine as
// "qwen3:latest") and over-report free slots — the one direction ruling
// R62's at-least figure must never go.
func (f *facade) capacityPairLedger() (inFlight, peak map[capacityPairKey]int) {
	p := f.host
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	inFlight = make(map[capacityPairKey]int)
	for pair, count := range p.pairInFlight {
		if pair.engine != f.profile.Name {
			continue
		}
		key := capacityPairKey{nodeID: pair.nodeID, model: f.profile.normalizeModel(pair.model)}
		inFlight[key] += count
	}
	peak = make(map[capacityPairKey]int)
	for pair, count := range p.observedPeakPair {
		if pair.engine != f.profile.Name {
			continue
		}
		key := capacityPairKey{nodeID: pair.nodeID, model: f.profile.normalizeModel(pair.model)}
		if count > peak[key] {
			peak[key] = count
		}
	}
	return inFlight, peak
}

// capacitySnapshotDoc projects the facade's stored state into one page of
// the availability document. Pure read: it touches only this facade's
// discovery overlay and the host's ledgers under their own lock, and mutates
// nothing. The cursor names the last model of the previous page and resumes
// strictly after it — normalized the way the filter is, so a hand-written
// short form names the row it means — and a cursor no model carries restarts
// from the top, because a page token is a convenience and a stale one must
// not be an error. The model filter matches the way the routing path matches
// — the engine's normalization is applied to both sides.
func (f *facade) capacitySnapshotDoc(now time.Time, limit int, cursor, model string) capacityDoc {
	if limit < 1 {
		limit = capacityDefaultLimit
	} else if limit > capacityMaxLimit {
		limit = capacityMaxLimit
	}
	wanted := f.profile.normalizeModel(model)
	// The walk pages over normalized names, so the cursor is normalized
	// through the same rule as the filter: a client that hand-writes the
	// short form of a model ("qwen3" for the page's "qwen3:latest")
	// resumes where that model sits instead of missing the raw lookup and
	// silently restarting from the top. A faithful client echoes the
	// served token, which normalizes to itself, and sees no difference.
	cursor = f.profile.normalizeModel(cursor)

	type owners struct {
		rows    []capacityNodeRow
		cluster capacityCluster
		freeSum int
		stated  bool
	}
	byModel := make(map[string]*owners)
	inFlight, peak := f.capacityPairLedger()

	for _, n := range f.discovery.Nodes() {
		rows := capacityRows(n)
		if rows == nil {
			// No record, a withheld record, or an inventory never read:
			// this node states nothing about any model.
			continue
		}
		record := n.Capacity
		age := now.Sub(time.Unix(record.ObservedAtUnix, 0))
		stale := age > capacityFreshness
		for _, row := range rows {
			name := f.profile.normalizeModel(row.Name)
			if name == "" {
				continue
			}
			if wanted != "" && name != wanted {
				continue
			}
			cell := capacityPairKey{nodeID: n.ID, model: name}
			nodeRow := capacityNodeRow{
				NodeID:          n.ID,
				QueueLength:     record.QueueLength,
				SlotsProvenance: capacityProvenance(f.profile.Name, row, peak[cell]),
				ContextPerSlot:  row.ContextPerSlot,
				SampleAgeMs:     max(0, age.Milliseconds()),
				Stale:           stale,
			}
			entry := byModel[name]
			if entry == nil {
				entry = &owners{}
				byModel[name] = entry
			}
			entry.cluster.Owners++
			if stale {
				entry.cluster.StaleOwners++
			}
			// R62's math, behind the shared gate: a known provenance and a
			// record stating the pool. A record stating NEITHER engine-level
			// counter may still state the model row's own share — Ollama's
			// ladder is such a record, since that reader deliberately states
			// no engine-level counters — and for that row the share IS the
			// pool: the at-least figure over it subtracts only this proxy's
			// dispatches, the same documented per-proxy asymmetry the whole
			// view carries. A record stating one engine-level counter without
			// the other is half a pool either way and stays withheld: the
			// ceiling-without-usage half has no number to compute, and the
			// usage-without-ceiling half (a llama.cpp engine whose resident
			// models disagree on pool size) states real usage the row-level
			// share knows nothing of — substituting the share would zero a
			// stated fact and OVER-report free, the one direction an at-least
			// figure may never go. Own in-flight is subtracted even though
			// the engine's counter may already include it — under-reporting
			// free is safe, and the floor keeps the double-count from going
			// negative.
			total, inUse, pool := record.SlotsTotal, record.SlotsInUse, record.SlotsTotal != nil && record.SlotsInUse != nil
			if !pool && record.SlotsTotal == nil && record.SlotsInUse == nil {
				total, inUse, pool = row.SlotsShare, nil, row.SlotsShare != nil
			}
			if nodeRow.SlotsProvenance != capacityProvenanceUnknown && pool {
				used := 0
				if inUse != nil {
					used = *inUse
				}
				free := *total - used - inFlight[cell]
				if free < 0 {
					free = 0
				}
				nodeRow.SlotsFree = &free
				nodeRow.SlotsTotal = total
				entry.freeSum += free
				entry.stated = true
			} else {
				entry.cluster.UnknownOwners++
			}
			entry.rows = append(entry.rows, nodeRow)
		}
	}

	names := make([]string, 0, len(byModel))
	for name := range byModel {
		names = append(names, name)
	}
	slices.Sort(names)

	start := 0
	if cursor != "" {
		// slices.Index finds the exact model the cursor names; a miss
		// leaves start at 0, which is the restart-from-top contract.
		if i := slices.Index(names, cursor); i >= 0 {
			start = i + 1
		}
	}
	end := min(start+limit, len(names))

	doc := capacityDoc{
		Engine:     f.profile.Name,
		ObservedAt: now,
		Models:     make([]capacityModel, 0, end-start),
	}
	for _, name := range names[start:end] {
		entry := byModel[name]
		slices.SortFunc(entry.rows, func(a, b capacityNodeRow) int {
			return cmp.Compare(a.NodeID, b.NodeID)
		})
		if entry.stated {
			sum := entry.freeSum
			entry.cluster.FreeSlotsAtLeast = &sum
		}
		doc.Models = append(doc.Models, capacityModel{
			Name:    name,
			Cluster: entry.cluster,
			Nodes:   entry.rows,
		})
	}
	if end < len(names) {
		last := doc.Models[len(doc.Models)-1].Name
		doc.NextCursor = &last
	}
	return doc
}

// serveCapacity answers GET /v1/capacity with one page of the projection.
// The query carries the filter and the walk: ?model= picks one model,
// ?limit= sizes the page (clamped, never rejected), ?cursor= resumes it.
// Only operational metadata is logged — engine, counts, cursor — never the
// document, which is the whole capacity state a caller is polling for.
func (f *facade) serveCapacity(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()
	limit, _ := strconv.Atoi(query.Get("limit"))
	cursor := query.Get("cursor")
	doc := f.capacitySnapshotDoc(time.Now(), limit, cursor, query.Get("model"))

	body, err := json.Marshal(doc)
	if err != nil {
		slog.Warn("capacity snapshot encoding failed", "engine", doc.Engine, "err", err)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"failed to encode capacity snapshot"}`))
		return
	}
	slog.Debug("served capacity snapshot",
		"engine", doc.Engine,
		"pageModels", len(doc.Models),
		"modelFilter", query.Get("model") != "",
		"cursor", cursor != "",
	)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(body)
}
