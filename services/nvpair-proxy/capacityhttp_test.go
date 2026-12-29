// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// capacityNode returns a discovery entry whose engine record is the given one.
// A manual entry is the vehicle because it is the only non-pinned discovery
// shape these projector tests need; the record rides on it unaltered, the way
// the relay projection lands one for a peer whose capacity was reported.
func capacityNode(id string, record *noderec.EngineCapacity) Node {
	n := prNode(id)
	n.Capacity = record
	return n
}

// capacityFixture builds a proxy and its sole facade over the given discovery
// nodes, in the construction style of the reservation tests. No candidate
// resolution runs against these nodes: the projector reads stored records
// only.
func capacityFixture(t *testing.T, nodes ...Node) (*Proxy, *facade) {
	t.Helper()
	disc := NewDiscovery()
	for _, n := range nodes {
		disc.AddManual(n)
	}
	p := testProxy(anyProfile(t), disc, 11435)
	return p, p.soleFacade()
}

// seedPairPeak plants an observed-concurrency peak the way real dispatch
// bursts would have left it, so the falsifier tests can start from the ledger
// state without driving requests through the routing path. It mirrors
// seedPairDispatch in flight_test.go.
func seedPairPeak(p *Proxy, engine, nodeID, model string, peak int) {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.observedPeakPair == nil {
		p.observedPeakPair = make(map[dispatchPair]int)
	}
	p.observedPeakPair[dispatchPair{engine: engine, nodeID: nodeID, model: model}] = peak
}

func TestCapacitySnapshotDoc_OmitsUnknownOwnersFromFreeSlotsSum(t *testing.T) {
	now := time.Now()
	known := capacityNode("known-owner", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(3), SlotsInUse: capacityInt(1), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{{
			Name: "qwen3:latest", SlotsShare: capacityInt(4), SlotsSource: noderec.SlotsSourceRunnerArgv,
		}},
	})
	// The record states no slot ceiling at all. A good provenance tag does
	// not change that: there is no number to add, and a zero would turn an
	// absent fact into a false constraint on the fleet total.
	silent := capacityNode("silent-owner", &noderec.EngineCapacity{
		SlotsTotal: nil, SlotsInUse: capacityInt(1), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{{
			Name: "qwen3:latest", SlotsSource: noderec.SlotsSourceRunnerArgv,
		}},
	})
	_, f := capacityFixture(t, known, silent)

	doc := f.capacitySnapshotDoc(now, 50, "", "")
	require.Len(t, doc.Models, 1)
	model := doc.Models[0]
	require.Equal(t, "qwen3:latest", model.Name)
	require.Len(t, model.Nodes, 2)
	assert.Equal(t, 2, model.Cluster.Owners, "both owners are counted even though one states no number")
	assert.Equal(t, 1, model.Cluster.UnknownOwners)
	require.NotNil(t, model.Cluster.FreeSlotsAtLeast)
	assert.Equal(t, 2, *model.Cluster.FreeSlotsAtLeast, "only the owner that states slots contributes to the at-least figure")
	assert.Zero(t, model.Cluster.StaleOwners)

	require.NotNil(t, model.Nodes[0].SlotsFree)
	assert.Equal(t, 2, *model.Nodes[0].SlotsFree)
	assert.GreaterOrEqual(t, model.Nodes[0].SampleAgeMs, int64(0))
	assert.Less(t, model.Nodes[0].SampleAgeMs, int64(2000), "a record stamped now reads as a fresh sample age")
	assert.False(t, model.Nodes[0].Stale)
	assert.Nil(t, model.Nodes[1].SlotsFree, "the silent owner shows no free-slot number")
	assert.Nil(t, model.Nodes[1].SlotsTotal, "and no total either — absence is its claim")
}

func TestCapacitySnapshotDoc_FreeSlotsSubtractEngineUseAndOwnDispatches(t *testing.T) {
	now := time.Now()
	node := capacityNode("workstation", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(4), SlotsInUse: capacityInt(1), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{{
			Name: "qwen3:latest", SlotsShare: capacityInt(4), SlotsSource: noderec.SlotsSourceRunnerArgv,
		}},
	})

	t.Run("total minus engine in-use minus own in-flight", func(t *testing.T) {
		p, f := capacityFixture(t, node)
		seedPairDispatch(p, "ollama", "workstation", "qwen3:latest", 2)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		require.Len(t, doc.Models, 1)
		require.Len(t, doc.Models[0].Nodes, 1)
		require.NotNil(t, doc.Models[0].Nodes[0].SlotsFree)
		assert.Equal(t, 1, *doc.Models[0].Nodes[0].SlotsFree, "4 slots − 1 engine-busy − 2 own in-flight")
	})

	t.Run("floors at zero instead of going negative", func(t *testing.T) {
		// The engine's counter can already include this proxy's own traffic
		// and lag it at the same time; a negative "at least" figure would be
		// nonsense, so the bias lands on reporting fewer free slots.
		p, f := capacityFixture(t, node)
		seedPairDispatch(p, "ollama", "workstation", "qwen3:latest", 10)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		require.NotNil(t, doc.Models[0].Nodes[0].SlotsFree)
		assert.Equal(t, 0, *doc.Models[0].Nodes[0].SlotsFree)
		require.NotNil(t, doc.Models[0].Cluster.FreeSlotsAtLeast)
		assert.Equal(t, 0, *doc.Models[0].Cluster.FreeSlotsAtLeast, "a stated zero counts as a stated number")
	})

	t.Run("folds the request's spelling into the row's ledger cell", func(t *testing.T) {
		// The dispatch ledger counts under the model spelling the client
		// asked for ("qwen3"), while the capacity row spells it the engine's
		// way ("qwen3:latest"). Subtracting only the exact spelling would
		// miss this proxy's own traffic on a tag-folding engine.
		p, f := capacityFixture(t, node)
		seedPairDispatch(p, "ollama", "workstation", "qwen3", 2)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		require.NotNil(t, doc.Models[0].Nodes[0].SlotsFree)
		assert.Equal(t, 1, *doc.Models[0].Nodes[0].SlotsFree, "the ledger cell counted as qwen3 still holds back the qwen3:latest row")
	})
}

func TestCapacitySnapshotDoc_MarksStaleSamplesAndStillSumsThem(t *testing.T) {
	now := time.Now()
	aged := capacityNode("slow-peer", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(3), SlotsInUse: capacityInt(0),
		ObservedAtUnix: now.Add(-capacityFreshness - time.Second).Unix(),
		Models: []noderec.ModelEntry{{
			Name: "qwen3:latest", SlotsShare: capacityInt(4), SlotsSource: noderec.SlotsSourceRunnerArgv,
		}},
	})
	_, f := capacityFixture(t, aged)

	doc := f.capacitySnapshotDoc(now, 50, "", "")
	require.Len(t, doc.Models, 1)
	require.Len(t, doc.Models[0].Nodes, 1)
	node := doc.Models[0].Nodes[0]
	assert.True(t, node.Stale, "a sample past capacityFreshness reads as stale")
	assert.GreaterOrEqual(t, node.SampleAgeMs, (capacityFreshness + time.Second).Milliseconds())
	assert.Equal(t, 1, doc.Models[0].Cluster.StaleOwners)
	// Staleness is a flag on the number, not a veto of it: the endpoint is a
	// report, and hiding the figure would turn "old opinion" into "no
	// opinion", which the document already has a separate spelling for.
	require.NotNil(t, doc.Models[0].Cluster.FreeSlotsAtLeast)
	assert.Equal(t, 3, *doc.Models[0].Cluster.FreeSlotsAtLeast)
	assert.Zero(t, doc.Models[0].Cluster.UnknownOwners)
}

func TestCapacityProvenance_MapsEveryStatedSource(t *testing.T) {
	stated := capacityInt(4)

	// The four class names are wire contract (ruling R63): Task 8's soak
	// recorder keys on them, so they are pinned here verbatim.
	accept := func(name, engine string, row noderec.ModelEntry, peak int, want string) {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, want, capacityProvenance(engine, row, peak))
		})
	}

	accept("ollama runner argv", "ollama", noderec.ModelEntry{SlotsSource: noderec.SlotsSourceRunnerArgv}, 0, "engine-stated")
	accept("ollama launch env", "ollama", noderec.ModelEntry{SlotsSource: noderec.SlotsSourceLaunchEnv}, 0, "operator-declared")
	accept("ollama derived default", "ollama", noderec.ModelEntry{SlotsSource: noderec.SlotsSourceDerivedDefault}, 1, "derived")
	accept("ollama derived never observed busy", "ollama", noderec.ModelEntry{SlotsSource: noderec.SlotsSourceDerivedDefault}, 0, "derived")
	accept("ollama derived disproved at peak two", "ollama", noderec.ModelEntry{SlotsSource: noderec.SlotsSourceDerivedDefault}, 2, "unknown")
	accept("ollama unrecognized tag", "ollama", noderec.ModelEntry{SlotsSource: "registry-default"}, 0, "unknown")
	accept("ollama untagged row states nothing", "ollama", noderec.ModelEntry{}, 0, "unknown")
	accept("llamacpp slots without a tag", "llamacpp", noderec.ModelEntry{SlotsShare: stated}, 0, "engine-stated")
	accept("llamacpp row stating no slots", "llamacpp", noderec.ModelEntry{}, 0, "unknown")
	accept("lmstudio", "lmstudio", noderec.ModelEntry{SlotsShare: stated}, 0, "engine-stated")
	accept("vllm", "vllm", noderec.ModelEntry{SlotsShare: stated}, 0, "operator-declared")
	accept("engine outside the table", "whisper", noderec.ModelEntry{SlotsShare: stated}, 0, "unknown")
}

func TestCapacitySnapshotDoc_DemotesDerivedDefaultOncePeakDisprovesIt(t *testing.T) {
	// Resolution 4.1's falsifier, at the projection only: a derived slot
	// figure for a pair this proxy has actually run two-deep is contradicted
	// by the proxy's own ledger, so the document withholds it. Nothing here
	// writes back — the scheduler keeps seeing the derived row as the
	// conservative floor it still is.
	now := time.Now()
	derivedRecord := func() *noderec.EngineCapacity {
		return &noderec.EngineCapacity{
			SlotsTotal: capacityInt(4), SlotsInUse: capacityInt(1), ObservedAtUnix: now.Unix(),
			Models: []noderec.ModelEntry{{
				Name: "qwen3:latest", SlotsShare: capacityInt(4),
				SlotsSource: noderec.SlotsSourceDerivedDefault, ContextPerSlot: capacityInt(8192),
			}},
		}
	}

	t.Run("peak two withholds the slots figure", func(t *testing.T) {
		p, f := capacityFixture(t, capacityNode("workstation", derivedRecord()))
		seedPairPeak(p, "ollama", "workstation", "qwen3:latest", 2)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		require.Len(t, doc.Models, 1)
		require.Len(t, doc.Models[0].Nodes, 1)
		node := doc.Models[0].Nodes[0]
		assert.Nil(t, node.SlotsFree, "the contradicted figure is absent, not zero")
		assert.Nil(t, node.SlotsTotal)
		assert.Equal(t, "unknown", node.SlotsProvenance)
		require.NotNil(t, node.ContextPerSlot)
		assert.Equal(t, 8192, *node.ContextPerSlot, "the demotion speaks only to the slot fields")
		assert.Nil(t, doc.Models[0].Cluster.FreeSlotsAtLeast, "an unknown contributes nothing to the at-least figure")
		assert.Equal(t, 1, doc.Models[0].Cluster.UnknownOwners)
		assert.Equal(t, 1, doc.Models[0].Cluster.Owners)
	})

	t.Run("peak one leaves it derived", func(t *testing.T) {
		p, f := capacityFixture(t, capacityNode("workstation", derivedRecord()))
		seedPairPeak(p, "ollama", "workstation", "qwen3:latest", 1)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		node := doc.Models[0].Nodes[0]
		assert.Equal(t, "derived", node.SlotsProvenance)
		require.NotNil(t, node.SlotsFree)
		assert.Equal(t, 3, *node.SlotsFree)
		require.NotNil(t, node.SlotsTotal)
		assert.Equal(t, 4, *node.SlotsTotal)
		require.NotNil(t, doc.Models[0].Cluster.FreeSlotsAtLeast)
		assert.Equal(t, 3, *doc.Models[0].Cluster.FreeSlotsAtLeast)
		assert.Zero(t, doc.Models[0].Cluster.UnknownOwners)
	})

	t.Run("peak two leaves stated rows alone", func(t *testing.T) {
		// The same node, the same slots, the same observed peak — with the
		// runner-argv tag the number stands: only the derived rung is
		// falsifiable (resolution 4.1), never an engine-stated figure.
		p, f := capacityFixture(t, capacityNode("workstation", &noderec.EngineCapacity{
			SlotsTotal: capacityInt(4), SlotsInUse: capacityInt(1), ObservedAtUnix: now.Unix(),
			Models: []noderec.ModelEntry{{
				Name: "qwen3:latest", SlotsShare: capacityInt(4), SlotsSource: noderec.SlotsSourceRunnerArgv,
			}},
		}))
		seedPairPeak(p, "ollama", "workstation", "qwen3:latest", 2)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		node := doc.Models[0].Nodes[0]
		assert.Equal(t, "engine-stated", node.SlotsProvenance)
		require.NotNil(t, node.SlotsFree)
		assert.Equal(t, 3, *node.SlotsFree)
	})
}

func TestCapacitySnapshotDoc_PaginatesModelsWithExclusiveCursor(t *testing.T) {
	now := time.Now()
	row := func(name string) noderec.ModelEntry {
		return noderec.ModelEntry{Name: name, SlotsSource: noderec.SlotsSourceRunnerArgv}
	}
	_, f := capacityFixture(t, capacityNode("library", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(2), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{
			row("delta:latest"), row("alpha:latest"), row("echo:latest"), row("bravo:latest"), row("charlie:latest"),
		},
	}))

	// Models come back name-sorted, and the walk never repeats or skips one:
	// the cursor names the last model of a page and the next page starts
	// strictly after it.
	page1 := f.capacitySnapshotDoc(now, 2, "", "")
	require.Len(t, page1.Models, 2)
	assert.Equal(t, []string{"alpha:latest", "bravo:latest"}, modelNames(page1))
	require.NotNil(t, page1.NextCursor)
	assert.Equal(t, "bravo:latest", *page1.NextCursor)

	page2 := f.capacitySnapshotDoc(now, 2, *page1.NextCursor, "")
	require.Len(t, page2.Models, 2)
	assert.Equal(t, []string{"charlie:latest", "delta:latest"}, modelNames(page2))
	require.NotNil(t, page2.NextCursor)
	assert.Equal(t, "delta:latest", *page2.NextCursor)

	page3 := f.capacitySnapshotDoc(now, 2, *page2.NextCursor, "")
	require.Len(t, page3.Models, 1)
	assert.Equal(t, []string{"echo:latest"}, modelNames(page3))
	assert.Nil(t, page3.NextCursor, "the end of the list is reported as a null cursor, not an empty string")
}

func TestCapacitySnapshotDoc_ShortFormCursorResumesAtTheNormalizedModel(t *testing.T) {
	now := time.Now()
	row := func(name string) noderec.ModelEntry {
		return noderec.ModelEntry{Name: name, SlotsSource: noderec.SlotsSourceRunnerArgv}
	}
	_, f := capacityFixture(t, capacityNode("library", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(2), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{
			row("delta"), row("alpha"), row("echo"), row("bravo"), row("charlie"),
		},
	}))

	// The document pages over normalized names, so a hand-written short
	// form of a page token — the client's own spelling "bravo" for the row
	// the page calls "bravo:latest" — is normalized through the same rule
	// the model filter uses and resumes strictly after the model it names,
	// instead of missing the raw lookup and silently restarting the walk
	// from the top. A faithful client echoes the served token, normalizes
	// to itself, and is unaffected.
	doc := f.capacitySnapshotDoc(now, 2, "bravo", "")
	assert.Equal(t, []string{"charlie:latest", "delta:latest"}, modelNames(doc),
		"a short-form cursor resumes where the model it names sits in the page order")
	require.NotNil(t, doc.NextCursor)
	assert.Equal(t, "delta:latest", *doc.NextCursor)
}

func TestCapacitySnapshotDoc_UnknownCursorAndUnsetLimitFallBackSafely(t *testing.T) {
	now := time.Now()
	row := func(name string) noderec.ModelEntry {
		return noderec.ModelEntry{Name: name, SlotsSource: noderec.SlotsSourceRunnerArgv}
	}
	_, f := capacityFixture(t, capacityNode("library", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(2), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{
			row("delta"), row("alpha"), row("echo"), row("bravo"), row("charlie"),
		},
	}))

	t.Run("a cursor no model carries restarts from the top", func(t *testing.T) {
		doc := f.capacitySnapshotDoc(now, 2, "northwind", "")
		assert.Equal(t, []string{"alpha:latest", "bravo:latest"}, modelNames(doc))
	})

	t.Run("a zero limit answers with the default page", func(t *testing.T) {
		doc := f.capacitySnapshotDoc(now, 0, "", "")
		require.Len(t, doc.Models, 5, "50 is the default and fits the whole fixture; a clamp never turns into an error")
		assert.Nil(t, doc.NextCursor)
	})

	t.Run("a negative limit answers with the default page", func(t *testing.T) {
		doc := f.capacitySnapshotDoc(now, -3, "", "")
		require.Len(t, doc.Models, 5)
		assert.Nil(t, doc.NextCursor)
	})
}

func TestCapacitySnapshotDoc_ClampsOversizedLimitToTwoHundred(t *testing.T) {
	now := time.Now()
	rows := make([]noderec.ModelEntry, 0, 201)
	for i := range 201 {
		rows = append(rows, noderec.ModelEntry{
			Name: fmt.Sprintf("m%03d:latest", i), SlotsSource: noderec.SlotsSourceRunnerArgv,
		})
	}
	_, f := capacityFixture(t, capacityNode("library", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(2), ObservedAtUnix: now.Unix(), Models: rows,
	}))

	doc := f.capacitySnapshotDoc(now, 9999, "", "")
	assert.Len(t, doc.Models, 200, "the served page never exceeds the R68 ceiling")
	require.NotNil(t, doc.NextCursor)
	assert.Equal(t, "m199:latest", *doc.NextCursor)

	rest := f.capacitySnapshotDoc(now, 9999, *doc.NextCursor, "")
	assert.Equal(t, []string{"m200:latest"}, modelNames(rest), "the clamped walk still reaches every model")
	assert.Nil(t, rest.NextCursor)
}

func TestCapacitySnapshotDoc_ModelFilterMatchesTheNormalizedName(t *testing.T) {
	now := time.Now()
	_, f := capacityFixture(t, capacityNode("workstation", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(2), SlotsInUse: capacityInt(0), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{
			{Name: "qwen3:latest", SlotsSource: noderec.SlotsSourceRunnerArgv},
			{Name: "llama3.2:latest", SlotsSource: noderec.SlotsSourceRunnerArgv},
		},
	}))

	// The filter reads the way the routing path reads a model: an Ollama
	// client may ask for "qwen3" and mean the row the engine spells
	// "qwen3:latest".
	doc := f.capacitySnapshotDoc(now, 50, "", "qwen3")
	require.Len(t, doc.Models, 1)
	assert.Equal(t, "qwen3:latest", doc.Models[0].Name)

	none := f.capacitySnapshotDoc(now, 50, "", "no-such-model")
	assert.Empty(t, none.Models)
	require.NotNil(t, none.Models, "a filtered miss is an empty list, not a null")
}

func TestServeCapacity_EmptyStoreAnswers200WithEmptyModelList(t *testing.T) {
	// handleHTTP carries the capacity branch, so this also proves the branch
	// runs before resolveCandidates: this facade has zero candidates for
	// anything, and an availability report must answer 200 with what the
	// proxy holds anyway, not the 502 a routed path would give.
	_, f := capacityFixture(t)
	rec := httptest.NewRecorder()
	f.handleHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/capacity", nil))

	require.Equal(t, http.StatusOK, rec.Code)
	assert.Equal(t, "application/json", rec.Header().Get("Content-Type"))

	var doc map[string]any
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &doc), "body %s", rec.Body.String())
	assert.Equal(t, "ollama", doc["engine"])
	require.Contains(t, doc, "models")
	assert.Equal(t, []any{}, doc["models"], "an empty store still answers a valid document with models: []")
	require.Contains(t, doc, "nextCursor", "the cursor key is present at the end of a page, spelled null")
	assert.Nil(t, doc["nextCursor"])
	require.Contains(t, doc, "observedAt")
	observedAt, isString := doc["observedAt"].(string)
	require.True(t, isString, "observedAt must be a JSON string, got %T", doc["observedAt"])
	_, err := time.Parse(time.RFC3339, observedAt)
	assert.NoError(t, err, "observedAt is a parseable timestamp")
	assert.NotContains(t, doc, "error")
}

func TestServeCapacity_ModelFilterAndLimitQuerySelectAndClamp(t *testing.T) {
	now := time.Now()
	row := func(name string) noderec.ModelEntry {
		return noderec.ModelEntry{Name: name, SlotsSource: noderec.SlotsSourceRunnerArgv}
	}
	_, f := capacityFixture(t, capacityNode("library", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(2), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{
			row("delta"), row("alpha"), row("echo"), row("bravo"), row("charlie"),
		},
	}))

	t.Run("model query returns just that model", func(t *testing.T) {
		rec := httptest.NewRecorder()
		f.handleHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/capacity?model=charlie", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		doc := decodeCapacityDoc(t, rec)
		require.Len(t, doc.Models, 1)
		assert.Equal(t, "charlie:latest", doc.Models[0].Name, "the filter reads the way the routing path reads a model")
	})

	t.Run("limit zero never becomes an error body", func(t *testing.T) {
		rec := httptest.NewRecorder()
		f.handleHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/capacity?limit=0", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		doc := decodeCapacityDoc(t, rec)
		require.Len(t, doc.Models, 5, "zero falls back to the default page size")
		assert.Nil(t, doc.NextCursor)
	})
}

// TestServeCapacity_InFlightPairSurvivesAMidRequestSnapshot is R2A-15's capacity
// pin. The /v1/capacity document subtracts this proxy's own in-flight dispatches
// (the dispatch ledger) from the free-slot figure. A priority snapshot used to
// wipe that ledger ~2x/s, so the document intermittently over-reported free
// slots — it stopped seeing dispatches that were genuinely in flight. Under
// R2A-15 the ledger belongs to the dispatcher, so a snapshot landing while a
// dispatch is in flight must leave the document alone: the in-flight count still
// holds back its slots. The schema is unchanged — this is the same slotsFree
// figure, no longer intermittently inflated.
func TestServeCapacity_InFlightPairSurvivesAMidRequestSnapshot(t *testing.T) {
	now := time.Now()
	node := capacityNode("workstation", &noderec.EngineCapacity{
		SlotsTotal: capacityInt(4), SlotsInUse: capacityInt(1), ObservedAtUnix: now.Unix(),
		Models: []noderec.ModelEntry{{
			Name: "qwen3:latest", SlotsShare: capacityInt(4), SlotsSource: noderec.SlotsSourceRunnerArgv,
		}},
	})
	p, f := capacityFixture(t, node)
	// A dispatch is in flight: it holds back two of the node's four slots.
	seedPairDispatch(p, "ollama", "workstation", "qwen3:latest", 2)

	// A scheduler snapshot lands while that dispatch is still in flight.
	p.SetPriority([]string{"workstation"})

	rec := httptest.NewRecorder()
	f.handleHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/capacity", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	doc := decodeCapacityDoc(t, rec)
	require.Len(t, doc.Models, 1)
	require.Len(t, doc.Models[0].Nodes, 1)
	require.NotNil(t, doc.Models[0].Nodes[0].SlotsFree)
	// 4 total − 1 engine-busy − 2 own in-flight. The snapshot did not wipe the
	// ledger, so the in-flight dispatch still holds back its slots.
	assert.Equal(t, 1, *doc.Models[0].Nodes[0].SlotsFree,
		"the in-flight dispatch survives the snapshot and still holds back its slots")
}

func TestRouteFor_CapacityGETIsClassifiedOnAllFourEngineProfiles(t *testing.T) {
	// GET /v1/capacity must be classified on every profile: Routes is a
	// classifier, not an allowlist, so an unlisted path would be forwarded
	// to the engine verbatim — and no engine owns PAIR's availability
	// document. Loopback-only comes free from handlePlain (the plaintext
	// personality is the only caller that reaches handleHTTP). The cluster
	// mTLS ingress does read this table — serveLocalAvailableModels runs
	// routeFor over the peer's request — but it answers only
	// roleModelListOpenAIGET and handleClusterIngress has no capacity
	// branch, so a peer's GET /v1/capacity is forwarded verbatim to the
	// loopback engine, which does not serve it. Broadening
	// serveLocalAvailableModels' role handling is exactly what would widen
	// what a peer can make this proxy answer locally: do not add
	// roleCapacityGET there.
	for _, name := range []string{"ollama", "lmstudio", "llamacpp", "vllm"} {
		profile, ok := profileFor(name)
		require.True(t, ok, "%s profile missing", name)
		t.Run(name+" classifies GET as capacity", func(t *testing.T) {
			matched, ok := profile.routeFor(http.MethodGet, "/v1/capacity")
			require.True(t, ok, "GET /v1/capacity must not fall through to upstream forwarding")
			assert.True(t, matched.Role.isCapacity())
			assert.Equal(t, "/v1/capacity", matched.upstreamPath())
		})
		t.Run(name+" leaves other methods unclassified", func(t *testing.T) {
			_, ok := profile.routeFor(http.MethodPost, "/v1/capacity")
			assert.False(t, ok, "only GET is the availability endpoint; a POST must keep the forward behavior")
		})
	}
}

// decodeCapacityDoc decodes a served response into the document type itself,
// so the assertions read as field names rather than map lookups.
func decodeCapacityDoc(t *testing.T, rec *httptest.ResponseRecorder) capacityDoc {
	t.Helper()
	var doc capacityDoc
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &doc), "body %s", rec.Body.String())
	return doc
}

// modelNames lists a page's model names in order, which is what the cursor
// walk is actually about.
func modelNames(doc capacityDoc) []string {
	names := make([]string, 0, len(doc.Models))
	for _, m := range doc.Models {
		names = append(names, m.Name)
	}
	return names
}

// TestCapacitySnapshotDoc_ProjectsTheModelRowShareWhenTheRecordStatesNoPool:
// Ollama's reader states slots only on model rows — it never states engine-level
// counters — so the ladder's figure is the model row's SlotsShare. The record
// that states no engine-level pool falls through to that share: the row's pool
// total is the share, and the at-least free figure subtracts only this proxy's
// own in-flight dispatches, the documented per-proxy asymmetry. A row with
// neither pool nor share stays an unknown owner, and the falsifier's withheld
// provenance still withholds the fall-through number.
func TestCapacitySnapshotDoc_ProjectsTheModelRowShareWhenTheRecordStatesNoPool(t *testing.T) {
	now := time.Now()
	ladder := func(source string) *noderec.EngineCapacity {
		return &noderec.EngineCapacity{
			// SlotsTotal/SlotsInUse deliberately nil: Ollama's shape.
			ObservedAtUnix: now.Unix(),
			Models: []noderec.ModelEntry{{
				Name: "qwen3:latest", SlotsShare: capacityInt(2), SlotsSource: source,
			}},
		}
	}

	t.Run("stated share answers free slots", func(t *testing.T) {
		_, f := capacityFixture(t, capacityNode("laptop", ladder(noderec.SlotsSourceRunnerArgv)))

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		require.Len(t, doc.Models, 1)
		require.Len(t, doc.Models[0].Nodes, 1)
		node := doc.Models[0].Nodes[0]
		require.NotNil(t, node.SlotsTotal, "the row's share is its pool")
		assert.Equal(t, 2, *node.SlotsTotal)
		require.NotNil(t, node.SlotsFree)
		assert.Equal(t, 2, *node.SlotsFree)
		assert.Equal(t, "engine-stated", node.SlotsProvenance)
		require.NotNil(t, doc.Models[0].Cluster.FreeSlotsAtLeast)
		assert.Equal(t, 2, *doc.Models[0].Cluster.FreeSlotsAtLeast)
		assert.Zero(t, doc.Models[0].Cluster.UnknownOwners)
	})

	t.Run("own dispatches subtract from the shared pool", func(t *testing.T) {
		p, f := capacityFixture(t, capacityNode("laptop", ladder(noderec.SlotsSourceLaunchEnv)))
		seedPairDispatch(p, "ollama", "laptop", "qwen3:latest", 2)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		node := doc.Models[0].Nodes[0]
		require.NotNil(t, node.SlotsFree)
		assert.Equal(t, 0, *node.SlotsFree, "2 slots − 2 own in-flight, floored at zero")
		require.NotNil(t, doc.Models[0].Cluster.FreeSlotsAtLeast)
		assert.Equal(t, 0, *doc.Models[0].Cluster.FreeSlotsAtLeast, "a stated zero counts as stated, not unknown")
		assert.Zero(t, doc.Models[0].Cluster.UnknownOwners)
	})

	t.Run("a disproved derived figure still withholds the number", func(t *testing.T) {
		p, f := capacityFixture(t, capacityNode("laptop", ladder(noderec.SlotsSourceDerivedDefault)))
		seedPairPeak(p, "ollama", "laptop", "qwen3:latest", derivedDefaultFalsifierPeak)

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		node := doc.Models[0].Nodes[0]
		assert.Equal(t, "unknown", node.SlotsProvenance)
		assert.Nil(t, node.SlotsFree, "the falsifier withholds the fall-through figure too")
		assert.Equal(t, 1, doc.Models[0].Cluster.UnknownOwners)
		assert.Nil(t, doc.Models[0].Cluster.FreeSlotsAtLeast)
	})

	t.Run("a half-stated engine pool stays withheld either way", func(t *testing.T) {
		// Usage without a ceiling — the shape a llama.cpp engine states when
		// its resident models disagree on pool size — carries real usage the
		// row share knows nothing about: falling through to the share would
		// zero the stated in-use and over-report free, the direction an
		// at-least figure may never lean. The mirror half (a ceiling without
		// usage) has no number to compute at all. Both count as unknown.
		agreeing := func(total, inUse *int) *noderec.EngineCapacity {
			return &noderec.EngineCapacity{
				SlotsTotal: total, SlotsInUse: inUse, ObservedAtUnix: now.Unix(),
				Models: []noderec.ModelEntry{{
					Name: "qwen3:latest", SlotsShare: capacityInt(4), SlotsSource: noderec.SlotsSourceRunnerArgv,
				}},
			}
		}
		_, f := capacityFixture(t,
			capacityNode("usage-without-ceiling", agreeing(nil, capacityInt(3))),
			capacityNode("ceiling-without-usage", agreeing(capacityInt(4), nil)))

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		require.Len(t, doc.Models, 1)
		require.Len(t, doc.Models[0].Nodes, 2)
		for _, node := range doc.Models[0].Nodes {
			assert.Nil(t, node.SlotsFree, "%s: half a pool states no free number", node.NodeID)
			assert.Nil(t, node.SlotsTotal, "%s: nor a total — together, never half", node.NodeID)
		}
		assert.Equal(t, 2, doc.Models[0].Cluster.UnknownOwners)
		assert.Nil(t, doc.Models[0].Cluster.FreeSlotsAtLeast)
	})

	t.Run("a stamp ahead of this clock reports age zero", func(t *testing.T) {
		// A peer whose clock runs ahead, or a local adjustment, ages its
		// record "backwards": the truth we can state is "no older than",
		// whose floor is zero — a negative duration would be a lie about
		// the future and a NaN in any client that divides by it.
		skewed := &noderec.EngineCapacity{
			SlotsTotal: capacityInt(2), SlotsInUse: capacityInt(0),
			ObservedAtUnix: now.Add(time.Hour).Unix(),
			Models: []noderec.ModelEntry{{
				Name: "qwen3:latest", SlotsShare: capacityInt(2), SlotsSource: noderec.SlotsSourceRunnerArgv,
			}},
		}
		_, f := capacityFixture(t, capacityNode("skewed-peer", skewed))

		doc := f.capacitySnapshotDoc(now, 50, "", "")
		node := doc.Models[0].Nodes[0]
		assert.Zero(t, node.SampleAgeMs, "the floor of \"no older than\" is zero, never negative")
		assert.False(t, node.Stale)
	})
}

// The strata class is conditional, unlike LM Studio's unconditional rule:
// a Strata row carries a slot statement only when the engine stated its
// pool (the reader stamps InFlightEngine exactly then), and an evicted or
// pool-unmaterialized row must stay unknown rather than pose stated
// capacity it never got.
func TestCapacityProvenance_StrataStatesSlotsOnlyWhenThePoolWasStated(t *testing.T) {
	stated := noderec.ModelEntry{Name: "qwen4-35b-a3b-ud-iq4_xs", Loaded: true, InFlightEngine: capacityInt(0)}
	assert.Equal(t, capacityProvenanceEngineStated, capacityProvenance("strata", stated, 0))

	evicted := noderec.ModelEntry{Name: "qwen4-35b-a3b-ud-iq4_xs", Loaded: false}
	assert.Equal(t, capacityProvenanceUnknown, capacityProvenance("strata", evicted, 0))

	unmaterialized := noderec.ModelEntry{Name: "qwen4-35b-a3b-ud-iq4_xs", Loaded: true}
	assert.Equal(t, capacityProvenanceUnknown, capacityProvenance("strata", unmaterialized, 0))
}
