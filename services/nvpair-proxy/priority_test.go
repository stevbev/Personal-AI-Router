// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"strconv"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"
)

// prNode builds a discovery Node with a single non-local address so
// resolveCandidates resolves it deterministically (single candidate → no TCP
// probe) and it never trips the loopback rewrite or self-forward guard. The
// octet is derived from the id's first byte so each id gets a distinct valid IP.
func prNode(id string) Node {
	return Node{ID: id, Addresses: []string{"192.0.2." + strconv.Itoa(int(id[0]))}, Port: 11434}
}

// prProxy returns a proxy whose discovery holds the given node ids (a, b, c...).
func prProxy(t *testing.T, ids ...string) *Proxy {
	t.Helper()
	disc := NewDiscovery()
	for _, id := range ids {
		disc.AddManual(prNode(id))
	}
	return testProxy(anyProfile(t), disc, 11435)
}

func candidateIDs(p *Proxy) []string {
	return candidateIDsForModel(p, "")
}

func candidateIDsForModel(p *Proxy, model string) []string {
	cands := p.soleFacade().resolveCandidates(model)
	out := make([]string, 0, len(cands))
	for _, c := range cands {
		out = append(out, c.id)
	}
	return out
}

func assertOrder(t *testing.T, got, want []string) {
	t.Helper()
	require.Equal(t, want, got, "candidate order")
}

// TestResolveCandidates_PriorityOrder: the priority list dictates auto order.
func TestResolveCandidates_UsesSchedulerPriorityOrder(t *testing.T) {
	p := prProxy(t, "a", "b", "c")
	p.SetPriority([]string{"c", "a", "b"})
	assertOrder(t, candidateIDs(p), []string{"c", "a", "b"})
}

// TestResolveCandidates_UnlistedFallback: nodes absent from the priority list
// come last, in stable ID order.
func TestResolveCandidates_AppendsNodesMissingFromPriority(t *testing.T) {
	p := prProxy(t, "a", "b", "c")
	p.SetPriority([]string{"b"})
	assertOrder(t, candidateIDs(p), []string{"b", "a", "c"})
}

// TestResolveCandidates_UnknownIgnored: an id not in discovery is skipped.
func TestResolveCandidates_IgnoresUnknownPriorityNodes(t *testing.T) {
	p := prProxy(t, "a", "b", "c")
	p.SetPriority([]string{"zzz", "c"})
	assertOrder(t, candidateIDs(p), []string{"c", "a", "b"})
}

// TestResolveCandidates_ManualPinOverridesPriority: an explicit node/select pin
// wins over the priority list; the rest follow priority order.
func TestResolveCandidates_PrefersManuallySelectedNode(t *testing.T) {
	p := prProxy(t, "a", "b", "c")
	p.SetPriority([]string{"a", "b", "c"})
	p.soleFacade().SetSelected("b")
	assertOrder(t, candidateIDs(p), []string{"b", "a", "c"})
}

func TestResolveCandidates_FiltersBeforeSelectionAndPriority(t *testing.T) {
	disc := NewDiscovery()
	a, c, d := prNode("a"), prNode("c"), prNode("d")
	a.Models, c.Models, d.Models = []string{"llama"}, []string{"llama"}, []string{"mistral"}
	for _, n := range []Node{a, prNode("b"), c, d} {
		disc.AddManual(n)
	}
	p := testProxy(anyProfile(t), disc, 11435)
	p.soleFacade().SetSelected("d")
	p.SetPriority([]string{"d", "b", "c", "a"})
	assertOrder(t, candidateIDsForModel(p, "llama"), []string{"c", "a"})

	p.soleFacade().SetSelected("a")
	assertOrder(t, candidateIDsForModel(p, "llama"), []string{"a", "c"})
}

// The owner gate reading capacity must not lose a candidate it used to find, and
// must not manufacture one it would have refused. Each case here is one cell of
// ruling R35 at the layer that hands candidates to the dispatcher: an empty result
// is what turns into a local 502 with zero upstream dials, so the first case is the
// regression guard and the last is the one rejection this task authorizes.
//
// The overlay entries are assembled by hand rather than projected from a snapshot,
// because a manual entry is the only non-pinned target resolveCandidates will dial
// in a unit test; the snapshot → Node capacity projection is pinned in
// TestSubscribedToNode_ProjectsTheEngineCapacityRecord.
func TestResolveCandidates_StillDispatchesToASoleOwnerInsteadOfReturningNoOwner(t *testing.T) {
	tc := ollamaCase(t)

	t.Run("rows naming the model yield that one candidate", func(t *testing.T) {
		node := prNode("sole-owner")
		node.Capacity = &noderec.EngineCapacity{
			Engine: tc.profile.Name,
			Models: []noderec.ModelEntry{{Name: tc.advertisedModel, Loaded: true}},
		}
		disc := NewDiscovery()
		disc.AddManual(node)
		p := testProxy(tc.profile, disc, 11435)

		assertOrder(t, candidateIDsForModel(p, tc.requestedModel), []string{"sole-owner"})
	})

	t.Run("counters with no rows keep the name inventory's owner", func(t *testing.T) {
		// The permanent shape of an Ollama or LM Studio peer: capacity records
		// arrive, and none of them names a model.
		node := prNode("sole-owner")
		node.Models = []string{tc.advertisedModel}
		node.Capacity = &noderec.EngineCapacity{Engine: tc.profile.Name, SlotsTotal: capacityInt(4)}
		disc := NewDiscovery()
		disc.AddManual(node)
		p := testProxy(tc.profile, disc, 11435)

		assertOrder(t, candidateIDsForModel(p, tc.requestedModel), []string{"sole-owner"})
	})

	t.Run("rows naming only other models yield no candidate", func(t *testing.T) {
		node := prNode("sole-owner")
		node.Models = []string{tc.advertisedModel}
		node.Capacity = &noderec.EngineCapacity{
			Engine: tc.profile.Name,
			Models: []noderec.ModelEntry{{Name: "another-model", Loaded: true}},
		}
		disc := NewDiscovery()
		disc.AddManual(node)
		p := testProxy(tc.profile, disc, 11435)

		assert.Empty(t, candidateIDsForModel(p, tc.requestedModel),
			"an engine that names what it serves rules this model out")
	})
}

// These two pins are the Task 13 survivors: they state the ownership rule for
// the world where the four name inventories (models, modelsByEngine,
// loadedByEngine, downloadedByEngine) no longer exist on a directory node, and
// they are deliberately built with no name list at all so deleting those
// fields cannot weaken them. A manual entry is still the vehicle because it is
// the only non-pinned target resolveCandidates dials in a unit test, and
// post-migration node/add-manual carries capacity rows (ModelEntry{Name: …})
// exactly like these fixtures do.
func TestResolveCandidates_AManualNodeStillOwnsItsModelsWithoutTheNameLists(t *testing.T) {
	tc := ollamaCase(t)
	node := prNode("manual-owner")
	// No Models and no attribution of any kind: the record's rows are the
	// node's only statement of what it serves. Counters stay nil — a manual
	// entry has no capacity sweep, and a name row invents nothing.
	node.Capacity = &noderec.EngineCapacity{
		Engine: tc.profile.Name,
		Models: []noderec.ModelEntry{{Name: tc.advertisedModel}},
	}
	disc := NewDiscovery()
	disc.AddManual(node)
	p := testProxy(tc.profile, disc, 11435)

	require.Equal(t, []string{"manual-owner"}, candidateIDsForModel(p, tc.requestedModel),
		"rows naming the model make this node an owner with no name list behind them")
}

func TestResolveCandidates_ReturnsNoOwnerForAModelNoCapacityRecordNames(t *testing.T) {
	tc := ollamaCase(t)

	t.Run("rows naming only other models leave the model unowned", func(t *testing.T) {
		node := prNode("other-owner")
		node.Capacity = &noderec.EngineCapacity{
			Engine: tc.profile.Name,
			Models: []noderec.ModelEntry{{Name: "another-model", Loaded: true}},
		}
		disc := NewDiscovery()
		disc.AddManual(node)
		p := testProxy(tc.profile, disc, 11435)

		assert.Empty(t, candidateIDsForModel(p, tc.requestedModel),
			"an engine that names what it serves rules this model out, name list or not")
	})

	t.Run("an inventory stated as empty leaves the model unowned", func(t *testing.T) {
		// Models [] is "read, serves nothing" — the authoritative cell of the
		// gate's table. A node claiming it owns nothing cannot own this model.
		node := prNode("empty-owner")
		node.Capacity = &noderec.EngineCapacity{
			Engine: tc.profile.Name,
			Models: []noderec.ModelEntry{},
		}
		disc := NewDiscovery()
		disc.AddManual(node)
		p := testProxy(tc.profile, disc, 11435)

		assert.Empty(t, candidateIDsForModel(p, tc.requestedModel),
			"an empty stated inventory is an exclusion, never a silent defer")
	})
}

// TestResolveCandidates_EmptyReverts: an empty priority list reverts to the
// default stable ID order.
func TestResolveCandidates_RevertsToDefaultOrderForEmptyPriority(t *testing.T) {
	p := prProxy(t, "c", "a", "b")
	p.SetPriority([]string{"c", "a"})
	p.SetPriority(nil) // clear
	assertOrder(t, candidateIDs(p), []string{"a", "b", "c"})
}

// TestSetPriority_CountAndCopy: SetPriority returns the stored length and
// PriorityList hands back an independent copy.
func TestSetPriority_ReturnsCountAndCopiesInput(t *testing.T) {
	p := prProxy(t, "a")
	require.Equal(t, 3, p.SetPriority([]string{"a", "b", "c"}), "SetPriority count")
	got := p.PriorityList()
	got[0] = "mutated"
	require.Equal(t, "a", p.PriorityList()[0], "PriorityList returned an aliased slice")
}

// TestHandleSetPriority_Response: the node/set-priority request returns {count}.
func TestHandleSetPriority_RespondsWithAcceptedNodeCount(t *testing.T) {
	rec := &recRW{}
	p := newTestProxy(anyProfile(t), NewCodec(rec), NewDiscovery(), 11435)

	id := json.RawMessage(`7`)
	p.handleMessage(&Message{
		JSONRPC: "2.0",
		ID:      &id,
		Method:  "node/set-priority",
		Params:  json.RawMessage(`{"generation":1,"nodes":["x","y"]}`),
	})

	require.Contains(t, rec.String(), `"count":2`, "expected response with count=2")
	require.Equal(t, []string{"x", "y"}, p.PriorityList(), "stored priority")
}

// A generation is required, because this method is relayed verbatim from any
// client. An unversioned snapshot would clear the reservations without
// advancing the epoch, so a reservation taken before it would still match and
// release one taken after — leaving the node reading idle and attracting every
// later dispatch.
func TestHandleSetPriority_RejectsUnversionedSnapshot(t *testing.T) {
	rec := &recRW{}
	p := newTestProxy(anyProfile(t), NewCodec(rec), NewDiscovery(), 11435)

	// Establish a baseline plus a live reservation against it.
	applySnapshot(p, schedulerwire.Priority{Nodes: []string{"x", "y"}})
	_, held := p.reserveCandidate(p.soleFacade(), "", reservationCandidates("x", "y"))
	require.True(t, held.held, "no reservation was taken from the baseline")

	id := json.RawMessage(`8`)
	p.handleMessage(&Message{
		JSONRPC: "2.0",
		ID:      &id,
		Method:  "node/set-priority",
		Params:  json.RawMessage(`{"nodes":["y","x"]}`),
	})

	require.Contains(t, rec.String(), `"code":-32602`, "unversioned snapshot was not rejected")
	// The baseline and the reservation both survive the rejection.
	got := p.PriorityList()
	require.Len(t, got, 2, "a rejected snapshot changed the baseline")
	assert.Equal(t, "x", got[0], "a rejected snapshot changed the baseline (%v)", got)
	assert.Equal(t, 1, reservationCount(p, held.nodeID), "a rejected snapshot cleared the reservation on")
}
