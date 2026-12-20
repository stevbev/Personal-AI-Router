// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"strconv"
	"testing"
	"time"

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

// --- Per-(engine, model) constrained orders (stage 2) ---

// frameCandidates builds candidates carrying their discovery nodes, the shape
// resolveCandidates produces: the frame path matches a candidate to a frame
// entry through providerIdentity — candidate IDs may be manual keys — and reads
// a ceiling from the node's own capacity record.
func frameCandidates(nodes ...Node) []candidate {
	out := make([]candidate, 0, len(nodes))
	for _, n := range nodes {
		out = append(out, candidate{id: n.ID, node: n})
	}
	return out
}

// freshCapacity is a capacity record stamped now: a ceiling the ceiling check
// is allowed to believe. Aging it past capacityFreshness must flip every one
// of these to unknown.
func freshCapacity(slotsTotal, slotsInUse int) *noderec.EngineCapacity {
	return &noderec.EngineCapacity{
		SlotsTotal:     capacityInt(slotsTotal),
		SlotsInUse:     capacityInt(slotsInUse),
		ObservedAtUnix: time.Now().Unix(),
	}
}

func modelKeyFor(engine, model string) schedulerwire.ModelKey {
	return schedulerwire.ModelKey{Engine: engine, Model: model}
}

func modelReservationCount(p *Proxy, nodeID string, key schedulerwire.ModelKey) int {
	p.priorityMu.RLock()
	defer p.priorityMu.RUnlock()
	return p.modelReservations[nodeModelReservation{nodeID: nodeID, key: key}]
}

// seedModelReservation plants a per-key claim the way a concurrent in-flight
// request would have left it, so a test can set the ledger state a reservation
// round starts from without re-deriving it through reserveCandidate.
func seedModelReservation(p *Proxy, nodeID string, key schedulerwire.ModelKey, count int) {
	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.modelReservations == nil {
		p.modelReservations = make(map[nodeModelReservation]int)
	}
	p.modelReservations[nodeModelReservation{nodeID: nodeID, key: key}] = count
}

func reservedIDForModel(p *Proxy, model string, candidates []candidate) string {
	candidates = append([]candidate(nil), candidates...)
	ordered, _ := p.reserveCandidate(p.soleFacade(), model, candidates)
	return ordered[0].id
}

// Applying a newer generation for one key clears only that key's per-key
// claims: the frame's order supersedes the accounting of the one it replaces,
// and only for its own key. The node-total ledger and every other key's
// claims are untouched.
func TestSetModelPriority_ClearsOnlyThatKeysReservations(t *testing.T) {
	p := prProxy(t, "a", "b")
	engine := p.soleFacade().profile.Name
	flatPriority(p, 1, "a", "b")

	applyModelFrame(t, p, engine, "m-one", 1, "a", "b")
	applyModelFrame(t, p, engine, "m-two", 1, "a", "b")

	keyOne := modelKeyFor(engine, "m-one")
	keyTwo := modelKeyFor(engine, "m-two")
	_, heldOne := p.reserveCandidate(p.soleFacade(), "m-one", frameCandidates(prNode("a"), prNode("b")))
	require.True(t, heldOne.held, "no reservation was taken under the m-one frame")
	_, heldTwo := p.reserveCandidate(p.soleFacade(), "m-two", frameCandidates(prNode("a"), prNode("b")))
	require.True(t, heldTwo.held, "no reservation was taken under the m-two frame")

	require.Equal(t, 1, modelReservationCount(p, heldOne.nodeID, keyOne), "the m-one claim was not taken")
	require.Equal(t, 1, modelReservationCount(p, heldTwo.nodeID, keyTwo), "the m-two claim was not taken")
	nodeTotal := reservationCount(p, heldOne.nodeID) + reservationCount(p, heldTwo.nodeID)
	require.Equal(t, 2, nodeTotal, "both claims sit on the node-total ledger too")

	// A newer generation for m-one only.
	applyModelFrame(t, p, engine, "m-one", 2, "b", "a")

	require.Zero(t, modelReservationCount(p, heldOne.nodeID, keyOne),
		"the newer m-one frame cleared only its own key's claims")
	require.Equal(t, 1, modelReservationCount(p, heldTwo.nodeID, keyTwo),
		"another key's claims must survive their sibling's frame")
	require.Equal(t, nodeTotal, reservationCount(p, heldOne.nodeID)+reservationCount(p, heldTwo.nodeID),
		"a per-key frame must not touch the node-total ledger")
}

// A zero generation is rejected at the RPC boundary, and setModelPriority
// itself ignores one as a backstop: the broker has a stale-skip gate too, but
// it is pinned only against its own twin, so the proxy's rules are the last
// line and must not let an unversioned frame clear claims or roll a frame back.
func TestSetModelPriority_RejectsZeroGeneration(t *testing.T) {
	rec := &recRW{}
	p := newTestProxy(anyProfile(t), NewCodec(rec), NewDiscovery(), 11435)
	engine := p.soleFacade().profile.Name
	flatPriority(p, 1, "a")
	applyModelFrame(t, p, engine, "m", 3, "a")
	_, held := p.reserveCandidate(p.soleFacade(), "m", frameCandidates(prNode("a")))
	require.True(t, held.held, "no reservation was taken under the frame")
	key := modelKeyFor(engine, "m")

	// Zero at the method is ignored: the applied frame and its claims stand.
	count := p.setModelPriority(schedulerwire.ModelPriority{
		Engine: engine, Model: "m", Nodes: []string{"b"}, Generation: 0,
	})
	require.Equal(t, 1, count, "an ignored zero generation must report the applied frame's size")
	frame, ok := p.modelFrame(p.soleFacade(), "m")
	require.True(t, ok, "the applied frame vanished under a zero generation")
	require.Equal(t, []string{"a"}, frame.Nodes, "a zero generation rolled the frame back")
	require.Equal(t, 1, modelReservationCount(p, held.nodeID, key), "a zero generation cleared claims")

	// At the RPC boundary a zero generation is an error and changes nothing.
	id := json.RawMessage(`9`)
	p.handleMessage(&Message{
		JSONRPC: "2.0",
		ID:      &id,
		Method:  "model/set-priority",
		Params:  json.RawMessage(`{"engine":"` + engine + `","model":"m","nodes":["b"]}`),
	})
	require.Contains(t, rec.String(), `"code":-32602`, "an unversioned frame was not rejected at the boundary")
	frame, ok = p.modelFrame(p.soleFacade(), "m")
	require.True(t, ok, "the applied frame vanished under a rejected call")
	require.Equal(t, []string{"a"}, frame.Nodes, "a rejected call changed the frame")
	require.Equal(t, 1, modelReservationCount(p, held.nodeID, key), "a rejected call cleared claims")
}

// An equal generation is an acknowledged no-op, not a re-apply: the broker can
// redeliver a frame that timed out after the proxy already applied it, and a
// re-apply would clear the claims taken since — exactly the dispatches the
// frame's order does not yet account for.
func TestSetModelPriority_EqualGenerationIsNoOp(t *testing.T) {
	p := prProxy(t, "a", "b")
	engine := p.soleFacade().profile.Name
	flatPriority(p, 1, "a", "b")
	applyModelFrame(t, p, engine, "m", 5, "b", "a")
	_, held := p.reserveCandidate(p.soleFacade(), "m", frameCandidates(prNode("a"), prNode("b")))
	require.True(t, held.held, "no reservation was taken under the frame")
	key := modelKeyFor(engine, "m")

	// A redelivery of the applied generation, carrying a different order: the
	// proxy acknowledges it and applies nothing.
	count := p.setModelPriority(schedulerwire.ModelPriority{
		Engine: engine, Model: "m", Nodes: []string{"a", "b"}, Generation: 5,
	})
	require.Equal(t, 2, count, "the no-op must report the applied frame's size")
	frame, ok := p.modelFrame(p.soleFacade(), "m")
	require.True(t, ok, "the applied frame vanished under a redelivery")
	require.Equal(t, []string{"b", "a"}, frame.Nodes, "a redelivered generation reordered the frame")
	require.Equal(t, 1, modelReservationCount(p, held.nodeID, key), "a redelivered generation cleared live claims")
}

// An older generation is stale and ignored outright: it must neither reorder
// the frame nor clear the claims taken against the newer one.
func TestSetModelPriority_OlderGenerationIsIgnored(t *testing.T) {
	p := prProxy(t, "a", "b")
	engine := p.soleFacade().profile.Name
	flatPriority(p, 1, "a", "b")
	applyModelFrame(t, p, engine, "m", 5, "b", "a")
	_, held := p.reserveCandidate(p.soleFacade(), "m", frameCandidates(prNode("a"), prNode("b")))
	require.True(t, held.held, "no reservation was taken under the frame")
	key := modelKeyFor(engine, "m")

	count := p.setModelPriority(schedulerwire.ModelPriority{
		Engine: engine, Model: "m", Nodes: []string{"a", "b"}, Generation: 4,
	})
	require.Equal(t, 2, count, "a stale generation must report the applied frame's size")
	frame, ok := p.modelFrame(p.soleFacade(), "m")
	require.True(t, ok, "the applied frame vanished under a stale generation")
	require.Equal(t, []string{"b", "a"}, frame.Nodes, "a stale generation rolled the frame back")
	require.Equal(t, 1, modelReservationCount(p, held.nodeID, key), "a stale generation cleared claims")
}

// With a frame applied for the request's key, the argmin is scoped to the
// frame's members and their per-key state: the node-total favors a, but a
// carries this key's claim and the frame orders b first, so b is picked.
func TestReserveCandidate_ScopesArgminToKeyOrder(t *testing.T) {
	engine := anyProfile(t).Name
	build := func(withFrame bool) *Proxy {
		p := prProxy(t, "a", "b")
		applySnapshot(p, schedulerwire.Priority{
			Nodes: []string{"a", "b"},
			Ranks: []schedulerwire.NodeRank{
				{ID: "a", Pending: 0},
				{ID: "b", Pending: 1},
			},
		})
		if withFrame {
			applyModelFrame(t, p, engine, "m", 1, "b", "a")
			// One in-flight dispatch of this key already sits on a.
			seedModelReservation(p, "a", modelKeyFor(engine, "m"), 1)
		}
		return p
	}

	// The stage-1 baseline on the same state: the node-total argmin picks a.
	require.Equal(t, "a",
		reservedIDForModel(build(false), "m", frameCandidates(prNode("a"), prNode("b"))),
		"stage-1 baseline on the node-total ledger")

	keyed := build(true)
	ordered, held := keyed.reserveCandidate(keyed.soleFacade(), "m", frameCandidates(prNode("a"), prNode("b")))
	require.Equal(t, "b", ordered[0].id, "the frame scopes the argmin to its own key")
	require.Equal(t, []string{"b", "a"}, candidateIDsFrom(ordered), "frame members lead in frame order")
	require.Equal(t, "b", held.nodeID, "the reservation head")
	require.Equal(t, modelKeyFor(engine, "m"), held.modelKey, "the reservation records its key")
	require.Equal(t, uint64(1), held.modelGeneration, "the reservation records the frame generation it was taken against")
}

// A frame member whose fresh record states a ceiling and usage at it is
// skipped for the head; the next frame member is chosen. The skip shapes the
// head only — the full member stays in the round for failover.
func TestReserveCandidate_SkipsCeilingFullNodeWhenKnown(t *testing.T) {
	p := prProxy(t, "a", "c")
	engine := p.soleFacade().profile.Name
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"a", "c"},
		Ranks: []schedulerwire.NodeRank{{ID: "a"}, {ID: "c"}},
	})
	full := prNode("c")
	full.Capacity = freshCapacity(1, 1)
	free := prNode("a")
	free.Capacity = freshCapacity(1, 0)
	applyModelFrame(t, p, engine, "m", 1, "c", "a")

	ordered, held := p.reserveCandidate(p.soleFacade(), "m", frameCandidates(full, free))
	require.Equal(t, "a", ordered[0].id, "the known-full frame member was not skipped")
	require.Equal(t, "a", held.nodeID, "the reservation head")
	require.Equal(t, []string{"a", "c"}, candidateIDsFrom(ordered), "the skipped member must stay in the round")
}

// Unknown never skips: an unstated ceiling, an absent record, or a record too
// old to believe all leave the member eligible. A stale value that would have
// looked saturated must never keep a candidate out (Review Focus 2).
func TestReserveCandidate_NeverSkipsWhenCeilingUnknown(t *testing.T) {
	t.Run("an unstated ceiling is eligible", func(t *testing.T) {
		p := prProxy(t, "a", "c")
		engine := p.soleFacade().profile.Name
		applySnapshot(p, schedulerwire.Priority{
			Nodes: []string{"a", "c"},
			Ranks: []schedulerwire.NodeRank{{ID: "a"}, {ID: "c"}},
		})
		unknown := prNode("c")
		unknown.Capacity = &noderec.EngineCapacity{
			SlotsInUse: capacityInt(5), // usage stated, ceiling not
		}
		applyModelFrame(t, p, engine, "m", 1, "c", "a")

		require.Equal(t, "c",
			reservedIDForModel(p, "m", frameCandidates(unknown, prNode("a"))),
			"a member with no stated ceiling was skipped")
	})

	t.Run("an aged record reads as unknown", func(t *testing.T) {
		p := prProxy(t, "a", "c")
		engine := p.soleFacade().profile.Name
		applySnapshot(p, schedulerwire.Priority{
			Nodes: []string{"a", "c"},
			Ranks: []schedulerwire.NodeRank{{ID: "a"}, {ID: "c"}},
		})
		aged := prNode("c")
		aged.Capacity = freshCapacity(1, 1)
		aged.Capacity.ObservedAtUnix = time.Now().Add(-capacityFreshness - time.Second).Unix()
		applyModelFrame(t, p, engine, "m", 1, "c", "a")

		require.Equal(t, "c",
			reservedIDForModel(p, "m", frameCandidates(aged, prNode("a"))),
			"a member whose saturated-looking record had aged was skipped")
	})
}

// Never-empty: when every frame member is known-full the proxy falls back to
// the unconstrained stage-1 choice — a request must still go out, and the
// fallback claim is a node-total one, because the decision was no longer the
// frame's.
func TestReserveCandidate_NeverEmptyFallsBack(t *testing.T) {
	p := prProxy(t, "a", "b", "c")
	engine := p.soleFacade().profile.Name
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"a", "b", "c"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "a", Pending: 1},
			{ID: "b", Pending: 2},
			{ID: "c", Pending: 0},
		},
	})
	fullA := prNode("a")
	fullA.Capacity = freshCapacity(1, 1)
	fullB := prNode("b")
	fullB.Capacity = freshCapacity(2, 2)
	applyModelFrame(t, p, engine, "m", 1, "a", "b")

	ordered, held := p.reserveCandidate(p.soleFacade(), "m", frameCandidates(fullA, fullB, prNode("c")))
	require.Len(t, ordered, 3, "the fallback must not empty the round")
	require.Equal(t, "c", ordered[0].id, "the fallback must be the unconstrained stage-1 choice")
	require.Equal(t, "c", held.nodeID, "the reservation head")
	require.Equal(t, 1, reservationCount(p, "c"), "the fallback claim sits on the node-total ledger")
	require.Zero(t, modelReservationCount(p, "c", modelKeyFor(engine, "m")),
		"the fallback decision is not the frame's, so it takes no per-key claim")
}

// Absence means unconstrained, never "zero candidates": with no frame for the
// request's key the node-total argmin path runs exactly as it did before
// frames existed — even while a frame for another key is applied.
func TestModelFrame_AbsentMeansStageOne(t *testing.T) {
	p := prProxy(t, "a", "b")
	engine := p.soleFacade().profile.Name
	applySnapshot(p, schedulerwire.Priority{
		Nodes: []string{"a", "b"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "a", Pending: 0},
			{ID: "b", Pending: 1},
		},
	})
	applyModelFrame(t, p, engine, "other", 1, "b", "a")

	_, ok := p.modelFrame(p.soleFacade(), "m")
	require.False(t, ok, "a frame for another key is not this key's frame")

	ordered, held := p.reserveCandidate(p.soleFacade(), "m", frameCandidates(prNode("a"), prNode("b")))
	require.Equal(t, "a", ordered[0].id, "the node-total argmin path must run without a frame")
	require.Equal(t, "a", held.nodeID, "the reservation head")
	require.Zero(t, held.modelGeneration, "no frame means no per-key claim")
	require.Equal(t, 1, reservationCount(p, "a"), "the node-total ledger takes the claim")
	p.releaseReservation(held)

	// A frame that lists nothing is still a frame the broker delivered and the
	// proxy applied: it scopes to no members, so the round is exactly the
	// unconstrained stage-1 one — absence and an empty listing both mean
	// unconstrained, never "no candidates" (ModelPriority.Clone normalizes an
	// empty listing to nil on the wire, so this is also the nil-listing pin).
	applyModelFrame(t, p, engine, "m", 1)

	ordered, held = p.reserveCandidate(p.soleFacade(), "m", frameCandidates(prNode("a"), prNode("b")))
	require.Equal(t, "a", ordered[0].id, "an empty frame changed the stage-1 choice")
	require.Equal(t, []string{"a", "b"}, candidateIDsFrom(ordered), "an empty frame reordered the round")
	require.Equal(t, "a", held.nodeID, "the reservation head")
	require.Zero(t, held.modelGeneration, "an empty frame must not take a per-key claim")
	require.Equal(t, 1, reservationCount(p, "a"), "the node-total ledger takes the claim")
}

// applyModelFrame applies one constrained order the way the broker delivers
// it: a broker-minted generation greater than zero.
func applyModelFrame(t *testing.T, p *Proxy, engine, model string, generation uint64, nodes ...string) {
	t.Helper()
	count := p.setModelPriority(schedulerwire.ModelPriority{
		Engine:     engine,
		Model:      model,
		Nodes:      nodes,
		Generation: generation,
	})
	require.Equal(t, len(nodes), count, "applying the frame for model %q", model)
}
