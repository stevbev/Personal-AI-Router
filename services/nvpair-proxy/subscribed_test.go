// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

// Replacing the relay snapshot removes departed peers while preserving the
// independently configured manual overlay.
func TestSubscribedOverlay_MergesDiscoveryAndManualNodes(t *testing.T) {
	d := NewDiscovery()

	d.AddManual(Node{ID: "m1", Port: 11434, Addresses: []string{"10.0.0.1"}})

	d.SetSubscribed([]Node{{ID: "s1", Port: 11434, Addresses: []string{"10.0.0.2"}, IP: "10.0.0.2"}})

	nodes := d.Nodes()
	ids := map[string]bool{}
	for _, n := range nodes {
		ids[n.ID] = true
	}
	require.Contains(t, ids, "m1", "Nodes() should include both manual and subscribed entries")
	require.Contains(t, ids, "s1", "Nodes() should include both manual and subscribed entries")

	// A subsequent snapshot that omits s1 drops it (wholesale replace); the manual
	// overlay is untouched.
	d.SetSubscribed(nil)
	for _, n := range d.Nodes() {
		require.NotEqual(t, "s1", n.ID, "s1 should be gone from Nodes() after a snapshot omitting it")
	}
	require.True(t, d.IsManual("m1"), "manual node m1 should survive a subscribed-set replace")
}

// The returned changes drive node/discovered, node/updated, and node/removed
// notifications so clients learn which peers currently run this engine.
func TestSubscribedDiff_ReportsAddedChangedAndRemovedNodes(t *testing.T) {
	d := NewDiscovery()

	s1 := Node{ID: "s1", Port: 11434, Addresses: []string{"10.0.0.2"}, IP: "10.0.0.2"}
	disc, upd, rem := d.SetSubscribed([]Node{s1})
	require.Len(t, disc, 1, "first snapshot: want discovered=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Equal(t, "s1", disc[0].ID, "first snapshot: want discovered=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Empty(t, upd, "first snapshot: want discovered=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Empty(t, rem, "first snapshot: want discovered=[s1], got disc (%v, %v, %v)", disc, upd, rem)

	// Same set again: no events.
	disc, upd, rem = d.SetSubscribed([]Node{s1})
	require.Equal(t, 0, len(disc)+len(upd)+len(rem), "unchanged snapshot should emit nothing, got disc (%v, %v, %v)", disc, upd, rem)

	// Model inventory is routing data; changing it must update the subscribed
	// overlay even when the endpoint is unchanged.
	s1Models := s1
	s1Models.Models = []string{"llama"}
	disc, upd, rem = d.SetSubscribed([]Node{s1Models})
	require.Empty(t, disc, "changed models: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Len(t, upd, 1, "changed models: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Equal(t, "s1", upd[0].ID, "changed models: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Empty(t, rem, "changed models: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)

	// Changed IP: an update.
	s1b := s1Models
	s1b.IP = "10.0.0.9"
	s1b.Addresses = []string{"10.0.0.9"}
	disc, upd, rem = d.SetSubscribed([]Node{s1b})
	require.Empty(t, disc, "changed node: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Len(t, upd, 1, "changed node: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Equal(t, "s1", upd[0].ID, "changed node: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Empty(t, rem, "changed node: want updated=[s1], got disc (%v, %v, %v)", disc, upd, rem)

	// Dropped from the snapshot: a removal.
	disc, upd, rem = d.SetSubscribed(nil)
	require.Empty(t, disc, "omitted node: want removed=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Empty(t, upd, "omitted node: want removed=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Len(t, rem, 1, "omitted node: want removed=[s1], got disc (%v, %v, %v)", disc, upd, rem)
	require.Equal(t, "s1", rem[0].ID, "omitted node: want removed=[s1], got disc (%v, %v, %v)", disc, upd, rem)
}

// The proxy projects only its engine's service endpoint and model inventory.
// Other engine services and non-engine services cannot supply that endpoint.
func TestSubscribedToNode_ProjectsDiscoveryFields(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		const hostUUID = "39d19921-e31d-4cf9-8361-266223440d30"
		const address = "10.0.0.5"
		const modelName = "llama"
		const ownModel = "mine"
		const otherModel = "theirs"
		other := otherEngine(t, tc)

		withService := noderec.DirectoryNode{
			IdentityVerification: noderec.IdentityPinned,
			Trusted:              true,
			HostUUID:             hostUUID,
			Name:                 "host-a",
			IP:                   address,
			ModelsByEngine:       map[string][]string{tc.profile.Name: {modelName}},
			Services: map[noderec.ServiceKey]noderec.ServiceStatus{
				tc.profile.DiscoveryService: {Port: tc.profile.FacadePort},
			},
		}
		got, ok := subscribedToNode(tc.profile, withService)
		require.True(t, ok, "node advertising this engine + IP should project")
		require.Equal(t, hostUUID, got.ID, "unexpected projection (%v)", got)
		require.Equal(t, tc.profile.FacadePort, got.Port, "unexpected projection (%v)", got)
		require.Equal(t, address, got.IP, "unexpected projection (%v)", got)
		require.Equal(t, []string{modelName}, got.Models, "unexpected projection (%v)", got)

		// A record with neither attribution nor a stated inventory carries no
		// per-engine claim at all, so the projection carries none either. Every
		// supported release attributes models per engine; this is what a peer
		// predating attribution itself projects, and nothing on the wire can
		// resurrect a cross-engine name for it.
		unattributed := withService
		unattributed.ModelsByEngine = nil
		got, ok = subscribedToNode(tc.profile, unattributed)
		require.True(t, ok, "an unattributed record still routes to its engine endpoint")
		assert.Nil(t, got.Models, "no attribution and no stated inventory project no name list")

		noIP := withService
		noIP.IP = ""
		_, ok = subscribedToNode(tc.profile, noIP)
		require.False(t, ok, "node without IP should not project")

		// A node advertising only a non-engine service (node-info) is not a
		// routing target.
		niOnly := noderec.DirectoryNode{
			IdentityVerification: noderec.IdentityPinned,
			Trusted:              true,
			HostUUID:             "52863068-aeb6-4779-8eab-90f008626796",
			Name:                 "host-c",
			IP:                   "10.0.0.6",
			Services: map[noderec.ServiceKey]noderec.ServiceStatus{
				noderec.ServiceNodeInfo: {Port: 14318},
			},
		}
		_, ok = subscribedToNode(tc.profile, niOnly)
		require.False(t, ok, "node without this engine's service should not project")

		// Nor is a node running only the *other* engine.
		otherOnly := noderec.DirectoryNode{
			IdentityVerification: noderec.IdentityPinned,
			Trusted:              true,
			HostUUID:             "05e7dfaa-9ea5-4dd0-8b0e-516a22358815",
			Name:                 "host-e",
			IP:                   "10.0.0.8",
			Services: map[noderec.ServiceKey]noderec.ServiceStatus{
				other.DiscoveryService: {Port: other.FacadePort},
			},
		}
		_, ok = subscribedToNode(tc.profile, otherOnly)
		require.False(t, ok, "node running only another engine must not project")

		// Per-engine attribution: a dual-engine node projects ONLY this
		// engine's models, never the cross-engine union, so a model served
		// solely via the other engine is not ranked as an owner here.
		dual := noderec.DirectoryNode{
			IdentityVerification: noderec.IdentityPinned,
			Trusted:              true,
			HostUUID:             "c31483af-5b20-4681-8e9f-435911b72271",
			Name:                 "host-d",
			IP:                   "10.0.0.7",
			ModelsByEngine: map[string][]string{
				tc.profile.Name: {ownModel},
				other.Name:      {otherModel},
			},
			Services: map[noderec.ServiceKey]noderec.ServiceStatus{
				tc.profile.DiscoveryService: {Port: tc.profile.FacadePort},
			},
		}
		got, ok = subscribedToNode(tc.profile, dual)
		require.True(t, ok, "dual-engine node advertising this engine should project")
		require.Equal(t, []string{ownModel}, got.Models, "dual-engine projection Models")
	})
}

// A snapshot's per-engine capacity record is the owner gate's input, so the
// projection must carry this facade's engine verbatim: nil rows, an empty row
// list, and no record at all are three different statements and a projection that
// tidied one into another would turn "the engine says it serves nothing" into
// "nobody has an opinion" (or the reverse) one hop before routing reads it.
func TestSubscribedToNode_ProjectsTheEngineCapacityRecord(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		other := otherEngine(t, tc)
		base := noderec.DirectoryNode{
			IdentityVerification: noderec.IdentityPinned,
			Trusted:              true,
			HostUUID:             "7f2a1f66-9f0e-4b1e-9e1d-6b9a1f2a3d4e",
			Name:                 "host-a",
			IP:                   "192.0.2.40",
			Services: map[noderec.ServiceKey]noderec.ServiceStatus{
				tc.profile.DiscoveryService: {Port: tc.profile.FacadePort},
			},
		}
		row := noderec.ModelEntry{Name: "qwen3:latest", Loaded: true, SlotsShare: capacityInt(2)}

		t.Run("the record for this engine rides the projection unchanged", func(t *testing.T) {
			record := noderec.EngineCapacity{
				Engine:         tc.profile.Name,
				SlotsTotal:     capacityInt(4),
				SlotsInUse:     capacityInt(1),
				ObservedAtUnix: 1700000000,
				Models:         []noderec.ModelEntry{row},
			}
			rec := base
			rec.CapacityByEngine = map[string]noderec.EngineCapacity{tc.profile.Name: record}

			got, ok := subscribedToNode(tc.profile, rec)

			require.True(t, ok, "a node advertising this engine + IP should project")
			require.NotNil(t, got.Capacity, "this engine's capacity record must reach the routing view")
			assert.Equal(t, record, *got.Capacity, "the projected record must be what the peer stated, counters included")
		})

		t.Run("a nil row list stays nil and an empty one stays empty", func(t *testing.T) {
			notRead := base
			notRead.CapacityByEngine = map[string]noderec.EngineCapacity{
				tc.profile.Name: {Engine: tc.profile.Name, Models: nil},
			}
			servesNothing := base
			servesNothing.CapacityByEngine = map[string]noderec.EngineCapacity{
				tc.profile.Name: {Engine: tc.profile.Name, Models: []noderec.ModelEntry{}},
			}

			notReadNode, ok := subscribedToNode(tc.profile, notRead)
			require.True(t, ok, "a record with no rows should still project")
			require.NotNil(t, notReadNode.Capacity, "a record present with no rows is still a record")
			assert.Nil(t, notReadNode.Capacity.Models, `Models: nil is "inventory not read" and must not arrive as []`)

			emptyNode, ok := subscribedToNode(tc.profile, servesNothing)
			require.True(t, ok, "a record read as empty should still project")
			require.NotNil(t, emptyNode.Capacity, "a record read as empty is still a record")
			assert.NotNil(t, emptyNode.Capacity.Models, `Models: [] is "inventory read, serves nothing" and must not arrive as nil`)
			assert.Empty(t, emptyNode.Capacity.Models, "an inventory read as empty stays empty")
		})

		t.Run("another engine's record is not this facade's opinion", func(t *testing.T) {
			rec := base
			rec.CapacityByEngine = map[string]noderec.EngineCapacity{
				other.Name: {Engine: other.Name, Models: []noderec.ModelEntry{row}},
			}

			got, ok := subscribedToNode(tc.profile, rec)

			require.True(t, ok, "a node advertising this engine + IP should project")
			assert.Nil(t, got.Capacity, "a sibling engine's rows may not gate this engine's routing")
		})

		t.Run("a node that reported no capacity map projects no record", func(t *testing.T) {
			// Two different origins land here identically, and that is the behavior
			// being pinned: a peer that predates capacity sends no map, and the
			// broker withholds the map deliberately from a relay entry whose host
			// UUID is contested (ruling R40), because that address did not measure
			// it. The proxy cannot and must not tell them apart: both say "no
			// capacity claim here", so the gate keeps the ownership answer it
			// already had instead of inventing a new one.
			before, ok := subscribedToNode(tc.profile, base)
			require.True(t, ok, "a node advertising this engine + IP should project")
			after, ok := subscribedToNode(tc.profile, noderec.DirectoryNode{
				IdentityVerification: base.IdentityVerification,
				Trusted:              base.Trusted,
				HostUUID:             base.HostUUID,
				Name:                 base.Name,
				IP:                   base.IP,
				CapacityByEngine:     nil,
				Services:             base.Services,
			})
			require.True(t, ok, "a node advertising this engine + IP should project")

			assert.Nil(t, before.Capacity, "no capacity map means no capacity claim")
			assert.Nil(t, after.Capacity, "an explicitly withheld capacity map means the same no-claim")
		})

		t.Run("an empty capacity map projects no record", func(t *testing.T) {
			rec := base
			rec.CapacityByEngine = map[string]noderec.EngineCapacity{}

			got, ok := subscribedToNode(tc.profile, rec)

			require.True(t, ok, "a node advertising this engine + IP should project")
			assert.Nil(t, got.Capacity, "a sweep that found no queryable engine says nothing about this engine")
		})
	})
}

// Ruling R38: the overlay stores every snapshot it is given and uses the
// config-only comparison to decide what to announce, never what to keep. Capacity
// samples advance their receipt stamp every ~2 s, so a store gated on
// Capacity.EqualConfig would freeze the proxy's counters at the last config change
// and leave the saturation reads downstream staring at a statue.
func TestReplaceSubscribed_StoresEveryCapacitySampleAndAnnouncesOnlyConfigChanges(t *testing.T) {
	const hostUUID = "4db0d2c6-3a1b-4f4a-9c2b-8e7f6a5d4c3b"
	profile, ok := profileFor("ollama")
	require.True(t, ok, "ollama profile missing")
	rec := &recRW{}
	f := newTestProxy(profile, NewCodec(rec), NewDiscovery(), profile.FacadePort).soleFacade()

	// frame is one discovery:nodes document for this one node, with the capacity
	// map left to the caller: a nil map here is the arrival in which the node
	// states no capacity at all, which the sample helper below always does.
	frame := func(capacity map[string]noderec.EngineCapacity) json.RawMessage {
		out, err := json.Marshal(noderec.GetNodesResult{Nodes: []noderec.DirectoryNode{{
			DiscoveryRecordID:    "record-a",
			IdentityVerification: noderec.IdentityLocal,
			HostUUID:             hostUUID,
			Name:                 "host-a",
			IP:                   "192.0.2.41",
			Services:             map[noderec.ServiceKey]noderec.ServiceStatus{profile.DiscoveryService: {Port: profile.FacadePort}},
			CapacityByEngine:     capacity,
		}}})
		require.NoError(t, err, "marshal snapshot")
		return out
	}

	snapshot := func(slotsInUse, queueLength int, observedAt int64, rows []noderec.ModelEntry) json.RawMessage {
		return frame(map[string]noderec.EngineCapacity{
			profile.Name: {
				Engine:         profile.Name,
				SlotsTotal:     capacityInt(4),
				SlotsInUse:     capacityInt(slotsInUse),
				QueueLength:    capacityInt(queueLength),
				ObservedAtUnix: observedAt,
				Models:         rows,
			},
		})
	}

	// updateCount counts announced node/updated notifications so a later assert
	// cannot pass on one fired by an earlier snapshot: rec.String() accumulates
	// everything this facade has written. The method is engine-namespaced on the
	// wire, hence the unquoted suffix.
	updateCount := func() int { return strings.Count(rec.String(), "node/updated") }

	storedCapacity := func() noderec.EngineCapacity {
		nodes := f.discovery.Nodes()
		require.Len(t, nodes, 1, "the snapshot should leave exactly one routing target")
		require.NotNil(t, nodes[0].Capacity, "the overlay must store the record it was given")
		return *nodes[0].Capacity
	}

	rows := []noderec.ModelEntry{{Name: "qwen3:latest", Loaded: true}}

	f.replaceSubscribed(snapshot(1, 0, 1700000000, rows))
	require.Contains(t, rec.String(), "node/discovered", "a first snapshot announces a new node")
	require.Equal(t, 1, *storedCapacity().SlotsInUse, "first snapshot stores its counters")

	// A counter-only sample: same config, busier engine, newer receipt.
	f.replaceSubscribed(snapshot(3, 7, 1700000002, rows))
	assert.Equal(t, 3, *storedCapacity().SlotsInUse, "a counter-only snapshot must still be stored")
	assert.Equal(t, 7, *storedCapacity().QueueLength, "a counter-only snapshot must still be stored")
	assert.Equal(t, int64(1700000002), storedCapacity().ObservedAtUnix, "the receipt stamp must keep advancing")
	assert.NotContains(t, rec.String(), "node/updated", "counters alone are not a node change to announce")

	// A config fact moves: the same comparator now has to say so.
	moved := []noderec.ModelEntry{{Name: "qwen3:latest", Loaded: true, SlotsShare: capacityInt(2)}}
	f.replaceSubscribed(snapshot(3, 7, 1700000004, moved))
	assert.Contains(t, rec.String(), "node/updated", "a changed ceiling is a node change to announce")
	require.Equal(t, 2, *storedCapacity().Models[0].SlotsShare, "the changed config must be stored too")

	// The claim itself disappearing, then appearing again. Nothing else moves:
	// same identity, same name inventory, and the record that comes back carries
	// the same config facts as the one that left. So the announce below can only
	// come from capacityEqual treating "no record" and "a record" as the
	// different statements they are — unknown→known and known→unknown are
	// different statements to a consumer that renders or routes on the record.
	// These are ordinary arrivals: a peer upgrading to a capacity-carrying build,
	// an R40 contested identity resolving the map it withheld, an engine becoming
	// queryable or uninstalled.
	beforeGone := updateCount()
	f.replaceSubscribed(frame(nil))
	assert.Equal(t, beforeGone+1, updateCount(),
		"a capacity claim disappearing is a node change to announce")
	stored := f.discovery.Nodes()
	require.Len(t, stored, 1)
	assert.Nil(t, stored[0].Capacity,
		"the store keeps what it was given: a withheld snapshot replaces the record, it does not keep last-good")

	beforeBack := updateCount()
	f.replaceSubscribed(snapshot(3, 7, 1700000006, moved))
	assert.Equal(t, beforeBack+1, updateCount(),
		"the same claim appearing again is a node change to announce, even with unchanged config")
	require.NotNil(t, storedCapacity().Models[0].SlotsShare, "the reappearing record must be stored")
}

// The stable host UUID keeps routing and scheduling independent of PC renames
// and same-named machines. Host preserves the hostname for display.
func TestSubscribedToNode_KeysByHostUUID(t *testing.T) {
	forEachEngine(t, func(t *testing.T, tc engineCase) {
		const uuid = "11111111-1111-1111-1111-111111111111"
		const name = "host-a"
		n := noderec.DirectoryNode{
			IdentityVerification: noderec.IdentityPinned,
			Trusted:              true,
			HostUUID:             uuid,
			Name:                 name,
			IP:                   "10.0.0.5",
			Services: map[noderec.ServiceKey]noderec.ServiceStatus{
				tc.profile.DiscoveryService: {Port: tc.profile.FacadePort},
			},
		}
		got, ok := subscribedToNode(tc.profile, n)
		require.True(t, ok, "node advertising this engine + IP should project")
		require.Equal(t, uuid, got.ID, "ID (%v)", uuid)
		require.Equal(t, name, got.Host)
	})
}
