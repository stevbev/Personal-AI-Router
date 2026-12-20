// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The twin-collapse suite. A manual entry and the discovered record of the same
// machine are one provider: stage 2 counts owners, and two records of one host
// would read as two providers and call half-empty hardware full.
//
// The fixtures need the relay-discovered twin to be a routable candidate, and a
// subscribed node is only routable with a cluster pin (resolveCandidates drops
// an unpinned relay peer, and no httptest server answers cluster mTLS), so the
// mesh is stood up the way TestResolveCandidates_FollowsLivePinSet does it.

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"

	"nvpair-shared/clustertrust"
	"nvpair-shared/clustertrusttest"
)

const (
	// twinHostUUID is the host UUID both of one machine's records carry.
	twinHostUUID = "3f2a1c4e-8b7d-4e59-a6f0-1c2d3e4f5a6b"
	// twinPeerUUID pins the discovered twin in the test mesh.
	twinPeerUUID = "58991a8e-a87f-4701-8313-b6390bf3525c"
	twinSelfUUID = "d5fe8c42-8c6d-4e95-87a5-1fa04110a153"
)

// twinProxy builds a proxy whose discovery holds the given nodes, with a mesh
// that pins twinPeerUUID so a subscribed twin is routable.
func twinProxy(t *testing.T, disc *Discovery) *Proxy {
	t.Helper()
	clusterDir := filepath.Join(t.TempDir(), "cluster")
	p := testProxy(anyProfile(t), disc, 11435)
	p.mesh = clustertrust.Open(clusterDir)
	clustertrusttest.Join(t, clusterDir, "cluster-xyz", twinSelfUUID, twinPeerUUID)
	return p
}

// TestResolveCandidates_CollapsesManualAndDiscoveredTwins: a manual entry and
// the discovered record of the same machine are one provider. Exactly one
// candidate survives, and it carries the manual record's address — the operator
// authored that address, so it is the authoritative one.
func TestResolveCandidates_CollapsesManualAndDiscoveredTwins(t *testing.T) {
	disc := NewDiscovery()
	disc.AddManual(Node{
		ID: "gpu-box", HostUUID: twinHostUUID,
		Addresses: []string{"192.0.2.10"}, Port: 11434,
		Models: []string{"m"},
	})
	disc.SetSubscribed([]Node{{
		ID: twinHostUUID, HostUUID: twinHostUUID, ClusterUUID: twinPeerUUID,
		Addresses: []string{"192.0.2.20"}, Port: 11434,
		Models: []string{"m"},
	}})
	p := twinProxy(t, disc)

	cands := p.soleFacade().resolveCandidates("m")
	require.Len(t, cands, 1, "two records of one host must collapse to one candidate (%v)", candidateIDList(cands))
	require.Equal(t, "gpu-box", cands[0].id, "the manual record's node survives")
	require.Equal(t, "http", cands[0].url.Scheme, "a manual record is dialed plain")
	require.Equal(t, "192.0.2.10:11434", cands[0].url.Host, "the survivor carries the manual record's address")
}

// TestResolveCandidates_KeepsDistinctHostsApart: the collapse is per provider,
// never a merge — two nodes with different host UUIDs advertising the same
// model stay two candidates.
func TestResolveCandidates_KeepsDistinctHostsApart(t *testing.T) {
	const otherHostUUID = "9c8b7a6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d"

	disc := NewDiscovery()
	disc.AddManual(Node{
		ID: "gpu-box", HostUUID: twinHostUUID,
		Addresses: []string{"192.0.2.10"}, Port: 11434,
		Models: []string{"m"},
	})
	disc.SetSubscribed([]Node{{
		ID: otherHostUUID, HostUUID: otherHostUUID, ClusterUUID: twinPeerUUID,
		Addresses: []string{"192.0.2.20"}, Port: 11434,
		Models: []string{"m"},
	}})
	p := twinProxy(t, disc)

	cands := p.soleFacade().resolveCandidates("m")
	require.Len(t, cands, 2, "distinct hosts stay distinct candidates")
	// Stage-1 ID order: the UUID sorts before "gpu-box".
	assertOrder(t, candidateIDList(cands), []string{otherHostUUID, "gpu-box"})
}

// twinFixture is the shadowing fixture the alias tests share: a manual entry
// and the discovered record of one machine (twinHostUUID), plus an unrelated
// manual survivor whose ID sorts before the twin survivor's. The second
// survivor is what makes the alias observable: with it, a lost alias shows up
// as a different dispatch order, not just a different candidate count.
func twinFixture() *Discovery {
	disc := NewDiscovery()
	disc.AddManual(Node{
		ID: "gpu-box", HostUUID: twinHostUUID,
		Addresses: []string{"192.0.2.10"}, Port: 11434,
		Models: []string{"m"},
	})
	disc.AddManual(Node{
		ID: "aaa-manual", HostUUID: "9c8b7a6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
		Addresses: []string{"192.0.2.30"}, Port: 11434,
		Models: []string{"m"},
	})
	disc.SetSubscribed([]Node{{
		ID: twinHostUUID, HostUUID: twinHostUUID, ClusterUUID: twinPeerUUID,
		Addresses: []string{"192.0.2.20"}, Port: 11434,
		Models: []string{"m"},
	}})
	return disc
}

// TestResolveCandidates_PriorityOnCollapsedTwinRoutesToSurvivor: the
// scheduler's priority list is keyed by host UUID — the discovered twin's ID,
// the one the node/* events announced. After the collapse that key must still
// resolve to the surviving manual candidate and lead the dispatch order ahead
// of an unrelated survivor; the dropped twin must not resurrect a second
// candidate. The second survivor is load-bearing: without the ID alias the
// priority lookup misses and the ID fallback orders the survivors the other
// way, so this test fails if the alias is removed.
func TestResolveCandidates_PriorityOnCollapsedTwinRoutesToSurvivor(t *testing.T) {
	disc := twinFixture()
	p := twinProxy(t, disc)
	p.SetPriority([]string{twinHostUUID})

	cands := p.soleFacade().resolveCandidates("m")
	// Stage-1 order is [discovered twin, aaa-manual, gpu-box] by ID; the
	// collapse drops the twin, and the priority entry for its ID must place
	// the survivor first instead of falling back to ID order.
	assertOrder(t, candidateIDList(cands), []string{"gpu-box", "aaa-manual"})
}

// TestResolveCandidates_SelectionOnCollapsedTwinRoutesToSurvivor: a node
// selection made against the discovered twin's ID — what the UI lists and the
// node/* events announced — survives the collapse the same way: it resolves
// to the surviving manual candidate and leads, ahead of the unrelated
// survivor the ID fallback would otherwise place first.
func TestResolveCandidates_SelectionOnCollapsedTwinRoutesToSurvivor(t *testing.T) {
	disc := twinFixture()
	p := twinProxy(t, disc)
	p.soleFacade().SetSelected(twinHostUUID)

	cands := p.soleFacade().resolveCandidates("m")
	assertOrder(t, candidateIDList(cands), []string{"gpu-box", "aaa-manual"})
}

// TestResolveCandidates_CollapseKeepsSurvivorOrder: the collapse is a stable
// filter — survivors keep their stage-1 (ID-sorted) relative order. The manual
// survivor's ID sorts last here, after an unrelated node, and must stay there.
func TestResolveCandidates_CollapseKeepsSurvivorOrder(t *testing.T) {
	disc := NewDiscovery()
	disc.AddManual(Node{
		ID: "zzz-manual", HostUUID: twinHostUUID,
		Addresses: []string{"192.0.2.10"}, Port: 11434,
		Models: []string{"m"},
	})
	disc.AddManual(Node{
		ID: "mmm-manual", HostUUID: "9c8b7a6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d",
		Addresses: []string{"192.0.2.30"}, Port: 11434,
		Models: []string{"m"},
	})
	disc.SetSubscribed([]Node{{
		ID: twinHostUUID, HostUUID: twinHostUUID, ClusterUUID: twinPeerUUID,
		Addresses: []string{"192.0.2.20"}, Port: 11434,
		Models: []string{"m"},
	}})
	p := twinProxy(t, disc)

	cands := p.soleFacade().resolveCandidates("m")
	// Stage-1 order is [discovered twin, mmm-manual, zzz-manual] by ID; the
	// collapse drops the discovered twin and keeps the survivors in place.
	assertOrder(t, candidateIDList(cands), []string{"mmm-manual", "zzz-manual"})
}
