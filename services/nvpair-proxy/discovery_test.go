// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The discovery read surface the demotion stamp site judges saturation
// through: Get is the accessor that hands the stamp site the node's CURRENT
// record, so it is pinned for the same discipline Has follows — one RLock
// over the overlays, no nesting with any other lock.

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestDiscovery_Get_PinsTheStampSitesRead: a node the overlays hold is
// returned as held — manual, subscribed, or local, with the precedence
// Nodes() merges in — and an id in neither overlay is a miss with no node.
func TestDiscovery_Get_PinsTheStampSitesRead(t *testing.T) {
	t.Run("manual entry", func(t *testing.T) {
		disc := NewDiscovery()
		node := prNode("busy")
		node.Capacity = freshCapacity(2, 1)
		require.True(t, disc.AddManual(node), "the fixture's manual add must land")

		got, ok := disc.Get("busy")
		require.True(t, ok, "a manual node is in the overlays")
		assert.Equal(t, node, got, "the stored node is returned as held")
	})

	t.Run("subscribed shadows a manual twin", func(t *testing.T) {
		disc := NewDiscovery()
		disc.AddManual(prNode("peer"))
		subscribed := prNode("peer")
		subscribed.Capacity = freshCapacity(1, 1)
		disc.SetSubscribed([]Node{subscribed})

		got, ok := disc.Get("peer")
		require.True(t, ok, "a subscribed node is in the overlays")
		assert.Equal(t, subscribed, got, "Nodes() merges subscribed before manual, so the read must agree")
	})

	t.Run("local node", func(t *testing.T) {
		disc := NewDiscovery()
		local := prNode("self")
		disc.SetLocal(local)

		got, ok := disc.Get("self")
		require.True(t, ok, "the local node is in the overlays")
		assert.Equal(t, local.ID, got.ID)
		assert.True(t, got.Local, "the local marker survives the read")
	})

	t.Run("miss", func(t *testing.T) {
		disc := NewDiscovery()

		got, ok := disc.Get("nowhere")
		require.False(t, ok, "an id in neither overlay is a miss")
		assert.Equal(t, Node{}, got, "a miss carries no node")
	})
}

// TestDiscovery_LocalNode_InheritsCapacityFromItsShadowedTwin: the broker-owned
// local projection carries no capacity — it states models and the loopback
// backend, nothing about slots — while the relay's record for the same host
// holds this host's own loopback-measured capacity row. A load-on-request
// facade sees only the projection because both sides key to this host's UUID,
// so the read must hand back the projection's address with the shadowed twin's
// capacity. Routing and the capacity endpoint must not read "no opinion" for
// the host's own engine while the relay carries the measurement.
func TestDiscovery_LocalNode_InheritsCapacityFromItsShadowedTwin(t *testing.T) {
	t.Run("Get returns the projection with the twin's capacity", func(t *testing.T) {
		disc := NewDiscovery()
		local := prNode("self")
		local.Host = "127.0.0.1"
		disc.SetLocal(local)
		twin := prNode("self")
		twin.Host = "192.0.2.1"
		twin.Capacity = freshCapacity(32, 0)
		disc.SetSubscribed([]Node{twin})

		got, ok := disc.Get("self")
		require.True(t, ok, "the local projection answers under its id")
		assert.Equal(t, "127.0.0.1", got.Host, "the address stays the broker's projection")
		require.NotNil(t, got.Capacity, "the shadowed twin's capacity answers through the projection")
		assert.Equal(t, 32, *got.Capacity.SlotsTotal)
		assert.Equal(t, 0, *got.Capacity.SlotsInUse)
	})

	t.Run("Nodes carries the inherited capacity too", func(t *testing.T) {
		disc := NewDiscovery()
		local := prNode("self")
		disc.SetLocal(local)
		twin := prNode("self")
		twin.Capacity = freshCapacity(4, 2)
		disc.SetSubscribed([]Node{twin})

		nodes := disc.Nodes()
		require.Len(t, nodes, 1, "the same-id twins merge into one row, as always")
		require.NotNil(t, nodes[0].Capacity, "the merged row is not capacity-blind")
		assert.Equal(t, 4, *nodes[0].Capacity.SlotsTotal)
	})

	t.Run("a later snapshot re-points the inherited capacity", func(t *testing.T) {
		disc := NewDiscovery()
		disc.SetLocal(prNode("self"))
		disc.SetSubscribed([]Node{{ID: "self", Capacity: freshCapacity(4, 0)}})

		fresh := freshCapacity(4, 3)
		disc.SetSubscribed([]Node{{ID: "self", Capacity: fresh}})

		got, ok := disc.Get("self")
		require.True(t, ok, "the twin id still answers")
		require.NotNil(t, got.Capacity, "the newest snapshot's answer is what reads see")
		assert.Equal(t, 3, *got.Capacity.SlotsInUse, "the read-time merge always takes the live twin")
	})

	t.Run("no twin means no capacity statement", func(t *testing.T) {
		disc := NewDiscovery()
		local := prNode("self")
		disc.SetLocal(local)

		got, ok := disc.Get("self")
		require.True(t, ok, "the projection stands alone before any relay record arrives")
		assert.Nil(t, got.Capacity, "absence stays absence: no twin, no capacity claim")
	})
}
