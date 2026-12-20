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
