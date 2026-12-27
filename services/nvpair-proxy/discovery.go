// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// Discovery is the proxy's routing-target set. Post-cutover the proxy
// no longer runs its own _nvpair-ollama browse: routing targets are pushed down
// from the broker's discovery relay (discovery:nodes snapshots for the ol
// service) into the subscribed overlay, merged with user-added manual nodes. The
// proxy is
// itself advertised — as an ol service — by the node-scanner daemon's single
// _nvpair-node record, keyed off the engine port the broker's poller registers.
//
// The routable Node projection (IP / withPrimaryIP) and the manual-node
// overlay live here; request-path reachability (TCP-probe + failover) lives in
// proxy.go.

import (
	"slices"
	"sync"

	"nvpair-shared/discovery"
	"nvpair-shared/netpick"
	"nvpair-shared/noderec"
)

// uuidFromTXT extracts a node's stable uuid= from its TXT records. Kept as a
// thin re-export of the shared helper (it was triplicated across the two proxies
// and the scanner before consolidation).
var uuidFromTXT = discovery.UUIDFromTXT

// Node is the proxy's routable view of a node. It adds a canonical dialable IP
// field over the discovered node shape.
type Node struct {
	// Local is set only by the broker-owned local inventory projection, never by JSON.
	Local bool `json:"-"`

	ID string `json:"id"`
	// HostUUID is the stable per-host UUID of the machine this node runs on —
	// the identity the discovery feed keys a host by. Relay-fed records always
	// carry it (subscribedToNode also uses it as the node's ID); a manual entry
	// carries it once the broker's hardware probe has authenticated the machine,
	// and stays empty until then. Empty is "unknown identity", not "identity X":
	// providerIdentity falls back to the node's ID, and the twin collapse in
	// resolveCandidates never merges on an unknown identity. Decoding a producer
	// that does not send the field leaves it empty — the intended
	// decode-compatible shape of an additive wire field.
	HostUUID  string   `json:"hostUuid,omitempty"`
	Host      string   `json:"host"`
	Port      int      `json:"port"`
	Addresses []string `json:"addresses"`
	TXT       []string `json:"txt"`
	// Models is the latest model inventory carried by the broker's discovery
	// snapshot, and it is a DEFERRAL source, not the authority: since R41 the
	// capacity record is the engine's complete self-statement, and nodeAdvertisesModel
	// consults this list only where capacity has no opinion — R35's first two
	// rows (no record, or a record whose Models is nil), which is the permanent
	// shape of Ollama, LM Studio, and vLLM nodes, plus manual and pre-attribution
	// peers that carry no capacity at all. This retention is the sanctioned
	// exception to the branch's one-canonical-path rule; the wire's flat union
	// is gone, and capacity (below) outranks this wherever both speak.
	Models []string `json:"models,omitempty"`
	// IP is the single canonical LAN address a consumer should dial/display for
	// this node, resolved via the shared netpick ranker: the node's
	// own ip= TXT if present, else the best-scored advertised IPv4. It is
	// stamped onto outbound node/* notifications only (see withPrimaryIP) so a
	// downstream consumer agrees on the same address the proxy routes to.
	IP string `json:"ip,omitempty"`
	// Capacity is this facade's engine's capacity record as the peer's directory
	// record reported it — the model inventory the engine stated about itself, plus
	// the saturation counters routing will one day read. Nil means the node states
	// NOTHING about this engine's capacity, and the three ways that arrives are
	// deliberately the same value: the record carried no capacity map at all (a
	// peer predating capacity, or the broker withholding it from a relay entry whose
	// host UUID is contested, where the address did not do the measuring), the map
	// carried no record for this engine (its reader is not installed on that host),
	// or this is a manual entry, which no capacity sweep ever reads. Only nil is
	// "no opinion"; a present record with a nil Models list is a different statement
	// (the inventory was not read) and a present record with an empty one is a third
	// (read, and this engine serves nothing). Pointed rather than a bare
	// EngineCapacity because a value type cannot hold the first of those three
	// without inventing a sentinel, and a sentinel a decoder can also produce by
	// accident is how an absent fact starts looking like a stated zero.
	//
	// Written in production only by the relay-snapshot projection
	// (subscribedToNode), which is the one place that knows which engine the record
	// belongs to: the map key on the wire is the authority and the record's own
	// Engine field is not guaranteed to survive a peer. node/add-manual decodes this
	// same struct, and the broker's manual payload (nvpair-ui-broker's
	// proxyManualNode) declares no capacity field, so a manual entry arrives with
	// none and is gated by the name inventory as it always was.
	Capacity *noderec.EngineCapacity `json:"capacity,omitempty"`
	// ClusterUUID is the relay peer's cluster principal (its mTLS cert UUID),
	// carried from the discovery DirectoryNode. Non-empty only for a clustered
	// peer; it is the key used to pin the peer's server cert when dialing its
	// promoted proxy over cluster mTLS. Whether we actually hold that pin is
	// resolved against the live mesh at routing time (resolveCandidates), never
	// cached here: a cached answer goes stale the moment a peer is paired or
	// removed. Internal routing metadata, not part of the proxy's outward node
	// contract.
	ClusterUUID string `json:"-"`
}

// providerIdentity returns the identity that makes two Node values entries for
// the same provider: the host's UUID when the node carries one, else the node's
// own ID. The fallback is deliberately the ID and never "": an unknown host
// identity must not merge with anything, and every node's ID is distinct within
// the merged discovery set. Used by resolveCandidates' twin collapse and by any
// owner counting that must see a manual entry shadowing a discovered record of
// the same machine as one provider.
func providerIdentity(n Node) string {
	if n.HostUUID != "" {
		return n.HostUUID
	}
	return n.ID
}

// withPrimaryIP returns a copy of the node with IP resolved by the shared ranker
// (netpick.Primary over its TXT + Addresses).
func (n Node) withPrimaryIP() Node {
	n.IP = netpick.Primary(n.TXT, n.Addresses)
	return n
}

// Discovery holds the proxy's routing targets: the relay-fed subscribed overlay
// and the user-added manual overlay.
type Discovery struct {
	localNode *Node

	mu          sync.RWMutex
	manualNodes map[string]Node
	// subscribedNodes are routing targets pushed down by the broker's discovery
	// relay (discovery:nodes snapshots for the ol service), keyed by node ID (the
	// directory instance name).
	subscribedNodes map[string]Node
}

func NewDiscovery() *Discovery {
	return &Discovery{
		manualNodes:     make(map[string]Node),
		subscribedNodes: make(map[string]Node),
	}
}

// Nodes returns the merged subscribed + manual node set (manual entries that
// aren't also present via the relay are appended).
func (d *Discovery) Nodes() []Node {
	d.mu.RLock()
	defer d.mu.RUnlock()
	out := make([]Node, 0, len(d.manualNodes)+len(d.subscribedNodes))
	seen := make(map[string]struct{}, len(d.subscribedNodes))
	if d.localNode != nil {
		out = append(out, d.localNodeLocked())
		seen[d.localNode.ID] = struct{}{}
	}
	for id, n := range d.subscribedNodes {
		if _, known := seen[id]; known {
			continue
		}
		out = append(out, n)
		seen[id] = struct{}{}
	}
	for id, n := range d.manualNodes {
		if _, exists := seen[id]; !exists {
			out = append(out, n)
		}
	}
	return out
}

// Has reports whether a node id is still present in either overlay. Used to
// watch an in-flight request's target: a node that has dropped out of discovery
// is not coming back to answer the attempt already sent to it.
func (d *Discovery) Has(id string) bool {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.localNode != nil && d.localNode.ID == id {
		return true
	}
	if _, ok := d.subscribedNodes[id]; ok {
		return true
	}
	_, ok := d.manualNodes[id]
	return ok
}

// Get returns the node the overlays currently hold for id — local first, then
// subscribed, then manual, the precedence Nodes() merges in — and reports false
// when neither overlay holds the id. This is the read the demotion stamp site
// judges saturation through: a candidate's resolve-time snapshot ages past
// belief while the attempt runs, and whether a node is saturated at demotion
// time is a fact about the node now. The lock discipline mirrors Has's: one
// RLock over the overlays, no nesting with any other lock.
func (d *Discovery) Get(id string) (Node, bool) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.localNode != nil && d.localNode.ID == id {
		return d.localNodeLocked(), true
	}
	if n, ok := d.subscribedNodes[id]; ok {
		return n, true
	}
	n, ok := d.manualNodes[id]
	return n, ok
}

// localNodeLocked projects the local node as the reads must report it. The
// broker-owned inventory projection never carries a capacity row, yet for a
// load-on-request engine it is the only copy of this host under that id: the
// relay's capacity-bearing record for the same host UUID is shadowed by the
// precedence Get and Nodes apply. The id collision can only mean this host's
// own UUID — the broker stamps the projection with its node id, the relay
// keys records by host UUID, and both name this machine — so the twin's row
// is this host's loopback measurement pointed at this host: inheriting it
// states a fact this host measured itself, while withholding it would read
// "no opinion" about an engine this very proxy answers for. The twin is
// replaced wholesale on every snapshot, so the merge always reads the newest
// sample. Relay-only: manual entries are user config and hold no capacity to
// inherit. The inherited pointer is the stored twin's, shared with every other
// read result and with the snapshot map: records are treated as immutable once
// stored (a new sample replaces the Node wholesale, nobody writes through the
// pointer), and that invariant is what keeps one shared pointer race-free. The
// caller must hold d.mu.
func (d *Discovery) localNodeLocked() Node {
	n := *d.localNode
	if n.Capacity == nil {
		if twin, ok := d.subscribedNodes[n.ID]; ok {
			n.Capacity = twin.Capacity
		}
	}
	return n
}

// SetSubscribed replaces the relay-fed routing overlay with the given set and
// reports what changed versus the previous set (keyed by node ID): nodes newly
// present, nodes whose routable details changed, and nodes that dropped out. The
// broker pushes the full filtered snapshot on every change, so the overlay is
// replaced wholesale; the returned diff lets the caller emit node/discovered|
// updated|removed so a consumer (the UI) learns which peers currently run this
// engine — the signal the proxy's own _nvpair-ollama browse provided before
// discovery was consolidated onto the relay. Manual nodes are a separate overlay
// and are untouched.
//
// The store is unconditional and the diff is only ever a decision about acting.
// A capacity-bearing node re-pushes its record roughly every two seconds with a
// newer receipt stamp and different counters, and nodeEqual ignores exactly those
// fields so a queue wobble cannot churn node/* events; if this function kept the
// previous Node whenever nodeEqual called the pair equal, the proxy's capacity
// counters would freeze at the last config change and every saturation reading
// downstream would be a statue. Nothing here may consult the diff before storing.
func (d *Discovery) SetSubscribed(nodes []Node) (discovered, updated, removed []Node) {
	d.mu.Lock()
	defer d.mu.Unlock()
	next := make(map[string]Node, len(nodes))
	for _, n := range nodes {
		next[n.ID] = n
		switch prev, ok := d.subscribedNodes[n.ID]; {
		case !ok:
			discovered = append(discovered, n)
		case !nodeEqual(prev, n):
			updated = append(updated, n)
		}
	}
	for id, prev := range d.subscribedNodes {
		if _, ok := next[id]; !ok {
			removed = append(removed, prev)
		}
	}
	d.subscribedNodes = next
	return discovered, updated, removed
}

// nodeEqual reports whether two routable Nodes carry the same routing/display
// identity — the fields a consumer dials or renders. A change in any of them
// warrants a node/updated.
//
// Capacity is compared by EngineCapacity.EqualConfig on purpose: which models an
// engine states, its slot ceiling and each model's share are routing facts a
// consumer must hear about, while SlotsInUse, QueueLength, InFlightEngine and the
// receipt stamp move on every ~2 s sample and must never announce a node change.
// That is a reason to stay quiet, never a reason to drop the sample: the caller
// stores whatever it was given and only uses this comparison to decide whether to
// act (see SetSubscribed).
func nodeEqual(a, b Node) bool {
	return a.ID == b.ID && a.Host == b.Host && a.Port == b.Port && a.IP == b.IP &&
		slices.Equal(a.Addresses, b.Addresses) && slices.Equal(a.TXT, b.TXT) &&
		slices.Equal(a.Models, b.Models) && capacityEqual(a.Capacity, b.Capacity)
}

// capacityEqual compares two nodes' capacity claims by their config facts, keeping
// "neither said anything" (both nil) equal and any change of mind — a claim
// appearing, disappearing, or moving — a change. A nil pointer is not compared with
// EqualConfig, because a zero EngineCapacity and a withheld record are different
// statements that must not be read as equal.
func capacityEqual(a, b *noderec.EngineCapacity) bool {
	if (a == nil) != (b == nil) {
		return false
	}
	return a == nil || a.EqualConfig(*b)
}

func (d *Discovery) AddManual(node Node) (added bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	_, exists := d.manualNodes[node.ID]
	d.manualNodes[node.ID] = node
	return !exists
}

func (d *Discovery) RemoveManual(id string) (removed bool) {
	d.mu.Lock()
	defer d.mu.Unlock()
	_, exists := d.manualNodes[id]
	if exists {
		delete(d.manualNodes, id)
	}
	return exists
}

func (d *Discovery) IsManual(id string) bool {
	d.mu.RLock()
	defer d.mu.RUnlock()
	_, exists := d.manualNodes[id]
	return exists
}

func (d *Discovery) SetLocal(node Node) {
	d.mu.Lock()
	defer d.mu.Unlock()
	node.Local = true
	node.Models = append([]string{}, node.Models...)
	d.localNode = &node
}

func (d *Discovery) LocalModels() ([]string, bool) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.localNode == nil {
		return nil, false
	}
	return append([]string{}, d.localNode.Models...), true
}
