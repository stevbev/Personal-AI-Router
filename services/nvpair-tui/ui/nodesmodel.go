// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"maps"
	"net"
	"sort"
	"strings"
	"time"

	"nvpair-shared/noderec"
)

// Being listed and being reachable are different facts: a cluster member that
// has gone away stays in the roster, and showing it without that distinction is
// what made departed peers look present. What decides reachability is the
// backend's own eviction — see discoveredPresence, which deliberately keeps no
// timer of its own.

// nodePresence is whether PAIR can currently reach a node.
type nodePresence int

const (
	// presenceUnknown is a node we have no liveness evidence for either way —
	// a roster member that discovery has never reported and no probe covers.
	presenceUnknown nodePresence = iota
	presenceOnline
	presenceOffline
)

func (p nodePresence) String() string {
	switch p {
	case presenceOnline:
		return "Online"
	case presenceOffline:
		return "Offline"
	default:
		return "Unknown"
	}
}

// nodeMembership is a node's relationship to our cluster. It is deliberately
// separate from presence: the old single STATUS column conflated "we trust
// this node" with "this node is up", so a departed member read as Connected.
type nodeMembership int

const (
	// membershipNone is a standalone node — the only kind that can be invited.
	membershipNone nodeMembership = iota
	membershipMember
	membershipPending
	// membershipForeign is a node that belongs to some other cluster. It must
	// leave that one before it can pair with us.
	membershipForeign
)

func (m nodeMembership) String() string {
	switch m {
	case membershipMember:
		return "Member"
	case membershipPending:
		return "Pending"
	case membershipForeign:
		return "Other cluster"
	default:
		return "-"
	}
}

// invitable reports whether an invite to this node could succeed. An existing
// relationship — ours or another cluster's — must be removed first, and the
// peer rejects the attempt either way, so the UI declines to send it.
func (m nodeMembership) invitable() bool {
	return m == membershipNone
}

// relationship describes a membership in a sentence.
//
// String is a table cell — "Member", "Other cluster" — and lowercasing it into
// prose produced "peer is already other cluster". A column label and a clause
// are not the same text.
func (m nodeMembership) relationship() string {
	switch m {
	case membershipMember:
		return "a member of this cluster"
	case membershipPending:
		return "part-way through pairing"
	case membershipForeign:
		return "in another cluster"
	default:
		return "unrelated to this cluster"
	}
}

// nodeRow is one machine as the Nodes tab presents it, merged from the three
// feeds that each hold part of the picture:
//
//   - discovery — liveness, address, and model inventory (AvailableNode)
//   - cluster   — membership state for peers we have paired with
//   - manual    — user-added entries discovery cannot see, plus their probes
//
// Verified host identities join matching feeds. Unverified discoveries retain
// separate record keys, and unverified manual configurations retain manual keys.
type nodeRow struct {
	identityVerification noderec.IdentityVerification
	key                  string
	name                 string
	address              string
	// addresses is every address the node published, ranked by the node itself
	// with address first, retained for filtering and display. Workers own
	// connection attempts and hardware address failover.
	addresses []string
	port      int

	presence   nodePresence
	membership nodeMembership
	self       bool

	// manualIDs are the handles node/remove needs, one per manual entry that
	// merged into this row: the same machine can be added twice, once by
	// hostname and once by IP. Empty unless the node was added by hand.
	manualIDs []string
	// Hardware comes from the broker for every source, including manual entries.
	info           *noderec.NodeInfo
	infoReceivedAt time.Time

	modelsByEngine     map[string][]string
	loadedByEngine     map[string][]string
	downloadedByEngine map[string][]string
	// capacityByEngine carries each engine's structured capacity record as
	// the discovery snapshot delivered it, keyed by engine-manager name. The
	// row keeps it whole — counters and receipt stamp included — so the row
	// mirrors what the producer published; the views that render it read only
	// the config facts, and the counters stay hidden until stage 4.
	capacityByEngine map[string]noderec.EngineCapacity
}

// modelCount is the number of distinct models the node advertises.
//
// Each engine is read from exactly one source — its capacity rows when the
// scanner reported an inventory, otherwise its name list — the same exclusive
// ladder DirectoryNode.EngineModels documents and the desktop bridge mirrors,
// so the two clients cannot disagree about this number. A row is a model the
// engine lists, cold included: an on-disk GGUF with no child process was in
// the old name lists and R41 keeps it in the rows, and the display limit here
// hides slot counts, not listed models. A node whose engines carry no rows —
// Ollama and LM Studio permanently, every engine on a pre-capacity peer — is
// counted from the per-engine lists; a node with neither rows nor attribution
// advertises nothing, because the directory keeps no cross-engine union to
// count instead.
func (n nodeRow) modelCount() int {
	engines := make(map[string]struct{}, len(n.capacityByEngine)+len(n.modelsByEngine))
	for engine := range n.capacityByEngine {
		engines[engine] = struct{}{}
	}
	for engine := range n.modelsByEngine {
		engines[engine] = struct{}{}
	}
	seen := make(map[string]struct{}, len(engines))
	for engine := range engines {
		for _, name := range n.engineModelNames(engine) {
			seen[name] = struct{}{}
		}
	}
	return len(seen)
}

// engineModelNames is one engine's model list under the exclusive ladder: the
// capacity rows when the record states its inventory (Models non-nil), the
// per-engine name list otherwise — a missing key there means this engine
// serves nothing, NOT a cross-engine answer. Within a present record, Models
// nil means "not read" and defers; an empty list is the engine's authoritative
// "serves nothing" and does not (ruling R35's table). There is no union
// behind the ladder: the record keeps no cross-engine list, so an engine
// that neither states rows nor is attributed simply has nothing to report.
func (n nodeRow) engineModelNames(engine string) []string {
	if record, ok := n.capacityByEngine[engine]; ok && record.Models != nil {
		names := make([]string, 0, len(record.Models))
		for _, entry := range record.Models {
			names = append(names, entry.Name)
		}
		return names
	}
	return n.modelsByEngine[engine]
}

// sameCapacityConfig reports whether two per-engine capacity maps state the
// same config facts. The model table renders config — names and residency —
// so that is the only comparison allowed to schedule a repaint; counters and
// the receipt stamp move every sweep (ruling R36) and must not churn the
// screen. This is the screen-local twin of the store-versus-publish split in
// the scanner's applyCapacity: keep every record, act on config differences.
func sameCapacityConfig(a, b map[string]noderec.EngineCapacity) bool {
	return maps.EqualFunc(a, b, noderec.EngineCapacity.EqualConfig)
}

// nodeFeeds is the raw input to a merge: one snapshot from each source.
type nodeFeeds struct {
	discovered []availableNode
	members    []clusterNode
	manual     []manualNode
	selfUUID   string
}

// mergeNodes folds the three feeds into the unified list the Nodes tab renders.
//
// Discovery is the base layer because it carries the richest record. The
// cluster roster then contributes membership and, critically, keeps a member
// listed even when discovery has dropped it — that node is offline, not gone.
// Manual entries join matching authenticated host identities. Names and shared
// addresses never join unverified discoveries to those records.
func mergeNodes(in nodeFeeds) []nodeRow {
	byKey := make(map[string]*nodeRow, len(in.discovered)+len(in.members)+len(in.manual))
	order := make([]string, 0, len(byKey))

	get := func(key string) *nodeRow {
		if row, ok := byKey[key]; ok {
			return row
		}
		row := &nodeRow{key: key}
		byKey[key] = row
		order = append(order, key)
		return row
	}

	for _, d := range in.discovered {
		row := get(d.nodeKey())
		row.identityVerification = d.IdentityVerification
		row.name = d.Name
		row.address = d.IPAddress
		row.addresses = candidateAddresses(d)
		row.port = d.Port
		row.modelsByEngine = d.ModelsByEngine
		row.loadedByEngine = d.LoadedByEngine
		row.downloadedByEngine = d.DownloadedByEngine
		row.capacityByEngine = d.CapacityByEngine
		row.info = d.Info
		row.infoReceivedAt = d.infoReceivedAt
		row.presence = discoveredPresence(d)
		switch {
		case d.Trusted && d.IdentityVerification != noderec.IdentityUnverified:
			row.membership = membershipMember
		case d.Clustered:
			row.membership = membershipForeign
		}
	}

	for _, m := range in.members {
		key := m.NodeUUID
		if key == "" {
			key = m.ID
		}
		row := get(key)
		if row.name == "" {
			row.name = m.Name
		}
		if row.address == "" {
			row.address = m.IPAddress
			row.port = m.Port
		}
		row.membership = memberMembership(m.State)
		// A member discovery has not reported is listed but unreachable; one it
		// did report keeps the presence computed above. Unknown is precisely
		// "no feed has graded this row", since every discovered node gets a
		// verdict and so does every probed manual entry.
		if row.presence == presenceUnknown {
			row.presence = presenceOffline
		}
	}

	for _, m := range in.manual {
		row := matchManual(byKey, m)
		if row == nil {
			row = get("manual:" + m.ID)
			row.name = m.Name
			row.address = m.Address
		}
		row.manualIDs = append(row.manualIDs, m.ID)
		if row.name == "" {
			row.name = m.Address
		}
		// Where the probe actually reached node-info, for a row discovery has
		// not already given a port to.
		if row.port == 0 {
			row.port = m.NodeInfoPort
		}
		// A probe is direct evidence and outranks discovery silence: a node on
		// a network that filters multicast is reachable but never announced.
		// Any service answering counts — a host running only LM Studio is as
		// reachable as one running Ollama.
		if m.answered() {
			row.presence = presenceOnline
		} else if row.presence == presenceUnknown {
			row.presence = presenceOffline
		}
	}

	if in.selfUUID != "" {
		if row, ok := byKey[in.selfUUID]; ok {
			row.self = true
			row.presence = presenceOnline
		}
	}

	rows := make([]nodeRow, 0, len(order))
	for _, key := range order {
		rows = append(rows, *byKey[key])
	}
	sortNodeRows(rows)
	return rows
}

// filterNodeRows narrows a node list to those matching a case-insensitive
// substring of the name or any of the node's addresses.
//
// Addresses are included because half of what an operator knows a machine by is
// its IP — especially the ones added by address in the first place, which may
// carry a name they have never seen.
func filterNodeRows(rows []nodeRow, filter string) []nodeRow {
	needle := strings.ToLower(strings.TrimSpace(filter))
	if needle == "" {
		return rows
	}
	out := make([]nodeRow, 0, len(rows))
	for _, n := range rows {
		if nodeMatchesFilter(n, needle) {
			out = append(out, n)
		}
	}
	return out
}

// nodeMatchesFilter reports whether one row matches an already-lowercased needle.
func nodeMatchesFilter(n nodeRow, needle string) bool {
	if strings.Contains(strings.ToLower(n.name), needle) {
		return true
	}
	if strings.Contains(strings.ToLower(n.address), needle) {
		return true
	}
	for _, a := range n.addresses {
		if strings.Contains(strings.ToLower(a), needle) {
			return true
		}
	}
	return false
}

// candidateAddresses is the node's addresses in the order it ranked them, with
// its primary first and duplicates removed. The broker omits the list entirely
// when a node published a single address, so that case falls back to it.
func candidateAddresses(d availableNode) []string {
	out := make([]string, 0, len(d.IPAddresses)+1)
	seen := make(map[string]bool, len(d.IPAddresses)+1)
	for _, a := range append([]string{d.IPAddress}, d.IPAddresses...) {
		a = strings.TrimSpace(a)
		if a == "" || seen[a] {
			continue
		}
		seen[a] = true
		out = append(out, a)
	}
	return out
}

// matchManual joins only authenticated host identities. Configuration keys
// otherwise remain independent of names, addresses, and unverified UUID claims.
func matchManual(byKey map[string]*nodeRow, m manualNode) *nodeRow {
	if m.IdentityVerification == noderec.IdentityPinned && m.HostUUID != "" {
		return byKey[m.HostUUID]
	}
	return byKey["manual:"+m.ID]
}

// normalizeHost reduces an address to a comparable host: trimmed, lowercased,
// and without a port.
func normalizeHost(address string) string {
	host := strings.TrimSpace(address)
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	}
	return strings.ToLower(host)
}

// discoveredPresence grades a node that appears in the broker's discovery
// snapshot: reachable if it has somewhere to be reached.
//
// Scanner expires missed mDNS observations independently of verified peers,
// which it retains using recent authenticated inventory or inference activity.
// The broker owns presence, so this client follows its snapshot without another
// expiry timer. lastSeen describes record changes rather than availability.
//
// This is also what the desktop app does, which matters because the two should
// not disagree about whether a machine is up. Its rule is
// `anyEngineUp(node) || node.nodeInfoUp`, where nodeInfoUp begins as
// `Boolean(ipAddress) && port > 0` from the same snapshot and goes false only
// when the broker drops the node. Hardware refreshes are independently owned by
// the services, and their failure does not demote a node in either client.
func discoveredPresence(n availableNode) nodePresence {
	if n.IPAddress == "" || n.Port <= 0 {
		return presenceOffline
	}
	return presenceOnline
}

// memberMembership maps a cluster roster state onto the membership shown. The
// manager reports intermediate states while a join is settling; anything that
// is not clearly established reads as pending rather than as a full member.
func memberMembership(state string) nodeMembership {
	switch strings.ToLower(state) {
	case "joined", "active", "connected", "trusted", "member":
		return membershipMember
	case "":
		return membershipMember
	default:
		return membershipPending
	}
}

// sortNodeRows orders the table: this machine first, then reachable nodes, then
// by name. Rows are keyed rather than indexed by the view, so re-ordering as
// state changes does not move the operator's selection.
func sortNodeRows(rows []nodeRow) {
	sort.SliceStable(rows, func(i, j int) bool {
		a, b := rows[i], rows[j]
		if a.self != b.self {
			return a.self
		}
		if (a.presence == presenceOnline) != (b.presence == presenceOnline) {
			return a.presence == presenceOnline
		}
		return strings.ToLower(a.name) < strings.ToLower(b.name)
	})
}
