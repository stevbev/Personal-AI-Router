// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"maps"
	"net"
	"net/http"
	"slices"
	"strconv"
	"sync"
	"time"

	"nvpair-shared/httpcon"
	"nvpair-shared/noderec"
)

// engineCapacityPath is the GET path of the engine-manager capacity document,
// {"engines":{"<engine-id>":{…}}}. The producer names the same string
// engineCapacityPath in nvpair-engine-manager/httpserver.go; no compile-time
// tie binds the two, so services/tests/capacity_http_test.go stands a real
// scanner against a stub that answers only this path and fails the rename
// there rather than silently reporting nothing forever.
const engineCapacityPath = "/v1/engine-state"

// capacityFetchTimeout bounds one capacity read from dial through body decode.
// It must stay under the 2 s telemetry tick the fetch rides so a wedged peer
// costs at most part of one sweep instead of delaying the next dispatch, and
// far above any honest answer: engine-manager's capacity handler reads no
// engine, it relays the last published sweep, so a fetch that takes this long
// means the endpoint is gone rather than slow. The per-request context enforces
// it independently of the pooled client's models-length timeout budget.
const capacityFetchTimeout = 1500 * time.Millisecond

// capacityMaxResponseBytes bounds the capacity body. Each engine's record
// carries its model rows, so this exceeds the few hundred bytes one host
// reports by orders of magnitude while staying far below the 16 MiB bound the
// /v1/models read allows.
const capacityMaxResponseBytes = 256 << 10

// fetchEngineCapacity reads one engine-manager's capacity document. The
// transport is exactly fetchModels' — the pinned per-peer mTLS pool or, for
// this host's own engine-manager, loopback HTTP — because capacity answers from
// the same service, port, and trust domain, and there is deliberately no
// plaintext fallback for a peer. The document decodes straight into the shared
// noderec.EngineCapacity records: no local mirror struct exists to drift, and
// the decoder's own fidelity is what keeps "models":[] distinct from
// "models":null and an absent engine key distinct from both. Each record is
// named from its map key, since the map key is the authority and the wire
// value carries no engine field, and stamped with local receipt time so a
// peer's clock cannot make its capacity look fresher than it is.
func (d *daemon) fetchEngineCapacity(ctx context.Context, ip string, port int, clusterUUID string) (capacitySample, bool) {
	client, scheme, ok := d.modelsClient(ip, clusterUUID)
	if !ok {
		slog.Debug("capacity enrichment skipped: peer is not a pinned cluster member",
			"ip", ip, "clusterUuid", clusterUUID)
		return capacitySample{}, false
	}
	url := scheme + "://" + net.JoinHostPort(ip, strconv.Itoa(port)) + engineCapacityPath
	requestCtx, cancel := context.WithTimeout(ctx, capacityFetchTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(requestCtx, http.MethodGet, url, nil)
	if err != nil {
		return capacitySample{}, false
	}
	resp, err := client.Do(req)
	if err != nil {
		slog.Debug("capacity enrichment failed", "ip", ip, "url", url, "err", err)
		return capacitySample{}, false
	}
	defer httpcon.DrainAndClose(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return capacitySample{}, false
	}
	// A 200 whose body carries `"engines":null` — or no `engines` key at all —
	// decodes successfully into a nil map, and that is a *successful* all-unknown
	// sweep, not a failure: engine-manager answered, and its answer is that this
	// sweep read no engine. applyCapacity stores it, so a previously populated
	// map is replaced by nil, which is ruling R25's mode (b): a producer that is
	// answering and says it has nothing replaces a stale number, because routing
	// must never see an old ceiling as fresh. Retention is mode (a) only, for a
	// sweep that failed or timed out — and that one never gets here, since the
	// false return below leaves the record untouched. So nil here means "read,
	// and nothing was read"; it is never a repair, and nothing promotes it to an
	// empty map, which would mean "read, and every engine serves nothing".
	var document struct {
		Engines map[string]noderec.EngineCapacity `json:"engines"`
	}
	reader := io.LimitReader(resp.Body, capacityMaxResponseBytes)
	if err := json.NewDecoder(reader).Decode(&document); err != nil {
		return capacitySample{}, false
	}
	sample := capacitySample{byEngine: document.Engines}
	if scheme == "https" {
		d.mesh.Refresh()
		if resp.TLS == nil || len(resp.TLS.PeerCertificates) == 0 || !d.mesh.VerifyPeerCertificate(clusterUUID, resp.TLS.PeerCertificates[0]) {
			return capacitySample{}, false
		}
		sample.certificate = resp.TLS.PeerCertificates[0]
	}
	received := time.Now().Unix()
	for engine, record := range sample.byEngine {
		record.Engine = engine
		record.ObservedAtUnix = received
		sample.byEngine[engine] = record
	}
	return sample, true
}

// dispatchCapacity claims each due engine-manager capacity read through the
// capacity retry gate and starts it on the telemetry loop's bounded workers.
// It shares that loop's 2 s jittered tick — peers cannot synchronize onto one
// peer's port — but not its retry gate or address memory, for the same reason
// the telemetry and preview gates are separate: different endpoints fail on
// different schedules and must not back each other off. This host's own
// record is a target like any other; its answer, read over loopback, is what
// this node's own owner gate consumes first.
func (d *daemon) dispatchCapacity(ctx context.Context, now time.Time, sem chan struct{}, workers *sync.WaitGroup) {
	for _, target := range d.dir.snapshot(noderec.ServiceEngineManager) {
		if target.IP == "" ||
			(target.IdentityVerification != noderec.IdentityLocal && target.IdentityVerification != noderec.IdentityPinned) {
			continue // unverified announcements are never capacity sources
		}
		// Keep the addresses and endpoint from this sweep even while a previous
		// worker holds the last permit and newer inventory replaces the directory.
		target.IPs = slices.Clone(target.CandidateIPs())
		target.Services = maps.Clone(target.Services)
		hosts := target.CandidateIPs()
		if d.reg != nil && target.HostUUID == d.reg.record().HostUUID {
			hosts = []string{loopbackHost}
		}
		if len(hosts) == 0 {
			continue
		}
		targetKey := telemetryTargetKey(hosts, target.Services[noderec.ServiceEngineManager].Port)
		token, due := d.capacityRetries.claim(target.HostUUID, targetKey, now)
		if !due {
			continue
		}
		workers.Go(func() {
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				d.capacityRetries.finish(target.HostUUID, token, true, time.Now())
				return
			}
			// The gate's ok is "the attempt got a trustworthy answer", the same
			// contract dispatchTelemetry uses, not "the directory changed":
			// scoring a successful-but-unchanged read as a failure would drive a
			// healthy cluster's capacity reads back to the 30 s retry ceiling.
			ok := d.refreshNodeCapacityOnce(ctx, target)
			if ctx.Err() != nil {
				ok = true
			}
			d.capacityRetries.finish(target.HostUUID, token, ok, time.Now())
		})
	}
}

// refreshNodeCapacityOnce fetches one target's capacity document and replaces
// the directory record's whole per-engine capacity map with it. It mirrors
// refreshNodeModels exactly — the remembered-address dial, the local loopback
// special case, and the proof, record, and certificate rechecks under peerMu
// before the guarded write — because capacity rides the same trust path and
// must not be able to authenticate less strictly than the inventories do. Only
// a valid apply of a local record refreshes the cache publication folds back.
//
// The bool is the retry gate's `ok`: whether this attempt got a trustworthy
// answer and landed it, which is what refreshNodeTelemetryCandidates returns
// too. It is deliberately not "did the directory change" — publish-or-not is
// decided inside, by applyCapacity — because finish(ok=false) starts the
// exponential backoff (4 s, 8 s, 16 s, 30 s cap) and claim refuses every later
// fetch until then. Answering with `changed` would score a healthy peer whose
// counters merely kept moving as a failing one, and with them steady, score
// literally every fetch as a failure: the cluster working correctly would decay
// this loop to one fetch per 30 s per node. A false return here means the fetch
// failed, the node left the directory, the peer's proof no longer holds, or the
// record moved to another endpoint while the fetch ran.
func (d *daemon) refreshNodeCapacityOnce(ctx context.Context, target noderec.DirectoryNode) bool {
	if _, present := d.dir.get(target.HostUUID); !present {
		return false
	}
	hosts := target.CandidateIPs()
	emPort := target.Services[noderec.ServiceEngineManager].Port
	clusterUUID := target.ClusterUUID
	if d.reg != nil && target.HostUUID == d.reg.record().HostUUID {
		hosts = []string{loopbackHost}
		clusterUUID = ""
	}
	ask := func(host string) (capacitySample, bool) {
		return d.fetchEngineCapacity(ctx, host, emPort, clusterUUID)
	}
	key := hostKey{recordKey: target.HostUUID, service: noderec.ServiceEngineManager}
	_, sample, fetched := askRemembered(&d.capacityHosts, key, hosts, ask)
	if !fetched {
		return false
	}
	d.peerMu.Lock()
	defer d.peerMu.Unlock()
	d.mesh.Refresh()
	if current, present := d.dir.get(target.HostUUID); present && current.IdentityVerification == noderec.IdentityPinned {
		if current.ClusterUUID != clusterUUID ||
			current.DiscoveryRecordID != target.DiscoveryRecordID ||
			!d.currentPeerRecord(current) ||
			!slices.Equal(current.CandidateIPs(), hosts) ||
			!d.mesh.VerifyPeerCertificate(clusterUUID, sample.certificate) {
			return false
		}
	}
	node, changed, valid := d.dir.applyCapacity(target.HostUUID, target.IP, emPort, sample.byEngine)
	if !valid {
		return false
	}
	if node.IdentityVerification == noderec.IdentityLocal {
		// The cache and the directory record deliberately hold the same map, as
		// localModels does: this is the only place either is written from, and
		// every writer of CapacityByEngine replaces the whole map with a fresh
		// sweep's answer (applyCapacity stores the decoder's map, promote and
		// publishSelfLocked only move references). Nothing mutates a stored
		// capacity map or one of its records in place, so folding the cached
		// reference into a rebuilt local record cannot show a torn or partially
		// updated sweep. A writer that edited in place would have to clone here.
		//
		// The port stamp is written with the answer it describes: this fetch
		// asked target's engine-manager at emPort, so the cache is that
		// endpoint's answer and publication compares this stamp with whatever
		// port the local record advertises when it folds the cache back.
		d.localCapacity = sample.byEngine
		d.localCapacityPort = emPort
	}
	if changed {
		codec := d.codec
		d.queuePublication(publicationKey(noderec.NotifyNodeUpdated, node.DiscoveryRecordID), func() {
			emitNodeEvent(codec, noderec.NotifyNodeUpdated, node)
		})
	}
	// The answer arrived and was stored: this attempt succeeded whether or not
	// it was different enough to republish.
	return true
}
