// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"log/slog"
	"net"
	"net/http"
	"strconv"
	"time"

	"nvpair-shared/clustertrust"
	"nvpair-shared/noderec"
	"nvpair-shared/splitlisten"
)

// modelsPath is the LAN endpoint a peer's discovery daemon fetches to enrich a
// node's model list. Versioned so future remote engine operations can live
// alongside it under /v1.
const modelsPath = "/v1/models"

// engineCapacityPath is the LAN endpoint carrying this node's per-engine
// capacity — slot ceiling, occupancy, queue depth, and which models an engine
// serves — as the last capacity sweep recorded it. It is the consumer of the
// watch's cache: this node's scanner reads it to fill its own directory card and
// a peer's scanner reads it to fill this node's card on the other side of the
// pin gate. Consumers pull; nothing is pushed about it.
const engineCapacityPath = "/v1/engine-state"

// gatedSurface is one LAN route: its path and the handler both personalities
// serve. Declaring the two together is the point — a route cannot be registered
// ungated or tested for one gate and missed by the other.
type gatedSurface struct {
	path    string
	handler func(*Executor) http.Handler
}

// gatedSurfaces is every LAN route this service serves, and gatedMuxes
// registers both personalities from this one list. That is the real guarantee:
// a route cannot reach a mux without both gates wrapped around it, because there
// is no other way onto these muxes. What it does NOT buy is test coverage of the
// gated *handlers*: the gate checks in models_gate_test.go wrap a canned
// okHandler, so they prove the gates, not that a given route is behind them.
// TestGatedSurface_KeepsEveryRegisteredRouteBehindBothGates closes that gap by
// driving these muxes.
var gatedSurfaces = []gatedSurface{
	{modelsPath, func(exec *Executor) http.Handler { return modelsHandler(exec) }},
	{engineCapacityPath, func(exec *Executor) http.Handler { return engineCapacityHandler(exec) }},
}

// gatedMuxes builds the two personalities: the plaintext mux, whose every route
// is restricted to loopback, and the cluster mux, whose every route is restricted
// to pinned peers.
func gatedMuxes(exec *Executor, mesh *clustertrust.Mesh) (plain, cluster *http.ServeMux) {
	plain = http.NewServeMux()
	cluster = http.NewServeMux()
	for _, surface := range gatedSurfaces {
		handler := surface.handler(exec)
		plain.Handle(surface.path, loopbackOnly(handler))
		cluster.Handle(surface.path, requirePinnedPeer(mesh, handler))
	}
	return plain, cluster
}

// gatedSurfacePaths is gatedSurfaces' routes, for callers that need the paths
// rather than the handlers.
func gatedSurfacePaths() []string {
	paths := make([]string, 0, len(gatedSurfaces))
	for _, surface := range gatedSurfaces {
		paths = append(paths, surface.path)
	}
	return paths
}

// serveHTTP runs engine-manager's LAN read surfaces (the em service) on
// 0.0.0.0:port until ctx is cancelled, backed by exec: the model list and the
// per-engine capacity document. The model list moved off the mDNS TXT record
// (which couldn't hold an unbounded list) onto HTTP, and engine-manager owns
// both because it already owns engine state. A bind failure is non-fatal:
// engine management over stdio must keep working even if the LAN endpoint
// can't come up.
//
// A node's model inventory and its engine capacity are cluster data, so the LAN
// side is cluster mTLS: they tell anyone who asks which models this machine
// holds and how busy its engines are, inventory of the same kind the workload
// and error surfaces protect. Treating model names as non-sensitive because they
// used to ride in an mDNS TXT record was a blind spot — the TXT broadcast was
// itself the thing being replaced.
//
// One port carries both personalities, split by each connection's first byte:
//
//   - plain HTTP, restricted to loopback. This is how THIS node's own scanner
//     enriches its own card (it always dials 127.0.0.1 for self, both on publish
//     and on the periodic model refresh), and it must keep working when this node
//     belongs to no cluster — a standalone machine still has to show its own
//     models. A non-loopback plaintext caller is refused.
//   - cluster mTLS, restricted to pinned peers. The leaf is resolved per
//     handshake from live membership, so an unclustered node presents none and no
//     LAN caller gets in at all, and a node that joins starts serving its peers on
//     the same listener with no rebind.
func serveHTTP(ctx context.Context, port int, exec *Executor, mesh *clustertrust.Mesh) {
	addr := net.JoinHostPort("0.0.0.0", strconv.Itoa(port))

	plainMux, tlsMux := gatedMuxes(exec, mesh)

	ln, err := net.Listen("tcp", addr)
	if err != nil {
		slog.Warn("engine-manager HTTP endpoint disabled (bind failed)", "addr", addr, "err", err)
		return
	}
	split := splitlisten.New(ln)
	plainSrv := &http.Server{Handler: plainMux, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: clustertrust.PeerListenerIdleTimeout}
	tlsSrv := &http.Server{Handler: tlsMux, ReadHeaderTimeout: 10 * time.Second, IdleTimeout: clustertrust.PeerListenerIdleTimeout}

	context.AfterFunc(ctx, func() {
		shutCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = plainSrv.Shutdown(shutCtx)
		_ = tlsSrv.Shutdown(shutCtx)
		_ = split.Close()
	})
	slog.Info("serving engine LAN surfaces", "addr", addr, "paths", gatedSurfacePaths(),
		"clustered", mesh.Clustered())
	go serveOrWarn(tlsSrv, tls.NewListener(split.TLS(), mesh.ServerTLSConfig()))
	serveOrWarn(plainSrv, split.Plain())
}

func modelsHandler(exec *Executor) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		result, err := exec.modelsResult(r.Context())
		if err != nil {
			// The scanner keeps its last-good inventory on a non-200 reply.
			// A timed-out sweep must not look like an authoritative empty list.
			http.Error(w, "model inventory unavailable", http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		// {"models":[...union...],"modelsByEngine":{"ollama":[...],...},
		// "loadedByEngine":{"ollama":[...],...},"modelAliases":[...]} — the
		// flat union stays for existing consumers; modelsByEngine and
		// loadedByEngine are additive (omitempty, so absent when nothing
		// reports them). modelAliases carries this node's configured cluster
		// model aliases — broker-pushed, see Executor.SetModelAliases — read by
		// peer scanners to enrich this node's directory entry on the other side
		// of the pinned-mTLS gate.
		//
		// modelAliases does NOT share those two fields' omit rule: it is absent
		// only while the broker has delivered no document. A node that
		// configures none announces [], because the reading side's editor
		// replaces the whole list it shows and must not offer to do that over a
		// silence. Hence the pointer: an empty slice with omitempty would drop
		// the very case the empty list exists to state.
		aliases, reported := exec.modelAliasesSnapshot()
		var announced *[]noderec.ModelAlias
		if reported {
			announced = &aliases
		}
		announcement := struct {
			ModelsResult
			ModelAliases *[]noderec.ModelAlias `json:"modelAliases,omitempty"`
		}{ModelsResult: result, ModelAliases: announced}
		_ = json.NewEncoder(w).Encode(announcement)
	}
}

// engineCapacityDocument is /v1/engine-state's whole body.
type engineCapacityDocument struct {
	Engines map[string]noderec.EngineCapacity `json:"engines"`
}

// engineCapacityHandler answers with the capacity the watch last published.
// It reads no engine: a peer's fetch must not fan out into slot and props reads
// on this host's engines, and the sweep that produced the numbers already
// happened on the watch's own bounded, single-flight schedule. That also means
// there is nothing here to time out, so the route needs no deadline of its own.
func engineCapacityHandler(exec *Executor) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		samples := exec.capacitySnapshot()
		if samples == nil {
			// No sweep has completed since process start: this node has no
			// capacity to report, which is not the same claim as "no engine
			// here reports capacity". A consumer keeps its last-good record on
			// a non-200 reply, so answering 200 with an empty map here would
			// erase what a peer already knows about this host — the same rule
			// modelsResult states above for a timed-out model sweep.
			http.Error(w, "engine capacity unavailable", http.StatusServiceUnavailable)
			return
		}
		// An empty-but-present map is a completed sweep that found no installed
		// engines, and it answers 200: the host genuinely has nothing to report,
		// and that is information a router can act on.
		engines := make(map[string]noderec.EngineCapacity, len(samples))
		for engine, sample := range samples {
			engines[engine] = sample.toWire(engine)
		}
		w.Header().Set("Content-Type", "application/json")
		// {"engines":{"<engine>":{"slotsTotal":8,"slotsInUse":3,"queueLength":1,
		// "models":[{"name":"…","loaded":true,"slotsShare":8,"contextPerSlot":4096,
		// "inFlightEngine":3}],"observedAtUnix":N}}} — every unreported counter is
		// omitted rather than sent as 0, and "models":[] means the inventory was
		// read and serves nothing while "models":null means it was not read.
		// SlotsTotalArgs and the sample's engine-level per-slot context have no
		// field on the shared type and so cannot reach here.
		_ = json.NewEncoder(w).Encode(engineCapacityDocument{Engines: engines})
	}
}

// serveOrWarn runs srv on l, treating a normal shutdown (and the sub-listener
// closing under it) as success.
func serveOrWarn(srv *http.Server, l net.Listener) {
	if err := srv.Serve(l); err != nil && !errors.Is(err, http.ErrServerClosed) && !errors.Is(err, net.ErrClosed) {
		slog.Warn("engine-manager HTTP endpoint exited", "err", err)
	}
}

// loopbackOnly restricts h to callers on this machine. A LAN caller must use the
// mTLS personality instead, so plaintext access can never widen past the host
// that owns the engines.
func loopbackOnly(h http.Handler) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !isLoopbackRemote(r.RemoteAddr) {
			slog.Warn("rejected non-loopback plaintext model request; cluster peers must use mTLS",
				"remote", r.RemoteAddr, "path", r.URL.Path)
			http.Error(w, "forbidden: plaintext model requests are accepted only from loopback", http.StatusForbidden)
			return
		}
		h.ServeHTTP(w, r)
	}
}

// pinnedPeerHandler serves a request whose caller has already been verified,
// receiving that caller's cluster UUID.
type pinnedPeerHandler func(w http.ResponseWriter, r *http.Request, caller string)

// requirePinnedCaller gates h on cluster-peer mTLS: the authenticated caller
// must present a certificate this node currently pins. Membership and pins are
// re-derived first, so a cluster joined or left, or a peer paired or removed,
// after startup is reflected without a restart.
//
// Unconditional by design — not "if this node is clustered". VerifyClientPin is
// already false for a node that belongs to no cluster, so wrapping it in a
// membership test would be the one thing that could reopen the surface.
//
// It hands the verified identity to h so that a route needing the caller
// authorizes once, here, rather than re-verifying after reading a request body.
func requirePinnedCaller(mesh *clustertrust.Mesh, h pinnedPeerHandler) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		mesh.Refresh()
		caller, ok := mesh.VerifyClientPin(r)
		if !ok {
			http.Error(w, "forbidden: not a pinned cluster peer", http.StatusForbidden)
			return
		}
		h(w, r, caller)
	}
}

// requirePinnedPeer is requirePinnedCaller for routes that do not need the
// caller's identity.
func requirePinnedPeer(mesh *clustertrust.Mesh, h http.Handler) http.HandlerFunc {
	return requirePinnedCaller(mesh, func(w http.ResponseWriter, r *http.Request, _ string) {
		h.ServeHTTP(w, r)
	})
}

// isLoopbackRemote reports whether an http.Request RemoteAddr is a loopback
// address.
func isLoopbackRemote(remoteAddr string) bool {
	host, _, err := net.SplitHostPort(remoteAddr)
	if err != nil {
		host = remoteAddr
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}
