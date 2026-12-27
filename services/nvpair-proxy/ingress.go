// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"time"
)

const engineIdentityProbeHeader = "X-NVPAIR-Engine-Identity-Probe"

// healthCachePath is the one path the cluster ingress answers from a cached
// verdict: the health endpoint peer keepalives probe (amendment 4). Every
// other path is always forwarded — only this one has a sleep-defeating
// keepalive audience.
const healthCachePath = "/health"

// healthCacheWindow is how long a forwarded GET /health verdict is answered
// from cache without touching the engine. Peer keepalives are forwarded to the
// local engine several times a minute, and every forward resets
// --sleep-idle-seconds' idle timer, so a joined node never sleeps and stage
// 3/4's residency logic never sees honest cold state. The window is far
// shorter than any state a health verdict feeds and far longer than a
// keepalive interval.
//
// It is a var (not a const) only so a test can shorten it; production never
// reassigns it.
var healthCacheWindow = 15 * time.Second

// healthCache is the last verdict the engine itself produced for GET /health.
// Only statuses the engine actually produced land here: a transport failure
// never reaches the capture, so a dead engine is dialed again on the next
// probe instead of being answered from a stale verdict.
type healthCache struct {
	verdict int
	at      time.Time
}

// localBackend is the explicit loopback engine the cluster mTLS ingress
// forwards to. It is supplied by the broker over node/set-local-backend and is
// deliberately NOT sourced from the discovery overlay: a request that arrived
// over the LAN mTLS ingress can only ever be dumped on this node's own local
// engine, never re-routed to a peer, so the ingress path is strictly terminal
// and cannot recurse or amplify.
type localBackend struct {
	Engine        string `json:"engine"`
	Host          string `json:"host"`
	Port          int    `json:"port"`
	Healthy       bool   `json:"healthy"`
	LoadOnRequest bool   `json:"loadOnRequest,omitempty"`
}

// currentLocalBackend snapshots the configured local engine.
func (f *facade) currentLocalBackend() localBackend {
	f.backendMu.RLock()
	defer f.backendMu.RUnlock()
	return f.backend
}

// setLocalBackend records (or, with a zero port / unhealthy flag, effectively
// clears) the local engine this facade's ingress serves.
//
// A non-loopback host is rejected rather than stored. The ingress forwards a
// pin-authenticated peer's request straight here without consulting discovery,
// so an off-box host would turn this node into a relay to an address chosen by
// whoever can reach the control channel. The broker only ever sends 127.0.0.1;
// this is the same defence-in-depth re-validation setLoopbackAlias performs on
// the alias the broker sends it.
func (f *facade) setLocalBackend(b localBackend) error {
	if b.Host != "" && !isLoopbackHost(b.Host) {
		return fmt.Errorf("local backend host %q is not loopback", b.Host)
	}
	f.backendMu.Lock()
	defer f.backendMu.Unlock()
	if f.backend != b || !b.Healthy || !b.LoadOnRequest {
		f.invalidatePreparedModel()
	}
	f.backend = b
	return nil
}

// localBackendTarget returns the loopback URL of the current local engine, and
// false when none is set/healthy (the ingress then answers 503 rather than
// forwarding). The host defaults to 127.0.0.1, and setLocalBackend refuses to
// store anything that is not loopback, so this is always a loopback target.
func (f *facade) localBackendTarget() (*url.URL, bool) {
	b := f.currentLocalBackend()
	if b.Port <= 0 || (!b.Healthy && !b.LoadOnRequest) {
		return nil, false
	}
	host := b.Host
	if host == "" {
		host = "127.0.0.1"
	}
	return &url.URL{Scheme: "http", Host: net.JoinHostPort(host, strconv.Itoa(b.Port))}, true
}

// handlePlain is the plaintext personality: it accepts requests only from
// loopback and hands them to the full local router (handleHTTP). A non-loopback
// caller — any LAN peer — is refused; peers must use the mTLS ingress. This is
// what closes the former open-relay exposure (the listener still binds all
// interfaces for the TLS personality, but plaintext is loopback-only).
func (f *facade) handlePlain(w http.ResponseWriter, r *http.Request) {
	if !isLoopbackRemote(r.RemoteAddr) {
		slog.Warn("rejected non-loopback plaintext request; cluster peers must use mTLS",
			"remote", r.RemoteAddr, "method", r.Method, "path", r.URL.Path)
		writeIngressError(w, http.StatusForbidden, "loopback-only",
			"plaintext requests are accepted only from loopback; cluster peers must use the mTLS ingress")
		return
	}
	// Engine-manager marks its private identity/action requests so this
	// compatibility facade can never be mistaken for the local Ollama backend.
	if r.Header.Get(engineIdentityProbeHeader) == "1" {
		writeIngressError(w, http.StatusConflict, "proxy-facade",
			"the compatibility facade is not the "+f.profile.DisplayName+" engine")
		return
	}
	f.handleHTTP(w, r)
}

// handleClusterIngress is the LAN mTLS personality: it authenticates the caller
// against this node's cluster pins and, once the peer is a trusted cluster
// member, forwards the request straight to the local loopback engine — exactly
// like the local plaintext path, with no route filtering. The mTLS pin is the
// sole authorization boundary (a trusted peer is treated like a local client),
// so the two personalities stay behaviorally identical toward the engine. It
// never calls resolveCandidates, so a peer request cannot be re-routed onward.
func (f *facade) handleClusterIngress(w http.ResponseWriter, r *http.Request) {
	// Re-derive membership and pins per request so a cluster left, or a peer
	// paired or removed, after startup is reflected immediately without a proxy
	// restart — a removed peer must stop being accepted right away, which is the
	// whole point of the gate.
	f.host.mesh.Refresh()
	peer, ok := f.host.mesh.VerifyClientPin(r)
	if !ok {
		writeIngressError(w, http.StatusForbidden, "cluster-auth",
			"client certificate is not a pinned member of this node's cluster")
		return
	}
	if f.serveLocalAvailableModels(w, r) {
		return
	}
	target, ok := f.localBackendTarget()
	if !ok {
		writeIngressError(w, http.StatusServiceUnavailable, "no-local-backend",
			"no local inference backend is available on this node")
		return
	}
	slog.Debug("cluster ingress forwarding to local backend",
		"peer", peer, "method", r.Method, "path", r.URL.Path, "target", target.Host)
	if r.Method == http.MethodGet && r.URL.Path == healthCachePath {
		f.serveCachedHealthProbe(w, r, target)
		return
	}
	if f.profile.LoadOnRequest && f.currentLocalBackend().LoadOnRequest && isInferenceRequest(f.profile, r.Method, r.URL.Path) {
		body, model, err := bufferBodyAndModel(r, false)
		if err != nil {
			status, message := http.StatusBadRequest, "request body could not be read"
			if errors.Is(err, errBodyTooLarge) {
				status, message = http.StatusRequestEntityTooLarge, "request body exceeds 32 MiB limit"
			}
			writeIngressError(w, status, "request-body", message)
			return
		}
		if body != nil {
			r.Body = io.NopCloser(bytes.NewReader(body))
		}
		proxy := f.newLocalReverseProxy(target)
		copy := r.Clone(r.Context())
		copy.URL.Host = target.Host
		proxy.Transport = f.requestTransport(proxy.Transport, copy, model, nil)
		f.observePeerUsage(proxy, f.profile.usageDialect(r.Method, r.URL.Path, bodyRequestsStream(body)), model)
		proxy.ServeHTTP(w, r)
		return
	}
	f.reverseProxyToLocal(w, r, target)
}

// observePeerUsage attaches the usage tail filter to a peer-ingress proxy
// (ruling R2A-2 — the filter lives on resp.Body inside ModifyResponse on both
// streaming paths; statusCapture wraps the client writer and is not it).
//
// The peer path never injects: injection is a local-routing decision made in
// handleHTTP, and a request arriving over mTLS has already been injected (or
// not) by the proxy that sent it. So this filter only observes — it never
// strips. Stripping here would eat the usage tail the originating proxy's own
// filter still needs to parse and take back, and a tail the engine grew on
// its own belongs to the client either way.
//
// Ruling R2A-7: the ingress path parses usage and never reports an observation.
// This process did not dispatch the request, so the (engine, node, model)
// concurrency this proxy's ledger tracks says nothing about it, and the node id
// passed to the observer is empty because the process does not know its own
// cluster node id — inventing one would misattribute the sample. It still parses
// because the same filter code serves the streaming paths, and a parsed record
// with no registered attempt is dropped at the seam (see
// Proxy.noteRequestUsage).
func (f *facade) observePeerUsage(proxy *httputil.ReverseProxy, dialect usageDialect, model string) {
	if dialect == usageDialectNone {
		return
	}
	parser := f.host.usageObserver(dialect, f.profile.Name, "", model, f.host.nextUsageAttemptID.Add(1))
	proxy.ModifyResponse = func(resp *http.Response) error {
		resp.Body = &usageTail{rc: resp.Body, parser: parser, strip: false}
		return nil
	}
}

// reverseProxyToLocal streams the request to the local engine, preserving
// cancellation (the request context is the proxy's root context, so a client
// disconnect or shutdown tears down the upstream call and stops generation).
func (f *facade) reverseProxyToLocal(w http.ResponseWriter, r *http.Request, target *url.URL) {
	f.newLocalReverseProxy(target).ServeHTTP(w, r)
}

// serveCachedHealthProbe answers a forwarded GET /health from the cached
// verdict while it is fresh, and otherwise forwards it to the engine and
// caches the status the engine produced (amendment 4). The cached answer is
// the verdict alone — llama.cpp's and vLLM's /health bodies are empty, so
// there is nothing else a peer's probe needs. A transport failure is never
// cached: ModifyResponse only fires for a response the engine actually
// produced, so a dead engine is dialed again on the next probe rather than
// answered from a stale verdict — the failure a peer needs to see stays
// visible.
func (f *facade) serveCachedHealthProbe(w http.ResponseWriter, r *http.Request, target *url.URL) {
	if verdict, ok := f.takeHealthVerdict(); ok {
		w.WriteHeader(verdict)
		return
	}
	proxy := f.newLocalReverseProxy(target)
	verdict := 0
	proxy.ModifyResponse = func(resp *http.Response) error {
		verdict = resp.StatusCode
		return nil
	}
	proxy.ServeHTTP(w, r)
	if verdict != 0 {
		f.storeHealthVerdict(verdict)
	}
}

// takeHealthVerdict returns the cached /health verdict while it is fresh, and
// false once the window has passed or nothing has been cached yet.
func (f *facade) takeHealthVerdict() (int, bool) {
	f.healthMu.Lock()
	defer f.healthMu.Unlock()
	if f.health == nil || time.Since(f.health.at) >= healthCacheWindow {
		return 0, false
	}
	return f.health.verdict, true
}

// storeHealthVerdict records the verdict the engine just produced, stamping
// the start of its freshness window.
func (f *facade) storeHealthVerdict(verdict int) {
	f.healthMu.Lock()
	defer f.healthMu.Unlock()
	f.health = &healthCache{verdict: verdict, at: time.Now()}
}

func (f *facade) newLocalReverseProxy(target *url.URL) *httputil.ReverseProxy {
	return &httputil.ReverseProxy{
		Director: func(req *http.Request) {
			req.URL.Scheme = target.Scheme
			req.URL.Host = target.Host
			req.Host = target.Host
		},
		Transport: f.host.plainHTTPTransport(),
		ErrorHandler: func(ew http.ResponseWriter, _ *http.Request, err error) {
			slog.Warn("cluster ingress upstream error", "target", target.Host, "err", err)
			writeIngressError(ew, http.StatusBadGateway, "backend-error", "local inference backend error")
		},
	}
}

// isLoopbackRemote reports whether an http.Request RemoteAddr (host:port) is a
// loopback address (127.0.0.0/8 or ::1). An unparseable/empty RemoteAddr is not
// loopback, so it fails closed.
func isLoopbackRemote(remoteAddr string) bool {
	host, _, err := net.SplitHostPort(remoteAddr)
	if err != nil {
		host = remoteAddr
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// writeIngressError returns the actual failure without granting browser permissions.
func writeIngressError(w http.ResponseWriter, status int, code, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	body, err := json.Marshal(map[string]string{"error": msg, "code": code})
	if err != nil {
		body = []byte(`{"error":"ingress error"}`)
	}
	_, _ = w.Write(body)
}
