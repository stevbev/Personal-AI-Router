// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/clustertrust"
	"nvpair-shared/clustertrusttest"
)

const (
	healthTestCallerUUID  = "e06b1ef9-9e59-43e7-8658-49a60a74e7f7"
	healthTestServingUUID = "f8beb748-b1a9-4e7e-8c03-ecb90e2e7da2"
)

// healthCluster stands up the serving side of a cluster-mTLS ingress in front
// of a fake engine, plus the caller-side mesh a pinned peer dials with. The
// ingress is the real handleClusterIngress over real mTLS, so the tests drive
// exactly the path a peer keepalive takes: pin-authenticated request in,
// loopback engine out.
func healthCluster(t *testing.T, engine http.HandlerFunc) (*facade, *http.Client, string) {
	t.Helper()
	callerDir, servingDir := t.TempDir(), t.TempDir()
	clustertrusttest.WriteKeypair(t, callerDir, healthTestCallerUUID)
	clustertrusttest.WriteAdmission(t, callerDir, "cluster", 1)
	clustertrusttest.WriteKeypair(t, servingDir, healthTestServingUUID)
	clustertrusttest.WriteAdmission(t, servingDir, "cluster", 1)
	pinExactCert(t, callerDir, servingDir, healthTestServingUUID)
	pinExactCert(t, servingDir, callerDir, healthTestCallerUUID)

	fakeEngine := httptest.NewServer(engine)
	t.Cleanup(fakeEngine.Close)
	engineURL, err := url.Parse(fakeEngine.URL)
	require.NoError(t, err)
	enginePort, err := strconv.Atoi(engineURL.Port())
	require.NoError(t, err)

	profile, ok := profileFor("llamacpp")
	require.True(t, ok)
	proxy := NewProxy(NewCodec(rwNop{}))
	f := newFacade(proxy, profile, NewDiscovery(), profile.StandalonePort)
	proxy.facades = map[string]*facade{profile.Name: f}
	require.NoError(t, f.setLocalBackend(localBackend{Engine: profile.Name, Host: "127.0.0.1", Port: enginePort, Healthy: true}))
	t.Cleanup(proxy.closeIdleTransports)

	servingMesh := clustertrust.Open(servingDir)
	proxy.mesh = servingMesh
	ingress := httptest.NewUnstartedServer(http.HandlerFunc(f.handleClusterIngress))
	ingress.TLS = servingMesh.ServerTLSConfig()
	ingress.StartTLS()
	t.Cleanup(ingress.Close)

	callerMesh := clustertrust.Open(callerDir)
	tlsCfg, ok := callerMesh.ClientTLSConfig(healthTestServingUUID)
	require.True(t, ok, "caller mesh must pin the serving node")
	client := &http.Client{Transport: &http.Transport{TLSClientConfig: tlsCfg}, Timeout: 5 * time.Second}
	return f, client, ingress.URL
}

// pinExactCert pins source's actual node certificate into destination, the way
// a completed pairing lands a peer's real leaf. clustertrusttest.Join's fresh
// mint would not match the serving node's own keypair, so the pin has to be
// the certificate the ingress will really present.
func pinExactCert(t *testing.T, destination, source, peerUUID string) {
	t.Helper()
	certPEM, err := os.ReadFile(filepath.Join(source, "node.crt"))
	require.NoError(t, err)
	clustertrusttest.WritePeerPinFromCertificate(t, destination, peerUUID, certPEM)
}

// TestHealth_CachedWithinWindowDoesNotTouchEngine is amendment 4's pin: a
// forwarded GET /health inside the cache window is answered without the engine
// being touched, so peer keepalives stop resetting --sleep-idle-seconds' idle
// timer on a joined node. Two probes a second apart reach the engine once and
// both answer 200.
func TestHealth_CachedWithinWindowDoesNotTouchEngine(t *testing.T) {
	var hits atomic.Int32
	_, client, ingressURL := healthCluster(t, func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "/health", r.URL.Path, "probed path")
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	})

	for range 2 {
		resp, err := client.Get(ingressURL + "/health")
		require.NoError(t, err)
		assert.Equal(t, http.StatusOK, resp.StatusCode, "both probes answer 200")
		require.NoError(t, resp.Body.Close())
		time.Sleep(time.Second)
	}

	assert.Equal(t, int32(1), hits.Load(), "the second probe must be answered from the cached verdict, not the engine")
}

// TestHealth_ExpiredWindowRefetches: once the window has passed the cached
// verdict is stale and the next probe must reach the engine again. The cache
// bounds keepalive wakeups; it does not freeze the health answer forever.
func TestHealth_ExpiredWindowRefetches(t *testing.T) {
	original := healthCacheWindow
	healthCacheWindow = 100 * time.Millisecond
	t.Cleanup(func() { healthCacheWindow = original })

	var hits atomic.Int32
	_, client, ingressURL := healthCluster(t, func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusOK)
	})

	resp, err := client.Get(ingressURL + "/health")
	require.NoError(t, err)
	assert.Equal(t, http.StatusOK, resp.StatusCode, "first probe")
	require.NoError(t, resp.Body.Close())

	time.Sleep(150 * time.Millisecond)

	resp, err = client.Get(ingressURL + "/health")
	require.NoError(t, err)
	assert.Equal(t, http.StatusOK, resp.StatusCode, "second probe")
	require.NoError(t, resp.Body.Close())

	assert.Equal(t, int32(2), hits.Load(), "an expired window must refetch from the engine")
}

// TestReapLedgers_DropsIdlePeaksKeepsLive pins amendment 5's bound: the
// measurement ledgers shed entries that have gone idle, never ones still
// counting, and never the reservation ledgers beside them.
func TestReapLedgers_DropsIdlePeaksKeepsLive(t *testing.T) {
	p := NewProxy(NewCodec(rwNop{}))
	now := time.Now()

	live := dispatchPair{engine: "llamacpp", nodeID: "node-live", model: "m-live"}
	fresh := dispatchPair{engine: "llamacpp", nodeID: "node-fresh", model: "m-fresh"}
	stale := dispatchPair{engine: "llamacpp", nodeID: "node-stale", model: "m-stale"}
	counting := dispatchPair{engine: "llamacpp", nodeID: "node-counting", model: "m-counting"}
	zero := dispatchPair{engine: "llamacpp", nodeID: "node-zero", model: "m-zero"}

	// Seed through the production writers so the stamps they set are the
	// production stamps.
	p.priorityMu.Lock()
	p.notePairDispatchLocked(live.engine, live.nodeID, live.model)
	p.notePairDispatchLocked(fresh.engine, fresh.nodeID, fresh.model)
	p.notePairDispatchLocked(stale.engine, stale.nodeID, stale.model)
	p.notePairDispatchLocked(counting.engine, counting.nodeID, counting.model)
	p.priorityMu.Unlock()
	for _, pair := range []dispatchPair{live, fresh, stale, counting} {
		p.notePairTtfb(pair.engine, pair.nodeID, pair.model, 120)
	}

	p.priorityMu.Lock()
	// fresh and stale have finished serving; only stale's last touch is old.
	p.clearPairDispatchLocked(fresh.engine, fresh.nodeID, fresh.model)
	p.clearPairDispatchLocked(stale.engine, stale.nodeID, stale.model)
	p.pairTouch[stale] = now.Add(-2 * time.Hour)
	// A counting dispatch whose ledger was last touched two hours ago: the
	// live count, not the stamp, is what keeps it (resolution 4.1).
	p.pairTouch[counting] = now.Add(-2 * time.Hour)
	// Reservations the reaper must leave alone, and a zero cell no production
	// writer should have left behind. The reservation maps are seeded directly
	// (their production creators run inside reservation paths this test does
	// not exercise), matching how flight_test seeds pairInFlight.
	if p.priorityReservations == nil {
		p.priorityReservations = make(map[string]int)
	}
	if p.modelReservations == nil {
		p.modelReservations = make(map[nodeModelReservation]int)
	}
	p.priorityReservations["node-reserved"] = 2
	p.modelReservations[nodeModelReservation{nodeID: "node-reserved"}] = 2
	p.pairInFlight[zero] = 0
	p.priorityMu.Unlock()

	p.reapLedgers(now)

	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	assert.Equal(t, 1, p.pairInFlight[live], "a live dispatch keeps its count")
	assert.Equal(t, 1, p.observedPeakPair[live], "entry touched now survives")
	assert.Equal(t, 1, p.ttfbEmas[live].samples, "entry touched now survives")
	assert.Contains(t, p.pairTouch, live, "a surviving entry keeps its stamp")
	assert.Equal(t, 1, p.observedPeakPair[fresh], "an idle-but-fresh peak survives")
	assert.Equal(t, 1, p.ttfbEmas[fresh].samples, "an idle-but-fresh EMA survives")
	assert.NotContains(t, p.observedPeakPair, stale, "a peak untouched for 2 h is reaped")
	assert.NotContains(t, p.ttfbEmas, stale, "an EMA untouched for 2 h is reaped")
	assert.NotContains(t, p.pairTouch, stale, "a reaped entry's stamp goes with it")
	assert.Equal(t, 1, p.pairInFlight[counting], "an in-flight entry is untouched")
	assert.Equal(t, 1, p.observedPeakPair[counting], "a live peak never rotates out")
	assert.Equal(t, 1, p.ttfbEmas[counting].samples, "a live EMA never rotates out")
	assert.NotContains(t, p.pairInFlight, zero, "a zero cell is reaped")
	assert.Equal(t, 2, p.priorityReservations["node-reserved"], "reaping never disturbs reservations")
	assert.Equal(t, 2, p.modelReservations[nodeModelReservation{nodeID: "node-reserved"}], "reaping never disturbs per-key reservations")
}
