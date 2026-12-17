// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The capacity half of the scanner's 2 s loop: fetchEngineCapacity reads an
// engine-manager's {"engines":{…}} document over the same pinned-mTLS /
// loopback-HTTP transport as the model inventory, refreshNodeCapacityOnce folds
// it through the same proof rechecks, and directory.applyCapacity replaces the
// record's whole capacity map under the same endpoint guard. These unit tests
// drive those methods directly against stub engine-managers (nil codec where
// the emit decision is not under test; a captured codec where it is), plus the
// promote-path pins: promote runs on every verified peer-info sample and
// preserves fetched data only field by field, so capacity must be named there
// or each peer-info arrival would erase the last capacity fetch.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/clustertrusttest"
	"nvpair-shared/noderec"
)

// capacityStub is a swappable /v1/engine-state handler: a test changes the
// status and body between fetches to simulate a ceiling change, queue drift,
// or a transient failure. The body is raw JSON text so each test states
// exactly which wire form — "models":[], "models":null, or an absent engine
// key — the scanner had to distinguish. Any other path 404s, which is what
// pins the request path at this level too.
type capacityStub struct {
	mu     sync.Mutex
	status int
	body   string
}

func (s *capacityStub) set(status int, body string) {
	s.mu.Lock()
	s.status = status
	s.body = body
	s.mu.Unlock()
}

func (s *capacityStub) handler(t *testing.T) http.HandlerFunc {
	t.Helper()
	return func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != engineCapacityPath {
			http.NotFound(w, r)
			return
		}
		s.mu.Lock()
		status, body := s.status, s.body
		s.mu.Unlock()
		if status == 0 {
			status = http.StatusOK
		}
		w.WriteHeader(status)
		if body != "" {
			_, err := w.Write([]byte(body))
			assert.NoError(t, err)
		}
	}
}

// startCapacityStub stands up a stub engine-manager capacity surface and
// returns it plus the loopback port the daemon should dial.
func startCapacityStub(t *testing.T, status int, body string) (*capacityStub, int) {
	t.Helper()
	stub := &capacityStub{}
	stub.set(status, body)
	srv := httptest.NewServer(stub.handler(t))
	t.Cleanup(srv.Close)
	return stub, portFromURL(t, srv.URL)
}

func capacityInt(v int) *int { return &v }

// readNotifyMethods drains a captured codec buffer and reports the notification
// methods it recorded, in order.
func readNotifyMethods(t *testing.T, output *bytes.Buffer) []string {
	t.Helper()
	var methods []string
	decoder := json.NewDecoder(output)
	for decoder.More() {
		var message Message
		require.NoError(t, decoder.Decode(&message))
		methods = append(methods, message.Method)
	}
	return methods
}

// A peer's capacity document must never arrive over a plaintext channel.
// fetchEngineCapacity reuses modelsClient, whose only plaintext allowance is
// this host's own engine-manager (empty clusterUUID + loopback); an unpinned
// principal gets no client at all, and a peer claim is never downgraded to the
// loopback shortcut just because its address happens to be this machine's.
func TestFetchEngineCapacity_UsesNoPlaintextFallbackForAPeer(t *testing.T) {
	f := newDiscoveryPeerFixture(t, "peer-uuid")
	var served atomic.Int32
	plaintext := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		served.Add(1)
		assert.NoError(t, json.NewEncoder(w).Encode(map[string]any{
			"engines": map[string]any{"ollama": map[string]any{"slotsTotal": 8}},
		}))
	}))
	t.Cleanup(plaintext.Close)
	port := portFromURL(t, plaintext.URL)

	t.Run("a principal this node does not pin is never dialed", func(t *testing.T) {
		_, ok := f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, "stranger-uuid")
		assert.False(t, ok, "an unpinned peer must not yield capacity")
		assert.Zero(t, served.Load(), "no request may reach a plaintext endpoint for an unpinned peer")
	})
	t.Run("a plaintext endpoint cannot satisfy the pinned mTLS dial", func(t *testing.T) {
		_, ok := f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, "peer-uuid")
		assert.False(t, ok, "a plaintext answer must not be accepted for a cluster peer")
		assert.Zero(t, served.Load(), "the plaintext endpoint must not have served a capacity document")
	})
}

// The models path verifies the peer certificate against the current pin after
// every read; capacity comes from the same service under the same trust domain
// and must authenticate exactly as strictly. The certificate that answered is
// held and rechecked, so a peer whose pin changed — re-paired, or replaced by
// another principal this host also trusts — gets no capacity accepted.
func TestFetchEngineCapacity_RejectsAPeerCertificateThatNoLongerMatchesThePin(t *testing.T) {
	f := newDiscoveryPeerFixture(t, "peer-uuid")
	f.respond = func(w http.ResponseWriter, r *http.Request) bool {
		if r.URL.Path != engineCapacityPath {
			return false
		}
		assert.NoError(t, json.NewEncoder(w).Encode(map[string]any{
			"engines": map[string]any{"ollama": map[string]any{"slotsTotal": 8, "models": []any{}}},
		}))
		return true
	}
	port := portFromURL(t, f.server.URL)

	sample, ok := f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, "peer-uuid")
	require.True(t, ok, "the current pin must accept the document")
	require.Len(t, sample.byEngine, 1)
	record, ok := sample.byEngine["ollama"]
	require.True(t, ok)
	assert.Equal(t, "ollama", record.Engine, "the map key names the record; the wire carried no engine field")
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 8, *record.SlotsTotal)
	require.NotNil(t, record.Models, `"models":[] is the authoritative "serves nothing" and must stay non-nil`)
	assert.Empty(t, record.Models)

	// Replace this host's saved pin for the peer: the certificate the peer
	// still presents no longer matches what is pinned here.
	clustertrusttest.WritePeerPin(t, f.selfDir, "peer-uuid")
	_, ok = f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, "peer-uuid")
	assert.False(t, ok, "capacity from a superseded peer certificate must not be accepted")
}

// A failed capacity read leaves the last accepted document in place. An owner
// gate that read an erased record would answer every request for a model this
// node does own with a local 502 and zero upstream dials, so a transient
// blip on the 2 s loop may only age the sample, never delete it.
func TestApplyCapacity_KeepsThePreviousSampleWhenAPeerFails(t *testing.T) {
	d := newRefreshTestDaemon()
	stub, port := startCapacityStub(t, http.StatusOK,
		`{"engines":{"ollama":{"slotsTotal":8,"slotsInUse":1,"models":[{"name":"llama3:8b","loaded":true}]}}}`)
	target := seedEMNode(d, "peer-C", "127.0.0.1", port)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "initial populate should report a change")

	stub.set(http.StatusInternalServerError, "")
	assert.False(t, d.refreshNodeCapacityOnce(t.Context(), target), "a failed fetch should not report a change")

	got, present := d.dir.get("peer-C")
	require.True(t, present)
	record, ok := got.EngineCapacity("ollama")
	require.True(t, ok, "the failed read must not drop the engine's record")
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 8, *record.SlotsTotal, "the last accepted ceiling survives a failed read")
	require.Len(t, record.Models, 1)
	assert.Equal(t, "llama3:8b", record.Models[0].Name)
}

// Directory publication fires for capacity config changes — the slot ceiling
// and the per-row allocations — and stays silent for counter-only movement,
// because this loop runs every two seconds and a queue-depth wobble must not
// republish the directory. ObservedAtUnix advances on every fetch and is
// likewise silent.
func TestApplyCapacity_FiresNodeUpdatedForACeilingChangeAndStaysSilentForQueueDrift(t *testing.T) {
	d := newRefreshTestDaemon()
	var output bytes.Buffer
	d.codec = NewCodec(&output)
	body := func(slotsTotal, slotsInUse, queueLength, contextPerSlot int) string {
		return fmt.Sprintf(`{"engines":{"ollama":{"slotsTotal":%d,"slotsInUse":%d,"queueLength":%d,`+
			`"models":[{"name":"llama3:8b","loaded":true,"slotsShare":%d,"contextPerSlot":%d}]}}}`,
			slotsTotal, slotsInUse, queueLength, slotsTotal, contextPerSlot)
	}
	stub, port := startCapacityStub(t, http.StatusOK, body(8, 0, 0, 8192))
	target := seedEMNode(d, "peer-A", "127.0.0.1", port)

	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "initial populate is a change")
	assert.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, &output),
		"acquiring capacity for the first time must publish the node")

	// Queue and slot usage drift with the same ceiling: live counters move,
	// the document is otherwise identical, and the receipt stamp advances.
	stub.set(http.StatusOK, body(8, 3, 7, 8192))
	assert.False(t, d.refreshNodeCapacityOnce(t.Context(), target), "queue drift is not a change")
	assert.Empty(t, readNotifyMethods(t, &output), "counter-only movement must not publish the directory")

	// The slot ceiling 8→4 is a config change and must publish exactly once.
	stub.set(http.StatusOK, body(4, 0, 0, 8192))
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "a ceiling change is a change")
	assert.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, &output),
		"a slot-ceiling change must fire discovery:node-updated")
	got, present := d.dir.get("peer-A")
	require.True(t, present)
	record, ok := got.EngineCapacity("ollama")
	require.True(t, ok)
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 4, *record.SlotsTotal, "the published record carries the new ceiling")

	// A per-row allocation change is config too — slotsShare and
	// contextPerSlot describe how the pool is divided, not how busy it is.
	stub.set(http.StatusOK, body(4, 0, 0, 4096))
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "a per-row context change is a change")
	assert.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, &output),
		"a per-row allocation change must fire discovery:node-updated")
}

// The guarded apply mirrors applyModels: a result may only land on a record
// that still advertises the same engine-manager ip+port the fetch targeted, so
// an in-flight fetch can never overwrite a record whose endpoint was replaced
// while it ran.
func TestApplyCapacity_IgnoresCapacityFromADifferentEnginePort(t *testing.T) {
	test := func(name, ip string, port int, withoutService bool) {
		t.Run(name, func(t *testing.T) {
			d := newDirectory()
			services := map[noderec.ServiceKey]noderec.ServiceStatus{
				noderec.ServiceEngineManager: {Port: 14322},
			}
			if withoutService {
				services = map[noderec.ServiceKey]noderec.ServiceStatus{}
			}
			d.upsert(noderec.DirectoryNode{
				HostUUID: "peer-E", IP: "10.0.0.9", Services: services,
				CapacityByEngine: map[string]noderec.EngineCapacity{
					"ollama": {Engine: "ollama", SlotsTotal: capacityInt(8), Models: []noderec.ModelEntry{}},
				},
			})

			_, changed, ok := d.applyCapacity("peer-E", ip, port,
				map[string]noderec.EngineCapacity{"vllm": {Engine: "vllm", Models: nil}})

			assert.False(t, ok, "a result for a replaced endpoint must be reported stale")
			assert.False(t, changed)
			node, present := d.get("peer-E")
			require.True(t, present)
			require.Len(t, node.CapacityByEngine, 1)
			_, hasVLLM := node.CapacityByEngine["vllm"]
			assert.False(t, hasVLLM, "the stale fetch must not reach the record")
			ollama, present := node.EngineCapacity("ollama")
			require.True(t, present, "the stored record must be left exactly as it was")
			require.NotNil(t, ollama.SlotsTotal)
			assert.Equal(t, 8, *ollama.SlotsTotal)
			require.NotNil(t, ollama.Models, `"serves nothing" must not be rewritten into "not read"`)
			assert.Empty(t, ollama.Models)
		})
	}
	test("address changes", "127.0.0.1", 14322, false)
	test("port changes", "10.0.0.9", 14323, false)
	test("engine-manager service disappears", "10.0.0.9", 14322, true)
}

// R33 pin, first half: directory.promote replaces the stored record wholesale
// and carries fetched data forward only field by field, and promote runs on
// every verified peer-info sample. Capacity arrives from the same
// engine-manager endpoint on its own 2 s fetch, so it must be in that carried
// set — otherwise each peer-info arrival erases the capacity the last fetch
// just wrote, and the scheduler watches an engine report capacity and then not.
func TestPromote_PreservesFetchedCapacityForTheSameEngineManagerEndpoint(t *testing.T) {
	d := newDirectory()
	peer := noderec.DirectoryNode{
		DiscoveryRecordID: "peer:verified-record", IdentityVerification: noderec.IdentityPinned,
		HostUUID: "peer-A", ClusterUUID: "peer-A", Trusted: true, IP: "10.0.0.9",
		Services: map[noderec.ServiceKey]noderec.ServiceStatus{
			noderec.ServiceNodeInfo:      {Port: 14318},
			noderec.ServiceEngineManager: {Port: 14322},
		},
	}
	d.upsert(peer)
	capacity := map[string]noderec.EngineCapacity{
		"ollama":   {Engine: "ollama", SlotsTotal: capacityInt(8), Models: []noderec.ModelEntry{{Name: "llama3:8b", Loaded: true}}},
		"lmstudio": {Engine: "lmstudio", SlotsTotal: capacityInt(4), Models: []noderec.ModelEntry{}},
	}
	_, changed, ok := d.applyCapacity("peer-A", "10.0.0.9", 14322, capacity)
	require.True(t, ok)
	require.True(t, changed)

	// The next verified peer-info sample for the same endpoint is exactly the
	// record publishPeerInfo builds on every read, promoted with the "no
	// candidate" form the telemetry refresh uses.
	next := peer
	next.GPUs = []GPUInfo{{Name: "verified GPU"}}
	_, _, promoteChanged := d.promote("", next)
	require.True(t, promoteChanged, "new hardware is a directory change on its own")

	got, present := d.get("peer-A")
	require.True(t, present)
	assert.Equal(t, next.GPUs, got.GPUs, "the sample's own facts landed")
	require.NotNil(t, got.CapacityByEngine, "the peer-info sample wiped the capacity fetch")
	require.Len(t, got.CapacityByEngine, 2)
	assert.True(t, got.CapacityByEngine["ollama"].Equal(capacity["ollama"]),
		"the ollama record must survive byte-for-byte, counters included")
	lmstudio, present := got.EngineCapacity("lmstudio")
	require.True(t, present)
	require.NotNil(t, lmstudio.Models, `"serves nothing" must survive as []`)
	assert.Empty(t, lmstudio.Models)
}

// R33 pin, second half: capacity is dropped when sameModelSource reports the
// engine-manager endpoint changed — carrying one endpoint's answer to another
// port is exactly what that gate exists to prevent.
func TestPromote_DropsFetchedCapacityWhenTheEngineManagersEndpointChanges(t *testing.T) {
	d := newDirectory()
	peer := noderec.DirectoryNode{
		DiscoveryRecordID: "peer:verified-record", IdentityVerification: noderec.IdentityPinned,
		HostUUID: "peer-A", ClusterUUID: "peer-A", Trusted: true, IP: "10.0.0.9",
		Services: map[noderec.ServiceKey]noderec.ServiceStatus{
			noderec.ServiceNodeInfo:      {Port: 14318},
			noderec.ServiceEngineManager: {Port: 14322},
		},
	}
	d.upsert(peer)
	_, changed, ok := d.applyCapacity("peer-A", "10.0.0.9", 14322,
		map[string]noderec.EngineCapacity{"ollama": {Engine: "ollama", SlotsTotal: capacityInt(8), Models: []noderec.ModelEntry{}}})
	require.True(t, ok)
	require.True(t, changed)

	// The peer re-announces its engine-manager on a new port.
	next := peer
	next.Services = map[noderec.ServiceKey]noderec.ServiceStatus{
		noderec.ServiceNodeInfo:      {Port: 14318},
		noderec.ServiceEngineManager: {Port: 14323},
	}
	next.GPUs = []GPUInfo{{Name: "verified GPU"}}
	d.promote("", next)

	got, present := d.get("peer-A")
	require.True(t, present)
	assert.Nil(t, got.CapacityByEngine,
		"capacity measured on the old engine-manager port must not be carried to the new one")
}

// The local record is where this host's own capacity enters and what the
// proxy's owner gate reads first — and publishSelfLocked rebuilds it wholesale
// from the registry, just as promote rebuilds a peer record. Like localModels,
// the accepted local answer must be folded back on every publication, so a
// service registration never blanks the capacity until the next fetch.
func TestPublishSelf_RetainsLocalCapacityWithoutWaitingForHTTP(t *testing.T) {
	d := newRefreshTestDaemon() // reg self uuid = "self-node-uuid"
	_, port := startCapacityStub(t, http.StatusOK,
		`{"engines":{"ollama":{"slotsTotal":8,"slotsInUse":0,"queueLength":0,"models":[{"name":"llama3:8b","loaded":true}]}}}`)
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceEngineManager, Port: port})
	d.publishSelf()
	target, present := d.dir.get("self-node-uuid")
	require.True(t, present)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "the loopback capacity fetch should land")

	// A service registration re-publishes the local record from the registry.
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceOllama, Port: 11434})
	d.publishSelf()

	got, present := d.dir.get("self-node-uuid")
	require.True(t, present)
	record, ok := got.EngineCapacity("ollama")
	require.True(t, ok, "re-publication must not blank the local capacity")
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 8, *record.SlotsTotal)
}
