// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The capacity half of the scanner's 2 s loop: fetchEngineCapacity reads an
// engine-manager's {"engines":{…}} document over the same pinned-mTLS /
// loopback-HTTP transport as the model inventory, refreshNodeCapacityOnce folds
// it through the same proof rechecks, and directory.applyCapacity stores the
// fetched map on every valid sweep under the same endpoint guard and republishes
// on any difference, counters and receipt stamp included. These unit tests
// drive those methods directly against stub engine-managers (nil codec where
// the emit decision is not under test; a captured codec where it is), plus the
// promote-path pins: promote runs on every verified peer-info sample and
// preserves fetched data only field by field, so capacity must be named there
// or each peer-info arrival would erase the last capacity fetch — and the
// dispatchCapacity pins: the retry gate's ok is fetch validity rather than the
// publication decision, and only an authenticated record is a capacity source.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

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
	mu       sync.Mutex
	status   int
	body     string
	requests atomic.Int32 // requests that reached the capacity path; a 404 is not counted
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
		s.requests.Add(1)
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

// readNotifyMethods waits for any queued publications (OBL-20) to be written,
// then drains a captured codec buffer and reports the notification methods it
// recorded, in order.
func readNotifyMethods(t *testing.T, d *daemon, output *bytes.Buffer) []string {
	t.Helper()
	d.drainPublications(t.Context())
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
// Canonical UUIDs, because clustertrust only recognizes a principal whose
// certificate carries one: a shorter fake identity is not an unpinned peer, it
// is no peer, and a "must not be accepted" assertion would pass for that reason
// instead of the pin.
const (
	peerUUID     = "2abc3d03-84cc-4e2f-85ca-c2eae6594e7d"
	strangerUUID = "9f3c1e88-2d4b-4a6f-9c1a-7b5e2d0f4a11"
)

func TestFetchEngineCapacity_UsesNoPlaintextFallbackForAPeer(t *testing.T) {
	f := newDiscoveryPeerFixture(t, peerUUID)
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
		_, ok := f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, strangerUUID)
		assert.False(t, ok, "an unpinned peer must not yield capacity")
		assert.Zero(t, served.Load(), "no request may reach a plaintext endpoint for an unpinned peer")
	})
	t.Run("a plaintext endpoint cannot satisfy the pinned mTLS dial", func(t *testing.T) {
		_, ok := f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, peerUUID)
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
	f := newDiscoveryPeerFixture(t, peerUUID)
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

	sample, ok := f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, peerUUID)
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
	clustertrusttest.WritePeerPin(t, f.selfDir, peerUUID)
	_, ok = f.daemon.fetchEngineCapacity(t.Context(), "127.0.0.1", port, peerUUID)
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
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "initial populate is a valid fetch")

	stub.set(http.StatusInternalServerError, "")
	assert.False(t, d.refreshNodeCapacityOnce(t.Context(), target), "a failed fetch must not be reported as a valid one")

	got, present := d.dir.get("peer-C")
	require.True(t, present)
	record, ok := got.EngineCapacity("ollama")
	require.True(t, ok, "the failed read must not drop the engine's record")
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 8, *record.SlotsTotal, "the last accepted ceiling survives a failed read")
	require.Len(t, record.Models, 1)
	assert.Equal(t, "llama3:8b", record.Models[0].Name)
}

// The Class-B engine-state facts ride the same typed channel as the counters:
// the scanner decodes engine-manager's document straight into
// map[string]noderec.EngineCapacity, so a fold that carries slotsTotal must
// carry enabled, awaitingModel, servingModel and kvCachePct unchanged — the
// fetch decodes, the proof recheck accepts, and the stored record is the
// producer's document field for field. A mirror struct anywhere on this path
// would drop them silently, which is why the pin is at the fold, not the
// decoder.
func TestApplyCapacity_CarriesEngineStateFactsThroughTheFold(t *testing.T) {
	d := newRefreshTestDaemon()
	_, port := startCapacityStub(t, http.StatusOK,
		`{"engines":{"vllm":{"engine":"vllm","slotsTotal":8,"slotsInUse":2,"enabled":true,"awaitingModel":false,`+
			`"models":[{"name":"svc/qwen","loaded":true,"servingModel":"svc/qwen","kvCachePct":26}]}}}`)
	target := seedEMNode(d, "peer-B", "127.0.0.1", port)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "the fold of a Class-B document is a valid fetch")

	got, present := d.dir.get("peer-B")
	require.True(t, present)
	record, ok := got.EngineCapacity("vllm")
	require.True(t, ok)
	require.NotNil(t, record.Enabled, "the stated ON fact survives the fold")
	assert.True(t, *record.Enabled)
	require.NotNil(t, record.AwaitingModel, "the stated awaiting fact survives the fold")
	assert.False(t, *record.AwaitingModel)
	require.Len(t, record.Models, 1)
	require.NotNil(t, record.Models[0].ServingModel, "the row's served-model fact survives the fold")
	assert.Equal(t, "svc/qwen", *record.Models[0].ServingModel)
	require.NotNil(t, record.Models[0].KVCachePct, "the row's KV counter survives the fold")
	assert.Equal(t, 26, *record.Models[0].KVCachePct)
}

// R36 pin: every valid sweep is stored, and the publication decision is made on
// a comparison that includes the live counters and the receipt stamp. So queue
// and slot drift with an unchanged ceiling both reaches the record and
// republishes the node — the counters are what this loop exists to carry, there
// is no periodic directory resync behind it, and a consumer's freshness window
// is measured against the stamp publication is what delivers. The config-change
// segments below predate R36 and no longer discriminate a config change from a
// steady one: because the receipt stamp advances every sweep, every sweep
// republishes now. What they prove is that a config difference reaches the
// stored record and travels on the sweep that saw it; the comparison that
// really separates config from counters is pinned at comparator level in
// services/shared/noderec/noderec_test.go:275 and :329-335, which fix exactly
// the fields EqualConfig — the capacity comparator inside DirectoryNode.Equals —
// does and does not read. This test asserted the opposite before R36, and
// passed only because the store was gated on the counter-blind comparator.
func TestApplyCapacity_FiresNodeUpdatedForEveryDifferenceIncludingQueueDrift(t *testing.T) {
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

	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "initial populate is a valid fetch")
	assert.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output),
		"acquiring capacity for the first time must publish the node")

	// Queue and slot usage drift with the same ceiling: live counters move, the
	// document is otherwise identical, and the receipt stamp advances. This is
	// the sweep the pre-R36 code threw away, so all three consequences are
	// asserted: stored, published, and scored as a successful fetch.
	stub.set(http.StatusOK, body(8, 3, 7, 8192))
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target),
		"a counter-only fetch succeeded and must not be scored a failure")
	assert.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output),
		"counter-only movement must publish the directory")
	drifted, present := d.dir.get("peer-A")
	require.True(t, present)
	record, ok := drifted.EngineCapacity("ollama")
	require.True(t, ok)
	require.NotNil(t, record.QueueLength)
	assert.Equal(t, 7, *record.QueueLength, "the drifted queue length must be what is stored")
	require.NotNil(t, record.SlotsInUse)
	assert.Equal(t, 3, *record.SlotsInUse, "the drifted slot usage must be what is stored")

	// The slot ceiling 8→4: the new ceiling must reach the stored record and
	// reach subscribers on the sweep that saw it. That sweep publishes like
	// every other one now — the receipt stamp advances regardless of what
	// changed — so this pins the stored value and its delivery, not a
	// publication only a config change could trigger.
	stub.set(http.StatusOK, body(4, 0, 0, 8192))
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "a sweep reporting a new ceiling succeeds")
	assert.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output),
		"the sweep that saw the new ceiling publishes, like every sweep")
	got, present := d.dir.get("peer-A")
	require.True(t, present)
	record, ok = got.EngineCapacity("ollama")
	require.True(t, ok)
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 4, *record.SlotsTotal, "the published record carries the new ceiling")

	// A per-row allocation change — slotsShare and contextPerSlot describe
	// how the pool is divided, not how busy it is — pins the same pair of
	// facts: stored, and delivered on the sweep that saw it.
	stub.set(http.StatusOK, body(4, 0, 0, 4096))
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "a sweep reporting new per-row allocation succeeds")
	assert.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output),
		"the sweep that saw the new allocation publishes, like every sweep")
	got, present = d.dir.get("peer-A")
	require.True(t, present)
	record, ok = got.EngineCapacity("ollama")
	require.True(t, ok)
	require.Len(t, record.Models, 1)
	require.NotNil(t, record.Models[0].ContextPerSlot)
	assert.Equal(t, 4096, *record.Models[0].ContextPerSlot, "the new per-row allocation is what is stored")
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

// R37 pin: the capacity retry gate's ok means "this attempt got a trustworthy
// answer", never "the directory changed". A peer that answers three ticks in a
// row with a byte-identical document has succeeded three times, so it must be
// asked again on every one of them; answering with the publication decision
// scored each of those as a failure, and finish(false) sets retryAt to 4 s,
// 8 s, 16 s, 30 s while claim refuses every fetch until then. Since the
// pre-R36 store gate made almost no sweep report a change, that was not a
// busy-node edge case but the normal state of a healthy cluster: capacity
// decayed to one fetch per 30 s for every node. The counts are read from the
// stub, so the test fails against the code that returned `changed`.
func TestDispatchCapacity_KeepsFetchingOnEveryTickWhileAPeerAnswersIdentically(t *testing.T) {
	d := newRefreshTestDaemon()
	stub, port := startCapacityStub(t, http.StatusOK,
		`{"engines":{"ollama":{"slotsTotal":8,"slotsInUse":2,"queueLength":1,`+
			`"models":[{"name":"llama3:8b","loaded":true}]}}}`)
	target := seedEMNode(d, "peer-R", "127.0.0.1", port)
	target.IdentityVerification = noderec.IdentityLocal // the filter's admission is pinned separately
	d.dir.upsert(target)

	// One semaphore and one WaitGroup per dispatch, as in the telemetry loop, so
	// a suppressed fetch is a skipped claim rather than a queued worker.
	sem := make(chan struct{}, telemetryRefreshConcurrency)
	at := time.Now()
	var requests []int
	for tick := range 3 {
		var workers sync.WaitGroup
		d.dispatchCapacity(t.Context(), at.Add(time.Duration(tick)*telemetryRefreshInterval), sem, &workers)
		workers.Wait()
		requests = append(requests, int(stub.requests.Load()))
	}

	require.Equal(t, []int{1, 2, 3}, requests,
		"three successful ticks must be three fetches: a steady answer is not a failure")
}

// lookupCapacity reads one node's capacity map out of the directory snapshot.
// It scans rather than calling get(hostUUID) because an unverified record is
// stored under its discovery record ID, not its host UUID, and a test of the
// trust filter has to find the record either way to say it stayed untouched.
func lookupCapacity(d *daemon, hostUUID string) (map[string]noderec.EngineCapacity, bool) {
	for _, node := range d.dir.snapshot(noderec.ServiceEngineManager) {
		if node.HostUUID == hostUUID {
			return node.CapacityByEngine, true
		}
	}
	return nil, false
}

// "Unverified announcements are never capacity sources" is a trust boundary, so
// it is enforced here rather than by inspection: only a record whose
// engine-manager endpoint has been proved — this host's own, or a pinned cluster
// member — may be dialed for capacity. Every other capacity unit test seeds a
// record whose identity is unassigned and calls refreshNodeCapacityOnce
// directly, which is a shape production never dispatches; against that shape an
// inverted filter stays green. Here the address is loopback and the cluster UUID
// empty, so a fetch would genuinely succeed if the filter let it through, and
// the local subtest is the control proving the fixture would notice.
func TestDispatchCapacity_NeverFetchesCapacityFromAnUnverifiedAnnouncement(t *testing.T) {
	announcement := func(identity noderec.IdentityVerification, hostUUID string, port int) noderec.DirectoryNode {
		return noderec.DirectoryNode{
			HostUUID: hostUUID, Name: hostUUID, IP: "127.0.0.1",
			DiscoveryRecordID:    "peer:announced-" + hostUUID,
			IdentityVerification: identity,
			Services: map[noderec.ServiceKey]noderec.ServiceStatus{
				noderec.ServiceEngineManager: {Port: port},
			},
		}
	}
	fetchFrom := func(t *testing.T, identity noderec.IdentityVerification, hostUUID string) (requests int, stored map[string]noderec.EngineCapacity) {
		t.Helper()
		d := newRefreshTestDaemon()
		stub, port := startCapacityStub(t, http.StatusOK,
			`{"engines":{"ollama":{"slotsTotal":8,"models":[]}}}`)
		d.dir.upsert(announcement(identity, hostUUID, port))

		var workers sync.WaitGroup
		d.dispatchCapacity(t.Context(), time.Now(), make(chan struct{}, telemetryRefreshConcurrency), &workers)
		workers.Wait()

		stored, found := lookupCapacity(d, hostUUID)
		require.True(t, found, "the announced record must still be in the directory")
		return int(stub.requests.Load()), stored
	}

	t.Run("an announcement whose endpoint ownership is unproved", func(t *testing.T) {
		requests, stored := fetchFrom(t, noderec.IdentityUnverified, "peer-U")
		assert.Zero(t, requests, "an unverified announcement is never dialed for capacity")
		assert.Nil(t, stored, "and its capacity map stays unset")
	})
	t.Run("the identity-less record the unit helpers used to seed", func(t *testing.T) {
		requests, stored := fetchFrom(t, "", "peer-B")
		assert.Zero(t, requests, "a record no path has authenticated is not a capacity source")
		assert.Nil(t, stored, "and its capacity map stays unset")
	})
	t.Run("control: this host's own authenticated record is fetched", func(t *testing.T) {
		requests, stored := fetchFrom(t, noderec.IdentityLocal, "peer-L")
		assert.Equal(t, 1, requests, "the same address and document must be fetched once admitted")
		require.Len(t, stored, 1, "and the answer must land, or the two cases above prove nothing")
	})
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
	d := newRefreshTestDaemon() // reg self uuid = "88243a2a-3c28-4e75-8bc5-1e0e8ee9a928"
	_, port := startCapacityStub(t, http.StatusOK,
		`{"engines":{"ollama":{"slotsTotal":8,"slotsInUse":0,"queueLength":0,"models":[{"name":"llama3:8b","loaded":true}]}}}`)
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceEngineManager, Port: port})
	d.publishSelf()
	target, present := d.dir.get("88243a2a-3c28-4e75-8bc5-1e0e8ee9a928")
	require.True(t, present)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "the loopback capacity fetch should land")

	// A service registration re-publishes the local record from the registry.
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceOllama, Port: 11434})
	d.publishSelf()

	got, present := d.dir.get("88243a2a-3c28-4e75-8bc5-1e0e8ee9a928")
	require.True(t, present)
	record, ok := got.EngineCapacity("ollama")
	require.True(t, ok, "re-publication must not blank the local capacity")
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 8, *record.SlotsTotal)
}

// R39 pin: the fold above means the cache must not outlive the service it
// describes. An engine-manager that unregisters and re-registers — the
// unregister's usual sequel, on the same port or another — is a different
// endpoint, and the old numbers describe a service that is no longer there.
// localModels has the same gap and is deliberately NOT the precedent: a
// models list is replaced wholesale by the next 15 s sweep, whereas capacity
// publishes every 2 s, so a stale fold is actively propagated instead of
// sitting quietly until something asks. The whole map drops, so the record
// reads "not read" — the state every consumer already treats as no opinion —
// until a fresh loopback fetch lands.
func TestPublishSelf_DropsCachedLocalCapacityWhenTheEngineManagerServiceGoesAway(t *testing.T) {
	d := newRefreshTestDaemon()
	_, port := startCapacityStub(t, http.StatusOK,
		`{"engines":{"ollama":{"slotsTotal":8,"models":[{"name":"llama3:8b","loaded":true}]}}}`)
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceEngineManager, Port: port})
	d.publishSelf()
	target, present := d.dir.get("88243a2a-3c28-4e75-8bc5-1e0e8ee9a928")
	require.True(t, present)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "the loopback capacity fetch should land")

	// The owned engine-manager unregisters. The rebuilt local record must
	// read "not read" rather than carry the departed endpoint's numbers.
	d.reg.unregister(noderec.ServiceEngineManager)
	d.publishSelf()
	got, present := d.dir.get("88243a2a-3c28-4e75-8bc5-1e0e8ee9a928")
	require.True(t, present)
	assert.False(t, got.HasService(noderec.ServiceEngineManager), "the service really left the local record")
	assert.Nil(t, got.CapacityByEngine, "a local record without the engine-manager service must not carry capacity")

	// A re-registration must not resurrect the old endpoint's answer. This
	// is the case the fold makes dangerous: with the service advertised
	// again, the cached map would ride every 2 s publication as if the new
	// endpoint had reported it.
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceEngineManager, Port: port + 1})
	d.publishSelf()

	got, present = d.dir.get("88243a2a-3c28-4e75-8bc5-1e0e8ee9a928")
	require.True(t, present)
	require.True(t, got.HasService(noderec.ServiceEngineManager), "the re-registration itself landed")
	assert.Nil(t, got.CapacityByEngine,
		"a re-registered engine-manager starts unread; the dead endpoint's capacity must not be folded back")
}

// R39 has a second door that does not go through unregister: registry.register
// updates a service's port in place and the register handler republishes self,
// so an engine-manager that crash-restarts on another port leaves the local
// record still advertising *an* engine-manager. The service-presence check
// therefore still passes and the cached map folds back onto an endpoint that
// never reported it — the same stale answer the unregister case drops, arriving
// by the route that skips that drop. So the cache also remembers the port it was
// measured from, and the fold only happens while that is still the port on the
// record.
func TestPublishSelf_DropsCachedLocalCapacityWhenTheEngineManagersPortChangesInPlace(t *testing.T) {
	const selfUUID = "88243a2a-3c28-4e75-8bc5-1e0e8ee9a928"
	d := newRefreshTestDaemon()
	_, firstPort := startCapacityStub(t, http.StatusOK,
		`{"engines":{"ollama":{"slotsTotal":8,"models":[{"name":"llama3:8b","loaded":true}]}}}`)
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceEngineManager, Port: firstPort})
	d.publishSelf()
	target, present := d.dir.get(selfUUID)
	require.True(t, present)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "the loopback capacity fetch should land")

	// The owned engine-manager is now on another port, with no unregister in
	// between, and the service is still advertised on the local record.
	_, secondPort := startCapacityStub(t, http.StatusOK, `{"engines":{"ollama":{"slotsTotal":3,"models":[]}}}`)
	require.NotEqual(t, firstPort, secondPort, "the two stubs must be two different endpoints")
	d.reg.register(noderec.RegisterParams{Service: noderec.ServiceEngineManager, Port: secondPort})
	d.publishSelf()

	got, present := d.dir.get(selfUUID)
	require.True(t, present)
	require.Equal(t, secondPort, got.Services[noderec.ServiceEngineManager].Port,
		"the record does advertise the new endpoint, which is what makes the cached fold wrong")
	assert.Nil(t, got.CapacityByEngine,
		"capacity measured on the old engine-manager port must not be re-attributed to the new one")

	// And the drop means "not read", not a lockout: the endpoint that is
	// actually there gets its own answer published as soon as it is fetched.
	target, present = d.dir.get(selfUUID)
	require.True(t, present)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "the current endpoint should be fetchable")
	got, present = d.dir.get(selfUUID)
	require.True(t, present)
	record, ok := got.EngineCapacity("ollama")
	require.True(t, ok, "a fetch of the current endpoint must publish capacity again")
	require.NotNil(t, record.SlotsTotal)
	assert.Equal(t, 3, *record.SlotsTotal, "the new endpoint's own ceiling, not the departed one's 8")
}

// sameCapacity's outer nil guard — (a == nil) == (b == nil) — is what keeps
// "no sweep has reported this node" (nil) distinct from "every sweep read
// every engine and none is queryable" (empty map), and that difference is
// exactly the owner gate's line between no opinion and an authoritative
// nothing. maps.EqualFunc collapses the two, so without the guard a
// nil↔empty transition publishes nothing and the consumer keeps the shape
// the last sweep did NOT report. Drive both directions through the real
// fetch — `{"engines":null}` decodes to nil, `{"engines":{}}` to an empty
// map — and assert exactly one publication each way plus the stored shape.
func TestApplyCapacity_PublishesNilAndEmptyCapacityTransitionsInBothDirections(t *testing.T) {
	d := newRefreshTestDaemon()
	var output bytes.Buffer
	d.codec = NewCodec(&output)
	stub, port := startCapacityStub(t, http.StatusOK,
		`{"engines":{"ollama":{"slotsTotal":8,"models":[]}}}`)
	target := seedEMNode(d, "peer-G", "127.0.0.1", port)

	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "initial populate is a valid fetch")
	require.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output),
		"acquiring capacity for the first time must publish the node")

	// Live map → "engines":null: the producer answered and read no engine
	// this sweep. That replaces the map with nil and republishes.
	stub.set(http.StatusOK, `{"engines":null}`)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target), "an all-unknown sweep is a successful fetch")
	require.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output))
	got, present := d.dir.get("peer-G")
	require.True(t, present)
	assert.Nil(t, got.CapacityByEngine, `the null sweep stores nil ("no opinion"), not an empty map`)

	// null → {} is a change in the other direction, and the one that only
	// the guard can see: exactly one publication, and the record shows a
	// non-nil empty map.
	stub.set(http.StatusOK, `{"engines":{}}`)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target))
	require.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output),
		"nil to empty must publish: no opinion and authoritative nothing are different states")
	got, present = d.dir.get("peer-G")
	require.True(t, present)
	require.NotNil(t, got.CapacityByEngine, `the empty sweep stores a non-nil map ("read, nothing")`)
	assert.Empty(t, got.CapacityByEngine)

	// And back the other way, once more exactly one publication.
	stub.set(http.StatusOK, `{"engines":null}`)
	require.True(t, d.refreshNodeCapacityOnce(t.Context(), target))
	require.Equal(t, []string{noderec.NotifyNodeUpdated}, readNotifyMethods(t, d, &output),
		"empty to nil must publish in the other direction")
	got, present = d.dir.get("peer-G")
	require.True(t, present)
	assert.Nil(t, got.CapacityByEngine, "and the record reads no opinion again")
}
