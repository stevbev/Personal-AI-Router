// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"net"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
	"nvpair-shared/schedulerwire"

	"nvpair-ui-broker/workloadstore"
)

// TestSchedulerFeedBaselinePrecedesConcurrentLiveWorkload exercises the
// scheduler-spawn ordering: active workload upserts are queued first, followed
// by telemetry and discovery, and a concurrent live transition can only follow
// all three. Terminal history must never be replayed.
func TestSchedulerFeedBaseline_PrecedesConcurrentLiveWorkload(t *testing.T) {
	brokerSide, schedulerSide := net.Pipe()
	t.Cleanup(func() {
		_ = brokerSide.Close()
		_ = schedulerSide.Close()
	})
	worker := &rpcWorker{peer: NewPeer(NewCodec(brokerSide))}
	b := &Broker{workloads: workloadstore.New(), telemetry: newTelemetryCache()}
	b.workloads.Apply(storeIncoming(t, "active", "host", "ollama", "run", "running", "a"))
	b.workloads.Apply(storeIncoming(t, "historic", "host", "ollama", "run", "completed", "a"))
	b.telemetry.Upsert(sourceScanner, noderec.NodeTelemetry{
		HostUUID:          "a",
		GPUUtilizationPct: 50,
		TelemetryValid:    true,
	}, time.Now(), time.Now())

	feedLocked := make(chan struct{})
	initDone := make(chan int, 1)
	go func() {
		// This is the same lock order and baseline sequence used by
		// spawnJobScheduler.
		b.workloadEmitMu.Lock()
		b.schedulerFeedMu.Lock()
		b.setScheduler(worker)
		close(feedLocked)
		replayed := b.replayActiveWorkloadsToScheduler(worker)
		b.replayTelemetryToScheduler(worker)
		assert.NoError(t, worker.Notify("discovery:nodes-changed", []AvailableNode{{HostUUID: "a"}}))
		b.schedulerFeedMu.Unlock()
		b.workloadEmitMu.Unlock()
		initDone <- replayed
	}()
	<-feedLocked

	liveInfo := storeIncoming(t, "live", "host", "lmstudio", "run", "queued", "a").Info
	liveParams, err := json.Marshal(map[string]json.RawMessage{"workloadInfo": liveInfo})
	require.NoError(t, err, "marshal live workload")
	liveDone := make(chan struct{})
	go func() {
		b.emitWorkloadEvent("workloads:upsert", liveParams)
		close(liveDone)
	}()

	require.NoError(t, schedulerSide.SetReadDeadline(time.Now().Add(2*time.Second)), "set read deadline")
	codec := NewCodec(schedulerSide)
	first := readSchedulerTestMessage(t, codec)
	second := readSchedulerTestMessage(t, codec)
	third := readSchedulerTestMessage(t, codec)
	fourth := readSchedulerTestMessage(t, codec)

	require.Equal(t, "workloads:upsert", first.Method, "first scheduler frame")
	require.Equal(t, "active", workloadIDFromParams(t, first.Params), "first scheduler frame")
	require.Equal(t, schedulerwire.MethodTelemetry, second.Method, "second scheduler frame")
	require.Equal(t, "discovery:nodes-changed", third.Method, "third scheduler frame")
	require.Equal(t, "workloads:upsert", fourth.Method, "fourth scheduler frame")
	require.Equal(t, "live", workloadIDFromParams(t, fourth.Params), "fourth scheduler frame")

	select {
	case replayed := <-initDone:
		require.Equal(t, 1, replayed, "replayed")
	case <-time.After(2 * time.Second):
		require.FailNow(t, "scheduler initialization did not finish")
	}
	select {
	case <-liveDone:
	case <-time.After(2 * time.Second):
		require.FailNow(t, "live workload fanout did not finish")
	}
}

func readSchedulerTestMessage(t *testing.T, codec *Codec) *Message {
	t.Helper()
	msg, err := codec.Read()
	require.NoError(t, err, "read scheduler frame")
	return msg
}

func workloadIDFromParams(t *testing.T, params json.RawMessage) string {
	t.Helper()
	var env struct {
		WorkloadInfo struct {
			ID string `json:"id"`
		} `json:"workloadInfo"`
	}
	require.NoError(t, json.Unmarshal(params, &env), "decode workload params")
	return env.WorkloadInfo.ID
}

// Hold one delivery while two newer rankings queue. The intermediate generation
// must be dropped so delayed work cannot overwrite the latest scheduling state.
func TestDeliverPriority_SkipsStaleGenerationsAndPreservesNewest(t *testing.T) {
	b := &Broker{}
	oldInput := schedulerwire.Priority{
		Nodes: []string{"old"},
		Ranks: []schedulerwire.NodeRank{{ID: "old", Pending: 1}},
	}
	oldGeneration, _ := b.cachePrioritySnapshot(oldInput)
	oldInput.Nodes[0] = "mutated-after-cache"
	oldInput.Ranks[0].Pending = 99

	var appliedMu sync.Mutex
	var applied []schedulerwire.Priority
	record := func(priority schedulerwire.Priority) {
		appliedMu.Lock()
		applied = append(applied, priority.Clone())
		appliedMu.Unlock()
	}

	oldEntered := make(chan struct{})
	releaseOld := make(chan struct{})
	oldDone := make(chan struct{})
	go func() {
		b.deliverPrioritySnapshot(oldGeneration, func(priority schedulerwire.Priority) {
			record(priority)
			close(oldEntered)
			<-releaseOld
		})
		close(oldDone)
	}()
	waitSchedulerTestChannel(t, oldEntered, "old delivery did not start")

	middleGeneration, _ := b.cachePrioritySnapshot(schedulerwire.Priority{
		Nodes: []string{"middle"},
		Ranks: []schedulerwire.NodeRank{{ID: "middle", Pending: 2}},
	})
	middleDone := make(chan struct{})
	go func() {
		b.deliverPrioritySnapshot(middleGeneration, record)
		close(middleDone)
	}()
	newPriority := schedulerwire.Priority{
		Nodes: []string{"new"},
		Ranks: []schedulerwire.NodeRank{{ID: "new", Pending: 3}},
	}
	newGeneration, _ := b.cachePrioritySnapshot(newPriority)
	newDone := make(chan struct{})
	go func() {
		b.deliverPrioritySnapshot(newGeneration, record)
		close(newDone)
	}()

	close(releaseOld)
	waitSchedulerTestChannel(t, oldDone, "old delivery did not finish")
	waitSchedulerTestChannel(t, middleDone, "stale middle delivery did not finish")
	waitSchedulerTestChannel(t, newDone, "new delivery did not finish")

	appliedMu.Lock()
	defer appliedMu.Unlock()
	require.Len(t, applied, 2, "applied snapshots")
	wantOld := schedulerwire.Priority{
		Nodes: []string{"old"},
		Ranks: []schedulerwire.NodeRank{{ID: "old", Pending: 1}},
	}
	// Ranking rather than DeepEqual: a cached snapshot also carries the
	// generation the broker stamped on it, which is not part of what the
	// scheduler produced.
	require.True(t, applied[0].SameRanking(wantOld), "first applied snapshot (%v)", wantOld)
	require.Equal(t, oldGeneration, applied[0].Generation, "first applied generation")
	require.True(t, applied[1].SameRanking(newPriority), "last applied snapshot (%v)", newPriority)
	require.Equal(t, newGeneration, applied[1].Generation, "last applied generation")
}

// The per-key delivery gate is the backstop the proxy's per-key generation
// rules lean on: the proxy trusts the broker's ordering from here on, so a
// delayed delivery of a generation the key has moved past must be dropped and
// the newest generation must still arrive. One scope down from
// TestDeliverPriority_SkipsStaleGenerationsAndPreservesNewest: same hold-one-
// deliver-two shape, judged per (engine, model) key.
func TestDeliverModelFrame_SkipsStaleGenerationsAndPreservesNewest(t *testing.T) {
	b := &Broker{}
	key := schedulerwire.ModelKey{Engine: "ollama", Model: "a"}
	oldInput := schedulerwire.ModelPriority{Engine: "ollama", Model: "a", Nodes: []string{"old"}}
	oldGeneration, _ := b.cacheModelFrame(oldInput)
	oldInput.Nodes[0] = "mutated-after-cache"

	var appliedMu sync.Mutex
	var applied []schedulerwire.ModelPriority
	record := func(frame schedulerwire.ModelPriority) {
		appliedMu.Lock()
		applied = append(applied, frame.Clone())
		appliedMu.Unlock()
	}

	oldEntered := make(chan struct{})
	releaseOld := make(chan struct{})
	oldDone := make(chan struct{})
	go func() {
		b.deliverModelFrame(key, oldGeneration, func(frame schedulerwire.ModelPriority) {
			record(frame)
			close(oldEntered)
			<-releaseOld
		})
		close(oldDone)
	}()
	waitSchedulerTestChannel(t, oldEntered, "old delivery did not start")

	middleGeneration, _ := b.cacheModelFrame(schedulerwire.ModelPriority{
		Engine: "ollama", Model: "a", Nodes: []string{"middle"},
	})
	middleDone := make(chan struct{})
	go func() {
		b.deliverModelFrame(key, middleGeneration, record)
		close(middleDone)
	}()
	newFrame := schedulerwire.ModelPriority{Engine: "ollama", Model: "a", Nodes: []string{"new"}}
	newGeneration, _ := b.cacheModelFrame(newFrame)
	newDone := make(chan struct{})
	go func() {
		b.deliverModelFrame(key, newGeneration, record)
		close(newDone)
	}()

	close(releaseOld)
	waitSchedulerTestChannel(t, oldDone, "old delivery did not finish")
	waitSchedulerTestChannel(t, middleDone, "stale middle delivery did not finish")
	waitSchedulerTestChannel(t, newDone, "new delivery did not finish")

	appliedMu.Lock()
	defer appliedMu.Unlock()
	require.Len(t, applied, 2, "applied frames")
	wantOld := schedulerwire.ModelPriority{Engine: "ollama", Model: "a", Nodes: []string{"old"}}
	// Frame rather than DeepEqual: the cached frame also carries the generation
	// the broker minted for the key, which is not part of what the scheduler
	// produced.
	require.True(t, applied[0].SameFrame(wantOld), "first applied frame (%v)", wantOld)
	require.Equal(t, oldGeneration, applied[0].Generation, "first applied generation")
	require.True(t, applied[1].SameFrame(newFrame), "last applied frame (%v)", newFrame)
	require.Equal(t, newGeneration, applied[1].Generation, "last applied generation")
}

// The scheduler computes one node-wide ranking and emits it once per engine, so
// the broker sees the same content twice per recompute. The duplicate has to be
// dropped before it mints a generation: a second delivery of one recompute
// clears the proxy's optimistic reservations a second time, discarding the
// dispatches the first delivery's pending counts do not yet include.
func TestDuplicatePerEngineEmission_DoesNotMintAGeneration(t *testing.T) {
	b := &Broker{}
	ranking := schedulerwire.Priority{
		Nodes: []string{"b", "a"},
		Ranks: []schedulerwire.NodeRank{{ID: "b", Pending: 1}, {ID: "a", Pending: 4}},
	}

	first, fresh := b.cachePrioritySnapshot(ranking)
	require.True(t, fresh, "first emission of a ranking was treated as a duplicate")

	second, fresh := b.cachePrioritySnapshot(ranking)
	require.False(t, fresh, "the sibling engine's identical emission minted a second generation")
	require.Equal(t, first, second, "duplicate emission moved the generation")

	// A genuinely changed ranking still advances, so the dedupe is not just
	// swallowing everything after the first.
	changed, fresh := b.cachePrioritySnapshot(schedulerwire.Priority{
		Nodes: []string{"a", "b"},
		Ranks: []schedulerwire.NodeRank{{ID: "a", Pending: 0}, {ID: "b", Pending: 5}},
	})
	require.True(t, fresh, "changed ranking must be fresh")
	require.Greater(t, changed, first, "changed ranking must advance its generation")
}

// An empty ranking is a legitimate state — it means the scheduler has no
// influence — and must be distinguishable from having no ranking at all, or a
// repush would either send nothing or send an uncached zero value.
func TestEmptyRanking_IsCachedNotTreatedAsAbsent(t *testing.T) {
	b := &Broker{}
	_, fresh := b.cachePrioritySnapshot(schedulerwire.Priority{})
	require.True(t, fresh, "first empty ranking was treated as a duplicate")
	b.schedMu.Lock()
	have := b.havePriority
	b.schedMu.Unlock()
	require.True(t, have, "an empty ranking did not mark a ranking as cached, so repush would skip it")
}

func TestRepushPriority_DeliversCompleteSnapshotToReplacementProxy(t *testing.T) {
	brokerSide, proxySide := net.Pipe()
	t.Cleanup(func() {
		_ = brokerSide.Close()
		_ = proxySide.Close()
	})
	proxy := &proxyProcess{peer: NewPeer(NewCodec(brokerSide))}
	go proxy.peer.Serve(nil, nil)

	b := &Broker{}
	want := schedulerwire.Priority{
		Nodes: []string{"b", "a"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "b", Pending: 1},
			{ID: "a", Pending: 4},
		},
	}
	b.cachePrioritySnapshot(want)
	b.setProxy(proxy) // replacement proxy starts with no scheduler state

	replayed := make(chan struct{})
	go func() {
		b.repushPriority(context.Background())
		close(replayed)
	}()

	require.NoError(t, proxySide.SetDeadline(time.Now().Add(2*time.Second)), "set proxy pipe deadline")
	codec := NewCodec(proxySide)
	request := readSchedulerTestMessage(t, codec)
	require.Equal(t, "node/set-priority", request.Method, "replacement request method")
	var got schedulerwire.Priority
	require.NoError(t, json.Unmarshal(request.Params, &got), "decode replacement priority")
	require.True(t, got.SameRanking(want), "replacement priority (%v, %v)", got, want)
	// The replay reuses the cached generation rather than minting one, so the
	// child can recognize a redelivery it has already applied. A repush that
	// arrived unversioned would clear reservations on every proxy ready.
	require.NotEqual(t, uint64(0), got.Generation, "replayed snapshot carried no generation; the child cannot detect a redelivery")
	require.NoError(t, codec.Respond(request.ID, map[string]int{"count": len(got.Nodes)}), "respond to replacement priority")
	waitSchedulerTestChannel(t, replayed, "priority replay did not finish")
}

// The scheduler emits one frame per (engine, model) key per recompute, and
// re-emits an unchanged frame when nothing moved. The broker's dedupe is per
// key: an identical frame for the same key must not mint another generation,
// while a different key carrying the same Nodes order is a real frame for a
// different model, not a duplicate. Driven through the notification hook the
// scheduler's reader goroutine invokes.
func TestBroker_ModelFramesDedupePerKey(t *testing.T) {
	b := &Broker{}
	frameA := schedulerwire.ModelPriority{Engine: "ollama", Model: "a", Nodes: []string{"n1", "n2"}}
	frameB := schedulerwire.ModelPriority{Engine: "ollama", Model: "b", Nodes: []string{"n1", "n2"}}

	notify := func(frame schedulerwire.ModelPriority) {
		t.Helper()
		params, err := json.Marshal(frame)
		require.NoError(t, err, "marshal frame")
		b.forwardSchedulerNotification(schedulerwire.MethodModelPriority, params)
	}

	notify(frameA)
	notify(frameA) // the scheduler's duplicate emission of one recompute

	b.schedMu.Lock()
	cachedA, ok := b.modelFrames[frameA.Key()]
	b.schedMu.Unlock()
	require.True(t, ok, "the first frame for model %q was not cached", frameA.Model)
	require.Equal(t, uint64(1), cachedA.priority.Generation, "the duplicate frame minted a second generation for model %q", frameA.Model)
	require.True(t, cachedA.priority.SameFrame(frameA), "the cached frame for model %q is not the one the scheduler sent", frameA.Model)

	// Same Nodes order, different key: a process-wide comparison would call
	// this a duplicate of model "a"'s frame. It is a real frame for a
	// different model and must be cached under its own key and generation.
	notify(frameB)

	b.schedMu.Lock()
	cachedB, ok := b.modelFrames[frameB.Key()]
	b.schedMu.Unlock()
	require.True(t, ok, "the frame for model %q was treated as a duplicate of model %q", frameB.Model, frameA.Model)
	require.NotEqual(t, uint64(0), cachedB.priority.Generation, "a new key's frame was cached unversioned; the proxy rejects zero")
	require.NotEqual(t, cachedA.priority.Generation, cachedB.priority.Generation, "two keys' fresh frames shared a generation; each fresh frame must mint its own")
	require.True(t, cachedB.priority.SameFrame(frameB), "the cached frame for model %q is not the one the scheduler sent", frameB.Model)
}

// Model-frame generations are minted from one process-wide counter (the same
// pattern as the node-wide ranking's priorityGeneration): every fresh frame
// advances the number, whatever key it belongs to, so each key's generations
// strictly ascend no matter what the other keys emit — and an unchanged frame
// re-emitted by the scheduler replays the cached number without minting one.
// A per-key counter restarted at 1 when eviction dropped the frame, which is
// what let a reissued frame look stale to a proxy still holding a higher
// generation (see TestModelFramesEviction_GenerationDoesNotRestartAfterEviction).
func TestBroker_ModelGenerationsAscendAcrossKeys(t *testing.T) {
	b := &Broker{}
	frame := func(engine, model, node string) schedulerwire.ModelPriority {
		return schedulerwire.ModelPriority{Engine: engine, Model: model, Nodes: []string{node}}
	}

	first, fresh := b.cacheModelFrame(frame("ollama", "a", "n1"))
	require.True(t, fresh, "the first frame for a key was treated as a duplicate")
	require.Equal(t, uint64(1), first, "the first frame ever minted was not generation 1; the proxy rejects zero")

	second, fresh := b.cacheModelFrame(frame("ollama", "a", "n2"))
	require.True(t, fresh, "a changed frame was treated as a duplicate")
	require.Equal(t, uint64(2), second, "a changed frame did not advance the counter")

	third, fresh := b.cacheModelFrame(frame("ollama", "a", "n3"))
	require.True(t, fresh, "a changed frame was treated as a duplicate")
	require.Equal(t, uint64(3), third, "a changed frame did not advance the counter")

	// Re-emitting the latest unchanged frame is still a duplicate.
	again, fresh := b.cacheModelFrame(frame("ollama", "a", "n3"))
	require.False(t, fresh, "an unchanged frame minted a new generation")
	require.Equal(t, third, again, "the duplicate moved the generation")

	// A second key continues the same counter instead of restarting at 1:
	// its frames must not collide with generations key A already minted.
	bFirst, fresh := b.cacheModelFrame(frame("ollama", "b", "n1"))
	require.True(t, fresh, "key B's first frame was treated as a duplicate of key A's")
	require.Equal(t, uint64(4), bFirst, "a new key's fresh frame did not continue the shared counter")

	bSecond, fresh := b.cacheModelFrame(frame("ollama", "b", "n2"))
	require.True(t, fresh, "a changed frame for key B was treated as a duplicate")
	require.Equal(t, uint64(5), bSecond, "a changed frame for key B did not advance the counter")

	// A further change to A keeps advancing past B's newest, so A's own
	// sequence never repeats a number either.
	aFourth, fresh := b.cacheModelFrame(frame("ollama", "a", "n4"))
	require.True(t, fresh, "a changed frame for key A was treated as a duplicate")
	require.Equal(t, uint64(6), aFourth, "a changed frame did not advance the counter past the other key's newest")
}

// A respawned proxy starts with no scheduler state. The repush must replay the
// node-wide ranking and every cached (engine, model) frame, each at the
// generation the broker minted for it — not a freshly minted one — so the
// child can recognize a redelivery and the proxy's generation gate stays
// meaningful.
func TestBroker_RepushReplaysEveryKey(t *testing.T) {
	brokerSide, proxySide := net.Pipe()
	t.Cleanup(func() {
		_ = brokerSide.Close()
		_ = proxySide.Close()
	})
	proxy := &proxyProcess{peer: NewPeer(NewCodec(brokerSide))}
	go proxy.peer.Serve(nil, nil)

	b := &Broker{}
	nodeWide := schedulerwire.Priority{Nodes: []string{"b", "a"}}
	nodeGen, _ := b.cachePrioritySnapshot(nodeWide)

	frameA := schedulerwire.ModelPriority{Engine: "ollama", Model: "a", Nodes: []string{"n1"}}
	_, _ = b.cacheModelFrame(frameA)
	// Advance A once so its cached generation is not the counter's first:
	// the replay must re-send the cached number, not mint a new one.
	cachedA := schedulerwire.ModelPriority{Engine: "ollama", Model: "a", Nodes: []string{"n1", "n2"}}
	cachedGenA, _ := b.cacheModelFrame(cachedA)
	frameB := schedulerwire.ModelPriority{Engine: "llamacpp", Model: "m", Nodes: []string{"n2"}, Saturated: true, RetryAfterSeconds: 7}
	cachedGenB, _ := b.cacheModelFrame(frameB)

	b.setProxy(proxy) // replacement proxy starts with no scheduler state

	replayed := make(chan struct{})
	go func() {
		b.repushPriority(context.Background())
		close(replayed)
	}()

	require.NoError(t, proxySide.SetDeadline(time.Now().Add(2*time.Second)), "set proxy pipe deadline")
	codec := NewCodec(proxySide)

	request := readSchedulerTestMessage(t, codec)
	require.Equal(t, "node/set-priority", request.Method, "first replayed request method")
	var gotPriority schedulerwire.Priority
	require.NoError(t, json.Unmarshal(request.Params, &gotPriority), "decode replayed node-wide priority")
	require.True(t, gotPriority.SameRanking(nodeWide), "replayed node-wide frame (%v)", gotPriority)
	require.Equal(t, nodeGen, gotPriority.Generation, "replayed node-wide generation")
	require.NoError(t, codec.Respond(request.ID, map[string]int{"count": len(gotPriority.Nodes)}), "respond to node-wide replay")

	// One model/set-priority per cached key. Look each frame up by model:
	// the replay promises every key is delivered, not in which order.
	readModelFrame := func() schedulerwire.ModelPriority {
		t.Helper()
		request := readSchedulerTestMessage(t, codec)
		require.Equal(t, "model/set-priority", request.Method, "replayed model frame method")
		var got schedulerwire.ModelPriority
		require.NoError(t, json.Unmarshal(request.Params, &got), "decode replayed model frame")
		require.NoError(t, codec.Respond(request.ID, map[string]any{}), "respond to model frame replay")
		return got
	}
	firstModelFrame := readModelFrame()
	secondModelFrame := readModelFrame()
	byModel := map[string]schedulerwire.ModelPriority{
		firstModelFrame.Model:  firstModelFrame,
		secondModelFrame.Model: secondModelFrame,
	}
	require.Len(t, byModel, 2, "one replayed frame per cached key")

	gotA := byModel["a"]
	require.Equal(t, cachedA.Engine, gotA.Engine, "replayed engine for model a")
	require.True(t, cachedA.SameFrame(gotA), "replayed frame for model a (%v), want (%v)", gotA, cachedA)
	require.Equal(t, cachedGenA, gotA.Generation, "replayed generation for model a must be the cached one, not a freshly minted one")

	gotB := byModel["m"]
	require.Equal(t, frameB.Engine, gotB.Engine, "replayed engine for model m")
	require.True(t, frameB.SameFrame(gotB), "replayed frame for model m (%v), want (%v)", gotB, frameB)
	require.Equal(t, cachedGenB, gotB.Generation, "replayed generation for model m must be the cached one, not a freshly minted one")

	waitSchedulerTestChannel(t, replayed, "priority replay did not finish")
}

// TestModelFramesEviction_IdleKeyDroppedFreshKeyKept: ruling P-B8 — the
// model-frame cache bounds itself on the emission cadence: a frame whose key
// has seen no emission for the whole TTL is evicted by the cache's own
// maintenance pass, while a fresh key keeps its slot. A replacement proxy is
// replayed the fresh key's frame exactly, and the idle key's absence is
// invisible to it — a proxy holding no frame for a model routes stage-1
// style until the scheduler emits again, so dropping the cached entry costs
// nothing on the data plane.
func TestModelFramesEviction_IdleKeyDroppedFreshKeyKept(t *testing.T) {
	brokerSide, proxySide := net.Pipe()
	t.Cleanup(func() {
		_ = brokerSide.Close()
		_ = proxySide.Close()
	})
	proxy := &proxyProcess{peer: NewPeer(NewCodec(brokerSide))}
	go proxy.peer.Serve(nil, nil)

	b := &Broker{}
	idle := schedulerwire.ModelPriority{Engine: "ollama", Model: "idle-model", Nodes: []string{"n1"}}
	_, idleFresh := b.cacheModelFrame(idle)
	require.True(t, idleFresh, "the first frame for a key was treated as a duplicate")

	// The test's clock: age the idle key's stored stamp past the TTL. The
	// sweep reads stored stamps, so no wall-clock sleep is needed, and only
	// this key goes quiet.
	b.schedMu.Lock()
	stale := b.modelFrames[idle.Key()]
	stale.cachedAt = time.Now().Add(-modelFrameIdleTTL - time.Minute)
	b.modelFrames[idle.Key()] = stale
	b.schedMu.Unlock()

	// Caching a frame for another key runs the maintenance sweep: the idle
	// key is out, the fresh key in.
	fresh := schedulerwire.ModelPriority{Engine: "ollama", Model: "fresh-model", Nodes: []string{"n2"}}
	freshGen, freshOK := b.cacheModelFrame(fresh)
	require.True(t, freshOK, "a frame for a new key was treated as a duplicate")
	// Generations come from the process-wide counter, so this key continues
	// the numbering rather than starting its own at 1; all the eviction
	// promises is a frame the proxy's gate accepts, never zero.
	require.NotEqual(t, uint64(0), freshGen, "a cached frame was minted generation 0; the proxy rejects it")

	b.schedMu.Lock()
	_, idleCached := b.modelFrames[idle.Key()]
	_, freshCached := b.modelFrames[fresh.Key()]
	b.schedMu.Unlock()
	require.False(t, idleCached, "the idle key's frame survived a whole TTL without an emission")
	require.True(t, freshCached, "the maintenance sweep evicted the fresh key along with the idle one")

	b.setProxy(proxy) // replacement proxy starts with no scheduler state

	replayed := make(chan struct{})
	go func() {
		b.repushPriority(context.Background())
		close(replayed)
	}()

	require.NoError(t, proxySide.SetDeadline(time.Now().Add(2*time.Second)), "set proxy pipe deadline")
	codec := NewCodec(proxySide)

	// Read the replay to its end — every frame the repush sends, until the
	// pipe goes quiet — so map iteration order cannot hide a second frame:
	// the evicted key must not be replayed from any position.
	var replayedFrames []schedulerwire.ModelPriority
	for {
		request, err := codec.Read()
		if err != nil {
			break
		}
		require.Equal(t, "model/set-priority", request.Method, "replayed request method")
		var frame schedulerwire.ModelPriority
		require.NoError(t, json.Unmarshal(request.Params, &frame), "decode replayed model frame")
		require.NoError(t, codec.Respond(request.ID, map[string]any{}), "respond to model frame replay")
		replayedFrames = append(replayedFrames, frame)
	}
	waitSchedulerTestChannel(t, replayed, "priority replay did not finish")

	require.Len(t, replayedFrames, 1, "the replay must carry only the fresh key's frame — the evicted idle key is not replayed")
	require.True(t, fresh.SameFrame(replayedFrames[0]), "replayed frame (%v), want (%v)", replayedFrames[0], fresh)
	require.Equal(t, freshGen, replayedFrames[0].Generation, "the replay reuses the cached generation")
}

// TestModelFramesEviction_GenerationDoesNotRestartAfterEviction: eviction must
// not roll a key's generations back. A proxy that never restarted still holds
// the pre-idle frame, and the proxy's gate (nvpair-proxy setModelPriorityLocked)
// treats a Generation not strictly above the frame it holds as a silent no-op.
// A reissued frame that restarted its numbering below the held one would be
// rejected, and demand that resumes to an order differing from the held frame
// would keep routing the stale pre-idle order indefinitely. Minting therefore
// comes from a process-wide counter the eviction does not touch, so a reissued
// frame's generation is strictly above every generation the key ever had —
// which is exactly the number the proxy's gate compares, pinned here without
// involving a proxy.
func TestModelFramesEviction_GenerationDoesNotRestartAfterEviction(t *testing.T) {
	b := &Broker{}
	_, fresh := b.cacheModelFrame(schedulerwire.ModelPriority{Engine: "ollama", Model: "m", Nodes: []string{"n1"}})
	require.True(t, fresh, "the first frame for a key was treated as a duplicate")

	// The frame a never-restarted proxy holds when the key goes quiet: its
	// generation is the number the proxy's gate compares against.
	held := schedulerwire.ModelPriority{Engine: "ollama", Model: "m", Nodes: []string{"n1", "n2"}}
	heldGen, fresh := b.cacheModelFrame(held)
	require.True(t, fresh, "a changed frame was treated as a duplicate")
	require.GreaterOrEqual(t, heldGen, uint64(2), "the test needs a held generation above a first frame's")

	// Age the key past the TTL and let an emission for another key run the
	// cache's maintenance: the frame is evicted.
	b.schedMu.Lock()
	stale := b.modelFrames[held.Key()]
	stale.cachedAt = time.Now().Add(-modelFrameIdleTTL - time.Minute)
	b.modelFrames[held.Key()] = stale
	b.schedMu.Unlock()
	b.cacheModelFrame(schedulerwire.ModelPriority{Engine: "ollama", Model: "other", Nodes: []string{"n3"}})
	b.schedMu.Lock()
	_, evicted := b.modelFrames[held.Key()]
	b.schedMu.Unlock()
	require.False(t, evicted, "the idle key survived the maintenance sweep")

	// Demand resumes on the same key with a changed frame. The minted number
	// is what the proxy's gate tests — it applies iff strictly greater than
	// heldGen — so requiring exactly that of the minted generation pins the
	// fix against a never-restarted proxy holding the pre-idle order.
	reissueGen, fresh := b.cacheModelFrame(schedulerwire.ModelPriority{Engine: "ollama", Model: "m", Nodes: []string{"n2", "n3"}})
	require.True(t, fresh, "a reissued frame was treated as a duplicate of the evicted one")
	require.Greater(t, reissueGen, heldGen,
		"the reissued generation would fail the proxy's stale-generation gate (apply requires > %d), leaving the pre-idle order held", heldGen)

	// The reissued frame is cached at the number it minted, so the respawn
	// replay path carries the same generation the gate accepts.
	b.schedMu.Lock()
	cached, ok := b.modelFrames[held.Key()]
	b.schedMu.Unlock()
	require.True(t, ok, "the reissued frame was not cached")
	require.Equal(t, reissueGen, cached.priority.Generation, "the cached frame does not carry the generation it minted")
}

func waitSchedulerTestChannel(t *testing.T, ch <-chan struct{}, failure string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(2 * time.Second):
		require.FailNow(t, failure)
	}
}

// scheduler:get-status already returns exactly the interesting structure —
// per-engine emitted rankings and the capacity section — but it had no
// broker relay, so it was reachable only by hand-piping JSON-RPC to the
// child's stdin. The relay makes the same read-only snapshot callable from a
// client, verbatim in both directions.
func TestRelaySchedulerGetStatus_ReturnsTheSchedulersPerEngineRankings(t *testing.T) {
	clientSide, brokerClient := net.Pipe()
	brokerScheduler, schedulerSide := net.Pipe()
	t.Cleanup(func() {
		_ = clientSide.Close()
		_ = brokerClient.Close()
		_ = brokerScheduler.Close()
		_ = schedulerSide.Close()
	})
	worker := &rpcWorker{peer: NewPeer(NewCodec(brokerScheduler))}
	go worker.peer.Serve(nil, nil)

	b := &Broker{codec: NewCodec(brokerClient)}
	b.setScheduler(worker)

	id := json.RawMessage(`41`)
	handled := make(chan struct{})
	go func() {
		b.handleMessage(&Message{JSONRPC: "2.0", ID: &id, Method: "scheduler:get-status"})
		close(handled)
	}()

	require.NoError(t, schedulerSide.SetDeadline(time.Now().Add(2*time.Second)), "set scheduler pipe deadline")
	schedulerCodec := NewCodec(schedulerSide)
	request := readSchedulerTestMessage(t, schedulerCodec)
	require.Equal(t, "scheduler:get-status", request.Method, "relayed method")
	require.NoError(t, schedulerCodec.Respond(request.ID, json.RawMessage(
		`{"interval_ms":2000,`+
			`"engines":{`+
			`"ollama":{"engine":"ollama","emitted":[{"id":"b","pending":1,"gpuPressure":0,"rank":0}],"lastEmittedAt":1700000000000},`+
			`"lmstudio":{"engine":"lmstudio","emitted":[],"lastEmittedAt":0}},`+
			`"capacity":{}}`)), "respond as the scheduler")

	// The relayed response travels the client pipe before handleMessage
	// returns, and a net.Pipe write blocks until it is read: read the
	// response first, and only then join the handler goroutine.
	require.NoError(t, clientSide.SetDeadline(time.Now().Add(2*time.Second)), "set client pipe deadline")
	response := readSchedulerTestMessage(t, NewCodec(clientSide))
	require.Nil(t, response.Error, "relayed error instead of a result: %v", response.Error)
	var got struct {
		Engines map[string]struct {
			Engine  string `json:"engine"`
			Emitted []struct {
				ID   string `json:"id"`
				Rank int    `json:"rank"`
			} `json:"emitted"`
		} `json:"engines"`
	}
	require.NoError(t, json.Unmarshal(response.Result, &got), "decode relayed result")
	require.Contains(t, got.Engines, "ollama", "per-engine rankings")
	require.Len(t, got.Engines["ollama"].Emitted, 1, "ollama emitted list")
	require.Equal(t, "b", got.Engines["ollama"].Emitted[0].ID, "ranked node id")
	require.Equal(t, 0, got.Engines["ollama"].Emitted[0].Rank, "rank")
	waitSchedulerTestChannel(t, handled, "scheduler:get-status relay did not finish")
}
