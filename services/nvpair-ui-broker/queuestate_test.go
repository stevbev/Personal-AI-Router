// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

// The queue-state relay (ruling R2A-22): the proxy emits its admission-queue
// truth unaddressed, the scheduler is its only consumer, and the broker moves
// it verbatim. These pins mirror the observation relay's for the same failure
// classes: a broker that drops the method would age quietly as an unknown
// notification, and one that fans it per engine facade would multiply every
// queue statement — while an intake that does not know the method (an old
// scheduler during a rolling upgrade) must not disturb the relay path.

import (
	"encoding/json"
	"net"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// newQueueStateRelayBroker builds a broker whose scheduler peer is a live
// pipe, exactly the shape the observation relay test uses.
func newQueueStateRelayBroker(t *testing.T) (*Broker, net.Conn) {
	t.Helper()
	brokerSide, schedulerSide := net.Pipe()
	t.Cleanup(func() {
		_ = brokerSide.Close()
		_ = schedulerSide.Close()
	})
	b := &Broker{}
	b.setScheduler(&rpcWorker{peer: NewPeer(NewCodec(brokerSide))})
	return b, schedulerSide
}

func queueStateFrame(t *testing.T, state schedulerwire.QueueState) json.RawMessage {
	t.Helper()
	params, err := json.Marshal(state)
	require.NoError(t, err, "marshal queue state")
	return params
}

var queueStateSample = schedulerwire.QueueState{
	Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a",
	InFlightPair: 2, Seq: 9, EmittedAtUnixMs: 1_766_000_000_000,
}

// TestProxyQueueState_ReachesTheSchedulerOncePerEmission is the relay pin: the
// unaddressed notification is claimed once for the process and forwarded
// verbatim as a notification — no per-facade duplication, no request framing.
func TestProxyQueueState_ReachesTheSchedulerOncePerEmission(t *testing.T) {
	b, schedulerSide := newQueueStateRelayBroker(t)
	params := queueStateFrame(t, queueStateSample)

	// The relay writes synchronously and a net.Pipe write waits for its
	// reader, so the emissions run beside the reads.
	emitted := make(chan struct{})
	go func() {
		defer close(emitted)
		for range 2 {
			b.forwardProxyProcessNotification(0, 0, schedulerwire.MethodQueueState, params)
		}
	}()

	require.NoError(t, schedulerSide.SetReadDeadline(time.Now().Add(2*time.Second)), "set scheduler pipe deadline")
	codec := NewCodec(schedulerSide)
	for i := range 2 {
		msg, err := codec.Read()
		require.NoError(t, err, "read relayed queue state %d", i)
		require.Equal(t, schedulerwire.MethodQueueState, msg.Method, "relayed method")
		require.False(t, msg.IsRequest(), "queue state must be relayed as a notification, not an id-bearing call")
		var got schedulerwire.QueueState
		require.NoError(t, json.Unmarshal(msg.Params, &got), "decode relayed params")
		require.Equal(t, queueStateSample, got, "the payload rides verbatim")
	}
	select {
	case <-emitted:
	case <-time.After(2 * time.Second):
		require.FailNow(t, "the relay never returned from writing the queue states")
	}

	// Exactly two frames answered two emissions: the relay must not duplicate.
	require.NoError(t, schedulerSide.SetReadDeadline(time.Now().Add(200*time.Millisecond)), "set scheduler pipe deadline")
	if _, err := codec.Read(); err == nil {
		require.Fail(t, "a third scheduler frame arrived for two proxy emissions")
	}
}

// TestProxyQueueState_OldSchedulerIgnoringTheMethodDoesNotStallTheRelay is the
// mixed-version pin: a worker without the method answers nothing (the real
// old scheduler logs "ignoring notification" and moves on), and the relay
// path must keep serving every later statement — a drained pair's final zero
// most of all, because the consumer's stated-zero-versus-absent distinction
// depends on it arriving.
func TestProxyQueueState_OldSchedulerIgnoringTheMethodDoesNotStallTheRelay(t *testing.T) {
	b, schedulerSide := newQueueStateRelayBroker(t)

	require.NoError(t, schedulerSide.SetReadDeadline(time.Now().Add(2*time.Second)), "set scheduler pipe deadline")
	codec := NewCodec(schedulerSide)

	// One live statement, then the pair drains: an intake without the method
	// consumes each frame as unknown — reads, never responds — and the drain
	// zero behind it must still ride the pipe.
	first := queueStateFrame(t, schedulerwire.QueueState{
		Engine: "ollama", Model: "qwen3:0.6b", HostUUID: "uuid-a",
		InFlightPair: 1, Seq: 1, EmittedAtUnixMs: 1_766_000_000_000,
	})
	drained := queueStateFrame(t, schedulerwire.QueueState{
		Engine: "ollama", Model: "qwen3:0.6b", HostUUID: "uuid-a",
		InFlightPair: 0, Seq: 2, EmittedAtUnixMs: 1_766_000_000_500,
	})

	emitted := make(chan struct{})
	go func() {
		defer close(emitted)
		b.forwardProxyProcessNotification(0, 0, schedulerwire.MethodQueueState, first)
		b.forwardProxyProcessNotification(0, 0, schedulerwire.MethodQueueState, drained)
	}()

	var seqs []uint64
	for range 2 {
		msg, err := codec.Read()
		require.NoError(t, err, "an ignoring intake must not block later relays")
		require.Equal(t, schedulerwire.MethodQueueState, msg.Method)
		var got schedulerwire.QueueState
		require.NoError(t, json.Unmarshal(msg.Params, &got), "decode relayed params")
		seqs = append(seqs, got.Seq)
	}
	select {
	case <-emitted:
	case <-time.After(2 * time.Second):
		require.FailNow(t, "the relay stalled behind an intake that never answered")
	}
	assert.Equal(t, []uint64{1, 2}, seqs, "both statements arrive in order through a consumer that ignores them")
}

// TestProxyQueueState_ClosedSchedulerLink_LeavesTheRelayAlive pins the
// log-and-continue doctrine: with no usable scheduler the relay loses the
// statement and returns, never panicking and never holding the proxy's
// reader.
func TestProxyQueueState_ClosedSchedulerLink_LeavesTheRelayAlive(t *testing.T) {
	b, schedulerSide := newQueueStateRelayBroker(t)
	require.NoError(t, schedulerSide.Close(), "close the scheduler side first")

	require.NotPanics(t, func() {
		b.forwardProxyProcessNotification(0, 0, schedulerwire.MethodQueueState, queueStateFrame(t, queueStateSample))
	}, "a failed relay is logged, not raised")
}
