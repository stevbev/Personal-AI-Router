// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"encoding/json"
	"net"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// The proxy emits one observation per clean completed request and the
// scheduler is its only consumer. Neither end's own tests catch a broker that
// drops the method — it would age quietly as an unknown notification — or
// forwards it once per engine facade, multiplying every sample. Same seam
// concern the node-activity relay pins from the scanner side.
func TestProxyObservation_ReachesTheSchedulerOncePerEmission(t *testing.T) {
	brokerSide, schedulerSide := net.Pipe()
	t.Cleanup(func() {
		_ = brokerSide.Close()
		_ = schedulerSide.Close()
	})
	b := &Broker{}
	b.setScheduler(&rpcWorker{peer: NewPeer(NewCodec(brokerSide))})

	sample := schedulerwire.Observation{
		Engine: "llamacpp", Model: "big.gguf", HostUUID: "uuid-a", Bucket: 2,
		WallMs: 5_000, TTFBMs: 500, PromptTokens: 120, OutputTokens: 48, ColdLoad: true,
	}
	params, err := json.Marshal(sample)
	require.NoError(t, err, "marshal observation")

	// Unaddressed, exactly as the proxy's broker link sends it: routing must
	// claim it for the process, not once per engine facade. The relay writes
	// synchronously and a net.Pipe write waits for its reader, so the
	// emissions run beside the reads.
	emitted := make(chan struct{})
	go func() {
		defer close(emitted)
		for range 2 {
			b.forwardProxyProcessNotification(0, 0, schedulerwire.MethodObservation, params)
		}
	}()

	require.NoError(t, schedulerSide.SetReadDeadline(time.Now().Add(2*time.Second)), "set scheduler pipe deadline")
	codec := NewCodec(schedulerSide)
	for i := range 2 {
		msg, err := codec.Read()
		require.NoError(t, err, "read relayed observation %d", i)
		require.Equal(t, schedulerwire.MethodObservation, msg.Method, "relayed method")
		require.False(t, msg.IsRequest(), "observation must be relayed as a notification, not an id-bearing call")
		var got schedulerwire.Observation
		require.NoError(t, json.Unmarshal(msg.Params, &got), "decode relayed params")
		require.Equal(t, sample, got, "relayed observation")
	}
	select {
	case <-emitted:
	case <-time.After(2 * time.Second):
		require.FailNow(t, "the relay never returned from writing the observations")
	}

	// Exactly two frames answered two emissions: the relay must not duplicate.
	require.NoError(t, schedulerSide.SetReadDeadline(time.Now().Add(200*time.Millisecond)), "set scheduler pipe deadline")
	if _, err := codec.Read(); err == nil {
		require.Fail(t, "a third scheduler frame arrived for two proxy emissions")
	}
}
