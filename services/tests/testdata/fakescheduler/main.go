// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// fakescheduler is a wire-level scheduler fixture for the cross-version
// priority interop tests. It is not a scheduler: it never ranks, never reads
// capacity, and never talks to a proxy. It emits exactly the frames a real
// scheduler emits — node-wide schedule:priority, and optionally one
// schedule:model-priority — on a signal from the test, so the broker's real
// cache, generation-minting, and fan-out code runs against a known feed.
//
// Configuration comes from the environment because the broker spawns the
// scheduler with a fixed argv (only --log-level):
//
//	PAIR_TEST_SCHED_ENGINES     engines to emit node-wide frames for (default "ollama")
//	PAIR_TEST_SCHED_NODES       the node-wide ranking, comma-separated (required)
//	PAIR_TEST_SCHED_MODEL       also emit one schedule:model-priority for this model (optional)
//	PAIR_TEST_SCHED_MODEL_NODES the model frame's order (default PAIR_TEST_SCHED_NODES)
//	PAIR_TEST_SCHED_EMIT_FILE   emit only once this file exists
//
// The test creates the emit file after the proxy facade is ready, so the
// broker's fan-out has a live target when the frames arrive; the fixture
// polls for it every 50 ms and emits exactly once. A repeat emission would be
// dropped by the broker's per-key dedupe anyway, and once keeps the feed
// unambiguous. After emitting, the fixture keeps draining stdin (the broker
// stops it by closing stdin) and exits on EOF.
package main

import (
	"flag"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"time"

	"nvpair-shared/applog"
	"nvpair-shared/jsonrpc"
	"nvpair-shared/schedulerwire"
)

func main() {
	resolveLevel := applog.RegisterFlag(nil, slog.LevelInfo)
	flag.Parse()
	applog.Init("fakescheduler", resolveLevel())

	engines := splitCSV(envOr("PAIR_TEST_SCHED_ENGINES", "ollama"))
	nodes := splitCSV(os.Getenv("PAIR_TEST_SCHED_NODES"))
	if len(nodes) == 0 {
		fatalf("PAIR_TEST_SCHED_NODES is required")
	}
	emitFile := os.Getenv("PAIR_TEST_SCHED_EMIT_FILE")
	if emitFile == "" {
		fatalf("PAIR_TEST_SCHED_EMIT_FILE is required")
	}
	model := os.Getenv("PAIR_TEST_SCHED_MODEL")
	modelNodes := splitCSV(os.Getenv("PAIR_TEST_SCHED_MODEL_NODES"))
	if len(modelNodes) == 0 {
		modelNodes = nodes
	}

	codec := jsonrpc.NewCodec(stdio{})

	// Drain the broker's feed so its writes never block on a full pipe. A
	// request (only scheduler:get-status can arrive, relayed by a client)
	// gets an empty result so the relay does not hang on a 5s timeout.
	go func() {
		for {
			msg, err := codec.Read()
			if err != nil {
				return
			}
			if msg.IsRequest() {
				_ = codec.Respond(msg.ID, nil)
			}
		}
	}()

	waitForFile(emitFile)
	emit(codec, engines, nodes, model, modelNodes)
	slog.Info("fakescheduler emitted; draining stdin until EOF")

	// Keep reading until the broker closes stdin (teardown), then exit.
	for {
		if _, err := codec.Read(); err != nil {
			return
		}
	}
}

func emit(codec *jsonrpc.Codec, engines, nodes []string, model string, modelNodes []string) {
	ranks := make([]schedulerwire.NodeRank, 0, len(nodes))
	for _, id := range nodes {
		ranks = append(ranks, schedulerwire.NodeRank{ID: id})
	}
	for _, engine := range engines {
		if err := codec.Notify("schedule:priority", schedulerwire.EnginePriority{
			Engine: engine,
			Nodes:  nodes,
			Ranks:  ranks,
		}); err != nil {
			fatalf("emit schedule:priority: %v", err)
		}
	}
	if model != "" {
		// The scheduler emits the frame without a generation; the broker mints
		// one per key. The engine is the first in the list — one process hosts
		// every facade, and the tests front a single engine.
		if err := codec.Notify(schedulerwire.MethodModelPriority, schedulerwire.ModelPriority{
			Engine: engines[0],
			Model:  model,
			Nodes:  modelNodes,
		}); err != nil {
			fatalf("emit %s: %v", schedulerwire.MethodModelPriority, err)
		}
	}
}

func waitForFile(path string) {
	for {
		if _, err := os.Stat(path); err == nil {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func splitCSV(s string) []string {
	var out []string
	for _, part := range strings.Split(s, ",") {
		if part = strings.TrimSpace(part); part != "" {
			out = append(out, part)
		}
	}
	return out
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "fakescheduler: "+format+"\n", args...)
	os.Exit(2)
}

// stdio adapts the process's stdin/stdout into the single ReadWriter the
// shared codec wants. Reads and writes go to different fds, so the two
// goroutines (drain and emit) never contend on one handle.
type stdio struct{}

func (stdio) Read(p []byte) (int, error)  { return os.Stdin.Read(p) }
func (stdio) Write(p []byte) (int, error) { return os.Stdout.Write(p) }
