// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// fakeproxy is a wire-level fixture for a pre-stage-2 proxy build in the
// cross-version interop tests. It runs the real nvpair-proxy as a child and
// forwards the broker's frames to it verbatim — except model/set-priority,
// which a build from before that method existed would answer -32601 exactly
// the way nvpair-proxy answers any unknown method. Everything else
// (facade/enable, node/*, routing, ready notifications, responses upward)
// passes through untouched, so the broker sees a proxy that is fully alive
// except for that one method.
//
// The real proxy's path comes from the environment because the broker spawns
// the proxy fixture with its standard fixed argv:
//
//	NVPAIR_TEST_REAL_PROXY  path to the real nvpair-proxy binary (required)
//
// Lifecycle mirrors the real child: when the broker closes stdin the real
// proxy sees EOF and exits; when the real proxy exits the fixture exits too,
// so the broker's supervisor observes the death it would observe for the real
// binary. The fixture's own argv is passed through to the real proxy
// unchanged (--log-level and any cluster flags the broker adds), so the
// fixture parses no flags of its own.
//
// Both directions are pumped line-by-line (JSON-RPC frames are newline
// delimited) and every write to the fixture's stdout — the real proxy's
// forwarded frames and the one intercepted answer — goes through a single
// mutex, so a frame is never torn by a concurrent write.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"os/signal"
	"sync"
	"syscall"

	"nvpair-shared/applog"
	"nvpair-shared/engines"
	"nvpair-shared/jsonrpc"
)

// interceptedMethod is the one method this fixture answers itself. A proxy
// build without it falls through to the unknown-method default, so the answer
// is the -32601 nvpair-proxy itself produces for an unknown method.
const interceptedMethod = "model/set-priority"

// Frame caps. The broker reads the proxy link with a 1 MiB codec, so the real
// proxy never emits a frame larger than that; these caps are generous
// head-room, not tuned limits.
const (
	inboundFrameBytes  = 4 << 20
	outboundFrameBytes = 4 << 20
)

// outMu serializes every write to the fixture's stdout: the real proxy's
// forwarded frames and the intercepted answer share it, so neither tears the
// other's frame.
var outMu sync.Mutex

func main() {
	// The fixture parses no flags of its own. The broker hands the proxy a
	// fixed argv (--log-level, and --cluster-dir when the node is clustered);
	// every one of those belongs to the REAL proxy, which parses them itself.
	// Parsing them here would reject --cluster-dir as undefined, so os.Args[1:]
	// is passed through verbatim and nothing is consumed.
	applog.Init("fakeproxy", slog.LevelInfo)

	realBin := os.Getenv("NVPAIR_TEST_REAL_PROXY")
	if realBin == "" {
		fatalf("NVPAIR_TEST_REAL_PROXY is required")
	}

	cmd := exec.Command(realBin, os.Args[1:]...)
	childStdin, err := cmd.StdinPipe()
	if err != nil {
		fatalf("stdin pipe: %v", err)
	}
	childStdout, err := cmd.StdoutPipe()
	if err != nil {
		fatalf("stdout pipe: %v", err)
	}
	// The real proxy's stderr rides the fixture's, which the broker already
	// routes into its own non-blocking stderr sink — the same path a real
	// proxy's stderr takes.
	cmd.Stderr = os.Stderr

	if err := cmd.Start(); err != nil {
		fatalf("start %s: %v", realBin, err)
	}
	slog.Info("fakeproxy started real proxy", "path", realBin, "pid", cmd.Process.Pid)

	// broker → real proxy, one method intercepted. The intercepted answer is
	// written to the fixture's stdout (the broker), never to the real proxy.
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		sc.Buffer(make([]byte, 0, 64*1024), inboundFrameBytes)
		for sc.Scan() {
			line := sc.Bytes()
			if resp, method, intercepted := interceptFrame(line); intercepted {
				emitOut(resp)
				slog.Info("fakeproxy answered method-not-found", "method", method)
				continue
			}
			if _, werr := childStdin.Write(append(line, '\n')); werr != nil {
				// The real proxy is gone or the pipe broke; the exit path
				// below owns the shutdown from here.
				return
			}
		}
		// The broker closed stdin: the real proxy shuts down on its own EOF.
		_ = childStdin.Close()
	}()

	// real proxy → broker, verbatim, one frame at a time through the shared
	// stdout mutex. drained closes when the real proxy's stdout reaches EOF,
	// i.e. it exited and every frame has been forwarded.
	drained := make(chan struct{})
	go func() {
		sc := bufio.NewScanner(childStdout)
		sc.Buffer(make([]byte, 0, 64*1024), outboundFrameBytes)
		for sc.Scan() {
			emitOut(sc.Bytes())
		}
		close(drained)
	}()

	// A signal that reaches the fixture should take the real proxy with it;
	// the broker stops children by closing stdin, which the pump above
	// forwards, so this is only the unexpected-exit path.
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		select {
		case <-sigCh:
			_ = cmd.Process.Kill()
		case <-drained:
		}
	}()

	// Wait for the real proxy's stdout to fully drain before reaping, so the
	// forwarded frames are never cut short by Wait closing the pipe.
	<-drained
	waitErr := cmd.Wait()
	if waitErr != nil {
		var exitErr *exec.ExitError
		if errors.As(waitErr, &exitErr) {
			os.Exit(exitErr.ExitCode())
		}
		slog.Warn("real proxy exited with error", "err", waitErr)
		os.Exit(1)
	}
}

// emitOut writes one newline-terminated frame to the fixture's stdout under
// the shared mutex.
func emitOut(line []byte) {
	outMu.Lock()
	defer outMu.Unlock()
	_, _ = os.Stdout.Write(append(line, '\n'))
}

// interceptFrame reports whether the frame is a request for the one method
// this fixture answers itself. If so it returns the -32601 a pre-method build
// would write, the method as it arrived, and true. Everything else —
// unparseable frames included, which the real proxy's codec reports in its
// own way — is forwarded.
func interceptFrame(line []byte) (resp []byte, method string, intercepted bool) {
	var msg jsonrpc.Message
	if err := json.Unmarshal(line, &msg); err != nil {
		return nil, "", false
	}
	if !msg.IsRequest() {
		return nil, "", false
	}
	// The broker's fan-out sends the bare method; a client relay addresses it
	// to its engine. A build without the method has no case for either form,
	// so both fall through to the unknown-method default — and the default's
	// message echoes the method as it arrived.
	_, bare := engines.SplitAddressedMethod(msg.Method)
	if bare != interceptedMethod {
		return nil, "", false
	}
	out, err := json.Marshal(&jsonrpc.Message{
		JSONRPC: "2.0",
		ID:      msg.ID,
		Error:   &jsonrpc.RPCError{Code: -32601, Message: "method not found: " + msg.Method},
	})
	if err != nil {
		return nil, "", false
	}
	return out, msg.Method, true
}

func fatalf(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "fakeproxy: "+format+"\n", args...)
	os.Exit(2)
}
