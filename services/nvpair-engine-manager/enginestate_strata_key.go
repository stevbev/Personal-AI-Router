// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The Strata instance-key resolver. A GUI-launched Strata always serves its
// private engine port behind a key: the GUI host either uses the Serving-page
// key or generates a random one per instance and persists it in the run
// config it hands serve.server (app/host/server/native-control.mjs:1763-1766
// in the Strata source; the front reads it once at startup). The console
// path's "api_key": "none" sentinel — and every older keyless answer — keeps
// capacity reads keyless; this resolver exists only for what refuses.
//
// Resolution order within one capacity sweep:
//
//  1. the serving process itself: pidOnPort + its argv's --config (guarded
//     by argv --port equality, so PID reuse cannot point PAIR at another
//     instance's file);
//  2. the fallback scan of ~/.strata/data/native-instances for a config
//     whose port matches — newest mtime wins, because a GUI Load replaces
//     the config with a new file rather than editing the old one.
//
// Both legs re-read the current file every time: nothing here is cached
// across sweeps, so a rotated key is used by the very next sweep and no
// stale-key state exists to invalidate. The key is a credential: it is never
// logged (only the port and key-source are), never embedded in an error,
// and sent only as a loopback Bearer header to the engine it came from.

package main

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/shirou/gopsutil/v4/process"
)

// strataInstanceConfig is the slice of the GUI-written run config PAIR reads.
// Only these two fields are ever parsed; the file holds paths and settings
// PAIR has no reason to look at.
type strataInstanceConfig struct {
	Port   int    `json:"port"`
	APIKey string `json:"api_key"`
}

// strataConfigReadLimit bounds one config read. The GUI writes a few
// kilobytes; a file past this limit is not a run config, and the reader
// never looks past the head of it — mirroring how the capacity HTTP reads
// bound every engine body.
const strataConfigReadLimit = 1 << 20

// strataPeekConfig reads the two fields once, for the strict reader and the
// scan alike. Anything unreadable, unparseable, or oversized is simply "no
// config here".
func strataPeekConfig(path string) (strataInstanceConfig, bool) {
	f, err := os.Open(path)
	if err != nil {
		return strataInstanceConfig{}, false
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, strataConfigReadLimit))
	if err != nil {
		return strataInstanceConfig{}, false
	}
	var cfg strataInstanceConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return strataInstanceConfig{}, false
	}
	return cfg, true
}

// strataKeyFromConfigFile states the file's key only if the file speaks for
// the engine being read: the port must agree exactly (a disagreement is PID
// reuse or a stale file, and credentials never cross engines), and the key
// must be a real one — the keyless sentinel in any casing, a blank, and any
// unreadable shape all mean "no key here".
func strataKeyFromConfigFile(path string, wantPort int) (string, bool) {
	cfg, ok := strataPeekConfig(path)
	if !ok || cfg.Port != wantPort {
		return "", false
	}
	key := strings.TrimSpace(cfg.APIKey)
	if key == "" || strings.EqualFold(key, "none") {
		return "", false
	}
	return key, true
}

// strataConfigPathFromArgs picks --config out of a serve.server command
// line, guarded by --port equality: a process listening on the port whose
// argv disagrees about the port is somebody else's (PID reuse), and its
// config is not this engine's.
func strataConfigPathFromArgs(argv []string, wantPort int) (string, bool) {
	config, portAgrees := "", false
	want := strconv.Itoa(wantPort)
	for i := 0; i+1 < len(argv); i++ {
		switch argv[i] {
		case "--config":
			config = argv[i+1]
		case "--port":
			portAgrees = argv[i+1] == want
		}
	}
	if config == "" || !portAgrees {
		return "", false
	}
	return config, true
}

// strataServingConfigPath asks the process itself which config it serves.
// The ctx rides the gopsutil reads the way supervisedRunnerArgv passes its
// context (runnerprocs.go): those reads are local and short and do not
// cancel mid-syscall — the ctx parameterizes the /proc path lookup. The
// leg's real bound is pidOnPort's own: it shells out to lsof, falling back
// to ss, each lookup capped at portLookupTimeout, so one resolution — a
// path only an engine's own 401 ever reaches — costs at most a few seconds
// and never hangs.
func strataServingConfigPath(ctx context.Context, port int) (string, bool) {
	pid, _, ok := pidOnPort(port)
	if !ok {
		return "", false
	}
	proc, err := process.NewProcessWithContext(ctx, int32(pid))
	if err != nil {
		return "", false
	}
	argv, err := proc.CmdlineSliceWithContext(ctx)
	if err != nil {
		return "", false
	}
	return strataConfigPathFromArgs(argv, port)
}

// strataNativeInstancesScan finds the newest config claiming this port under
// the default data root. It is the fallback for when the process's argv
// cannot be read (a permission or platform surprise), not a search for any
// file that happens to hold a key: the port join is still required.
func strataNativeInstancesScan(wantPort int) (string, bool) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", false
	}
	files, err := filepath.Glob(filepath.Join(home, ".strata", "data", "native-instances", "*.json"))
	if err != nil {
		return "", false
	}
	var newest string
	var newestMtime time.Time
	for _, path := range files {
		cfg, ok := strataPeekConfig(path)
		if !ok || cfg.Port != wantPort {
			continue
		}
		st, err := os.Stat(path)
		if err != nil {
			continue
		}
		if st.ModTime().After(newestMtime) {
			newest, newestMtime = path, st.ModTime()
		}
	}
	if newest == "" {
		return "", false
	}
	return newest, true
}

// strataKeyForPort resolves the key for one refused Strata engine call.
// Every caller pays one resolution per refusal — the capacity sweep and
// an HTTP action's 401 retry both call it fresh, nothing is cached across
// calls, because the GUI regenerates the key on every launch and a cached
// answer could outlive the instance it named. When the serving process's
// own config is readable it is the sole authority: if it carries no usable
// key the answer is no key, because scanning sibling files could hand one
// engine another's credential. The scan is reached only when the process
// leg cannot answer at all. The seam (nil in production) lets reader tests
// supply keys and count lookups.
func (e *Executor) strataKeyForPort(ctx context.Context, port int) (string, bool) {
	if e.strataKeyLookup != nil {
		return e.strataKeyLookup(port)
	}
	if path, found := strataServingConfigPath(ctx, port); found {
		key, ok := strataKeyFromConfigFile(path, port)
		if ok {
			slog.Debug("strata capacity key resolved", "port", port, "key-source", "argv")
		}
		return key, ok
	}
	path, found := strataNativeInstancesScan(port)
	if !found {
		return "", false
	}
	key, ok := strataKeyFromConfigFile(path, port)
	if ok {
		slog.Debug("strata capacity key resolved", "port", port, "key-source", "scan")
	}
	return key, ok
}
