// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Supervised-runner slot reading for Ollama.
//
// The PAIR-launched `ollama serve` spawns one runner child per loaded model
// (observed live on the hub: .../Ollama.app/Contents/Resources/llama-server
// --model <blob> -c <ctx> -np <N> ...), and each runner states the effective
// slot count in its argv. This file decodes that figure out of the children's
// argv and — separately — enumerates the children of the supervised process to
// collect it. The two are kept apart so the decode is a pure function the
// tests can drive without touching the process table.
//
// The decode is defensive by construction: a slot figure is engine-stated only
// when EVERY enumerated runner states the SAME positive count. A runner whose
// flag is absent, unparseable, or non-positive is unflagged, and a single
// unflagged runner — or any disagreement — leaves the figure unknown. Absent is
// never zero: publishing 0 where the engine stated nothing would let an
// exclusion-shaped value masquerade as a stated capacity.

package main

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/shirou/gopsutil/v4/process"
)

// ollamaRunnerSlots decodes the slot count the enumerated runner argvs state,
// and reports whether they agree on one. stated is true only when at least one
// runner stated a positive count and every runner stated the same one; any
// unflagged runner, any disagreement, or an empty list yields (0, false). The
// figure is then the engine's own, not PAIR's guess.
func ollamaRunnerSlots(runnerArgvs [][]string) (slots int, stated bool) {
	agreed, anyStated := 0, false
	for _, argv := range runnerArgvs {
		n, ok := runnerArgvSlots(argv)
		if !ok {
			// This runner states no usable count. It could have disagreed with
			// the others, so the whole enumeration is unknown — never drop it
			// and publish the rest's agreement.
			return 0, false
		}
		if !anyStated {
			agreed, anyStated = n, true
		} else if agreed != n {
			return 0, false // runners disagree: no single stated figure
		}
	}
	if !anyStated {
		return 0, false // no runners: nothing stated the count
	}
	return agreed, true
}

// runnerArgvSlots returns the slot count a single runner argv states, or
// ok=false when it states none. The scan accepts the short "-np <int>" form
// and the long "--parallel <int>" / "--parallel=<int>" forms; llama-server
// treats them as the same knob. The last occurrence of the knob in the argv
// wins, as the engine's own flag parser does. A value that is absent, not an
// integer, or not positive leaves the runner unflagged: a runner that cannot
// state a real count is unknown, never zero.
func runnerArgvSlots(argv []string) (int, bool) {
	slots, stated := 0, false
	for i := 0; i < len(argv); i++ {
		tok := argv[i]
		var value string
		var hasValue bool
		switch {
		case tok == "-np" || tok == "--parallel":
			if i+1 < len(argv) {
				value, hasValue = argv[i+1], true
				i++ // its value token, not a flag of its own
			}
		case strings.HasPrefix(tok, "--parallel="):
			value, hasValue = strings.TrimPrefix(tok, "--parallel="), true
		default:
			continue
		}
		if !hasValue {
			// The last occurrence carries no value: the runner is unflagged,
			// even if an earlier occurrence stated one.
			slots, stated = 0, false
			continue
		}
		n, err := strconv.Atoi(value)
		if err != nil || n <= 0 {
			slots, stated = 0, false
			continue
		}
		slots, stated = n, true
	}
	return slots, stated
}

// supervisedRunnerArgvs is the seam the ollama capacity reader reaches the
// supervised-runner enumeration through (the plan's package-level function
// variable). It defaults to the real supervisedRunnerArgv method; the
// application tests in enginestate_test.go replace it with a stub so the
// decode and ladder tests never touch the process table or spawn anything.
var supervisedRunnerArgvs = (*Executor).supervisedRunnerArgv

// supervisedRunnerArgv enumerates the argv of the supervised engine's runner
// children — the PAIR-launched `ollama serve` and the model runners it spawns.
// It returns false when there is no supervised process to enumerate (the engine
// was not PAIR-started, has stopped, or its handle carries no process), so the
// caller has no runner facts and must leave slots absent.
//
// The enumeration is process-table work, never an engine read: it lists the
// children of the supervised PID and keeps only the ones that are ollama runner
// images running under the same real user — the PID-reuse guard. A child whose
// argv cannot be read is returned as an empty argv, which the decode treats as
// unflagged (forces unknown) rather than skipping: a child PAIR cannot classify
// is never silently dropped from the agreement.
func (e *Executor) supervisedRunnerArgv(engine string) ([][]string, bool) {
	st, err := e.state(engine)
	if err != nil {
		return nil, false
	}
	// The guarded read mirrors launchArgsIfOurs: st.proc is only a record of a
	// command PAIR itself wrote while it is non-nil, and the pid is taken under
	// the same lock. The process-table walk below runs outside the lock — it is
	// far too slow to hold st.mu for.
	st.mu.Lock()
	if st.proc == nil || st.proc.cmd == nil || st.proc.cmd.Process == nil {
		st.mu.Unlock()
		return nil, false
	}
	pid := st.proc.cmd.Process.Pid
	st.mu.Unlock()

	// The ruling fixes this method's signature without a context, and gopsutil's
	// process-table reads (a /proc glob, a sysctl, a toolhelp snapshot) are
	// bounded local syscalls it does not actually cancel on ctx — the ctx only
	// parameterizes the /proc path lookup. The sweep's cancellation surface is
	// the reader's HTTP reads, so a Background context here loses nothing.
	ctx := context.Background()
	parent, err := process.NewProcessWithContext(ctx, int32(pid))
	if err != nil {
		return nil, false // the supervised process is gone or unreadable
	}
	children, err := parent.ChildrenWithContext(ctx)
	if err != nil {
		return nil, false
	}

	argvs := make([][]string, 0, len(children))
	for _, child := range children {
		argv, err := child.CmdlineSliceWithContext(ctx)
		if err != nil || len(argv) == 0 {
			// An unreadable child counts as a runner whose flag is unparseable
			// (forces unknown), never as a skip: PAIR cannot rule out that it is
			// a runner it should have counted.
			argvs = append(argvs, nil)
			continue
		}
		if !isOllamaRunnerImage(argv[0]) {
			continue // not an ollama runner child: not enumerated at all
		}
		sameUser, verifiable := childRunsAsUs(ctx, child)
		if !verifiable {
			// A runner-shaped child whose ownership cannot be confirmed: count
			// it as unflagged (forces unknown) rather than vouch for it, so a
			// possible disagreement is never silently dropped.
			argvs = append(argvs, nil)
			continue
		}
		if !sameUser {
			continue // the PID was reused by another user's process: not ours
		}
		argvs = append(argvs, argv)
	}
	return argvs, true
}

// isOllamaRunnerImage reports whether argv0 names an ollama runner binary: the
// basename is "llama-server" (the runner observed live on the hub, in the
// Ollama.app bundle on macOS and the standalone build on Linux) or "ollama"
// (the engine's own binary, which can spawn runners under its own name). The
// basename, not the full path, is the guard: the install location varies by
// platform and package, but the runner's name does not. The executable suffix
// is trimmed because the Windows install ships the same image under
// lib\ollama\llama-server.exe — the name the runner carries on every other
// platform — so a runner that DOES run as a child matches by that one name.
// Observed Windows behaviour is the limit of what the enumeration can do
// there: both Win11 fleet nodes (ollama 0.40.25, model resident under
// runner "llamacpp", 2026-12-27) show serve with no runner child at all —
// that build runs llamacpp in-process on Windows — so the argv rung has no
// facts to read and honestly reports unknown; on Windows the launch-env and
// derived-default rungs are the ones that can state a figure. A miss here
// is inert (the child simply never enters the enumeration), which is the
// same unknown a platform without runner children reports anyway.
func isOllamaRunnerImage(argv0 string) bool {
	base := strings.TrimSuffix(filepath.Base(argv0), ".exe")
	return base == "llama-server" || base == "ollama"
}

// childRunsAsUs reports whether the child runs under the same real user as this
// process — the PID-reuse guard — and whether the platform exposed a uid to
// compare at all. On a platform with no uid concept (Windows) both are true:
// the argv[0] basename guard stands alone there. On Unix the child's first uid
// is its real uid (Linux) or, on macOS where gopsutil exposes only the
// effective uid, that figure — equal to the real uid for every non-setuid
// process PAIR runs. Where the uid cannot be read (the child just exited, or a
// permission quirk) verifiable is false and the caller treats the runner-shaped
// child as unflagged rather than vouching for it.
func childRunsAsUs(ctx context.Context, child *process.Process) (sameUser, verifiable bool) {
	ourUID := os.Getuid()
	if ourUID < 0 {
		return true, true // no uid concept (Windows): nothing to compare
	}
	uids, err := child.UidsWithContext(ctx)
	if err != nil || len(uids) == 0 {
		return false, false // uid unreadable: ownership unverifiable
	}
	return int(uids[0]) == ourUID, true
}
