// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// The supervised `ollama serve` process spawns one runner child per loaded
// model, and each runner carries the effective slot count in its argv: the
// short `-np N` form observed live on the hub, or the long `--parallel` form
// (llama-server accepts both spellings). These tests pin the pure decode of
// that argv into a slot figure, and the all-or-nothing agreement rule behind
// it: a figure is engine-stated only when EVERY enumerated runner states the
// SAME positive count. Any runner without a parseable positive count, any
// disagreement, or no runners at all leaves the figure unknown — (0, false) —
// never a guess and never a zero that could read as a stated capacity.

// runnerProc is the runner child's argv[0] as observed live on the hub: the
// Ollama.app bundle's llama-server. The decode never reads argv[0] (the
// enumeration filters on it), but the realistic shape keeps the fixtures
// honest about what a runner argv actually looks like.
const runnerProc = "/Applications/Ollama.app/Contents/Resources/llama-server"

func TestOllamaRunnerSlots_AgreementIsEngineStated(t *testing.T) {
	// Two runners stating the same count: the engine stated 4 slots, and the
	// agreement is what makes it a fact rather than one child's opinion.
	got, stated := ollamaRunnerSlots([][]string{
		{runnerProc, "--model", "x", "-np", "4", "-c", "4096"},
		{runnerProc, "--model", "y", "-np", "4", "-c", "4096"},
	})
	require.True(t, stated, "runners that agree state the engine's slot count")
	require.Equal(t, 4, got)
}

func TestOllamaRunnerSlots_DisagreementIsUnknown(t *testing.T) {
	// Runners that disagree: there is no single figure the engine stated, so
	// publishing either would be PAIR's number, not the engine's.
	got, stated := ollamaRunnerSlots([][]string{
		{runnerProc, "-np", "4"},
		{runnerProc, "-np", "2"},
	})
	require.False(t, stated, "disagreeing runners state nothing")
	require.Equal(t, 0, got, "unknown is 0 carried with stated=false, never a count")
}

func TestOllamaRunnerSlots_MissingFlagOnAnyRunnerIsUnknown(t *testing.T) {
	// One runner without the flag: its (unread) figure could disagree with the
	// stated one, so the enumeration is not fully stated and the figure stays
	// unknown — the missing runner is never silently dropped from the
	// agreement.
	got, stated := ollamaRunnerSlots([][]string{
		{runnerProc, "-np", "4"},
		{runnerProc, "--model", "x"},
	})
	require.False(t, stated)
	require.Equal(t, 0, got)
}

func TestOllamaRunnerSlots_NoRunnersIsUnknown(t *testing.T) {
	// No runner children enumerated: nothing stated the count, so it stays
	// unknown. An empty engine (no models loaded) and a failed enumeration
	// both arrive here as "no runners".
	got, stated := ollamaRunnerSlots(nil)
	require.False(t, stated)
	require.Equal(t, 0, got)

	got, stated = ollamaRunnerSlots([][]string{})
	require.False(t, stated, "an empty runner list states nothing either")
	require.Equal(t, 0, got)
}

func TestOllamaRunnerSlots_ParsesLongFormAndBadValues(t *testing.T) {
	t.Run("the long --parallel form states the count", func(t *testing.T) {
		got, stated := ollamaRunnerSlots([][]string{{runnerProc, "--parallel", "3"}})
		require.True(t, stated)
		require.Equal(t, 3, got)
	})

	t.Run("the --parallel=value form states the count", func(t *testing.T) {
		got, stated := ollamaRunnerSlots([][]string{{runnerProc, "--parallel=3"}})
		require.True(t, stated)
		require.Equal(t, 3, got)
	})

	t.Run("an unparseable value leaves the runner unflagged", func(t *testing.T) {
		got, stated := ollamaRunnerSlots([][]string{{runnerProc, "-np", "zero"}})
		require.False(t, stated)
		require.Equal(t, 0, got)
	})

	t.Run("a non-positive value leaves the runner unflagged", func(t *testing.T) {
		got, stated := ollamaRunnerSlots([][]string{{runnerProc, "-np", "0"}})
		require.False(t, stated)
		require.Equal(t, 0, got)
	})

	t.Run("the flag as the last token leaves the runner unflagged", func(t *testing.T) {
		got, stated := ollamaRunnerSlots([][]string{{runnerProc, "-np"}})
		require.False(t, stated, "a flag with no value states nothing")
		require.Equal(t, 0, got)
	})

	t.Run("the last occurrence of a repeated flag wins", func(t *testing.T) {
		got, stated := ollamaRunnerSlots([][]string{{runnerProc, "-np", "2", "-np", "4"}})
		require.True(t, stated)
		require.Equal(t, 4, got)
	})

	t.Run("an unflagged runner forces the whole enumeration unknown", func(t *testing.T) {
		// One runner states 4, the other's value is unparseable: the unread
		// runner could have disagreed, so the agreement fails as a whole.
		got, stated := ollamaRunnerSlots([][]string{
			{runnerProc, "-np", "4"},
			{runnerProc, "-np", "zero"},
		})
		require.False(t, stated)
		require.Equal(t, 0, got)
	})
}

// The enumeration's image gate decides which children of the supervised
// serve count as runners. Both spellings of every observed runner install
// must pass: macOS/Linux ship the bare name, and the captured Windows
// install (canopus, 2026-12-27) ships llama-server.exe and ollama.exe
// under lib\ollama\ — the same names, the executable suffix being the
// platform spelling. Windows-style backslash paths are deliberately absent
// from the table: filepath.Base splits on '\' only on Windows, so those
// forms belong to a Windows run of this suite, not to the table's point.
func TestIsOllamaRunnerImage_MatchesObservedNamesWithOrWithoutWindowsSuffix(t *testing.T) {
	cases := []struct {
		argv0 string
		want  bool
		why   string
	}{
		{"/Applications/Ollama.app/Contents/Resources/llama-server", true, "the hub's macOS runner"},
		{"/usr/local/bin/ollama", true, "a runner re-executed under the engine's own name"},
		{"/opt/ollama/lib/ollama/llama-server.exe", true, "the captured Windows runner"},
		{"/opt/ollama/ollama.exe", true, "the captured Windows engine image"},
		{"llama-server.exe", true, "bare basename still gates on the name"},
		{"/bin/bash", false, "an unrelated child of serve is never a runner"},
		{"C:/Windows/system32/conhost.exe", false, "the console host child seen live on Windows is not a runner"},
		{"/opt/ollama/lib/ollama/llama-quantize.exe", false, "the quantizer beside the runner is not a runner"},
	}
	for _, tc := range cases {
		t.Run(tc.argv0, func(t *testing.T) {
			require.Equal(t, tc.want, isOllamaRunnerImage(tc.argv0), tc.why)
		})
	}
}
