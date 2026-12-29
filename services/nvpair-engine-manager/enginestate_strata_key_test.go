// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// strataFixtureConfig writes one native-instances config file and returns
// its path. body is raw JSON so the garbage cases are expressible.
func strataFixtureConfig(t *testing.T, dir, name, body string) string {
	t.Helper()
	require.NoError(t, os.MkdirAll(dir, 0o755))
	path := filepath.Join(dir, name)
	require.NoError(t, os.WriteFile(path, []byte(body), 0o600))
	return path
}

func strataInstancesDir(home string) string {
	return filepath.Join(home, ".strata", "data", "native-instances")
}

// strataFakeHome points both home lookups (unix HOME, Windows USERPROFILE)
// at a temp dir for one test.
func strataFakeHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	return home
}

func TestStrataKeyFromConfigFile_StatesTheKeyWhenThePortAgrees(t *testing.T) {
	path := strataFixtureConfig(t, t.TempDir(), "a.json", `{"port":18500,"api_key":"secret"}`)
	key, ok := strataKeyFromConfigFile(path, 18500)
	require.True(t, ok)
	assert.Equal(t, "secret", key)
}

// The join between engine and file is the port: a file that disagrees is not
// this engine's config, and its credentials must never travel.
func TestStrataKeyFromConfigFile_RefusesAConfigThatDisagreesOnPort(t *testing.T) {
	path := strataFixtureConfig(t, t.TempDir(), "a.json", `{"port":9999,"api_key":"secret"}`)
	key, ok := strataKeyFromConfigFile(path, 18500)
	assert.False(t, ok)
	assert.Equal(t, "", key, "a refusal carries no key, not even the wrong one")
}

// Every shape that means "there is no key here" answers the same way: the
// keyless sentinel (in any casing), a blank, a file that is not a config,
// a config without the fields, and a file that cannot be read.
func TestStrataKeyFromConfigFile_TakesSentinelAndGarbageAsNoKey(t *testing.T) {
	cases := map[string]string{
		"lowercase sentinel": `{"port":18500,"api_key":"none"}`,
		"uppercase sentinel": `{"port":18500,"api_key":"NONE"}`,
		"blank key":          `{"port":18500,"api_key":"  "}`,
		"missing field":      `{"port":18500}`,
		"malformed JSON":     `{"port":18500,"api_key":`,
		// A GUI config is a few kilobytes; anything this large is not one,
		// and the reader must only ever look at its bounded head — a valid
		// prefix padded past the limit stays unread, exactly like garbage.
		"oversized valid prefix": `{"port":18500,"api_key":"secret","pad":"` + strings.Repeat("x", 1<<20) + `"}`,
	}
	for name, body := range cases {
		t.Run(name, func(t *testing.T) {
			path := strataFixtureConfig(t, t.TempDir(), "a.json", body)
			_, ok := strataKeyFromConfigFile(path, 18500)
			assert.False(t, ok)
		})
	}
	t.Run("unreadable path", func(t *testing.T) {
		_, ok := strataKeyFromConfigFile(filepath.Join(t.TempDir(), "absent.json"), 18500)
		assert.False(t, ok)
	})
}

func TestStrataConfigPathFromArgs_ReadsTheServingProcessCommandLine(t *testing.T) {
	// The argv shape a live macOS serve.server carries (captured 2026-12-29).
	serving := []string{
		"python3.12", "-m", "serve.server",
		"--engine", "strata",
		"--config", "/tmp/instance.json",
		"--host", "127.0.0.1",
		"--port", "18500",
		"--ready-file", "x",
	}
	path, ok := strataConfigPathFromArgs(serving, 18500)
	require.True(t, ok)
	assert.Equal(t, "/tmp/instance.json", path)

	_, ok = strataConfigPathFromArgs([]string{"python3.12", "-m", "serve.server", "--port", "18500"}, 18500)
	assert.False(t, ok, "a process without --config is not an instance we can read")

	_, ok = strataConfigPathFromArgs([]string{"python3.12", "-m", "serve.server", "--config", "/tmp/instance.json", "--port", "18499"}, 18500)
	assert.False(t, ok, "a PID whose --port disagrees is PID reuse: the file belongs to another engine")
}

func TestStrataNativeInstancesScan_PicksNewestMatchForThePort(t *testing.T) {
	home := strataFakeHome(t)
	dir := strataInstancesDir(home)
	older := strataFixtureConfig(t, dir, "older.json", `{"port":18500,"api_key":"outdated"}`)
	newest := strataFixtureConfig(t, dir, "newest.json", `{"port":18500,"api_key":"current"}`)
	strataFixtureConfig(t, dir, "other.json", `{"port":9999,"api_key":"elsewhere"}`)
	yesterday := time.Now().Add(-24 * time.Hour)
	require.NoError(t, os.Chtimes(older, yesterday, yesterday))

	path, ok := strataNativeInstancesScan(18500)
	require.True(t, ok)
	assert.Equal(t, newest, path, "a GUI Load replaces the config with a new file; the newest match is the live one")

	_, ok = strataNativeInstancesScan(4242)
	assert.False(t, ok, "no config for the port is no key")
}

func TestStrataKeyForPort_UsesTheSeamWhenPresent(t *testing.T) {
	strataFakeHome(t) // disk holds nothing: a returned key can only be the seam's
	ex := llamaTestExecutor(t, "strata")
	ex.strataKeyLookup = func(port int) (string, bool) {
		require.Equal(t, 18500, port)
		return "from-seam", true
	}
	key, ok := ex.strataKeyForPort(context.Background(), 18500)
	require.True(t, ok)
	assert.Equal(t, "from-seam", key)
}

func TestStrataKeyForPort_FallsBackToTheScanWhenNoProcessReads(t *testing.T) {
	home := strataFakeHome(t)
	strataFixtureConfig(t, strataInstancesDir(home), "a.json", `{"port":4242,"api_key":"scan-key"}`)
	ex := llamaTestExecutor(t, "strata")

	// Nothing listens on 4242 in the test environment, so the argv leg finds
	// no process and the port scan carries the answer.
	key, ok := ex.strataKeyForPort(context.Background(), 4242)
	require.True(t, ok)
	assert.Equal(t, "scan-key", key)
}
