// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Cross-process test for the scanner's engine-capacity fetch. A real
// nvpair-node-scanner binary registers a stub engine-manager (loopback HTTP,
// answering only /v1/engine-state), pulls its capacity on the 2 s loop, and
// carries the document out in discovery:node-* for the local record. Nothing
// at compile time ties the scanner's engineCapacityPath string to
// engine-manager's engineCapacityPath constant, and this is the scanner↔
// engine-manager half of that contract — the broker's own projection is not
// under test here — so the test speaks to the scanner's stdio directly: the
// stub answers only that path, and the assertions are the full
// noderec.DirectoryNode the scanner publishes. A renamed path, a decoder that
// collapses "models":[] into null or vice versa, or a fetch that
// never lands all fail here instead of reporting nothing forever.
package tests

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/noderec"
)

func TestScanner_FoldsEngineManagerCapacityIntoTheLocalRecord(t *testing.T) {
	if testing.Short() {
		t.Skip("needs the scanner's 2 s capacity loop to run; skipped under -short")
	}

	// Three capacity states in one document, and one engine key that is
	// deliberately absent from it: ollama answers with inventory, lmstudio
	// with "read, serves nothing" ([]), vllm with "inventory not read"
	// (null). No record carries an "engine" field and none carries
	// observedAtUnix: the scanner must name every record from its map key
	// and stamp the receipt time itself.
	const capacityBody = `{"engines":{` +
		`"ollama":{"slotsTotal":8,"slotsInUse":2,"queueLength":1,"contextPool":65536,` +
		`"models":[{"name":"llama3:8b","loaded":true,"slotsShare":8,"contextPerSlot":8192,"inFlightEngine":1}]},` +
		`"lmstudio":{"slotsTotal":4,"models":[]},` +
		`"vllm":{"models":null}}}`

	var mu sync.Mutex
	var requested []string
	emStub := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		requested = append(requested, r.URL.Path)
		mu.Unlock()
		if r.URL.Path != "/v1/engine-state" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, err := w.Write([]byte(capacityBody))
		assert.NoError(t, err)
	}))
	t.Cleanup(emStub.Close)
	stubURL, err := url.Parse(emStub.URL)
	require.NoError(t, err, "parse capacity stub URL")
	emPort, err := strconv.Atoi(stubURL.Port())
	require.NoError(t, err, "capacity stub port")

	// Run the scanner itself on stdio, outside any cluster, so this host's
	// own engine-manager reaches it over the loopback plaintext personality
	// — the same one engine-manager serves in every membership state.
	// --cluster-dir is a throwaway so the test never reads or mints the
	// developer's own identity.
	cmd := exec.Command(scannerBin, "--cluster-dir", t.TempDir())
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	require.NoError(t, err, "scanner stdin pipe")
	stdout, err := cmd.StdoutPipe()
	require.NoError(t, err, "scanner stdout pipe")
	require.NoError(t, cmd.Start(), "start scanner")
	t.Cleanup(func() {
		_ = stdin.Close()
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})
	events := startMsgReader(t, stdout)

	frame, err := json.Marshal(map[string]any{
		"jsonrpc": "2.0", "id": 1, "method": "discovery:register",
		"params": noderec.RegisterParams{Service: noderec.ServiceEngineManager, Port: emPort},
	})
	require.NoError(t, err, "marshal register frame")
	startedAt := time.Now()
	_, err = stdin.Write(append(frame, '\n'))
	require.NoError(t, err, "register engine-manager with the scanner")

	deadline := time.After(30 * time.Second)
	for {
		select {
		case msg, ok := <-events:
			require.True(t, ok, "scanner stream closed before publishing capacity")
			if msg.Method != noderec.NotifyNodeUpdated && msg.Method != noderec.NotifyNodeDiscovered {
				continue
			}
			var event noderec.NodeEvent
			require.NoError(t, json.Unmarshal(msg.Params, &event), "unmarshal %s", msg.Method)
			node := event.Node
			if node.IdentityVerification != noderec.IdentityLocal || node.CapacityByEngine == nil {
				continue // the pre-capacity publications of the local record
			}

			// The document's shape survived HTTP, the decode, the directory,
			// and the event wire intact.
			assert.Equal(t, []string{"lmstudio", "ollama", "vllm"}, sortedCapacityEngines(node),
				"exactly the engines the document carried; an absent key stays absent")

			ollama, present := node.EngineCapacity("ollama")
			require.True(t, present)
			assert.Equal(t, "ollama", ollama.Engine, "the scanner names each record from its map key")
			require.NotNil(t, ollama.SlotsTotal)
			assert.Equal(t, 8, *ollama.SlotsTotal, "slotsTotal")
			require.NotNil(t, ollama.SlotsInUse)
			assert.Equal(t, 2, *ollama.SlotsInUse, "slotsInUse")
			require.NotNil(t, ollama.QueueLength)
			assert.Equal(t, 1, *ollama.QueueLength, "queueLength")
			require.NotNil(t, ollama.ContextPool)
			assert.Equal(t, 65536, *ollama.ContextPool, "contextPool")
			require.Len(t, ollama.Models, 1)
			assert.Equal(t, "llama3:8b", ollama.Models[0].Name, "model row")
			assert.True(t, ollama.Models[0].Loaded, "loaded row")
			require.NotNil(t, ollama.Models[0].SlotsShare)
			assert.Equal(t, 8, *ollama.Models[0].SlotsShare, "per-row slotsShare")
			require.NotNil(t, ollama.Models[0].ContextPerSlot)
			assert.Equal(t, 8192, *ollama.Models[0].ContextPerSlot, "per-row contextPerSlot")
			require.NotNil(t, ollama.Models[0].InFlightEngine)
			assert.Equal(t, 1, *ollama.Models[0].InFlightEngine, "per-row inFlightEngine")
			assert.GreaterOrEqual(t, ollama.ObservedAtUnix, startedAt.Unix(),
				"the receipt stamp comes from this side of the wire, not the peer's clock")
			assert.LessOrEqual(t, ollama.ObservedAtUnix, time.Now().Unix()+1,
				"a receipt stamp cannot lie about the future")
			assert.Nil(t, ollama.Models[0].Downloaded,
				`a row that says nothing about download must not be told it owns one`)

			lmstudio, present := node.EngineCapacity("lmstudio")
			require.True(t, present)
			require.NotNil(t, lmstudio.Models,
				`"models":[] is the authoritative "serves nothing" and must not decode to null`)
			assert.Empty(t, lmstudio.Models)

			vllm, present := node.EngineCapacity("vllm")
			require.True(t, present)
			assert.Nil(t, vllm.Models,
				`"models":null means the inventory was not read and must not become "serves nothing"`)
			assert.Nil(t, vllm.SlotsTotal, "an unreported counter stays unreported, never zero")
			return
		case <-deadline:
			mu.Lock()
			paths := requested
			mu.Unlock()
			require.FailNowf(t, "capacity never reached the local directory record",
				"paths the scanner requested from the stub: %v", paths)
		}
	}
}

// sortedCapacityEngines lists the engines the published record carries, in a
// stable order for comparison.
func sortedCapacityEngines(node noderec.DirectoryNode) []string {
	engines := make([]string, 0, len(node.CapacityByEngine))
	for engine := range node.CapacityByEngine {
		engines = append(engines, engine)
	}
	slices.Sort(engines)
	return engines
}
