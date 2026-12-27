// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Command fake-engine is a tiny, pure-Go stand-in for a real inference
// engine, used by the engine-manager tests. It binds the loopback
// address given in OLLAMA_HOST (or FAKE_ADDR) and serves just enough to
// satisfy readiness/health probes and the bundled actions. Being pure
// Go, it compiles and runs on every target OS, so the lifecycle tests
// need no real engine, network, or installer.
//
// It lives under testdata/ so the module's own `go build ./...` and
// `go vet ./...` skip it; the tests build it explicitly in TestMain.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// A tiny stateful model registry so list/pull/delete actions are
// observable across calls. Seeded with one model so existing
// list_models assertions still see a non-empty list. loaded tracks which
// of those models are "resident in memory" so the loaded_models endpoints
// (/api/ps, /api/v1/models) have observable, mutable state; a test drives
// it via /testctl/loaded. Both are guarded by modelsMu.
var (
	modelsMu sync.Mutex
	models   = map[string]bool{"llama3.2:1b": true}
	loaded   = map[string]bool{"llama3.2:1b": true}
)

func modelNames() []string {
	modelsMu.Lock()
	defer modelsMu.Unlock()
	out := make([]string, 0, len(models))
	for n := range models {
		out = append(out, n)
	}
	return out
}

func loadedNames() []string {
	modelsMu.Lock()
	defer modelsMu.Unlock()
	out := make([]string, 0, len(loaded))
	for n := range loaded {
		out = append(out, n)
	}
	return out
}

// The fake's Ollama-shape surfaces render the shapes live-captured from
// Ollama 0.40.25, the PAIR-managed engine (2026-12-26, the hub): /api/tags
// rows carry name/model, modified_at, size, digest, a details object whose
// context_length is the model's STATIC context, and capabilities; /api/ps
// rows carry the identity keys plus expires_at, size_vram, a TOP-LEVEL
// context_length (the loaded model's actual context — unlike the tags row's,
// which nests under details), and the runner. The capture states no parallel
// field on either surface, and the fake states none either. The capacity
// reader's decode is pinned to this capture (enginestate_ollama.go). The
// values are stand-ins; the shape is the recorded fact.
const (
	ollamaFakeContextLength = 32768 // the captured context_length, stated on both surfaces
	ollamaFakeDigest        = "4ff64a7f502a08b7616edb8ca0a79eb1853fc363d842b7df4b46915d11a3fb09"
)

// The fake's LM Studio surface renders the shape live-captured from LM
// Studio on the hub (2026-12-25): rows carry key, type, max_context_length,
// and a loaded_instances array whose entries state the engine kind that
// loaded the model and the config it loaded it with — context_length and
// parallel on the running MLX model in the capture. The real build states
// no queue field anywhere, and the fake states none either. The capacity
// reader's decode is pinned to this capture (enginestate_lmstudio.go). The
// values are stand-ins; the shape is the captured fact.
const (
	lmStudioFakeMaxContextLength = 32768 // the captured rows' max_context_length
	lmStudioFakeInstanceContext  = 8192  // the captured instance's config.context_length
	lmStudioFakeParallel         = 4     // the captured instance's config.parallel
	lmStudioFakeEngineKind       = "mlx-llm"
)

// ollamaFakeDetails is the details object the capture carries on both
// surfaces. The /api/ps variant leaves out context_length, embedding_length
// and runner: the ps row states context_length and runner at its top level
// instead, and its details carry no embedding_length at all.
func ollamaFakeDetails(withStaticContext bool) map[string]any {
	details := map[string]any{
		"parent_model":       "",
		"format":             "gguf",
		"family":             "standin",
		"families":           []string{"standin"},
		"parameter_size":     "1.00B",
		"quantization_level": "Q4_K_M",
	}
	if withStaticContext {
		details["context_length"] = ollamaFakeContextLength
		details["embedding_length"] = 1024
		details["runner"] = "ggml"
	}
	return details
}

func ollamaFakeTagsRow(name string) map[string]any {
	return map[string]any{
		"name":         name,
		"model":        name,
		"modified_at":  "2026-12-26T00:00:00Z",
		"size":         397821516,
		"digest":       ollamaFakeDigest,
		"details":      ollamaFakeDetails(true),
		"capabilities": []string{"completion", "tools", "insert"},
	}
}

func ollamaFakePsRow(name string) map[string]any {
	return map[string]any{
		"name":           name,
		"model":          name,
		"size":           928755219,
		"digest":         ollamaFakeDigest,
		"details":        ollamaFakeDetails(false),
		"expires_at":     "2026-01-01T00:00:00Z",
		"size_vram":      1712345088,
		"context_length": ollamaFakeContextLength,
		"runner":         "llamacpp",
	}
}

// engineState is the llama.cpp-router-shaped capacity picture a test paints
// with /testctl/state, mirrored from the pinned build b11146: a router owns
// the port and answers /props (router form, no capacity keys) and /models
// (the model list with status.value spellings), while each loaded model's
// child answers /slots (a bare row array whose is_processing boolean is the
// engine's non-idle test) and /props (total_slots plus the per-slot n_ctx,
// answerable from cache while sleeping) and /metrics (the "llamacpp:"-named
// gauges). There is no "state" string, no "model" field on a row, no
// process-wide context pool and no kv_unified flag, because the recorded
// engine emits none of them.
//
// Known is false until a test says otherwise, so an engine nobody configured
// answers 404 on all four surfaces — the adopted-Ollama case, where there is
// no capacity surface to read. A fresh process also has no models; naming
// "known": false is the deliberate case, though, so a POST's intent is never
// inferred (R15). slotsHits counts per-model /slots and /props reads so a
// test can prove, for example, that no capacity reader ever asks a sleeping
// model for slots: in the real engine that request queues until the model
// wakes. Guarded by modelsMu, like the maps above.
type engineState struct {
	Known       bool
	Metrics     bool
	Models      []modelState
	SlotsHits   map[string]int
	PropsHits   map[string]int
	MetricsHits map[string]int
}

// modelState is one model as the router lists it, with the facts the child
// (or its cache) would report. Status uses the engine's spellings.
type modelState struct {
	Name     string
	Status   string
	Slots    int
	Busy     int
	Nctx     int
	Deferred int
	// SlotsDelayMS parks the model's /slots answer for that long, per request
	// — a stand-in for a child whose slot task queues silently. Test-only,
	// like the whole state surface: a capacity reader's per-read bound is the
	// only thing that cuts such a read short.
	SlotsDelayMS int
}

// llamaStatuses are the status.value spellings recorded at
// server-models.h:52-62.
var llamaStatuses = []string{"loading", "loaded", "sleeping", "downloaded", "downloading", "unloaded"}

var state = engineState{SlotsHits: map[string]int{}, PropsHits: map[string]int{}, MetricsHits: map[string]int{}}

// routerBuildInfo reports the fake router's build the way llama-server does.
// Update tests control it by writing <binary>.version-output; the capacity
// reader does not care, so a missing or unparseable file still yields a
// well-formed props document with a plausible build.
func routerBuildInfo() string {
	if raw, err := os.ReadFile(os.Args[0] + ".version-output"); err == nil {
		value := strings.TrimPrefix(string(raw), "version: ")
		if _, tagged, ok := strings.Cut(value, "(build "); ok {
			value = tagged
		}
		var build int
		if _, err := fmt.Sscanf(value, "%d", &build); err == nil {
			return fmt.Sprintf("b%d-test", build)
		}
	}
	return "fake-b11146"
}

func stateSnapshot() engineState {
	modelsMu.Lock()
	defer modelsMu.Unlock()
	return state
}

func setState(next engineState) {
	if next.SlotsHits == nil {
		next.SlotsHits = map[string]int{}
	}
	if next.PropsHits == nil {
		next.PropsHits = map[string]int{}
	}
	if next.MetricsHits == nil {
		next.MetricsHits = map[string]int{}
	}
	modelsMu.Lock()
	defer modelsMu.Unlock()
	state = next
}

// recordHit counts one per-model capacity-surface query the engine received,
// whether or not it went on to answer it, so /testctl/calls shows which surfaces
// a reader touched. The maps inside engineState are shared with the snapshot, so
// the count lands in the live state even though the handler read a copy.
//
// Counting before the status gates is the point. For a model with no child, the
// query itself is the defect — the router proxies /slots, /props and /metrics to a
// child and answering can START one — so a refusal that left no trace would let a
// wake-on-read reader look perfectly clean.
func recordHit(hits map[string]int, name string) {
	modelsMu.Lock()
	defer modelsMu.Unlock()
	hits[name]++
}

func decodeBody(r *http.Request) map[string]any {
	var m map[string]any
	_ = json.NewDecoder(r.Body).Decode(&m)
	return m
}

func bstr(m map[string]any, k string) string {
	if v, ok := m[k].(string); ok {
		return v
	}
	return ""
}

// reportDownloadProgress renders one `lms get` progress redraw at the
// percentage named in os.Args[2], in the CLI's own two-decimal shape.
func reportDownloadProgress() {
	if len(os.Args) < 3 {
		os.Exit(2)
	}
	percent, err := strconv.ParseFloat(os.Args[2], 64)
	if err != nil {
		os.Exit(2)
	}
	fmt.Printf("\r[====    ] %.2f%%", percent)
}

// writeAnnouncedPartial writes the partial file a transfer leaves and prints the
// download plan line `lms get` shows for it. The plan names the quantization
// the CLI chose, never the file, and that quantization is what lets a pull that
// pins none attribute the partial to itself. Here it is the part of the
// partial's name after its last hyphen.
func writeAnnouncedPartial(partial string) {
	name := strings.TrimSuffix(strings.TrimPrefix(filepath.Base(partial), "downloading_"), ".gguf.part")
	cut := strings.LastIndex(name, "-")
	if cut < 0 || os.MkdirAll(filepath.Dir(partial), 0o755) != nil || os.WriteFile(partial, []byte("partial"), 0o644) != nil {
		os.Exit(2)
	}
	fmt.Printf("\r ↓ To download: %s %s [GGUF] - 4.68 GB\x1b[0K\n", name[:cut], name[cut+1:])
}

// resolveLMSArtifact stands in for `lms get` resolving its argument before it
// downloads anything. A huggingface.co URL resolves, and so does a bare id
// under the hub/ owner, standing for an LM Studio Hub artifact such as
// qwen/qwen3-8b. Any other bare id is a Hugging Face repository the Hub does
// not have, and fails the way LM Studio fails it, so the runner falls back to
// the repository's URL as it does for a real community model.
func resolveLMSArtifact(arg string) {
	if strings.HasPrefix(arg, "https://huggingface.co/") || strings.HasPrefix(arg, "hub/") {
		return
	}
	fmt.Fprintf(os.Stderr, "Error: Failed to resolve artifact %q: The artifact does not exist or you do not have permission to read it\n", strings.ToLower(arg))
	os.Exit(1)
}

// downloadUntilInterrupted reports progress and then blocks until this process
// has been interrupted the given number of times, the way `lms get` waits
// while it downloads. A partial file named in os.Args[3] is written first, as a
// transfer under way would have, once the model in os.Args[4], if any,
// resolves. It listens for the interrupt before reporting: the caller cancels
// as soon as it reads progress, and an interrupt nothing is listening for ends
// the process before it can answer, which is what a CLI that exits without
// confirming looks like.
//
// When it waits for more than one interrupt, it writes a file named after the
// partial with ".missed" added once the first lands, for a test that must act
// only after the stop has begun.
func downloadUntilInterrupted(interrupts int) {
	if len(os.Args) > 4 {
		resolveLMSArtifact(os.Args[4])
	}
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, os.Interrupt)
	defer signal.Stop(signals)
	if len(os.Args) > 3 {
		writeAnnouncedPartial(os.Args[3])
	}
	reportDownloadProgress()
	for i := range interrupts {
		<-signals
		if i == 0 && interrupts > 1 && len(os.Args) > 3 {
			_ = os.WriteFile(os.Args[3]+".missed", nil, 0600)
		}
	}
}

func main() {
	// Installed and staged test executables each report their own release.
	if len(os.Args) == 2 && os.Args[1] == "--version" {
		if url := os.Getenv("PAIR_TEST_VERSION_GATE"); url != "" {
			// The helper keeps both output pipes open if the probe is killed.
			helper := exec.Command(os.Args[0], "wait-for-version", url)
			helper.Stdout, helper.Stderr = os.Stdout, os.Stderr
			if err := helper.Run(); err != nil {
				log.Fatal(err)
			}
		}
		if output, err := os.ReadFile(os.Args[0] + ".version-output"); err == nil {
			fmt.Fprint(os.Stderr, string(output))
			return
		}
		version, err := os.ReadFile(os.Args[0] + ".version")
		if err != nil {
			os.Exit(2)
		}
		fmt.Fprintln(os.Stderr, "Warning: could not connect to a running Ollama instance")
		fmt.Fprintf(os.Stderr, "Warning: client version is %s\n", version)
		return
	}
	if _, err := os.Stat(os.Args[0] + ".fail-start"); err == nil {
		os.Exit(1)
	}
	if path := os.Getenv("PAIR_TEST_ENV_FILE"); path != "" {
		values := map[string]string{}
		for _, key := range []string{"OLLAMA_ORIGINS", "PAIR_TEST_LITERAL", "PAIR_TEST_EMPTY", "OLLAMA_HOST", "MODEL_ENDPOINT"} {
			values[key] = os.Getenv(key)
		}
		data, _ := json.Marshal(values)
		if os.WriteFile(path, data, 0600) != nil {
			os.Exit(2)
		}
	}
	// "--fail-launch", or a model named org/fails-to-load, stands in for a launch
	// the engine rejects, such as a model that does not fit in GPU memory.
	for _, arg := range os.Args[1:] {
		if arg == "--fail-metal-oom" || arg == "--metal-oom-before-wait" {
			// Captured vLLM-Metal warm-up diagnostic. The same Metal signature is
			// reported at https://github.com/ml-explore/mlx-examples/issues/481.
			fmt.Fprintln(os.Stderr, "RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).")
			if arg == "--metal-oom-before-wait" {
				if err := os.WriteFile(os.Getenv("PAIR_TEST_STARTUP_MARKER"), []byte("ready"), 0o600); err != nil {
					os.Exit(2)
				}
				// Keep the child alive so cancellation, rather than an OOM exit,
				// is what ends this synthetic startup.
				time.Sleep(time.Hour)
				return
			}
			fmt.Fprintln(os.Stderr, "RuntimeError: Engine core initialization failed.")
			os.Exit(1)
		}
		if arg == "--fail-launch" || arg == "org/fails-to-load" {
			fmt.Fprintln(os.Stderr, "invalid launch", os.Args[1:])
			os.Exit(2)
		}
	}
	// Like vLLM, a server started with --model serves that one model and no
	// other.
	for i, arg := range os.Args[1:] {
		served, ok := strings.CutPrefix(arg, "--model=")
		if arg == "--model" && i+2 < len(os.Args) {
			served, ok = os.Args[i+2], true
		}
		if ok {
			models = map[string]bool{served: true}
			loaded = map[string]bool{served: true}
		}
	}
	// FAKE_SERVE_MODEL stands in for a server someone started on another model
	// than the saved launch arguments name, which PAIR then adopted.
	if served := os.Getenv("FAKE_SERVE_MODEL"); served != "" {
		models = map[string]bool{served: true}
		loaded = map[string]bool{served: true}
	}
	if path := os.Getenv("FAKE_START_LOG"); path != "" {
		file, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0600)
		if err != nil {
			os.Exit(2)
		}
		_ = json.NewEncoder(file).Encode(os.Args[1:])
		_ = file.Close()
	}
	// Subcommands used by command-mode + cmd-action tests. They run and
	// exit (no server), standing in for a daemon's control CLI.
	if len(os.Args) > 1 {
		switch os.Args[1] {
		// The five download subcommands stand in for `lms get` and cover the
		// ways it can answer an interrupt. Each takes the percentage to report
		// so the caller owns that number and can assert on the same constant it
		// passed in, then optionally the partial file its transfer leaves.
		case "canceldownload", "downloadmissesfirstinterrupt": // answers the prompt and confirms the cancellation
			// The first interrupt can land while `lms get` is mid-redraw and
			// never reach the handler that prints the prompt, and then the
			// second is the one it answers.
			interrupts := 1
			if os.Args[1] == "downloadmissesfirstinterrupt" {
				interrupts = 2
			}
			downloadUntilInterrupted(interrupts)
			fmt.Fprint(os.Stderr, "Continue to download in the background? (Y/N): ")
			answer, err := bufio.NewReader(os.Stdin).ReadString('\n')
			if err != nil || strings.TrimSpace(answer) != "n" {
				os.Exit(2)
			}
			fmt.Fprintln(os.Stderr, "Download canceled.")
			os.Exit(1)
		case "downloadcompletes": // finishes as the interrupt lands
			downloadUntilInterrupted(1)
			fmt.Fprintln(os.Stderr, "Download completed.")
			return
		case "downloadsilent": // exits without answering the prompt
			downloadUntilInterrupted(1)
			os.Exit(1)
		case "downloadignoresinterrupt": // never acknowledges, so it has to be killed
			// Take delivery of the interrupt and do nothing with it. Calling
			// signal.Ignore instead is worse than a no-op on Windows: the
			// runtime's console handler exits the process for an event no
			// receiver wants, which is the opposite of what this stands for.
			swallowed := make(chan os.Signal, 1)
			signal.Notify(swallowed, os.Interrupt)
			defer signal.Stop(swallowed)
			reportDownloadProgress()
			// Sleeping rather than blocking forever: a bare receive is the
			// runtime's deadlock condition, and that panic would exit the very
			// process this case needs to outlive its interrupt.
			time.Sleep(time.Hour)
			os.Exit(2)
		case "downloadleavesahelper": // stand in for an `lms get` that finishes
			// while a process it started keeps its output open, and write that
			// process's PID so the test can stop it.
			// args: downloadleavesahelper <percent> <pidfile>
			if len(os.Args) < 4 {
				os.Exit(2)
			}
			reportDownloadProgress()
			helper := exec.Command(os.Args[0], "holdoutput")
			helper.Stdout, helper.Stderr = os.Stdout, os.Stderr
			if helper.Start() != nil || os.WriteFile(os.Args[3], []byte(strconv.Itoa(helper.Process.Pid)), 0o644) != nil {
				os.Exit(2)
			}
			fmt.Fprintln(os.Stderr, "Download completed.")
			return
		case "wait-for-version":
			client := http.Client{Timeout: 15 * time.Second}
			resp, err := client.Get(os.Args[2])
			if err != nil {
				log.Fatal(err)
			}
			resp.Body.Close()
			return
		case "holdoutput": // the helper downloadleavesahelper starts
			time.Sleep(time.Minute)
			os.Exit(2)
		case "daemon", "server":
			if strings.Join(os.Args[1:], " ") == "daemon status" {
				if data, err := os.ReadFile(os.Getenv("PAIR_TEST_LMS_STOP")); err == nil && string(data) == `["daemon","down"]` {
					fmt.Println("LM Studio is not running")
					return
				}
				fmt.Println(os.Getenv("PAIR_TEST_LMS_HOST"))
				return
			}
			if strings.Join(os.Args[1:], " ") == "daemon status --json" {
				if os.Getenv("PAIR_TEST_LMS_STATUS") == "command-error" {
					fmt.Fprintln(os.Stderr, "host status unavailable")
					os.Exit(1)
				}
				fmt.Println(os.Getenv("PAIR_TEST_LMS_STATUS"))
				return
			}
			data, err := json.Marshal(os.Args[1:])
			if err != nil || os.WriteFile(os.Getenv("PAIR_TEST_LMS_STOP"), data, 0o600) != nil {
				os.Exit(1)
			}
			return
		case "upgrade":
			// A staged llmster registers its new executable and waits for Enter on Windows.
			key, err := bufio.NewReader(os.Stdin).ReadByte()
			if err != nil || key != '\n' || strings.Join(os.Args[1:], " ") != "upgrade --channel=stable" {
				os.Exit(1)
			}
			if pointer := os.Getenv("PAIR_TEST_LLMSTER_POINTER"); pointer != "" {
				data, err := os.ReadFile(pointer + ".next")
				if err != nil || os.WriteFile(pointer, data, 0o600) != nil {
					os.Exit(1)
				}
			}
			return
		case "-I": // stand in for the memory probe's Python -I -c invocation
			// Distinct readings in the service and engine environments let a test
			// observe which environment the probe actually received.
			fmt.Println(os.Getenv("PAIR_TEST_MEMORY_READING"))
			return
		case "captureargs": // record exact argv for launch-text round-trip tests
			if len(os.Args) < 3 {
				os.Exit(2)
			}
			data, err := json.Marshal(os.Args[3:])
			if err != nil || os.WriteFile(os.Args[2], data, 0o600) != nil {
				os.Exit(1)
			}
			return
		case "touch": // write a marker file so a test can assert the command ran
			if len(os.Args) > 2 {
				_ = os.WriteFile(os.Args[2], []byte("ok"), 0o644)
			}
			return
		case "echo": // print args to stdout so a cmd-action can capture output
			fmt.Println(strings.Join(os.Args[2:], " "))
			return
		case "resolvesim": // stand in for `lms get`: succeed only for a Hugging
			// Face URL (and only when it doesn't name a "nope" repo), else emit
			// LM Studio's resolve-failure on stderr and exit non-zero. Lets a
			// cmd-action test exercise the lms-get Hub→Hugging-Face fallback.
			arg := ""
			if len(os.Args) > 2 {
				arg = os.Args[2]
			}
			if strings.HasPrefix(arg, "https://huggingface.co/") && !strings.Contains(arg, "nope") {
				fmt.Println("downloaded " + arg)
				return
			}
			fmt.Fprintf(os.Stderr, "Error: Failed to resolve artifact %q: The artifact does not exist or you do not have permission to read it\n", strings.ToLower(arg))
			os.Exit(1)
		case "failoncethentouch": // fail the first call, then write a marker — for stop-retry tests
			// args: failoncethentouch <attemptfile> <marker>
			if len(os.Args) < 4 {
				os.Exit(2)
			}
			if _, err := os.Stat(os.Args[2]); err != nil {
				_ = os.WriteFile(os.Args[2], []byte("1"), 0o644)
				os.Exit(1)
			}
			_ = os.WriteFile(os.Args[3], []byte("ok"), 0o644)
			return
		case "noserve": // run but never bind — used to test readiness timeout
			time.Sleep(time.Hour)
			return
		case "failmark": // append a byte then exit non-zero — for uninstall-retry tests
			if len(os.Args) > 2 {
				if f, err := os.OpenFile(os.Args[2], os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); err == nil {
					_, _ = f.WriteString("x")
					_ = f.Close()
				}
			}
			os.Exit(1)
		case "downloadsim": // stand in for a flaky `lms get`: emit LM Studio's
			// transient "Download failed: Timed-out" on the first <fails>
			// invocations (counted in a file), then succeed — so a test can
			// prove the runner resumes a transient download in place.
			// args: downloadsim <counterfile> <fails> <model...>
			if len(os.Args) < 4 {
				fmt.Fprintln(os.Stderr, "downloadsim: need <counterfile> <fails>")
				os.Exit(2)
			}
			counterFile := os.Args[2]
			n := 1
			if b, err := os.ReadFile(counterFile); err == nil {
				if prev, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
					n = prev + 1
				}
			}
			_ = os.WriteFile(counterFile, []byte(strconv.Itoa(n)), 0o644)
			if fails, _ := strconv.Atoi(os.Args[3]); n <= fails {
				fmt.Fprintln(os.Stderr, "Error: Download failed: Timed-out. Please try to resume. - You can try to resume the download within LM Studio.")
				os.Exit(1)
			}
			fmt.Println("downloaded")
			return
		case "downloadstalls": // stand in for an `lms get` whose transfer times
			// out: write the partial file its plan announces, the way a real
			// download leaves one, then fail with LM Studio's transient
			// "Download failed" so the runner waits to resume it.
			// args: downloadstalls <partial> <model...>
			if len(os.Args) < 3 {
				fmt.Fprintln(os.Stderr, "downloadstalls: need <partial>")
				os.Exit(2)
			}
			if len(os.Args) > 3 {
				resolveLMSArtifact(os.Args[3])
			}
			writeAnnouncedPartial(os.Args[2])
			fmt.Fprintln(os.Stderr, "Error: Download failed: Timed-out. Please try to resume. - You can try to resume the download within LM Studio.")
			os.Exit(1)
		}
	}

	addr := os.Getenv("FAKE_ADDR")
	if addr == "" {
		addr = strings.TrimPrefix(os.Getenv("OLLAMA_HOST"), "http://")
	}
	if addr == "" {
		addr = "127.0.0.1:0"
	}
	if path := os.Getenv("FAKE_PID_FILE"); path != "" {
		if err := os.WriteFile(path, []byte(strconv.Itoa(os.Getpid())), 0o644); err != nil {
			log.Fatalf("write FAKE_PID_FILE %q: %v", path, err)
		}
	}
	if raw := os.Getenv("FAKE_START_DELAY"); raw != "" {
		delay, err := time.ParseDuration(raw)
		if err != nil {
			log.Fatalf("invalid FAKE_START_DELAY %q: %v", raw, err)
		}
		time.Sleep(delay)
	}
	// Tests release startup explicitly rather than racing a fixed delay.
	if gate := os.Getenv("FAKE_START_GATE"); gate != "" {
		if err := os.WriteFile(gate+".waiting", nil, 0o600); err != nil {
			log.Fatal(err)
		}
		for {
			if _, err := os.Stat(gate); err == nil {
				break
			} else if !os.IsNotExist(err) {
				log.Fatal(err)
			}
			time.Sleep(time.Millisecond)
		}
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	// Ollama-shape model API (stateful).
	mux.HandleFunc("/api/version", func(w http.ResponseWriter, _ *http.Request) {
		version, err := os.ReadFile(os.Args[0] + ".version")
		if err == nil {
			_ = json.NewEncoder(w).Encode(map[string]string{"version": strings.TrimSpace(string(version))})
		}
	})
	mux.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		ms := make([]map[string]any, 0)
		for _, n := range modelNames() {
			ms = append(ms, ollamaFakeTagsRow(n))
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"models": ms})
	})
	mux.HandleFunc("/api/pull", func(w http.ResponseWriter, r *http.Request) {
		if n := bstr(decodeBody(r), "name"); n != "" {
			modelsMu.Lock()
			models[n] = true
			modelsMu.Unlock()
		}
		// Stream Ollama-shape NDJSON status frames (a manifest line, two
		// download frames carrying total/completed so the streaming pull path
		// can compute a percentage, then a terminal success) so the
		// engine:pull-progress path has real frames to relay. A buffered
		// engine:action reader tolerates this too (it just concatenates).
		w.Header().Set("Content-Type", "application/x-ndjson")
		flusher, _ := w.(http.Flusher)
		for _, line := range []string{
			`{"status":"pulling manifest"}`,
			`{"status":"pulling","total":100,"completed":40}`,
			`{"status":"pulling","total":100,"completed":100}`,
			`{"status":"success"}`,
		} {
			_, _ = w.Write([]byte(line + "\n"))
			if flusher != nil {
				flusher.Flush()
			}
		}
	})
	mux.HandleFunc("/api/delete", func(w http.ResponseWriter, r *http.Request) {
		if n := bstr(decodeBody(r), "name"); n != "" {
			modelsMu.Lock()
			delete(models, n)
			modelsMu.Unlock()
		}
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("/api/generate", func(w http.ResponseWriter, r *http.Request) {
		b := decodeBody(r)
		model := bstr(b, "model")
		w.Header().Set("Content-Type", "application/json")
		if keep, ok := b["keep_alive"]; ok {
			if n, ok := keep.(float64); ok && n == 0 && model != "" {
				modelsMu.Lock()
				delete(loaded, model)
				modelsMu.Unlock()
				_ = json.NewEncoder(w).Encode(map[string]any{
					"model":       model,
					"response":    "",
					"done":        true,
					"done_reason": "unload",
				})
				return
			}
		}
		if model != "" && bstr(b, "prompt") == "" {
			modelsMu.Lock()
			loaded[model] = true
			modelsMu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model":       model,
				"response":    "",
				"done":        true,
				"done_reason": "load",
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"model": model, "response": "ack:" + bstr(b, "prompt"), "done": true})
	})
	// Ollama-shape loaded-models API: /api/ps lists only resident models (every
	// row is loaded), rendering the live-captured shape (ollamaFakePsRow): the
	// resident set from /testctl/loaded decides the rows, exactly as a real
	// load/unload would.
	mux.HandleFunc("/api/ps", func(w http.ResponseWriter, r *http.Request) {
		ms := make([]map[string]any, 0)
		for _, n := range loadedNames() {
			ms = append(ms, ollamaFakePsRow(n))
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"models": ms})
	})
	// LM Studio-shape (OpenAI-compatible). Each row also carries vLLM's root
	// (the model it loaded). FAKE_SERVED_MODEL_NAME stands in for vLLM's
	// --served-model-name: the id becomes that alias while root keeps the model.
	// This is also vLLM's served-model inventory: the capacity reader decodes
	// the data rows' id as the served model's name, one model per process.
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		data := make([]map[string]string, 0)
		for _, n := range modelNames() {
			id := n
			if alias := os.Getenv("FAKE_SERVED_MODEL_NAME"); alias != "" {
				id = alias
			}
			data = append(data, map[string]string{"id": id, "root": n, "object": "model"})
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
	})
	// LM Studio native REST v1 models API: /api/v1/models lists every model with
	// a loaded_instances array, so the loaded_models nonempty-array row filter
	// has something to match on. This is also the LM Studio capacity reader's
	// surface: the fake renders the LIVE-CAPTURED shape (the lmStudioFake*
	// constants above), and the reader's decode is pinned to that capture.
	mux.HandleFunc("/api/v1/models", func(w http.ResponseWriter, r *http.Request) {
		modelsMu.Lock()
		data := make([]map[string]any, 0, len(models))
		for n := range models {
			instances := []any{}
			if loaded[n] {
				instances = []any{map[string]any{
					"id":     n,
					"engine": lmStudioFakeEngineKind,
					"config": map[string]any{
						"context_length": lmStudioFakeInstanceContext,
						"parallel":       lmStudioFakeParallel,
					},
				}}
			}
			data = append(data, map[string]any{
				"key":                n,
				"type":               "llm",
				"max_context_length": lmStudioFakeMaxContextLength,
				"loaded_instances":   instances,
			})
		}
		modelsMu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"models": data})
	})
	// llama.cpp-router-shape capacity surfaces, mirrored from b11146 (see
	// engineState above for the recording). They read the state
	// /testctl/state paints, so a capacity reader can be tested against a
	// saturated engine, an idle one, a sleeping model, and an engine that
	// reports nothing at all.
	routerError := func(w http.ResponseWriter, code int, message, typ string) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(code)
		_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"code": code, "message": message, "type": typ}})
	}
	findModel := func(s engineState, name string) (modelState, bool) {
		for _, m := range s.Models {
			if m.Name == name {
				return m, true
			}
		}
		return modelState{}, false
	}
	// GET /props answers in the router's own form unless a model parameter
	// routes it to a child's cached props (server-models.cpp:1947-1971). The
	// router form carries no capacity keys at all.
	// One /props handler serves two readers. The capacity reader always asks for
	// one model (?model=); the update check asks the router itself, and the
	// update tests stage this binary's version through <binary>.version-output,
	// so build_info must come from that file when it exists rather than being a
	// constant. Two registrations of one pattern would panic ServeMux, so this is
	// deliberately a single handler.
	mux.HandleFunc("/props", func(w http.ResponseWriter, r *http.Request) {
		s := stateSnapshot()
		if !s.Known {
			http.NotFound(w, r)
			return
		}
		name := r.URL.Query().Get("model")
		if name == "" {
			w.Header().Set("Content-Type", "application/json")
			// The manifests' readiness probe matches role == "router", which
			// is exactly what the router's own props report.
			_ = json.NewEncoder(w).Encode(map[string]any{
				"role":                        "router",
				"max_instances":               4,
				"models_autoload":             true,
				"model_alias":                 "llama-server",
				"model_path":                  "none",
				"default_generation_settings": map[string]any{"params": map[string]any{}, "n_ctx": 0},
				"ui_settings":                 map[string]any{},
				"build_info":                  routerBuildInfo(),
				"cors_proxy_enabled":          false,
			})
			return
		}
		m, found := findModel(s, name)
		if !found {
			routerError(w, http.StatusBadRequest, "model '"+name+"' not found", "invalid_request")
			return
		}
		recordHit(s.PropsHits, name)
		if m.Status != "loaded" && m.Status != "sleeping" {
			routerError(w, http.StatusBadRequest, "model is not loaded", "invalid_request")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"default_generation_settings": map[string]any{"params": map[string]any{}, "n_ctx": m.Nctx},
			"total_slots":                 m.Slots,
			"model_alias":                 m.Name,
			"model_path":                  "/models/" + strings.ReplaceAll(m.Name, ":", "-") + ".gguf",
			"model_ftype":                 "Q4_K_M",
			"endpoint_slots":              true,
			"endpoint_props":              false,
			"endpoint_metrics":            s.Metrics,
			"build_info":                  routerBuildInfo(),
			"is_sleeping":                 m.Status == "sleeping",
			"cors_proxy_enabled":          false,
		})
	})
	// GET /slots is the slot authority but only ever for one model: the
	// router refuses it without a model parameter (server-models.cpp:1876),
	// and its answer is the child's BARE ARRAY of rows — no envelope, no
	// state strings, no model field (server-task.cpp:1513, server-context.cpp:
	// 686-694). is_processing is the engine's own non-idle boolean.
	mux.HandleFunc("/slots", func(w http.ResponseWriter, r *http.Request) {
		s := stateSnapshot()
		if !s.Known {
			http.NotFound(w, r)
			return
		}
		name := r.URL.Query().Get("model")
		if name == "" {
			routerError(w, http.StatusBadRequest, "model name is missing from the request", "invalid_request")
			return
		}
		m, found := findModel(s, name)
		if !found {
			routerError(w, http.StatusBadRequest, "model '"+name+"' not found", "invalid_request")
			return
		}
		recordHit(s.SlotsHits, name)
		if m.Status == "sleeping" {
			// Recorded behavior: the request proxies into the child and
			// queues until the model wakes. The fake refuses loudly instead
			// of hanging, so a reader that wobbles here is wrong anyway —
			// and a capacity sweep must never risk waking a sleeping model.
			routerError(w, http.StatusServiceUnavailable, "server is sleeping", "temporarily_unavailable")
			return
		}
		if m.Status != "loaded" {
			routerError(w, http.StatusBadRequest, "model is not loaded", "invalid_request")
			return
		}
		if m.SlotsDelayMS > 0 {
			// A parked child: the answer queues silently. The sleep honors the
			// request context, so a read abandoned by the reader's per-read
			// bound does not leave a handler goroutine parked for the delay.
			select {
			case <-time.After(time.Duration(m.SlotsDelayMS) * time.Millisecond):
			case <-r.Context().Done():
				return
			}
		}
		slots := make([]map[string]any, 0, max(m.Slots, 0))
		for id := range max(m.Slots, 0) {
			slot := map[string]any{"id": id, "n_ctx": m.Nctx, "speculative": false, "is_processing": id < m.Busy}
			if id < m.Busy {
				slot["id_task"] = 100 + id
				slot["n_prompt_tokens"] = 31
			}
			slots = append(slots, slot)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(slots)
	})
	// GET /metrics is Prometheus text with the recorded "llamacpp:" prefix
	// (server-task.cpp:1568-1603), proxied per model, and only while the
	// engine was started with --metrics. The one fact a capacity reader may
	// take from it is requests_deferred (R13); requests_processing is
	// emitted because the real engine emits it, not because a reader uses it.
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		s := stateSnapshot()
		if !s.Known {
			http.NotFound(w, r)
			return
		}
		name := r.URL.Query().Get("model")
		if name == "" {
			routerError(w, http.StatusBadRequest, "model name is missing from the request", "invalid_request")
			return
		}
		m, found := findModel(s, name)
		if !found {
			routerError(w, http.StatusBadRequest, "model '"+name+"' not found", "invalid_request")
			return
		}
		recordHit(s.MetricsHits, name)
		if m.Status != "loaded" && m.Status != "sleeping" {
			routerError(w, http.StatusBadRequest, "model is not loaded", "invalid_request")
			return
		}
		if !s.Metrics {
			routerError(w, http.StatusBadRequest, "This server does not support metrics endpoint. Start it with `--metrics`", "not_supported")
			return
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		fmt.Fprint(w, "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens\n"+
			"# TYPE llamacpp:prompt_tokens_total counter\n"+
			"llamacpp:prompt_tokens_total 0\n"+
			"# HELP llamacpp:requests_processing Number of requests processing\n"+
			"# TYPE llamacpp:requests_processing gauge\n"+
			"llamacpp:requests_processing "+strconv.Itoa(max(m.Busy, 0))+"\n"+
			"# HELP llamacpp:requests_deferred Number of requests deferred\n"+
			"# TYPE llamacpp:requests_deferred gauge\n"+
			"llamacpp:requests_deferred "+strconv.Itoa(max(m.Deferred, 0))+"\n")
	})
	// GET /models is the router's inventory: every known model with a
	// status.value spelling (server-models.cpp:2037-2110). Running rows also
	// carry the child-reported meta the router merges in.
	mux.HandleFunc("/models", func(w http.ResponseWriter, r *http.Request) {
		s := stateSnapshot()
		if !s.Known {
			http.NotFound(w, r)
			return
		}
		data := make([]map[string]any, 0, len(s.Models))
		for _, m := range s.Models {
			row := map[string]any{
				"id":         m.Name,
				"aliases":    []string{},
				"tags":       []string{},
				"object":     "model",
				"owned_by":   "llamacpp",
				"created":    1765000000,
				"status":     map[string]any{"value": m.Status, "args": []string{"llama-server", "--model", "/models/" + strings.ReplaceAll(m.Name, ":", "-") + ".gguf"}},
				"source":     "cache",
				"can_remove": m.Status != "loading",
			}
			if m.Status == "loaded" {
				row["meta"] = map[string]any{"n_ctx": m.Nctx, "n_ctx_train": 131072, "ftype": "Q4_K_M"}
			}
			data = append(data, row)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
	})
	// Test-control: replace the whole capacity state, so a test that posts
	// {"models":[{"name":"a",...}]} after a state with two models ends up
	// with exactly that one model. An omitted "known" means the engine does
	// report; "known": false takes all four read surfaces away at once. A
	// status outside llamaStatuses is refused with the state untouched, so a
	// typo in a test cannot quietly invent a fifth status for a reader to
	// trip over. A model may carry "slots_delay_ms", which parks its /slots
	// answer per request — the parked-child stand-in the per-read bound is
	// tested against. Not part of any engine's real API.
	mux.HandleFunc("/testctl/state", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Known   *bool `json:"known"`
			Metrics *bool `json:"metrics"`
			Models  []struct {
				Name         string `json:"name"`
				Status       string `json:"status"`
				Slots        int    `json:"slots"`
				Busy         int    `json:"busy"`
				Nctx         int    `json:"n_ctx"`
				Deferred     int    `json:"deferred"`
				SlotsDelayMS int    `json:"slots_delay_ms"`
			} `json:"models"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, "testctl/state: "+err.Error(), http.StatusBadRequest)
			return
		}
		next := engineState{Known: body.Known == nil || *body.Known, Metrics: body.Metrics == nil || *body.Metrics}
		for _, m := range body.Models {
			if !slices.Contains(llamaStatuses, m.Status) {
				http.Error(w, "testctl/state: status must be one of "+strings.Join(llamaStatuses, ", "), http.StatusBadRequest)
				return
			}
			slots, busy := max(m.Slots, 0), max(m.Busy, 0)
			if busy > slots {
				busy = slots
			}
			next.Models = append(next.Models, modelState{Name: m.Name, Status: m.Status, Slots: slots, Busy: busy, Nctx: m.Nctx, Deferred: max(m.Deferred, 0), SlotsDelayMS: max(m.SlotsDelayMS, 0)})
		}
		setState(next)
		w.WriteHeader(http.StatusOK)
	})
	// Test-control: report how many times each model's /slots and /props were
	// read since the state was last set, so a test can prove a reader stayed
	// off a surface (a sleeping model's slots, above all). Not part of any
	// engine's real API.
	mux.HandleFunc("/testctl/calls", func(w http.ResponseWriter, r *http.Request) {
		s := stateSnapshot()
		slots, props, metrics := s.SlotsHits, s.PropsHits, s.MetricsHits
		if slots == nil {
			slots = map[string]int{}
		}
		if props == nil {
			props = map[string]int{}
		}
		if metrics == nil {
			metrics = map[string]int{}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"slots": slots, "props": props, "metrics": metrics})
	})
	// Test-control: replace the loaded set wholesale from {"names":[...]} so a
	// test can simulate a load, an unload, or a TTL eviction without a real
	// engine. Not part of any engine's real API.
	mux.HandleFunc("/testctl/loaded", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Names []string `json:"names"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		modelsMu.Lock()
		loaded = make(map[string]bool, len(body.Names))
		for _, n := range body.Names {
			loaded[n] = true
		}
		modelsMu.Unlock()
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		b := decodeBody(r)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"model": bstr(b, "model"), "object": "chat.completion",
			"choices": []map[string]any{{"index": 0, "message": map[string]string{"role": "assistant", "content": "ok"}, "finish_reason": "stop"}}})
	})
	mux.HandleFunc("/api/error", func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	})
	mux.HandleFunc("/exit", func(w http.ResponseWriter, r *http.Request) {
		os.Exit(1) // simulate an unexpected engine crash
	})

	ln, err := net.Listen("tcp", addr)
	if err != nil {
		log.Fatalf("fake-engine listen %s: %v", addr, err)
	}
	fmt.Fprintf(os.Stderr, "fake-engine listening on %s\n", ln.Addr())
	if err := http.Serve(ln, mux); err != nil {
		log.Fatalf("fake-engine serve: %v", err)
	}
}
