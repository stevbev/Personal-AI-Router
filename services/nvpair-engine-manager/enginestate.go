// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Capacity reading: turning each running engine's own HTTP surfaces into
// engineCapacitySample, the fact base the routing directory will publish.
// Nothing here ranks or decides anything; it records what the engine said,
// and leaves nil where the engine said nothing.

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"nvpair-shared/noderec"
)

// modelCapacity is one model's capacity as the engine that serves it reports
// it. Every counter is a pointer so nil means *not reported*, never 0.
// SlotsShare is an allocation — the slot pool this model may use — never a
// count of its busy slots; filling it from live usage would republish the
// directory on every sweep.
//
// Downloaded is a read fact, not a derivation, and only the llama.cpp router
// reader states it: it comes from the status.value of the /models row that
// produced the entry (R41), so a model the engine lists but has no child for
// still carries its own row, with Loaded false, Downloaded as read, and every
// slot fact nil because nothing was asked. Readers that never see a download
// state (vLLM, Strata, an engine with no capacity surface) leave it nil,
// which means "this reader does not report download state" — never "the
// model is off disk".
type modelCapacity struct {
	Loaded     bool
	Downloaded *bool
	SlotsShare *int
	// SlotsSource tags where SlotsShare came from — a noderec.SlotsSource*
	// value. Readers may state it: the Ollama ladder states three classes
	// today — runner-argv (the engine's own ps/argv figures), launch-env
	// (the operator's recorded declaration), and derived-default (the one
	// derived figure, which the availability endpoint may demote). A row
	// that states nothing keeps the empty string, which is no statement,
	// never a default class.
	SlotsSource    string
	ContextPerSlot *int
	InFlightEngine *int
	// ServingModel is the model the row's engine surface states it is
	// serving. Only the vLLM reader states it today: its /v1/models
	// inventory names the served id, and the row is the ownership claim for
	// exactly that model. Readers whose surface states no served-model fact
	// leave it nil — the llama.cpp router serves many models per process and
	// states no per-row served model, Ollama's capture carries none.
	ServingModel *string
	// KVCachePct is the engine's KV-cache occupancy as a whole percent
	// (0–100), stated only by the vLLM reader from its kv_cache_usage_perc
	// gauge. A stated zero is a fact; an unreadable, ambiguous, or
	// not-a-percentage answer leaves it nil, never zero.
	KVCachePct *int
}

// engineCapacitySample is one engine process's capacity as that process
// reported it during one sweep. The pointer rule is the same as in
// modelCapacity: nil is "not reported", which downstream becomes "no
// opinion", never zero. SlotsTotalArgs is corroboration only: PAIR's own
// remembered --parallel, recorded so a disagreement with the engine's slot
// rows is visible in a log line. It dies inside this module — nothing
// downstream may read it.
type engineCapacitySample struct {
	SlotsTotal     *int
	SlotsInUse     *int
	QueueLength    *int
	ContextPool    *int
	ContextPerSlot *int
	SlotsTotalArgs *int
	// Enabled and AwaitingModel are the engine's ON-state statements from
	// PAIR's own managed state, not the engine's HTTP surface: the vLLM
	// reader states Enabled=true because it only ever runs for installed,
	// running engines. No reader states AwaitingModel today — the capacity
	// sweep reads running engines only, and awaiting means no serving
	// process runs — so it stays nil for carriage. Nil is "no statement",
	// never a stated false: the no-surface and failed-read paths return an
	// empty sample and state nothing at all.
	Enabled       *bool
	AwaitingModel *bool
	Models        map[string]modelCapacity
	ObservedAt    time.Time
}

// capacityResponseBounds reads are cheap but bounded; capacity bodies are tiny,
// so this keeps the tight loopback limit rather than reusing the 8 MiB action
// body limit from actions.go.
const capacityResponseLimit = 1 << 20

// engineHTTPStatusError is a non-200 engine answer that a caller may act on
// by code — today, only a 401 that can be retried with an instance key. Its
// text is byte-identical to the untyped fmt.Errorf it replaced, so no error
// string changes for any other reader. It carries the path and code only:
// never the body, never a request header.
type engineHTTPStatusError struct {
	path string
	code int
}

func (e *engineHTTPStatusError) Error() string {
	return fmt.Sprintf("GET %s: HTTP %d", e.path, e.code)
}

// fetchEngineAuth GETs one engine path over loopback, optionally bearing a
// credential. The identity-probe header marks the read as PAIR's own probe
// so a PAIR proxy fronting the port answers the engine behind it, and
// redirects are refused for the same reason readRunningEngineVersion refuses
// them: a redirect could move the read onto a different engine — and would
// carry the bearer there with it. The bearer is a credential: never logged,
// never embedded in an error, sent only to loopback, only when non-empty.
func (e *Executor) fetchEngineAuth(ctx context.Context, port int, path string, bearer string) ([]byte, error) {
	endpoint := fmt.Sprintf("http://127.0.0.1:%d%s", port, path)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set(engineIdentityProbeHeader, "1")
	if bearer != "" {
		req.Header.Set("Authorization", "Bearer "+bearer)
	}
	client := *e.client
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, &engineHTTPStatusError{path: path, code: resp.StatusCode}
	}
	return io.ReadAll(io.LimitReader(resp.Body, capacityResponseLimit))
}

// fetchEngine is the unauthenticated read every engine surface answers today.
func (e *Executor) fetchEngine(ctx context.Context, port int, path string) ([]byte, error) {
	return e.fetchEngineAuth(ctx, port, path, "")
}

// readEngineStateAuth is the shared JSON fetch for surfaces a key may gate.
func (e *Executor) readEngineStateAuth(ctx context.Context, port int, path string, bearer string, out any) error {
	body, err := e.fetchEngineAuth(ctx, port, path, bearer)
	if err != nil {
		return err
	}
	return json.Unmarshal(body, out)
}

// readEngineState is the shared JSON fetch every capacity decoder uses.
func (e *Executor) readEngineState(ctx context.Context, port int, path string, out any) error {
	return e.readEngineStateAuth(ctx, port, path, "", out)
}

// readEngineCapacity reads one engine process's capacity. Every running
// engine is read — adoption is not a suppression — and what an engine
// reports is decided by what its reader can read. A reader's failure,
// including an engine that refuses to answer, lands downstream as the
// empty all-unknown sample, which is a complete answer, not a failure.
// Engines with no reader answer the same empty sample.
func (e *Executor) readEngineCapacity(ctx context.Context, engine string, port int) (engineCapacitySample, error) {
	switch engine {
	case "llamacpp":
		return e.readLlamaCppCapacity(ctx, engine, port)
	case "vllm":
		return e.readVLLMCapacity(ctx, engine, port)
	case "lmstudio":
		return e.readLMStudioCapacity(ctx, engine, port)
	case "ollama":
		return e.readOllamaCapacity(ctx, engine, port)
	case "strata":
		return e.readStrataCapacity(ctx, engine, port)
	default:
		slog.Debug("engine capacity not read", "engine", engine, "reason", "no capacity surface")
		return engineCapacitySample{ObservedAt: time.Now()}, nil
	}
}

// engineCapacity reads every installed engine, in registry order, and
// publishes the result as this Executor's capacity cache. The returned error
// is only for the sweep itself being canceled — the caller must answer 503
// for that, because a timed-out sweep must not read as an authoritative
// "nothing anywhere" (the modelsResult contract). An engine that answers
// nothing simply samples as all-unknown with its entry present.
func (e *Executor) engineCapacity(ctx context.Context) (map[string]engineCapacitySample, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Registry order keeps the sweep deterministic; engines unknown to the
	// host (no state block) are skipped, and so are engines that are not
	// installed — their absence from the map is the "not read" state.
	samples := make(map[string]engineCapacitySample)
	for _, name := range e.reg.Names() {
		st, err := e.state(name)
		if err != nil {
			continue
		}
		st.mu.Lock()
		installed, running, port := st.installed, st.running, st.port
		st.mu.Unlock()
		if !installed {
			continue
		}
		if !running {
			samples[name] = engineCapacitySample{ObservedAt: time.Now()}
			continue
		}
		sample, err := e.readEngineCapacity(ctx, name, port)
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				// Named, because this error is what the capacity watch logs when
				// a sweep misses its deadline, and a host running more than one
				// engine cannot act on a bare "context deadline exceeded": it has
				// to know which engine's fan-out was too slow. The error stays
				// the same error underneath — wrapping adds the engine, it does
				// not change what the sweep means or publishes (nothing).
				return nil, fmt.Errorf("read %s capacity: %w", name, ctxErr)
			}
			slog.Debug("engine capacity read failed", "engine", name, "error", err)
			sample.ObservedAt = time.Now()
		}
		samples[name] = sample
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	e.capacityMu.Lock()
	e.capacity = samples
	e.capacityMu.Unlock()
	return samples, nil
}

// capacitySnapshot returns the last published sweep without touching any
// engine. The copy is shallow: a published sample is never mutated.
func (e *Executor) capacitySnapshot() map[string]engineCapacitySample {
	e.capacityMu.Lock()
	defer e.capacityMu.Unlock()
	if e.capacity == nil {
		return nil
	}
	return maps.Clone(e.capacity)
}

// toWire is one sample's exported view: the very noderec.EngineCapacity the
// node-scanner decodes this document into, so the JSON tags are declared once.
// Nothing else may convert a sample on the way out — a second wire struct would
// let the two spellings drift apart one hop from each other.
//
// SlotsTotalArgs and the engine-level ContextPerSlot have no counterpart on the
// shared type and stop here, which is where they are supposed to stop: argv is
// corroboration for one debug line, and the engine-level per-slot figure is the
// unanimous value of the rows' own contextPerSlot, so the rows carry it.
func (s engineCapacitySample) toWire(engine string) noderec.EngineCapacity {
	record := noderec.EngineCapacity{
		Engine:        engine,
		SlotsTotal:    s.SlotsTotal,
		SlotsInUse:    s.SlotsInUse,
		QueueLength:   s.QueueLength,
		ContextPool:   s.ContextPool,
		Enabled:       s.Enabled,
		AwaitingModel: s.AwaitingModel,
	}
	// Models keeps the three states the shared type exists to express: no key
	// at all is set by the caller that omits an engine, an empty non-nil list
	// here is "inventory read, this engine serves nothing", and nil is
	// "inventory not read" — which is what an engine with no reader, or a
	// reader whose read failed, publishes, and what an inventory answer
	// yielding no nameable rows publishes (the vLLM/LM Studio/Ollama
	// readers never turn a shapeless or keyless answer into the serves-nothing
	// claim; see readLMStudioCapacity's provenance record). Mapping an empty
	// map to nil would turn the first into the second one hop later, so a
	// healthy engine serving nothing would look like a broken reader.
	if s.Models != nil {
		record.Models = make([]noderec.ModelEntry, 0, len(s.Models))
		for name, model := range s.Models {
			// Downloaded travels exactly as the reader read it. The llama.cpp
			// router reader states it for every model the engine lists, cold
			// included (R41): it is the fact that separates "on disk, loads on
			// demand" from "not on disk yet" on a row whose engine has no child
			// process. It stays nil for a reader that never sees a download
			// surface, and nil means no statement, never off disk. SlotsSource
			// travels the same way: whatever tag the reader stated, verbatim —
			// toWire never invents one, and an unstated row stays unstated.
			record.Models = append(record.Models, noderec.ModelEntry{
				Name:           name,
				Loaded:         model.Loaded,
				Downloaded:     model.Downloaded,
				SlotsShare:     model.SlotsShare,
				SlotsSource:    model.SlotsSource,
				ContextPerSlot: model.ContextPerSlot,
				InFlightEngine: model.InFlightEngine,
				ServingModel:   model.ServingModel,
				KVCachePct:     model.KVCachePct,
			})
		}
		// Rows come out of a map; sorting once keeps the document stable, so a
		// fetch after an unchanged sweep is byte-identical.
		slices.SortFunc(record.Models, func(a, b noderec.ModelEntry) int {
			return strings.Compare(a.Name, b.Name)
		})
	}
	// ObservedAtUnix is the sample's own observation time, never the request's:
	// a consumer computing staleness has nothing else, since the cache carries
	// no error state and no blackout duration. A zero time states nothing, so
	// the field is left out rather than sent as year 1.
	if !s.ObservedAt.IsZero() {
		record.ObservedAtUnix = s.ObservedAt.Unix()
	}
	return record
}

// scanGauge sums a Prometheus gauge/counter out of a /metrics text body.
// Series carrying labels (vllm:num_requests_running{model_name="…"} 5.0) are
// matched by their name with the label set stripped, and every matching
// series counts. A body with no parseable match yields found=false, which
// keeps the counter nil rather than 0.
//
// A sample that is not affirmatively finite — NaN or either infinity — states
// nothing for the whole family: the sum comes back found=false, never as
// int(NaN) or int(Inf), an implementation-defined integer. The Prometheus
// format explicitly allows NaN samples and ParseFloat accepts them, so the
// test is stated positively (parsed > math.Inf(-1) && parsed < math.Inf(+1))
// for the same totality scanKVCachePct's range guard states: NaN fails every
// comparison and is rejected by construction, and both infinities fail the
// one leg they cannot pass — every float64 is either affirmatively finite or
// rejected, with no third category to slip through.
//
// The rejection is all-or-nothing on purpose: a gauge family emitting garbage
// gives no warrant to trust its siblings, so the first non-finite sample ends
// the scan and the finite remainder is never summed into a stated figure. The
// poisoning stays inside the family — another gauge in the same body still
// states — and the sum itself gets the same test: finite addends that
// overflow to an infinity state nothing either.
func scanGauge(body []byte, name string) (value float64, found bool) {
	for line := range bytes.Lines(body) {
		trimmed := strings.TrimSpace(string(line))
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		fields := strings.Fields(trimmed)
		if len(fields) < 2 {
			continue
		}
		metric := fields[0]
		if brace := strings.IndexByte(metric, '{'); brace >= 0 {
			metric = metric[:brace]
		}
		if metric != name {
			continue
		}
		parsed, err := strconv.ParseFloat(fields[len(fields)-1], 64)
		if err != nil {
			continue
		}
		if !(parsed > math.Inf(-1) && parsed < math.Inf(+1)) {
			// Not a count the engine could state: one bad sample ends
			// the family's statement, finite siblings and all.
			return 0, false
		}
		value += parsed
		found = true
	}
	if found && !(value > math.Inf(-1) && value < math.Inf(+1)) {
		// Finite addends overflowed the sum; an infinite sum states nothing.
		return 0, false
	}
	return value, found
}

// launchArgsIfOurs returns the remembered argv of PAIR's own launch of this
// engine, if there is one. Only while st.proc != nil is that argv a record of
// a command PAIR itself wrote, which is exactly when launch-flag
// corroboration is honest.
func (e *Executor) launchArgsIfOurs(engine string) ([]string, bool) {
	st, err := e.state(engine)
	if err != nil {
		return nil, false
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.proc == nil {
		return nil, false
	}
	return slices.Clone(st.proc.cmd.Args), true
}

// launchEnvIfOurs returns the value of one remembered launch-environment
// entry of PAIR's own launch of this engine, if there is one. The guard is
// launchArgsIfOurs's exactly: only while st.proc != nil is the environment a
// record of a command PAIR itself wrote, which is exactly when an operator
// declaration through the launch settings is honest evidence of what the
// engine was launched with. The value comes back raw — parsing is the call
// site's — and a duplicate key resolves last-wins WITHIN the recorded
// block: the canonical settings path (setEnvironmentValue) dedupes, so a
// recorded collision cannot arise there, and a shell-exported collision is
// the accepted inherited-env case — this reader reports PAIR's recorded
// value while the child's libc getenv may honor the shell's first match.
func (e *Executor) launchEnvIfOurs(engine, key string) (string, bool) {
	st, err := e.state(engine)
	if err != nil {
		return "", false
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.proc == nil {
		return "", false
	}
	value, found := "", false
	for _, entry := range st.proc.cmd.Env {
		name, v, ok := strings.Cut(entry, "=")
		if ok && name == key {
			value, found = v, true
		}
	}
	return value, found
}

func intPtr(v int) *int { return &v }

// boolPtr states a reported boolean fact. A nil *bool is never a reported false,
// which is what lets a reader that did not look say nothing.
func boolPtr(v bool) *bool { return &v }

// stringPtr states a reported string fact — the served-model statement — with
// the same rule: a nil *string is no statement, never an empty one.
func stringPtr(v string) *string { return &v }
