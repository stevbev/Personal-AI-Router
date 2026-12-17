// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"log/slog"
	"maps"
	"slices"
	"time"
)

// modelsChangedMethod is the push emitted whenever one of an engine's model
// lists changes: what it serves, what is loaded in memory, or what it has
// downloaded.
const modelsChangedMethod = "engine:models-changed"

// defaultLoadedPollSeconds is the default cadence of the loaded-model watcher,
// shared by NewExecutor and the --loaded-poll-interval flag so the two can't
// drift. 0 (via the flag) disables the watcher.
const defaultLoadedPollSeconds = 5

// defaultCapacityPollSeconds is the default cadence of the capacity watch. It
// shares the residency watcher's number by accident of history, not by
// contract: it is not a flag value, nothing may set it to 0, and it must never
// be read from loadedPollInterval — the flag that disables the residency push
// must not take the capacity cache with it. Only capacitySweepTimeout is drawn
// from it: one sweep has to be able to finish before the tick after it.
const defaultCapacityPollSeconds = 5

// capacitySweepWarnStreak is how many consecutive capacity sweeps have to miss
// their deadline before the fact is said at Warn. One miss is a blip — an
// engine that woke up late for one sweep — and keeping the previous sample is
// the right answer, so only a streak can tell a blackout apart from a blip.
// Two is enough to say it: at the default cadence the second miss is already
// ten seconds of a frozen sample, and waiting for a third only delays an
// operator who can do nothing until the engine answers. A streak is counted
// rather than escalating the first failure after a successful publish because a
// host whose very first sweep times out has no publish to miss, and would then
// report nothing forever while caching nothing at all.
const capacitySweepWarnStreak = 2

// modelsChangedParams is the engine:models-changed payload: which engine's
// lists changed (the trigger) plus the full current model result — the same
// shape engine:models returns — so a push-driven consumer swaps its whole
// snapshot instead of applying a delta.
type modelsChangedParams struct {
	Engine string       `json:"engine"`
	Models ModelsResult `json:"models"`
}

// residencyNeutralActions are engine actions that only read state and so can
// never change a model list. pokeLoaded is skipped after them (see
// Manager.runAction) to avoid a wasted out-of-cycle sweep — and with it a
// wasted capacity refresh, since one poke feeds both. Anything not listed
// here — load_model/unload_model/run_model/pull_model/delete_model, and chat,
// which can JIT-load a model — is treated as potentially changing one.
var residencyNeutralActions = map[string]bool{
	"list_models":     true,
	"list_downloaded": true,
	"loaded_models":   true,
}

// watchLoaded polls the model lists of every engine and emits
// engine:models-changed whenever one changes — covering explicit load/unload, LM
// Studio JIT auto-load, TTL/idle auto-eviction, and a model pulled or deleted.
// The engines themselves push nothing, so this internal poll is the only signal;
// keeping it here means a push-driven consumer never has to poll. It runs until
// ctx is cancelled and is pokeable (see Executor.pokeLoaded) for sub-tick
// latency after an explicit action. The first sweep only seeds the baseline (no emit) so a consumer's
// initial engine:models fetch isn't immediately shadowed by a redundant push.
func (e *Executor) watchLoaded(ctx context.Context) {
	interval := e.loadedPollInterval
	if interval <= 0 {
		return // watcher disabled
	}
	t := time.NewTicker(interval)
	defer t.Stop()

	var prev modelLists
	seeded := false
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		case <-e.loadedPoke:
		}
		changed, next, res := e.sweepModels(ctx, prev)
		prev = next
		if !seeded {
			seeded = true
			continue // first sweep only seeds the baseline
		}
		for _, name := range changed {
			e.notify(modelsChangedMethod, modelsChangedParams{Engine: name, Models: res})
		}
	}
}

// capacitySweepTimeout bounds one capacity sweep. A llama.cpp sweep is
// 1 + 2·models sequential round-trips (GET /models, then /slots or /props plus
// /metrics per model) and the HTTP client bounds only one response header
// (engineResponseHeaderTimeout, executor.go), so a wedged engine would
// otherwise hold the single-flight flag for minutes. It sits under the default
// cadence (defaultCapacityPollSeconds) so a sweep that uses all of it still
// leaves the next tick free to start.
//
// Because the bound is per sweep, not per request, it also caps how many
// models one engine may report before a sweep cannot fit: at 4 s the whole
// fan-out gets 4 s / (1 + 2·models) per round-trip — about 1.3 s with one
// loaded model, 800 ms with two, 570 ms with three, 235 ms with eight. A
// llama.cpp router proxies /slots to a child that may have to wake, which can
// take seconds alone, so an engine with a handful of loaded children can be
// slow-but-alive and never finish a sweep. That is a capacity blackout with a
// healthy engine on the other side, and it is why a streak of these goes up at
// Warn below rather than staying a debug line.
const capacitySweepTimeout = 4 * time.Second

// watchCapacity keeps the executor's capacity cache (enginestate.go) fresh for
// as long as ctx lives, on its own ticker and refreshed by the same poke the
// residency watcher takes. It is deliberately a second goroutine rather than a
// second sweep inside watchLoaded: the two have different costs and different
// failure modes, and a capacity read that queues inside a sleeping child must
// never delay or suppress the engine:models-changed push that already works.
// Unlike watchLoaded it is not switched off by loadedPollInterval, which tunes
// the residency push alone: consumers of this cache pull it, so a cadence that
// could be turned off by a residency flag would read as "no engine reports
// capacity" forever. It emits nothing.
func (e *Executor) watchCapacity(ctx context.Context) {
	interval := e.capacityPollInterval
	if interval <= 0 {
		interval = defaultCapacityPollSeconds * time.Second
	}
	t := time.NewTicker(interval)
	defer t.Stop()

	e.startCapacitySweep(ctx) // seed the cache rather than wait a whole tick
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		case <-e.capacityPoke:
		}
		e.startCapacitySweep(ctx)
	}
}

// startCapacitySweep launches one capacity sweep unless one is already in
// flight, in which case the trigger is dropped with one debug line. Only the
// background watch calls this, and engineCapacity publishes its own result, so
// a dropped trigger costs nothing: the sweep already running is reading the
// same engines, and the next tick is at most an interval away.
//
// A sweep fails only when its own deadline or the watch's context ends it, and
// a failed sweep publishes nothing, which leaves the previous sample in the
// cache rather than an empty one. That is the whole of the retention rule, and
// it is deliberately narrower than the residency watcher's: there, a list that
// could not be re-read is carried forward as last-good, because the cost of a
// blip is a churn of push notifications. Here the engine's own answer — however
// empty it is, including an engine with no capacity surface at all — is always
// published, because a stale ceiling carried forward with a fresh timestamp is
// exactly what routing must never be handed. So the two watchers disagree on
// purpose, in opposite directions: residency keeps last-good across a miss,
// capacity publishes the unknown.
func (e *Executor) startCapacitySweep(ctx context.Context) {
	if !e.capacitySweeping.CompareAndSwap(false, true) {
		slog.Debug("capacity sweep skipped", "reason", "one is already in flight")
		return
	}
	go func() {
		defer e.capacitySweeping.Store(false)
		sweepCtx, cancel := context.WithTimeout(ctx, capacitySweepTimeout)
		defer cancel()
		_, err := e.engineCapacity(sweepCtx)
		if err == nil {
			e.capacitySweepStreak.Store(0)
			return
		}
		if ctx.Err() != nil {
			return // the watch itself is being torn down; nothing is going stale
		}
		// One sweep that misses its deadline is a blip, and the cache holding
		// its previous sample is the right answer. A streak of them is not a
		// blip: it means the fan-out cannot fit inside capacitySweepTimeout at
		// all, so the cache is frozen at whatever it last read and routing will
		// keep reading that until the engine gets faster. At Debug that state
		// is invisible to an operator, so from capacitySweepWarnStreak on the
		// same fact is said at Warn. Streak rather than "the first failure
		// after a success" because a host whose very first sweep times out has
		// no successful publish to compare against, and would say nothing
		// forever while reporting nothing at all.
		streak := e.capacitySweepStreak.Add(1)
		if streak >= capacitySweepWarnStreak {
			slog.Warn("capacity sweeps keep missing their deadline; the cached sample is no longer current",
				"consecutive", streak, "timeout", capacitySweepTimeout, "error", err)
			return
		}
		slog.Debug("capacity sweep incomplete; keeping the previous sample", "timeout", capacitySweepTimeout, "error", err)
	}()
}

// modelLists is the watcher's baseline: the last-good value of each per-engine
// list in a ModelsResult, and the engines whose downloaded list the last sweep
// could not read.
type modelLists struct {
	advertised, loaded, downloaded, requestable map[string][]string
	downloadedMissed                            map[string]bool
}

// sweepModels performs one poll: it fetches the current model result and
// computes which engines changed relative to prev in any of the lists a consumer
// shows — what is served (ByEngine), loaded (LoadedByEngine) or downloaded
// (DownloadedByEngine). The loaded set alone misses a pull or delete, and for an
// engine with a separate disk inventory the downloaded list changes
// on its own. It returns those engine names, the refreshed baseline to carry
// into the next sweep, and the full result (the push payload). In each list an
// engine absent from this sweep keeps its last-good entry (see changedEngines),
// so a transient miss isn't mistaken for a change. It never mutates prev. Split
// out of watchLoaded so the diff logic is unit-testable without goroutines or
// timers.
func (e *Executor) sweepModels(ctx context.Context, prev modelLists) (changed []string, next modelLists, res ModelsResult) {
	res = e.ModelsResult(ctx)
	seen := map[string]bool{}
	sweep := func(prev, cur map[string][]string) map[string][]string {
		for _, name := range changedEngines(prev, cur) {
			if !seen[name] {
				seen[name] = true
				changed = append(changed, name)
			}
		}
		next := make(map[string][]string, len(prev)+len(cur))
		maps.Copy(next, prev)
		maps.Copy(next, cur)
		return next
	}
	next = modelLists{
		advertised:  sweep(prev.advertised, res.ByEngine),
		loaded:      sweep(prev.loaded, res.LoadedByEngine),
		downloaded:  sweep(prev.downloaded, res.DownloadedByEngine),
		requestable: sweep(prev.requestable, res.RequestableByEngine),
	}
	// A push made while an engine's downloaded list could not be read carries
	// no list for it, so a consumer drops its rows. When the list reads again,
	// push once even if it matches the last-good one, or those rows stay
	// missing until something else changes.
	for name := range prev.downloaded {
		if _, ok := res.DownloadedByEngine[name]; !ok {
			if next.downloadedMissed == nil {
				next.downloadedMissed = map[string]bool{}
			}
			next.downloadedMissed[name] = true
		}
	}
	for name := range prev.downloadedMissed {
		if _, ok := res.DownloadedByEngine[name]; ok && !seen[name] {
			seen[name] = true
			changed = append(changed, name)
		}
	}
	slices.Sort(changed)
	return changed, next, res
}

// pokeLoaded requests an immediate model-list check (non-blocking, coalesced).
// Called after an action that may change a list (load/unload/pull/delete/…) so the
// engine:models-changed push doesn't wait up to a full poll interval. The same
// nudge refreshes the capacity cache: a model that has just been loaded has to
// reach routing at the speed the residency push already has, and both sweeps
// answer the question "did an action just change something?" — each takes the
// signal on its own channel and under its own single-flight rule, so neither
// can consume the other's poke.
func (e *Executor) pokeLoaded() {
	select {
	case e.loadedPoke <- struct{}{}:
	default:
	}
	select {
	case e.capacityPoke <- struct{}{}:
	default:
	}
}

// changedEngines returns, sorted, the engine names whose list was reported
// this sweep (present in cur) and differs from the baseline prev — either a new
// key or a key whose set changed order-insensitively.
//
// A key present only in prev is deliberately NOT reported. The watcher can't
// tell an engine that genuinely stopped from one whose loaded_models query
// merely blipped this sweep (both drop the key), and a real stop already reaches
// consumers via engine:state-changed. Treating every disappearance as a change
// would emit spurious engine:models-changed churn — a drop then a re-add — on a
// single transient failure, so the watcher keeps such keys as last-good (see
// sweepModels) and waits for a definitive reading.
func changedEngines(prev, cur map[string][]string) []string {
	var changed []string
	for name, cv := range cur {
		if pv, ok := prev[name]; !ok || !sameStringSet(pv, cv) {
			changed = append(changed, name)
		}
	}
	slices.Sort(changed)
	return changed
}

// sameStringSet reports whether a and b contain the same elements, ignoring
// order and treating nil and empty as equal.
func sameStringSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	counts := make(map[string]int, len(a))
	for _, s := range a {
		counts[s]++
	}
	for _, s := range b {
		counts[s]--
		if counts[s] < 0 {
			return false
		}
	}
	return true
}
