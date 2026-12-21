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
		if len(changed) > 0 {
			// Class A event wake. A list changed with no engine action behind it —
			// a JIT auto-load, a TTL/idle eviction, a pull, or a manual flip — and
			// this watcher is the only thing that ever sees it, because the engines
			// push nothing. The capacity cache answers the same "did an action just
			// change something?" question an explicit poke does, so a detected change
			// has to refresh it inside one sweep trigger instead of waiting out the
			// next capacity tick; pokeCapacity is the same coalesced channel an
			// action feeds, so a storm of flips collapses to one pending sweep. The
			// nudge rides the detection rather than a second watcher of its own:
			// the residency sweep already read the engines, and the capacity sweep
			// it triggers re-reads them under its own bounds — it never wakes a model.
			e.pokeCapacity()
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
// loaded model, 800 ms with two, 570 ms with three, 235 ms with eight. Each of
// those round-trips is itself a router → child → router proxy, they are issued
// one after another. Amendment 1(i) gave each per-model read its own bound
// (capacityReadTimeout, enginestate_llamacpp.go), which cuts a single hung
// read short and ages that one row instead of running the sweep out — but
// with many loaded children the sweep budget still bites first (235 ms per
// round-trip at eight models is far under the 2 s per-read bound), so such an
// engine can be slow-but-alive and never finish a sweep. (Nothing here is a
// model that has to wake: a sleeping model is read from cached props and is
// never asked for its slots, and one still loading is skipped before any
// request (enginestate_llamacpp.go:138), so neither adds latency or a wake-up.)
// That is a capacity blackout with a healthy engine on the other side, and it
// is why the first missed sweep is said at Warn below and the ones after it at
// Debug, counted — see runCapacitySweep.
const capacitySweepTimeout = 4 * time.Second

// watchCapacity keeps the executor's capacity cache (enginestate.go) fresh for
// as long as ctx lives, on its own ticker and refreshed by the same poke the
// residency watcher takes. It is deliberately a second goroutine rather than a
// second sweep inside watchLoaded: the two have different costs and different
// failure modes, and a capacity fan-out that runs out to its deadline must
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
// flight. A trigger that arrives mid-sweep is not dropped: it sets the pending
// flag, and the running sweep's completion re-fires exactly one follow-up (see
// the goroutine's tail). The follow-up is the existing read path under the
// same bounds, and because it starts after the running sweep's reads are done,
// it sees every flip that landed while that sweep ran — a flip detected
// mid-sweep therefore reaches the cache inside one more sweep trigger, not the
// next tick. A burst of deferred triggers coalesces into that single follow-up:
// the flag is a bool, not a queue. Only the background watch and the completion
// path call this, and engineCapacity publishes its own result.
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
		e.capacitySweepPending.Store(true)
		slog.Debug("capacity sweep deferred", "reason", "one is already in flight; its completion re-fires one follow-up")
		return
	}
	go func() {
		e.runCapacitySweep(ctx)
		// Done: release the single-flight flag, then re-fire at most one
		// follow-up for whatever this sweep deferred. The order matters — a
		// follow-up's CAS would meet this sweep's own flag if it ran first, and
		// the deferred trigger would sit until some later sweep's completion
		// happened to re-fire it. A trigger arriving between the two steps is
		// taken by the watch itself (the CAS above now succeeds); if the flag is
		// still set when that new sweep starts, it rides into that sweep's own
		// completion — one trigger, one follow-up, never two at once.
		e.capacitySweeping.Store(false)
		if e.capacitySweepPending.Swap(false) {
			e.startCapacitySweep(ctx)
		}
	}()
}

// runCapacitySweep performs one engineCapacity read and reports the outcome to
// the streak log. Its early returns end only this sweep; startCapacitySweep's
// completion path — flag release, deferred re-fire — runs either way.
func (e *Executor) runCapacitySweep(ctx context.Context) {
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
	// The first missed sweep of a streak is said at Warn, and the ones after
	// it at Debug. The transition is the operator-relevant fact: until now
	// the cache was being replaced, and from here the sample routing reads
	// is frozen at whatever it last was — which is also how a slow-but-alive
	// engine whose fan-out cannot fit capacitySweepTimeout behaves, since
	// for it every sweep fails. Saying it once per blackout rather than
	// every sweep keeps the line worth reading at a level people see; the
	// continuing lines carry the streak, so the duration is still there for
	// anyone following up. A streak is counted rather than remembered as a
	// "published before" flag because the count is what a reader of the log
	// wants, and it distinguishes a one-sweep blip from a blackout without
	// the cache having to carry error state.
	streak := e.capacitySweepStreak.Add(1)
	if streak == 1 {
		slog.Warn("capacity sweeps are missing their deadline; the cached sample is no longer current",
			"timeout", capacitySweepTimeout, "error", err)
		return
	}
	slog.Debug("capacity sweep incomplete; keeping the previous sample",
		"consecutive", streak, "timeout", capacitySweepTimeout, "error", err)
}

// capacityRow is one model's last successfully observed in-flight count, and
// the time that observation was made. It is the retention behind amendment
// 1(i)'s row-granular staleness: when a model's per-model read times out on
// its own bound (capacityReadTimeout), the sweep's row for that model keeps
// this value with the age of this observation.
type capacityRow struct {
	inFlight   int
	observedAt time.Time
}

// noteCapacityInFlight records a successfully read in-flight count and
// stamps the observation. The llama.cpp reader calls it for every resident
// model whose usage source answered: the busy rows of a loaded child's
// /slots, and the implied zero of a sleeping child's props.
func (e *Executor) noteCapacityInFlight(engine, model string, inFlight int) {
	e.capacityRowsMu.Lock()
	defer e.capacityRowsMu.Unlock()
	if e.capacityRows == nil {
		e.capacityRows = map[string]map[string]capacityRow{}
	}
	rows, ok := e.capacityRows[engine]
	if !ok {
		rows = map[string]capacityRow{}
		e.capacityRows[engine] = rows
	}
	rows[model] = capacityRow{inFlight: inFlight, observedAt: time.Now()}
}

// retainedCapacityInFlight returns the last successfully observed in-flight
// count for one model — for a sweep whose read of that model timed out —
// together with the age of that observation. A nil value means the model was
// never successfully observed: there is nothing to keep, and unknown beats
// wrong.
//
// A failed read never writes here: repeated timeouts keep the value and its
// original observation time, so the row's age keeps growing instead of being
// restamped fresh by each failed sweep. That is what "the row ages toward
// unknown" rests on — the age travels with the value, and only a successful
// read replaces both.
func (e *Executor) retainedCapacityInFlight(engine, model string) (value *int, age time.Duration) {
	e.capacityRowsMu.Lock()
	defer e.capacityRowsMu.Unlock()
	row, ok := e.capacityRows[engine][model]
	if !ok {
		return nil, 0
	}
	return intPtr(row.inFlight), time.Since(row.observedAt)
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
	e.pokeCapacity()
}

// pokeCapacity requests an immediate capacity refresh (non-blocking, coalesced):
// a best-effort signal, so the send never blocks and a channel that already
// holds a pending trigger absorbs this one. Two sources feed it — an explicit
// action (via pokeLoaded) and the residency watcher's own models-changed
// detection (Class A event wake, see watchLoaded) — so a list that changed
// outside an action still reaches routing without waiting for the next capacity
// tick. The watch's single-flight flag (startCapacitySweep) is what makes the
// coalescing exact: at most one sweep runs at a time, and a trigger arriving
// mid-sweep defers into exactly one follow-up sweep instead of being lost.
func (e *Executor) pokeCapacity() {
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
