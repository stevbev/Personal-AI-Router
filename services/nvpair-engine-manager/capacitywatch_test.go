// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// The capacity cache (enginestate.go) has to be kept fresh on a cadence, and
// ruling R22 gives that cadence its own lifetime: bounded, single-flight,
// isolated from the residency watcher, independent of the --loaded-poll-sec
// flag, and refreshed by the same poke the residency watcher already takes.
// These tests drive that lifetime against the fake engine process, with the
// HTTP client wrapped so a test can make one capacity surface stop answering.

// capacityGateTransport talks to a real fake engine and, on command, makes one
// path stop answering — the only way to test a bounded, single-flight sweep
// against an engine that is genuinely wedged rather than merely slow.
type capacityGateTransport struct {
	base http.RoundTripper

	mu            sync.Mutex
	gated         string
	untilCancel   bool
	release       chan struct{}
	hits          map[string]int
	lastAbort     time.Time
	abortRecorded bool
}

func (g *capacityGateTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	path := req.URL.Path
	g.mu.Lock()
	g.hits[path]++
	gated, untilCancel, release := g.gated, g.untilCancel, g.release
	g.mu.Unlock()

	if gated != "" && (path == gated || pathWithQuery(req) == gated) {
		if untilCancel {
			// A reader that ignores its context here hangs the sweep; the
			// sweep's own deadline is what has to free it.
			<-req.Context().Done()
			g.mu.Lock()
			g.lastAbort, g.abortRecorded = time.Now(), true
			g.mu.Unlock()
			return nil, req.Context().Err()
		}
		select {
		case <-release:
		case <-req.Context().Done():
			return nil, req.Context().Err()
		}
	}
	return g.base.RoundTrip(req)
}

// gateOn makes path hang. When untilCancel is true the request is released
// only by its own context, so the sweep's deadline is the only thing that can
// end it.
func (g *capacityGateTransport) gateOn(path string, untilCancel bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.gated, g.untilCancel = path, untilCancel
}

func (g *capacityGateTransport) gateOff() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.gated = ""
}

// releaseAll lets every hung request through.
func (g *capacityGateTransport) releaseAll() {
	g.mu.Lock()
	release := g.release
	g.release = make(chan struct{})
	g.mu.Unlock()
	if release != nil {
		close(release)
	}
}

// pathWithQuery is the gate's full key, so a test can wedge one model's slot
// read without wedging the residency reads that share the engine's port.
func pathWithQuery(req *http.Request) string {
	if req.URL.RawQuery == "" {
		return req.URL.Path
	}
	return req.URL.Path + "?" + req.URL.RawQuery
}

func (g *capacityGateTransport) hitCount(path string) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.hits[path]
}

// abortAt reports when a gated read was finally released by its context, and
// whether that has happened at all.
func (g *capacityGateTransport) abortAt() (time.Time, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.lastAbort, g.abortRecorded
}

// capacityWatchHarness is one executor, one fake engine running under the
// llama.cpp id (so the capacity reader really fans out over /models, /slots,
// /props and /metrics), and a capture of every notification the executor
// emits — which the capacity watch must never add to.
type capacityWatchHarness struct {
	ex   *Executor
	gate *capacityGateTransport

	mu            sync.Mutex
	notifications []string
}

func (h *capacityWatchHarness) emitted(method string) int {
	h.mu.Lock()
	defer h.mu.Unlock()
	count := 0
	for _, m := range h.notifications {
		if m == method {
			count++
		}
	}
	return count
}

func (h *capacityWatchHarness) notificationCount() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.notifications)
}

// newCapacityWatchHarness starts the fake engine as `llamacpp` with the two
// actions a residency sweep needs, so one executor answers both sweeps.
func newCapacityWatchHarness(t *testing.T) *capacityWatchHarness {
	t.Helper()
	m := loadedActionManifest()
	m.Engine = "llamacpp"
	h := &capacityWatchHarness{}
	reg := NewRegistry()
	reg.engines[m.Engine] = m
	h.ex = NewExecutor(reg, NewReporter(nil), func(method string, _ any) {
		h.mu.Lock()
		h.notifications = append(h.notifications, method)
		h.mu.Unlock()
	}, t.TempDir())
	t.Cleanup(func() { _ = h.ex.Stop("llamacpp") })
	require.NoError(t, h.ex.Start(context.Background(), "llamacpp"), "start fake llama.cpp")
	h.gate = &capacityGateTransport{
		base:    http.DefaultTransport,
		release: make(chan struct{}),
		hits:    map[string]int{},
	}
	h.ex.client = &http.Client{Transport: h.gate}
	return h
}

// setCapacityCeiling publishes one loaded model with a slot ceiling of `slots`
// on the fake engine, which is what the capacity sample reports as SlotsTotal.
func setCapacityCeiling(t *testing.T, h *capacityWatchHarness, slots int) {
	t.Helper()
	setEngineState(t, h.ex, "llamacpp", map[string]any{
		"known":   true,
		"metrics": true,
		"models": []map[string]any{
			{"name": llamaQwen, "status": "loaded", "slots": slots, "busy": 0, "n_ctx": 4096, "deferred": 0},
		},
	})
}

// setResident moves the fake engine's resident set, the fact the residency
// sweep reports a change on.
func setResident(t *testing.T, h *capacityWatchHarness, names ...string) {
	t.Helper()
	st, err := h.ex.Status("llamacpp")
	require.NoError(t, err, "status")
	raw, err := json.Marshal(map[string][]string{"names": names})
	require.NoError(t, err)
	resp, err := http.Post(fmt.Sprintf("http://127.0.0.1:%d/testctl/loaded", st.Port), "application/json", bytes.NewReader(raw))
	require.NoError(t, err, "set resident set")
	require.NoError(t, resp.Body.Close())
}

// capacityCeiling reads the cached ceiling for the fake engine, nil meaning
// either no sample yet or the engine reported nothing.
func capacityCeiling(h *capacityWatchHarness) *int {
	sample, found := h.ex.capacitySnapshot()["llamacpp"]
	if !found {
		return nil
	}
	return sample.SlotsTotal
}

func waitForCapacity(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

// TestWatchCapacity_RefreshesTheSampleOnItsOwnCadenceWithResidencyPollingDisabled
// is ruling R23's pairing test: --loaded-poll-sec 0 turns the residency watcher
// off and must not turn the capacity cache off with it, because every consumer
// of the cache would otherwise read "no engine reports capacity" forever. It
// also pins that refreshing emits nothing — the cache is pulled, never pushed.
func TestWatchCapacity_RefreshesTheSampleOnItsOwnCadenceWithResidencyPollingDisabled(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ex.loadedPollInterval = 0 // the flag the operator would set
	h.ex.capacityPollInterval = 20 * time.Millisecond

	watchLoadedReturned := make(chan struct{})
	go func() { h.ex.watchLoaded(ctx); close(watchLoadedReturned) }()
	go h.ex.watchCapacity(ctx)

	setCapacityCeiling(t, h, 8)
	notificationsBefore := h.notificationCount() // the fake engine's own bring-up
	waitForCapacity(t, "the capacity cache to report the 8-slot ceiling", func() bool {
		got := capacityCeiling(h)
		return got != nil && *got == 8
	})

	// A config fact is never ignorable: the ceiling moves while the model stays
	// idle, and the next tick has to carry the new number.
	setCapacityCeiling(t, h, 4)
	waitForCapacity(t, "the capacity cache to report the 4-slot ceiling", func() bool {
		got := capacityCeiling(h)
		return got != nil && *got == 4
	})

	require.Zero(t, h.emitted(modelsChangedMethod), "a capacity refresh never emits; every consumer pulls the cache")
	require.Equal(t, notificationsBefore, h.notificationCount(),
		"the capacity watch added nothing to the wire (only the engine's bring-up notified)")

	// The residency watcher really is off: it returned at once, and no model
	// sweep has read the resident set.
	select {
	case <-watchLoadedReturned:
	case <-time.After(2 * time.Second):
		t.Fatal("watchLoaded kept running with loadedPollInterval <= 0")
	}
	require.Zero(t, h.gate.hitCount("/api/ps"), "no residency sweep runs while the residency watcher is off")

	// The capacity goroutine follows the context it was started with.
	cancel()
	time.Sleep(100 * time.Millisecond)
	before := h.gate.hitCount("/models")
	time.Sleep(200 * time.Millisecond)
	require.Equal(t, before, h.gate.hitCount("/models"), "the capacity watch kept sweeping after its context was cancelled")
}

// TestWatchCapacity_RunsOneSweepAtATimeAndRefiresOnceForMidSweepTriggers is
// ruling R22's single-flight requirement as amended by the Task 14 fix:
// overlapping fan-outs double the requests an engine sees and interleave
// publication, so a trigger arriving while a sweep is in flight never starts a
// second concurrent fan-out. It is not dropped either: each one defers into
// the pending flag, and the running sweep's completion re-fires exactly one
// follow-up — a burst of mid-sweep triggers costs one extra sweep, not one per
// trigger.
func TestWatchCapacity_RunsOneSweepAtATimeAndRefiresOnceForMidSweepTriggers(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ex.capacityPollInterval = time.Hour // only pokes trigger here

	setCapacityCeiling(t, h, 8)
	go h.ex.watchCapacity(ctx)
	waitForCapacity(t, "the first capacity sweep", func() bool { return capacityCeiling(h) != nil })
	// The seeding sweep publishes before it releases the single-flight flag;
	// wait the flag out so the sweep the poke below starts is deterministically
	// the one that hangs.
	waitForCapacity(t, "the seeding sweep to release the single-flight flag", func() bool {
		return !h.ex.capacitySweeping.Load()
	})

	captured := &captureDebug{}
	previousLogger := slog.Default()
	slog.SetDefault(slog.New(captured))
	t.Cleanup(func() { slog.SetDefault(previousLogger) })

	h.gate.gateOn("/slots", false) // parked until the test releases it below
	sweepsBefore := h.gate.hitCount("/models")
	slotsBefore := h.gate.hitCount("/slots")
	h.ex.pokeLoaded() // this one is the sweep that hangs
	waitForCapacity(t, "the hung sweep to reach /slots", func() bool {
		return h.gate.hitCount("/slots") > slotsBefore
	})

	// Both triggers arrive while the sweep is parked. Each defers — one debug
	// line each — and the pending flag, a bool, holds one follow-up for them.
	// The line waits are what make "mid-sweep" exact: the next trigger is only
	// sent once the previous one has been observed deferred.
	h.ex.pokeLoaded()
	waitForCapacity(t, "the first mid-sweep trigger to defer", func() bool {
		return len(captured.matching("capacity sweep deferred")) >= 1
	})
	h.ex.pokeLoaded()
	waitForCapacity(t, "the second mid-sweep trigger to defer", func() bool {
		return len(captured.matching("capacity sweep deferred")) >= 2
	})

	time.Sleep(200 * time.Millisecond)
	require.Equal(t, sweepsBefore+1, h.gate.hitCount("/models"), "one blocked sweep must not let a second fan-out start")
	require.Len(t, captured.matching("capacity sweep deferred"), 2,
		"each deferred mid-sweep trigger says so exactly once, got: %v", captured.recs)

	// Release: gate off first so the follow-up's reads are free, then let the
	// parked read through. The parked sweep finishes; its completion re-fires
	// exactly one follow-up for the two deferred triggers.
	h.gate.gateOff()
	h.gate.releaseAll()
	time.Sleep(200 * time.Millisecond)
	require.Equal(t, sweepsBefore+2, h.gate.hitCount("/models"),
		"the deferred mid-sweep triggers coalesce into exactly one follow-up sweep, not one each")
}

// TestWatchCapacity_AHungSweepDoesNotDelayTheResidencyWatchOrItsModelsChangedPush
// is ruling R22's isolation requirement. The residency watcher already works,
// and the capacity cache is new: a wedged engine may not cost the existing push
// a tick, a sweep, or its notification.
func TestWatchCapacity_AHungSweepDoesNotDelayTheResidencyWatchOrItsModelsChangedPush(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	t.Cleanup(h.gate.releaseAll)
	h.ex.loadedPollInterval = 30 * time.Millisecond
	h.ex.capacityPollInterval = 30 * time.Millisecond

	setCapacityCeiling(t, h, 8)
	setResident(t, h, llamaCache)
	go h.ex.watchCapacity(ctx)
	go h.ex.watchLoaded(ctx)

	waitForCapacity(t, "one capacity sweep and one residency sweep to land", func() bool {
		return capacityCeiling(h) != nil && h.gate.hitCount("/api/ps") > 0
	})

	// Wedge the engine's inventory surface — the connection-level one, since
	// amendment 1(i) turned a hung per-model read into an aged row with a
	// published sweep — then change what the engine has resident.
	h.gate.gateOn("/models", false)
	setResident(t, h) // evict everything: the residency sweep must see it

	waitForCapacity(t, "engine:models-changed while capacity is hung", func() bool {
		return h.emitted(modelsChangedMethod) > 0
	})

	// The push alone is not the requirement. An implementation that ran the
	// capacity sweep inline *after* sweepModels in the residency goroutine
	// still emits this push — it happens before the hang — and then freezes the
	// residency watcher for as long as the engine stays wedged. So the push has
	// to be followed by more residency sweeps, on cadence, with the wedge still
	// up: count the resident reads, wait out several intervals, and count again.
	advanced := h.gate.hitCount("/api/ps")
	time.Sleep(5 * h.ex.loadedPollInterval)
	require.Greater(t, h.gate.hitCount("/api/ps"), advanced,
		"the residency sweep stopped advancing while a capacity sweep was hung")

	// The capacity cache holds the last complete sweep — a hung read never
	// resets it, and the ceiling it keeps is still the one it read.
	got := capacityCeiling(h)
	require.NotNil(t, got, "a hung capacity sweep must leave the previous sample in place")
	require.Equal(t, 8, *got)
}

// TestWatchCapacity_AbortsASweepThatOutlivesItsDeadlineAndKeepsThePreviousSample
// is the connection-level half of ruling R22's bounded requirement. The
// per-read bound (capacityReadTimeout) covers the per-model proxied reads;
// the router's own inventory read is not one of them, so a sweep whose
// inventory read hangs still runs to its sweep deadline: the sample keeps the
// previous value, and the machinery is free to sweep again once the engine
// answers. (A hung per-model read no longer does this — amendment 1(i) ages
// that one row and lets the sweep publish; see
// TestLlamaCppSweep_HungModelRowAgesWithoutPoisoningSiblings.)
func TestWatchCapacity_AbortsASweepThatOutlivesItsDeadlineAndKeepsThePreviousSample(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ex.capacityPollInterval = 50 * time.Millisecond

	setCapacityCeiling(t, h, 8)
	go h.ex.watchCapacity(ctx)
	waitForCapacity(t, "the first capacity sweep", func() bool { return capacityCeiling(h) != nil })

	// The engine's inventory read stops answering at all: no reader-side
	// bound frees it, only the sweep's own deadline can. The ceiling stays
	// at 8 for the whole hang — a sweep that publishes anything during it
	// would be a leak past the gate.
	h.gate.gateOn("/models", true)
	blockedAt := time.Now()

	time.Sleep(1500 * time.Millisecond)
	got := capacityCeiling(h)
	require.NotNil(t, got, "a hung sweep must not empty the cache")
	require.Equal(t, 8, *got, "a timed-out sweep publishes nothing, so the previous sample survives")

	waitForCapacity(t, "the sweep to hit its own deadline", func() bool { _, done := h.gate.abortAt(); return done })
	abortedAt, _ := h.gate.abortAt()
	require.GreaterOrEqual(t, abortedAt.Sub(blockedAt), capacitySweepTimeout-250*time.Millisecond,
		"the sweep was released early, so the bound under test is not capacitySweepTimeout")

	// The engine answers again and the ceiling moved: the same watch, with
	// the single-flight flag free, brings the new number in.
	setCapacityCeiling(t, h, 4)
	h.gate.gateOff()
	waitForCapacity(t, "the cache to report 4 slots once the engine answers", func() bool {
		got := capacityCeiling(h)
		return got != nil && *got == 4
	})
}

// logCapture records every slog record with its level, so a test can tell a
// debug line apart from the same fact said where an operator will see it. The
// package's captureDebug keeps no level.
type logCapture struct {
	mu   sync.Mutex
	recs []string
}

func (c *logCapture) Enabled(context.Context, slog.Level) bool { return true }

func (c *logCapture) Handle(_ context.Context, r slog.Record) error {
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s", r.Level, r.Message)
	r.Attrs(func(a slog.Attr) bool {
		fmt.Fprintf(&b, " %s=%s", a.Key, a.Value)
		return true
	})
	c.mu.Lock()
	c.recs = append(c.recs, b.String())
	c.mu.Unlock()
	return nil
}

func (c *logCapture) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *logCapture) WithGroup(string) slog.Handler      { return c }

// matching returns the records of one level that carry every part. A part that
// looks like a field — it contains "=" — has to match a whole field, so
// "consecutive=2" cannot be satisfied by "consecutive=21".
func (c *logCapture) matching(level slog.Level, parts ...string) []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []string
	for _, rec := range c.recs {
		if !strings.HasPrefix(rec, level.String()) {
			continue
		}
		fields := strings.Fields(rec)
		all := true
		for _, p := range parts {
			if strings.Contains(p, "=") {
				if !slices.Contains(fields, p) {
					all = false
					break
				}
				continue
			}
			if !strings.Contains(rec, p) {
				all = false
				break
			}
		}
		if all {
			out = append(out, rec)
		}
	}
	return out
}

// blackoutLines snapshots the records the blackout assertions care about, for a
// failure message. testify formats its arguments eagerly, so handing it
// c.recs directly would read the slice while a sweep goroutine is still
// appending to it under the mutex; narrowing it keeps the message readable
// rather than a wall of skipped-sweep lines.
func (c *logCapture) blackoutLines() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	var out []string
	for _, rec := range c.recs {
		if strings.Contains(rec, "capacity sweep incomplete") || strings.Contains(rec, "missing their deadline") {
			out = append(out, rec)
		}
	}
	return out
}

// TestWatchCapacity_WarnsOnceWhenSweepsStartMissingTheirDeadline pins the one
// failure the 4 s bound can cause on its own. The bound is per sweep, so an
// engine that is slow-but-alive — a llama.cpp router whose inventory read
// legitimately needs longer than the sweep budget — fails every sweep,
// publishes nothing, and would say so only in a debug line no operator
// reads. The cache goes stale at the first miss, so that is the line that has
// to reach Warn; the sweeps after it keep counting at Debug so a long blackout
// does not turn the same fact into a wall of text.
//
// The wedge is on /models, the connection-level surface: amendment 1(i) gave
// the per-model reads their own bound, so a hung per-model read ages its row
// and the sweep still publishes — it is no longer a sweep-level miss.
func TestWatchCapacity_WarnsOnceWhenSweepsStartMissingTheirDeadline(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel() // the explicit cancel below ends the watch early; twice is fine
	h.ex.capacityPollInterval = 20 * time.Millisecond

	setCapacityCeiling(t, h, 8)
	go h.ex.watchCapacity(ctx)
	waitForCapacity(t, "a successful publish before the engine stops answering", func() bool {
		return capacityCeiling(h) != nil
	})

	captured := &logCapture{}
	previousLogger := slog.Default()
	slog.SetDefault(slog.New(captured))
	t.Cleanup(func() { slog.SetDefault(previousLogger) })

	// The engine stops answering its inventory and no reader-side bound frees
	// it: every sweep now runs to its deadline and publishes nothing.
	h.gate.gateOn("/models", true)

	// The Warn has to name the engine: on a host running several, a bare
	// "context deadline exceeded" tells an operator nothing to act on.
	waitForCapacity(t, "the first missed sweep to be said at Warn, naming the engine", func() bool {
		return len(captured.matching(slog.LevelWarn, "capacity sweeps are missing their deadline", "llamacpp")) == 1
	})
	got := capacityCeiling(h)
	require.NotNil(t, got, "a missed sweep must not empty the cache")
	require.Equal(t, 8, *got, "the cache holds the last published sample")

	// The streak continues: the fact is already told, so it is counted, not
	// repeated. Checked against the first continuing line, not against any
	// later one, or a wrong count would be satisfied by a subsequent miss.
	waitForCapacity(t, "the first continuing missed sweep to be logged", func() bool {
		return len(captured.matching(slog.LevelDebug, "capacity sweep incomplete")) > 0
	})
	require.NotEmpty(t, captured.matching(slog.LevelDebug, "capacity sweep incomplete", "consecutive=2"),
		"the sweep after the Warn is the second miss, so it has to count two: %v", captured.blackoutLines())
	require.Len(t, captured.matching(slog.LevelWarn, "capacity sweeps are missing their deadline"), 1,
		"one blackout is one warning, got: %v", captured.blackoutLines())

	// The engine answers: a published sweep ends the streak, so a later
	// blackout starts with a Warn again instead of a silent count.
	h.gate.gateOff()
	setCapacityCeiling(t, h, 4)
	waitForCapacity(t, "a sweep to publish again and reset the streak", func() bool {
		return h.ex.capacitySweepStreak.Load() == 0
	})
	got = capacityCeiling(h)
	require.NotNil(t, got)
	require.Equal(t, 4, *got, "the cache is current again")

	// Tearing the watch down cancels the sweep in flight; that is not a
	// blackout and must not be reported as one.
	cancel()
	time.Sleep(200 * time.Millisecond)
	require.Len(t, captured.matching(slog.LevelWarn, "capacity sweeps are missing their deadline"), 1,
		"a cancelled sweep at shutdown is not a missed deadline, got: %v", captured.blackoutLines())
}

// TestPokeLoaded_RefreshesTheCapacitySampleAndPureReadsStillSkipIt is ruling
// R21. A model load has to reach the cache in the same breath it reaches the
// residency push, or from Task 9 a freshly loaded model waits a whole poll
// interval plus the scanner's loop before it is routable.
func TestPokeLoaded_RefreshesTheCapacitySampleAndPureReadsStillSkipIt(t *testing.T) {
	h := newCapacityWatchHarness(t)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	h.ex.capacityPollInterval = time.Hour // only a poke can refresh here

	setCapacityCeiling(t, h, 8)
	go h.ex.watchCapacity(ctx)
	waitForCapacity(t, "the first capacity sweep", func() bool {
		got := capacityCeiling(h)
		return got != nil && *got == 8
	})

	setCapacityCeiling(t, h, 4)
	time.Sleep(200 * time.Millisecond)
	got := capacityCeiling(h)
	require.NotNil(t, got)
	require.Equal(t, 8, *got, "with no tick due, nothing moves the cache")

	h.ex.pokeLoaded()
	waitForCapacity(t, "a poke to refresh the capacity sample", func() bool {
		got := capacityCeiling(h)
		return got != nil && *got == 4
	})

	// The poke is still only for actions that can change what an engine has.
	// Every read-only action in every shipped manifest stays excluded, so
	// neither sweep runs on a plain list.
	neutral := map[string]bool{"list_models": true, "list_downloaded": true, "loaded_models": true}
	reg := loadWithOverrides(t, t.TempDir())
	for _, engine := range reg.Names() {
		m, ok := reg.Get(engine)
		require.True(t, ok, "engine %s", engine)
		for action := range m.Actions {
			if action == "chat" {
				// A chat can JIT-load: it is deliberately not neutral.
				require.False(t, residencyNeutralActions[action], "%s.%s must stay a trigger", engine, action)
				continue
			}
			require.Equal(t, neutral[action], residencyNeutralActions[action],
				"%s.%s neutrality must follow whether the action can change an engine's model set", engine, action)
		}
	}
}
