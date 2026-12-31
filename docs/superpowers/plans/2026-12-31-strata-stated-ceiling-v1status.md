<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Strata stated slot ceiling from `/v1/status` — implementation plan

Spec: `docs/superpowers/specs/2026-12-31-strata-stated-ceiling-v1status-design.md`
(approved 2026-12-31; Niko1221/Strata#12718 closed as answered; `concurrency`
is a stable contract). All work is in `services/nvpair-engine-manager/` on
branch `stevbev-omnibus`. Sign off every commit (`git commit -s`); `gofmt`
every touched file before committing.

## What the change is, in one paragraph

`readStrataCapacity` today derives the slot ceiling from `len(slots)`
(`enginestate_strata.go:126-142`), so an idle elastic instance states a low
ceiling and routing steers away from it. Strata states the engine's own
fitted ceiling on the authenticated `GET /v1/status` as
`concurrency.serving` (engine/control ≥ the #465 release; present even while
`loaded: false`, floored at 1 — fleet-verified on all three OSes, including
`serving: 2` on the motivating sagittarius instance). The reader gains that
read, published as `SlotsTotal`, with `activity.in_flight` counted into
`SlotsInUse`; an engine that does not answer the surface keeps today's
behavior exactly.

## Global constraints

- The status read rides `readEngineStateAuth` with the already-settled
  `bearer` (`""` first, the instance key after a `/slots` 401 —
  `enginestate_strata.go:89-112`). Never log the key.
- Status read failure — any error, 404 included — never fails the sample;
  it only voids the stated ceiling (garnish grade, like `/metrics`).
- The read is consulted only when `health.Loaded`.
- Absent (or non-positive — a healthy engine cannot state ≤ 0 because of
  its `max(1, …)` floor) `concurrency.serving` ⇒ byte-for-byte today's
  output. Every existing test fixture already exercises this for free:
  `capacityTransport` answers unlisted paths with 404
  (`enginestate_test.go:156-187`).
- No wire change, so no `service-contracts` touch; `desktop/` untouched.
- Do **not** add a `Requested` field to the doc type (a design-doc deviation
  recorded here: nothing reads it yet; add it with its first Debug consumer).

## Shared fixtures and assertions

Add to `enginestate_strata_test.go` (test-only file; `strconv` is already
imported):

```go
// strataStatus is the /v1/status slice the reader reads: the engine's own
// fitted concurrency ceiling, the live in-flight count that catches
// solo-path requests never materialized as slots, and the model window.
func strataStatus(serving int, inFlight int) string {
	return `{"activity":{"in_flight":` + strconv.Itoa(inFlight) +
		`},"concurrency":{"serving":` + strconv.Itoa(serving) +
		`,"requested":` + strconv.Itoa(serving) +
		`},"context":{"native":65536}}`
}
```

Assert pointer fields the way the file already does (`require.NotNil` then
`assert.Equal` on the dereference). Route tables use `ok(...)`; `hits`
proves a surface was or was not asked.

## Task 1 — state the ceiling for a dematerialized pool

The payoff row: loaded engine, empty `/slots`, stated ceiling ⇒ publish
counters instead of withholding.

Tests first, in `enginestate_strata_test.go`, then run
`go test -run 'TestReadStrataCapacity_' ./...` and watch both new cases
fail (the second fails on a `hits` assertion only after Task 1's read
lands — until then it fails identically to today, so expect one green
guard to flip meaning, not status):

```go
func TestReadStrataCapacity_LoadedIdlePoolPublishesStatedCeiling(t *testing.T) {
	// The elastic-pool case: model resident, pool dematerialized, engine
	// states its fitted ceiling. Routing must see capacity it could use.
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots()),
		"/v1/status": ok(strataStatus(2, 0)),
		"/metrics":   ok(strataMetrics(0)),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	require.NotNil(t, sample.SlotsTotal)
	assert.Equal(t, 2, *sample.SlotsTotal, "the engine's stated pool, not the empty materialized one")
	require.NotNil(t, sample.SlotsInUse)
	assert.Equal(t, 0, *sample.SlotsInUse)
	row := sample.Models[strataModel]
	require.NotNil(t, row.ContextPerSlot)
	assert.Equal(t, 65536, *row.ContextPerSlot, "the stated window carries the row across the idle pool")
}

func TestReadStrataCapacity_UnloadedInstanceIgnoresTheStatedCeiling(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	hits := map[string]int{}
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health": ok(strataHealth(false)),
		"/slots":  ok(strataSlots()),
		"/metrics": ok(strataMetrics(0)),
	}, hits)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	assert.Nil(t, sample.SlotsTotal, "residency stays the only capacity claim while unloaded")
	assert.Zero(t, hits["/v1/status"], "an unloaded instance is not asked its status")
}
```

(`strataMetrics(0)` — the file's existing metrics helper; if its name
differs, use the file's, do not reinvent it.)

Implement in `enginestate_strata.go`. After `strataMetricsDoc`:

```go
// strataStatusDoc is the /v1/status slice the reader reads (#465): the
// engine's own fitted slot ceiling and the live in-flight count. serving
// is a pointer so "engine too old for the surface" (404) and "engine
// states 1" stay distinguishable; a stated ceiling ≤ 0 is treated as
// absent — a running engine cannot state one (its own floor is 1).
type strataStatusDoc struct {
	Activity struct {
		InFlight int `json:"in_flight"`
	} `json:"activity"`
	Concurrency struct {
		Serving *int `json:"serving"`
	} `json:"concurrency"`
	Context struct {
		Native int `json:"native"`
	} `json:"context"`
}
```

After the `/metrics` block (line 114-120), still before the row build:

```go
var status strataStatusDoc
statusOK := false
if health.Loaded {
	if err := e.readEngineStateAuth(ctx, port, "/v1/status", bearer, &status); err != nil {
		slog.Debug("strata status unreadable", "engine", engine, "err", err)
	} else if status.Concurrency.Serving != nil && *status.Concurrency.Serving > 0 {
		statusOK = true
	}
}
```

Rewrite the `if len(slots) > 0 { ... }` row block (126-142) to compute
counters for both pool shapes, reference shape (placement/wording are
builder's taste; the rules are not):

```go
busy := 0
for _, slot := range slots {
	if slot.IsProcessing {
		busy++
	}
}
total := len(slots)
inUse := busy
ctxPerSlot := 0
if len(slots) > 0 {
	ctxPerSlot = slots[0].NCTX
}
if statusOK {
	serving := *status.Concurrency.Serving
	if serving > total {
		total = serving
	}
	if status.Activity.InFlight > inUse {
		inUse = status.Activity.InFlight
	}
	if ctxPerSlot == 0 && status.Context.Native > 0 {
		ctxPerSlot = status.Context.Native
	}
}
if total > 0 {
	sample.SlotsTotal = &total
	sample.SlotsInUse = &inUse
	row.InFlightEngine = &inUse
	if ctxPerSlot > 0 {
		row.ContextPerSlot = &ctxPerSlot
	}
}
```

Run the whole reader suite: `go test ./...`. Every pre-existing test is a
byte-identical regression proof (their route tables lack `/v1/status` ⇒ 404
⇒ `statusOK` false). Commit:

`git add -A services/nvpair-engine-manager && git commit -s -m "engine-manager: publish Strata's stated slot ceiling for an idle elastic pool"`

## Task 2 — in-flight requests that never touch `/slots`

A solo-path request runs outside the materialized pool; `in_flight` keeps
usage from undercounting. Expected already-green from Task 1's formula —
that is fine: this task pins the behavior, note "characterization" in the
commit body; if it genuinely fails, the formula is in the wrong place and
Task 1's block moves.

```go
func TestReadStrataCapacity_SoloPathRequestCountsInUseOnStatedCeiling(t *testing.T) {
	// One idle slot materialized while the engine carries the request
	// outside its pool (serving 2, in flight 1): usage is the engine's
	// live count, never the slots' polite fiction of idleness.
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots(strataSlotIdle)),
		"/v1/status": ok(strataStatus(2, 1)),
		"/metrics":   ok(strataMetrics(0)),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	require.NotNil(t, sample.SlotsInUse)
	assert.Equal(t, 1, *sample.SlotsInUse)
	require.NotNil(t, sample.Models[strataModel].InFlightEngine)
	assert.Equal(t, 1, *sample.Models[strataModel].InFlightEngine)
}
```

Commit: `engine-manager: count Strata in-flight requests outside the slot pool as usage`

## Task 3 — a materialized pool outranks a lower stated ceiling

The engine contradicting its own live state: the live pool wins, with a
Debug line (not asserted; the fleet's log is the witness).

```go
func TestReadStrataCapacity_MaterializedPoolOutranksLowerStatedCeiling(t *testing.T) {
	ex := llamaTestExecutor(t, "strata")
	ex.client = capacityTransport(t, map[string]capacityRoute{
		"/health":    ok(strataHealth(true)),
		"/slots":     ok(strataSlots(strataSlotBusy, strataSlotIdle)),
		"/v1/status": ok(strataStatus(1, 2)),
		"/metrics":   ok(strataMetrics(0)),
	}, nil)
	sample, err := ex.readStrataCapacity(context.Background(), "strata", 18500)
	require.NoError(t, err)
	require.NotNil(t, sample.SlotsTotal)
	assert.Equal(t, 2, *sample.SlotsTotal, "a pool the engine is running beats its own lower claim")
	require.NotNil(t, sample.SlotsInUse)
	assert.Equal(t, 2, *sample.SlotsInUse)
}
```

Add the Debug line inside the `statusOK` merge (`"strata states a smaller
pool than materialized"`, fields `engine`, `port`, `serving`,
`materialized`) if Task 1's reference shape left it out. Commit:
`engine-manager: let a materialized Strata pool outrank a lower stated ceiling`

## Task 4 — the status read carries the resolved instance key

Keyed GUI instances are the whole point (the reader already authenticates
`/slots`; `/v1/status` rides the same `_authorized()` gate). Extend the
proven pattern of
`TestReadStrataCapacity_AuthenticatesFromTheInstanceConfigAfterARefusal`
(same file, ~line 186): same `capacityTransportAuth` setup with that test's
instance-config fixture for `strataKeyForPort`, routes `/slots` refused
(401) first then `ok(...)` behind the key, `"/v1/status": ok(strataStatus(2, 0))`.
New test name:

```go
func TestReadStrataCapacity_StatusReadCarriesTheResolvedInstanceKey(t *testing.T) { ... }
```

Assert `auth["/v1/status"] == "Bearer "+key` (shape per the existing test's
`auth` capture) and the published ceiling. Commit:
`engine-manager: carry the resolved instance key to the Strata status read`

## Task 5 — documentation

- `enginestate_strata.go` header comment: add the `/v1/status` surface
  (keyed like `/slots`, states the fitted ceiling and in-flight count) and
  rewrite the `readStrataCapacity` doc comment's empty-pool clause — it
  withholds pool counters **only while the engine states no ceiling**.
- `spec.md` (~line 167, the Strata capacity sentence): after the
  authenticate-the-sweep clause add that the reader publishes
  `/v1/status.concurrency.serving` — the engine's own fitted pool — as the
  slot ceiling for loaded instances, counts `activity.in_flight` into
  usage, prefers the materialized pool when it exceeds the stated number,
  and falls back to the materialized length for engines predating the
  surface.
- `docs/superpowers/specs/2026-12-30-strata-elastic-pool-ceiling-design-question.md`:
  status line to *Resolved 2026-12-31 by
  `2026-12-31-strata-stated-ceiling-v1status-design.md`*.
Commit: `engine-manager: document the engine-stated Strata slot ceiling`

## Task 6 — full check

`gofmt -l .` empty in the component, `go test ./...` green in
`services/nvpair-engine-manager/`, and `make check` clean from the
repository root. Then the deployment note: the next omnibus build of
`nvpair-engine-manager` to the fleet (user-owned) turns sagittarius's
published `slotsTotal` from 1 to 2 while idle — that is the acceptance
observation, along with `slotsFree` no longer sitting at 0 during bursts.

## Out of scope (do not drift)

`requested` field or logging; gateway-port reads; the withdrawn
`stevbev/Strata:health-batch-slots` branch; `service-contracts` regeneration
(no wire change); llama.cpp/vLLM readers.
