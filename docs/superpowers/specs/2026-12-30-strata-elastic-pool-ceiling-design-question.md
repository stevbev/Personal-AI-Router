<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Design question: what ceiling should PAIR state for an elastic Strata pool?

Status: Resolved 2026-12-31 by
`2026-12-31-strata-stated-ceiling-v1status-design.md` — raised from fleet
observation on 2026-12-30 by the `feat/routing-capacity-truth` session
(ledger R2A-30). This document handed the question to the omnibus Strata
line; the design named above records the decision.

## The question

Strata's `/slots` is a **demand-materialized** list: pool entries appear as
load arrives and de-materialize when the instance idles. Our capacity reader
(and the `/v1/capacity` projection built on it) states `len(slots)` as the
engine's slot ceiling. That figure is true at sample time but tracks
*demand*, not *capability* — an idle instance states a lower ceiling than
the same instance under load. What ceiling should PAIR publish for such an
engine, and from which surface?

## Observed facts (live fleet, 2026-12-30, hub = arcturus)

All rows from the live cluster `/v1/capacity` door; the running build
authenticates to key-protected instances (the `fetchEngineAuth` bearer
path), so every cited row is a genuine engine-stated read, `sampleAgeMs`
around 1–2 s.

- sagittarius (idle, serving model `qwen3.8-flash-next-unsloth-ud-iq4_xs-v31`):
  `slotsTotal: 1, queueLength: 0, slotsProvenance: "engine-stated"`,
  intermittently `slotsFree: 0` while the user considered it idle (the one
  stated slot caught `is_processing` during bursty session traffic).
  The Strata app on sagittarius shows a pool of 2.
- sirius (actively serving the same model): states `slotsTotal: 2`.
- arcturus (idle, adopted instance `app-1`, port 18500, `api_key: true`):
  its own row states `slotsTotal: 1`; unauthenticated `/slots` answers 401,
  so the stated 1 is an authenticated engine answer, not a PAIR default.
- Strata's own server banner: the engine "runs the engine's joint
  multi-slot prefill and wide batch window by default (STRATA_KQP_METAL=1;
  … many chats at once faster)" — multi-slot concurrency is dynamic by
  design.

## Why this matters (routing consequence)

The capacity figure feeds routing: free slots, cluster rollups
(`freeSlotsAtLeast`), saturation ordering, and the estimator's concurrency
context all inherit the stated ceiling. The bias is **self-reinforcing
against exactly the nodes routing should favor**:

1. An idle elastic node states its ceiling low (1 of 2) and can show
   `slotsFree: 0` for the whole stated pool during a burst.
2. Traffic therefore keeps landing on the busier node, which states a full
   pool (2 of 2).
3. The hub's fitted-rate store accumulates samples for the busy node and
   stays thin for the idle one — and unknown never outranks estimated.

Three individually honest facts compound into routing away from the faster,
idle node. The user's live report: a `qwen3.8-flash-next` request routed to
sirius while sagittarius sat (apparently) idle at ~60% higher tps.

## Assumption this falsifies

`enginestate_strata.go` and the adopted-Strata design
(2026-12-28-adopted-strata-capacity-design.md) state the pool list is
"empty before the pool materializes and **full while the engine runs the
model**". Fleet observation shows a *partial* pool is a legitimate steady
state for a loaded, idle instance. Every downstream consumer that honors
the stated ceiling (proxy `slotsFree`, R62 pool gate, cluster sum,
estimator context) silently trusts a demand-tracking number as a capacity
number.

## Options (none chosen)

- **(b) Engine-side truth (recommended):** ask the Strata engine to state
  its configured pool maximum on `/health` or `/metrics` (e.g.
  `pool_max` alongside `max_context`). PAIR keeps its invariant — publish
  what the engine states — and the ceiling stops wobbling. Costs a Strata
  change; until it lands, readers could carry `pool_max` as nil-safe.
- **(a) Reader-side held max:** engine-manager keeps a slowly-decaying
  per-instance observed-max of `len(slots)` and states that as
  `SlotsTotal`, with live `len(slots)` for usage. Cons: invents a figure
  the engine never stated (presses on absent≠stated discipline); decay
  rate is a new tuning knob; wrong forever after a genuine shrink (RAM
  pressure eviction).
- **(c) Ranking-side distrust:** treat Strata's stated total as advisory;
  rank elastic engines on fitted rate + busy facts + `is_processing`
  counts only. Cons: forks ranking semantics per engine, weakens the
  single honest number `/v1/capacity` is for.
- **(d) Accept elasticity** as honest self-description and let admission
  control absorb it. Cons: the fleet evidence *is* the counterexample —
  users will (rightly) read `slotsFree: 0` as a lie.

Recommended shape: pursue **(b)** with **(a)** as the interim fallback only
if the Strata change is slow — and only if (a) is stated with an explicit
provenance distinct from `engine-stated` (the honesty bar: never let a
PAIR-inferred ceiling wear the engine's signature).

## Also in scope while this line is open

- `contextPerSlot` reads `slots[0].n_ctx`: with an elastic list, index 0's
  existence is now a runtime condition worth re-confirming.
- The "evicted vs pool-unmaterialized vs partially-materialized" state
  table needs a fourth row; the design doc's state table and the strata
  reader's tests (null-queue, slots-half failure, garbage-health gaps —
  ledger F-5) should be extended together.
- If held-max (a) lands, `EqualConfig`'s config-vs-counter split must be
  re-checked: a decayed ceiling must not thrash republish.

## Reproduction (read-only)

1. Hub door: `curl -s localhost:<facade>/v1/capacity` — compare a busy
   node's `slotsTotal` with an idle one running the same engine.
2. Idle Strata instance: watch `/slots` entry count over minutes while
   idle, then drive one request and watch it grow.
3. Cross-check against the Strata app's configured pool on the same host.

Raw evidence (broker log excerpts, capacity docs, manifest, and the
arcturus adopted-instance trace) is preserved in the routing branch's SDD
ledger: `.superpowers/sdd/2026-12-27-pair-routing-stage3-block2a-estimator/progress.md`
entry **R2A-30** (local to that session).
