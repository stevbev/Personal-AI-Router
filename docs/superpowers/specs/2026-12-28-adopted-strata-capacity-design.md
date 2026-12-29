<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Adopted-engine capacity + the Strata capacity reader — design

Date: 2026-12-28 · Status: awaiting approval · Branch home: `stevbev-omnibus`
(cherry-pickable commits; input branches frozen)

## Intent and why

Every Strata node in the fleet reports `slotsProvenance: "unknown"` on
`GET /v1/capacity` — both front doors — even when the model is loaded and
its slot pool is visible on the node itself. Two code facts cause it: the
engine-manager capacity sweep has no Strata reader (the sweep publishes a
fresh-timestamped *empty* sample), and the proxy's provenance classifier has
no `strata` case (its `default:` branch answers unknown regardless). The
operator wants honest fleet-wide availability, has already opened the node
APIs (`--no-api-key` on the Linux workers), and has ruled that **all
engines, adopted or PAIR-launched, get the capacity read** — adoption is no
longer a reason to withhold interrogation of an HTTP surface that answers.

## Goals

- A PAIR-visible Strata engine states its capacity: pool size, busy slots,
  queue depth, per-slot context, loaded/cold model — all *engine-stated*.
- The `adopted` gate in the capacity sweep is gone for every engine; what
  an engine reports is decided by what its reader can read.
- `/v1/capacity` (facade and cluster) shows real `freeSlotsAtLeast` for
  Strata nodes that answer; nodes that refuse stay honestly `unknown`.

## Non-goals

- No capacity figures for key-gated engines by using credentials PAIR
  found in the engine's state files. Refusal means unknown, full stop.
- No static "ceiling" sourced from launch argv for Strata — the engine
  itself states its pool when it has one (unlike llama.cpp, where the pool
  is only in argv).
- No changes to hardware telemetry, routing rules, or the wire types — the
  existing record fields carry every fact this design needs.

## Anti-goals

- A loaded, idle, able-to-serve engine ever looking *at capacity* to the
  router because a momentarily empty slot list was read as "pool of 0".
- A never-loaded (evicted) engine looking *free*.
- Directory republish churn from live figures leaking into
  `EqualConfig`-compared fields.

## Constraints

- Loopback HTTP from the node-local engine-manager only, three small GETs
  per Strata engine per sweep; no LAN probing, no credential handling.
- Absent is never zero (R rules standing): withheld counters must keep
  provenance honest downstream.
- `SlotsShare`/`ContextPerSlot`/`ServingModel` are `EqualConfig`-compared
  config facts: live-only quantities must not be written into fields whose
  churn republishes the directory. (`SlotsShare`'s comment names this trap
  explicitly.)

## Approaches considered

1. **Reader in engine-manager beside the four existing readers** (chosen).
   `readStrataCapacity` answers into the existing record; the sweep's
   `adopted` gate and its two `default:` rationales are rewritten; the
   proxy classifier gains a `strata` case. Trades: touches two binaries —
   engine-manager and proxy — so both carry release-intent bumps upstream.
2. *Generic engine-agnostic `/slots` probe configured per profile*: rejected
   — the other four engines' figures come from argv/env/derived math, not
   endpoints; a mechanism for one consumer is speculative generality.
3. *Strata-only gate exemption (keep `adopted` for the other four)*:
   rejected by the partner's ruling — one rule ("read what answers"), no
   engine-name special case inside an engine-agnostic gate.

## Design decisions (as decided)

**Engine semantics read per sweep** (`/health` + `/slots` + `/metrics`):

| Engine state | Published record |
|---|---|
| `/health` unreachable, 401, or garbage | today's empty sample: all counters nil, `Models: nil`, fresh timestamp — indistinguishable from "no reader", which is the honest read-failure state |
| `loaded: false` | inventory: one row, `Name` + `ServingModel` from `/health.model`, `Loaded: false`; no slot counters; `queueLength` from `/metrics.live.queued` |
| `loaded: true`, `/slots` non-empty | `SlotsTotal = len(/slots)`, `SlotsInUse = count(is_processing)`, row `InFlightEngine` = busy count (live), row `ContextPerSlot` = `n_ctx` (allocation, stable while loaded), inventory row `Loaded: true`, queue as above |
| `loaded: true`, `/slots` empty | as above minus the pool: no `SlotsTotal`/`SlotsInUse`/`InFlightEngine` — a loaded engine never poses "pool of 0"; the pool appears when the engine itself states it |

Why `/metrics.live.queued` rather than `/status.queued`: observed `/status`
serves stale `phase`/token fields after unload, while `/metrics.live` is
freshly stamped and showed `state: "unloaded"` correctly — the live block is
the one that proves it lives.

**Field placement.** `len(/slots)` is elastic (0 unloaded, N loaded): it
goes only into engine-level live counters (`SlotsTotal`/`SlotsInUse`), never
row `SlotsShare`, so load/evict transitions churn exactly as much as the
`Loaded` flip already does and no more. Per-slot `n_ctx` is stable while
loaded, so `ContextPerSlot` is safe as a config fact.

**Provenance class: `engine-stated`.** The figures are the runtime
reporting what it itself enforces and measures — LM Studio's R64 precedent.
Implemented as a `strata` case in `capacityProvenance`
(`services/nvpair-proxy/capacityhttp.go`), no new `SlotsSource` tag (rows
without slot figures carry no tag; the pool gate, not the tag, decides
free-slot math, as for LM Studio).

**Gate removal.** `readEngineCapacity` loses the `adopted` parameter;
`enginestate.go`'s "never PAIR's to interrogate" comment and the two
comments that name adopted engines as never-read (`:88` AwaitingModel,
`:251` Models-nil) are rewritten to the new rule. The `default:` switch
branch shrinks to genuinely reader-less engines and keeps the honest empty
sample. Comment on `noderec`'s `Downloaded` mentions adopted readers saying
nothing — Strata does not state download facts, so its rows leave
`Downloaded: nil` and that sentence stays true.

**Left to the builder.** Exact test-fixture shapes (each state above gets a
named test through an httptest mock); reader timeout budget consistent with
the existing four readers; slog metadata (engine, port, loaded, pool size —
never response bodies, per repo logging rule); no `/slots` response is ever
logged.

## Verification path

Unit: reader tests per state; classifier case test; sweep test proving
adopted instances now reach their readers (the flag's removal is itself the
test subject at the call site). Integration: the capacity/facade suites
already accept seeded records — add a strata record with counters to prove
`freeSlotsAtLeast` lands on both front doors. Live: redeploy the hub, then
`9999/v1/capacity` must show `freeSlotsAtLeast: 1` (or N) for the amd
workers with `slotsProvenance: engine-stated`, while canopus and this Mac's
adopted instance keep their honest unknown rows until opened.
