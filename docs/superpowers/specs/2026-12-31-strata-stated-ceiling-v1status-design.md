<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Design: state a Strata slot ceiling from `/v1/status.concurrency.serving`

Date: 2026-12-31. Resolves the open question
`2026-12-30-strata-elastic-pool-ceiling-design-question.md` (ledger R2A-30).
Size: small change.

Status: approved 2026-12-31, upstream settled. Niko1221/Strata#12718 was
closed as answered — `/v1/status` already states the ceiling and its
`concurrency` object is treated here as a **stable contract for third-party
routers** (operator decision, so no version-gating beyond the absent-field
fallback). The `/health`-side experiment (branch
`stevbev/Strata:health-batch-slots`) stays withdrawn and unmerged.

## Intent and why

Strata's `/slots` materializes with demand, so `len(slots)` tracks what runs,
not what could run. PAIR publishes it as `slotsTotal`, so an idle elastic
instance states a low ceiling, shows `slotsFree: 0` during bursts, and routing
self-reinforces away from it (the documented `qwen3.8-flash-next` case). Upstream
(Niko1221/Strata#12718) confirmed the engine already states its effective
ceiling: `GET /v1/status` → `concurrency: {serving, requested}` with
`serving = max(1, engine.batch)` — the fitted `INFO batch_slots` through the
#10851 normalization — present even while `loaded: false`. Verified on all
three OSes with PAIR's own bearer path: Linux (keyless terminal launch),
macOS (arcturus GUI instance), Windows (GUI instance, `serving=1 requested=1`).

## Goals

- `slotsTotal` from the engine's stated ceiling when the engine states one.
- State `slotsTotal`/`slotsFree` for a **loaded instance whose pool is
  dematerialized** (today's withhold row) — the idle-node case the question
  was about.
- No new provenance vocabulary: the number is the engine's, so
  `slotsProvenance` stays `engine-stated`.

## Non-goals

- Using `requested` in routing (config-vs-fitted drift is loggable, not
  routeable).
- Held observed-max (option (a)) and per-engine ranking distrust (c): both
  retired by the upstream answer.
- Any gateway-port reads: `/v1/status` lives on the keyed engine port only;
  the app-host gateway answers `No route`.

## Anti-goals

- A PAIR-inferred number wearing the engine's signature.
- A `slotsFree` below live reality (a solo-path request runs outside `/slots`).
- Behavior change for engines without the field (older builds): absent field ⇒
  exactly today's `len(slots)` logic.

## Constraints

- Read on the engine port with the same `bearer` resolution the `/slots` read
  already performs (keyless first; on 401 resolve the instance key once per
  sweep and retry). Never log the key.
- No wire change: `SlotsTotal`/`SlotsFree`/`QueueLength` already carry this;
  `capacityhttp.go` and `npm run service-contracts` stay untouched.
- One canonical path: the old len-based ceiling stays only as the
  documented absent-field fallback.

## Approaches

1. **`/v1/status` ceiling (chosen)** — reads an engine-stated number on a
   surface already in the reader's auth pattern; zero upstream change needed.
2. *Keyless `/health` field (our withdrawn PR)* — needed an upstream release;
   #12718 made it redundant. Branch `stevbev/Strata:health-batch-slots`
   stays unmerged.
3. *Held max / ranking fork* — rejected in the question doc; reconfirmed.

## Design

In `enginestate_strata.go`:

- New `strataStatusDoc`: `loaded bool`, `activity.in_flight int`,
  `concurrency.serving *int`, `concurrency.requested *int`, `context.native int`
  (pointer ceilings: absent ≠ 0).
- After the `/slots` read (so `bearer` is settled), `readEngineStateAuth(port,
  "/v1/status", bearer, &status)`; any failure (including 401 on keyed engines
  whose key could not be resolved) leaves `serving` nil — behavior falls back,
  never fails the sample.
- Only consulted when `health.Loaded` — an unloaded instance keeps today's
  residency-only row even though Strata states concurrency while idle.
- Ceiling merge (loaded, field present):
  `slotsTotal = max(serving, len(slots))` — if the stated number is ever below
  the materialized pool the engine contradicts its own live state; the live
  pool wins and a Debug line records the contradiction.
  `slotsFree = max(0, slotsTotal − max(busySlots, in_flight))` — `in_flight`
  catches solo-path requests that never touch `/slots`.
- `contextPerSlot`: keep `slots[0].n_ctx`; when the pool is empty and the
  field is absent, fall back to `context.native` (engine-stated context).
- Empty/dematerialized pool with a stated ceiling now publishes counters
  instead of withholding: this is the new fourth row of the state table.

`spec.md`: extend the Strata state table with the fourth row and the
`serving` source; adjust the withhold row's wording to "no stated ceiling".
Tests (reader table, existing fake-engine style): stated==len pool; empty pool
+ stated ceiling (new publish); solo-path `in_flight` on a stated ceiling of 1
(busy despite empty `/slots`); absent field ⇒ today's bytes; `serving < len`;
keyed 401 reusing the resolved bearer; `loaded:false` unchanged.

## Left to the builder

Struct placement and Debug wording; whether `requested` earns a Debug field.

## Landing

Commit on `stevbev-omnibus` (cluster benefit at next build). Port with the
`strataKeyForPort` batch when the capacity-truth PR branch is cut; PR #231 is
unaffected (no shared files).
