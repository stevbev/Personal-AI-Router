<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Strata instance key for manifest HTTP actions — design

## Intent and why

A GUI-launched Strata serves its HTTP front behind an auto-generated
instance key. `2026-12-29-strata-config-key-design.md` taught the capacity
reader to resolve that key from the GUI's own config file when `/slots`
refuses with 401. Live proof on the fleet surfaced the sibling case: the
manifest's `loaded_models` HTTP action (`GET /v1/models`) answers the same
401 every sweep. The engine:models inventory does **not** go dark —
the generic inventory path (`models.go`, where Strata's rows are built) already
falls back to `loadedModelsFromStateFiles` whenever the action fails (Strata's
own record of what its instance serves) and has been stating the GUI-keyed
model all along. So this is defense in depth, not a live
outage: make the primary HTTP action path carry the key, and demote the
state-file fallback to a true last resort.

## Goals

- Strata manifest HTTP actions ride the same resolver as the capacity
  reads: on a 401, resolve once, retry once with the key.
- The state-file fallback stays untouched as the safety net: an
  unresolvable key, or a retry that still refuses, behaves exactly as
  today (action error → existing fallback).
- The authenticated attempt never follows a redirect: a bearer must not
  travel to another engine.

## Non-goals

- Any other engine's auth (Ollama/vLLM/llama.cpp keys) — no engine but
  Strata gates loopback control surfaces with a per-instance file key.
- Generalizing auth into every engine-manager HTTP path — no second need
  exists; the whitelist stays per-engine as with capacity.
- Changing what the fallback provides or when it fires (it fires on any
  action failure — the byte-identical error text protects consumers and log
  continuity, not the fallback's trigger).
- The state-file fallback's documented assumption (one model, no alias)
  gets no new dependence either way; this change only makes the
  ground-truth path more often the one that answers.

## Anti-goals

- The key appearing in any log, error, or shipped payload.
- Any behavior change for non-Strata engines, for keyless Strata
  instances, or on the error text the fallback branch consumes.

## Constraints

- Reuse the whole existing mechanism: `strataKeyForPort` (argv config leg
  + port-joined scan fallback + test seam), the 401-only trigger,
  loopback-only, never cached across reads/sweeps.
- The existing action error text `action %q: engine returned HTTP %d: %s`
  (which embeds the engine's own response body — never our headers) stays
  byte-identical; consumers of action failures see no change.
- The action path, unlike `fetchEngine`, follows redirects with the shared
  client today. The keyless attempt must keep exactly that behavior
  (unchanged for all non-Strata engines); only the authenticated retry
  refuses redirects (`ErrUseLastResponse`), so adding the key cannot add
  a leak that the un-keyed world did not already contain.

## Approaches considered

- **A. Ship nothing.** The fallback works live; the 401 Debug line is
  truthful. Chosen against: one faith point (Strata's file record format
  and location) keeps the advertised set; the primary surface that knows
  the truth (the engine itself) stays unreachable for keyed instances.
- **B. Retry Strata's HTTP actions with the resolved key** *(chosen)*.
  Small, symmetric with the capacity design, reuses Task 1–2 machinery
  untouched. Cost: the action dispatch grows one engine-gated branch.
- **C. Generalize auth across all engine→HTTP paths.** A refactor ahead
  of need; only Strata has keys. Chosen against for now.

## The how

Single hook site: `dispatchAction` (actions.go), around its one
build→`client.Do`→read stretch, which already holds `engine`, `action`,
`port`, and the method/body/params shape.

1. Factor the stretch into a closure taking the bearer (so the retry
   rebuilds the request, including a fresh body reader for
   body-param actions). The keyless first attempt runs today's exact code
   path.
2. If `engine == "strata"` and the response is 401: resolve via
   `e.strataKeyForPort(ctx, port)`. No key → return today's error
   unchanged. Key → retry once with `Authorization: Bearer <key>` and
   `CheckRedirect: ErrUseLastResponse`.
3. A retry's non-2xx produces today's error shape from the retry's
   response; the retry's success is returned as if the first attempt had
   answered.
4. Debug on success only: `strata action read with instance-config key`
   with engine and action — operational metadata only, never the key.
   The resolver's existing `key-source` Debug rides along.
5. Resolution happens at most once per action call (per attempt there is
   at most one 401 → at most one resolve → at most one retry).

## What's left to the plan

- Test harness for actions (actions_test.go's executor/action fixtures),
  reusing `capacityTransportGuarded` for the gate simulation and the
  existing seam for lookup counting.
- Pinned cases: authenticated retry states the action; keyless Strata
  pays zero lookups and zero Authorization headers; non-Strata 401 pays
  zero lookups; retry-still-401 yields the identical error (fallback
  contract); authenticated attempt does not follow a redirect (target
  never requested); the key appears in no error string and no Debug
  record.
- spec.md: extend the Strata key-policy paragraph from "capacity reads"
  to "capacity reads and manifest HTTP actions".
