<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stages 3–4 — capacity coverage, cluster availability, and placement extras

Design for the third and fourth stages of the routing-capacity work (spec
2026-12-13, addendum 2026-12-19 §§3/6.4–6.8/6.12, rulings R-A…R-D4). The
requester ruled (2026-12-26) that stage 4 ships here too, so this design
covers both stages' seeds; the addendum's two open stage-4 proposals resolve
as proposed — build the VRAM cold-load gate, skip queue-position preemption.
Everything ships on `feat/routing-capacity-truth` inside the held pull
request: all features land in that branch, which then soaks on the owner's
live cluster for weeks before opening (the user's decision, 2026-12-25) —
soak begins only once every part below has landed. Checkpoint 1 is complete
and green (`plans/2026-12-15-stage1-cluster-baseline.md`, Stage 2 section).

## Intent and why

Two linked ends. First, a client that wants to open several sessions should
be able to ask the cluster, honestly, how many slots a model has free, so it
stops manufacturing congestion; today's surfaces cannot answer that (the
federated `/v1/models` dedupes to one row per model id and carries no slot
facts — proven live). Second, the stage-1-through-4 design decisions must
*demonstrate* improved cluster utilization in weeks of real use: the cluster
accurately informs slot availability (accepting the broadcast gap), clients
safely request up to cluster capacity, and routing prefers the best owner by
(throughput, free slots) — never a busy slow owner over a fast idle one. That
last sentence is also the soak's failure definition.

## Goals

1. Every **upstream** engine (llama.cpp, Ollama, LM Studio, vLLM) contributes
   capacity rows whose facts are engine-stated, operator-declared, or
   explicitly unknown — never silently absent, never inferred without a
   falsifier. Each reader is validated **live** on the owner's cluster (all
   four engines already run on arcturus), not by unit tests alone.
2. The §6.12 availability endpoint: per-engine, loopback-only, answering
   models × owning nodes × free slots × context with unknown markers, sample
   age, provenance class, and frame-cap pagination.
3. Estimate-aware placement: the shipped predicted-seconds comparator gains
   real estimates via the full addendum estimator subsystem (§6.6
   observation flow, `include_usage` injection, EMA buckets + contention
   fit, C1–C4, §6.7 — scope ruled full, 2026-12-26), so fast owners beat
   slow owners at equal slot count and the R43 exploration discount keeps a
   cold-but-capable owner reachable.
4. Soak instrumentation that survives desktop log rotation (~80 min at
   verbose): a recorder that periodically captures routing-baseline tables,
   capacity snapshots, and the availability payload, plus the weekly metrics
   below.
5. Operator surfaces before PR ship: an editable Ollama parallel launch field
   in PAIR's engine settings (the operator-declared rung), and the read-only
   availability token (Settings → Service, shown once, rotate/revoke).
6. Placement extras (stage-4 seeds): the context gate goes soft→hard on a
   token estimate; the VRAM cold-load gate ranks `downloaded && !loaded`
   owners against known-remaining memory; federated `/v1/models` rows carry
   slot/context fields; and session affinity routes repeat turns back to the
   owner holding the prompt cache.

## Non-goals

- Cross-engine merged catalog (R-C: per-engine scope only).
- Custom engines in capacity scope — **ruled out by the user (2026-12-25)**:
  a custom endpoint may be a frontier provider; there is no reliable way to
  measure its capacity. Custom keeps today's behavior (name inventory, no
  capacity rows, forever-unknown) unchanged.
- The Strata engine's capacity surface: the routing branch will later run on
  top of the Strata branch for the soak's second phase; that layering is
  planned after the four upstream engines are complete.
- PAIR-managed queue, reservations, or admission control (reopen conditions
  only, per §6.9.1). The endpoint is advisory: two clients reading "1 free"
  may both launch; the 429/`Retry-After` path stays the enforcement layer.
- Queue-position preemption (stage-4 [OPEN]): skipped as the proposal had
  it — no referent exists until §6.9.1's reopen conditions (adopted with
  the stage-4-in ruling, 2026-12-26).
- CLI-based engine reads (`lms ps`, `ollama ps` exec): HTTP + supervised-child
  observation only (Task 9's kill-safe rule).

## Constraints (inherited, binding)

- Absent ≠ zero, everywhere. A stale/undeclared/unreadable number is unknown,
  and unknown never constrains routing and never counts toward saturation or
  toward a free-slot total — and never excludes a candidate from a gate.
- No capacity inference without a falsifier (R41-class).
- Reads must never wake or perturb engines (sweeps already honor this; the
  endpoint must not fan out on demand either).
- One canonical path; no legacy fallbacks. Contract changes move Go service,
  broker relay, consumers, desktop bridge, tests, and docs together, then
  `service-contracts:check`.
- No per-value provenance metadata on the wire beyond the single typed
  source tag Ollama rows need (Part 1): every other slot number's class is
  derivable from (engine, field, source-presence rules); the endpoint
  labels classes by rule.
- Resolution 4.1 holds: `observedPeak` stays advisory, proxy-local, never a
  ceiling, and gets no proxy→broker→scheduler path.
- The release-intent block and bump table are rewritten at ship time to
  describe the FINAL shipped behavior (stages 1+2+3+4).

## Approaches considered

- **A + ladder (chosen).** Each engine contributes a fact ladder; the
  availability endpoint publishes `free = (stated ?? declared ?? unknown) −
  in-use − this proxy's optimistic reservations`, honestly typed. Covers
  loaded models with engine truth and unloaded models with declared/derived
  facts; every number auditable.
- **B: engine-truth-only.** Slots only when the engine itself states them.
  Rejected: Ollama unloaded and vLLM ceilings (our own launch args) would be
  permanently unknown, which defeats the client-throttling purpose on the
  user's actual fleet.
- **C: version-default tables.** Rejected as blanket inference; the narrow,
  falsifiable derivation below is what replaces it.
- (A three-tier custom-engine capacity contract was proposed and **rejected
  by the user** — see non-goals.)

## Part 1 — per-engine capacity coverage

Current truth (branch `e2097b8e`): llama.cpp reader shipped and live-proven
(both checkpoint-1 owners). The vLLM reader shipped (Task 9) with unit
coverage only — this stage makes it live-proven. The LM Studio reader shipped
*narrower than Task 9's intent*: it publishes names and residency only
(`{key, loaded_instances}`) with every capacity field deliberately nil,
because the repo's *recorded* shape of `GET /api/v1/models` stated no
parallel, context, or queue. A live capture of the real build on arcturus
(2026-12-25) shows the recording was thinner than reality: rows carry
`max_context_length`, and `loaded_instances[]` states `engine`
(`"mlx-llm"`), `config.context_length` (8192 observed) and
`config.parallel` (4 observed, on the running MLX model). The real build
states **no queue field anywhere** — Task 9's `queued` intent was off; LM
Studio queue stays unknown honestly. This stage fleshes the decode out to
the live-captured shape and proves it against the real engine. Ollama gets a
new reader, `enginestate_ollama.go`, designed against live probes of Ollama
0.40.25 (matrix in `sdd/.../progress.md`, 2026-12-24/25 sections):

| engine | slots | queue | context | notes |
| --- | --- | --- | --- | --- |
| llama.cpp | stated (engine + remembered `--parallel`) | stated | stated | shipped |
| vLLM | declared at our launch (`--max-num-seqs`) | stated (`vllm:num_requests_running/waiting`) | declared (`--max-model-len`) | shipped; live-validate |
| LM Studio | stated (`loaded_instances[].config.parallel`, live-captured) | unknown (real build states no queue field) | stated (`config.context_length` per loaded instance; `max_context_length` static) | shipped reader names rows only; this stage fleshes out the decode and live-validates on the MLX model |
| Ollama | ladder below | unknown (no surface) | stated (`/api/tags`, `/api/ps`) | new |

The Ollama ladder, strongest first:

1. **Engine-stated, loaded:** the runner child of the supervised
   `ollama serve` process carries its effective slots in argv (`-np N`,
   observed live; binary `Ollama.app/Contents/Resources/llama-server`). Parse
   only children of the supervised PID; same uid; decode defensively — flag
   absent ⇒ unknown. Also cross-checks `-c` against `/api/ps`
   `context_length`.
2. **Operator-declared:** recorded launch env `OLLAMA_NUM_PARALLEL` (typed as
   declared-config; needs the Part-4 settings field to be usable).
3. **Derived, falsifiable:** default 1 per the vendor FAQ, gated on the
   engine-stated `runner == "llamacpp"` from `/api/ps`, applicable to
   unloaded models only; `observedPeak >= 2` demotes it — the falsifier
   lives in the proxy's endpoint projection (see the provenance note below).
   Unknown runners (incl. MLX) ⇒ unknown.
4. Forward-compatibility: if a future build states `parallel` in `/api/ps`,
   that stated fact wins over rungs 2–3 automatically.

Wire shape: existing `noderec.EngineCapacity`/`ModelEntry` fields carry the
values. Provenance is derivable for llama.cpp, vLLM, and LM Studio (engine
kind + which field is set decides the class), but Ollama's rungs 1–3 all
land in the same integer, so an untagged row cannot be labeled honestly at
the endpoint. The engine manager therefore tags Ollama slot facts with a
small typed source (`runner-argv` / `launch-env` / `derived-default`); the
endpoint maps tag to provenance class. That is a capacity-row contract
change: Go service, broker relay, consumers, desktop bridge, tests, and docs
move together, per the standing rule.

The derived rung's falsifier (`observedPeak >= 2` ⇒ report unknown) lives in
the proxy's endpoint projection — observedPeak is proxy-local by resolution
4.1 and gets no scheduler path, so the demotion applies to the published
answer, per proxy, and resets with `observedPeak`'s restart behavior. The
scheduler keeps consuming a `derived-default` row as the conservative floor
it is: the vendor default can only under-promise (operator overrides go up,
VRAM reduction shows as lower peaks, not higher), so a wrong rung-3 number
errs toward under-use, never over-commit. [MY CALL]

Coverage verification pass (not Checkpoint 2 — that name belongs to the
addendum's throughput gate, defined in Part 5): all four engines already run
on arcturus — llama.cpp (`:8081` router), Ollama (`:11435`, PAIR-managed),
LM Studio (PAIR-installed; serving an MLX model on Metal), vLLM (`:8001`,
`--max-num-seqs 32 --max-model-len 65536`). First step confirms all four are
registered in the SAME PAIR instance under test (the vLLM launch lives under
`~/.nvpair` — standalone-broker lineage — while the desktop branch instance
uses its own library; reconcile before measuring). Then: per-engine rows
visible in discovery, `routing/diagnostics` capacity parity, one burst per
engine with the owner at ceiling proving the known-ceiling 429 path fires
for vLLM/Ollama/LM Studio owners too (the queue-based `Retry-After` on real
queue depths, and vLLM's stated waiting-count feeding it).

## Part 2 — the availability endpoint (§6.12)

Proxy HTTP surface, per engine, loopback-only (the proxy already refuses
non-loopback plaintext with a typed error — same door). Shape (names are the
builder's to tune):

```
GET /v1/capacity[?engine=llamacpp][&model=...][&cursor=...]
→ { "engine":"llamacpp", "observedAt":"...", "nextCursor":null,
    "models":[{
      "model":"mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M",
      "cluster":{"freeSlotsAtLeast":2,"unknownOwners":1,"owners":2},
      "nodes":[{
        "nodeId":"...","nodeName":"arcturus",
        "slotsFree":2,"slotsTotal":4,"queueLength":0,
        "slotsProvenance":"engine-stated",
        "contextPerSlot":32768,
        "sampleAgeMs":4200,"stale":false
      }]}]}
```

Rules: `freeSlotsAtLeast` sums known owners only and is paired with
`unknownOwners` so absence never reads as zero; per-node `sampleAgeMs` makes
the broadcast gap visible; `slotsProvenance` labels the ladder rung
(derivable from engine kind for llama.cpp/vLLM/LM Studio; from the typed
source tag for Ollama); pagination frame-caps per the addendum. The answer
is computed from the proxy's live view — sampled records minus its own
optimistic reservations — so it is fresher than the poll; multi-proxy
clusters undercount congestion per proxy (documented, same asymmetry stage 2
accepted). The endpoint must never fan out to engines: pure projection of
state the proxy already holds. Soak ships loopback-only WITHOUT the token;
Part 4 lands the token before the PR opens. [MY CALL]

The addendum seeds §6.12 under stage 4; this PR carries it in Part 2 because
the endpoint's slot column *is* the Part-1 readers' output shape — designing
them apart would design them twice.

## Part 3 — estimate-aware placement

In scope by the soak's failure definition (busy-slow over fast-idle must
stop). The addendum's binding stage-3 seed is the estimator subsystem, and
this design adopts it as written rather than sketching a rival estimator:

- **§6.6 observation flow proxy→broker→scheduler**, with the spec's
  exclusions list (`observedPeak` stays out — resolution 4.1). This is new
  wire surface: a proxy→broker→scheduler notification, its broker relay,
  and a scheduler consumer. It is distinct from the resolution-4.3
  directory channel, which is the scanner→consumers feed; stage 3's job on
  *that* channel is carrying the new Class-B facts (§6.4) that C1–C4 need
  to travel cross-node: `enabled`/`awaiting_model`/`serving_model`, plus
  KV-cache usage. [MY CALL: "no new channel" is honored at the transport —
  the notification reuses the existing broker stdio link.]
- **Streaming `include_usage` injection with the strip-back rule.** The
  proxy parses no token usage today (verified 2026-12-25); injection is how
  every streaming response grows a usage tail for the estimator. The addendum
  makes the interop test against a real streaming client a hard requirement.
- **EMA buckets + contention fit + published `samples`** feeding the shipped
  predicted-seconds comparator — spec §6.5's model (rate normalized by
  concurrency), not a raw blended TPS average: a busy node's degraded
  average is a symptom, and the fit is what predicts how an arrival fares at
  a *given* concurrency on a *given* owner.
- **§6.5 predicted-seconds ranking replaces `pending + gpuPressure`** (one
  function, two scopes; the node-wide path keeps model terms absent);
  unknown-never-wins; the shipped R43 exploration discount stays the
  reachability valve for unmeasured owners.
- **C1–C4 load-term rules**, including the strict
  `ON-but-serving-elsewhere` penalty — its input fields travel on the
  Class-B carriage above.
- **§6.7 external-load detection** (`in_flight_engine − in_flight_pair`,
  TTFB divergence in aggregate only).
- **F2** (per-key frame/estimate maps) gets its eviction pass here, with the
  idle-TTL discipline `observedPeak` already uses.
- **Spike first** (spec-mandated before stage 3, throwaway, labeled): does
  closing the connection cancel generation — now measurable on arcturus for
  all four engines; recorded unknown where it cannot be.

**Scope ruled (requester, 2026-12-26): the full subsystem as seeded** — the
slimmer amended estimator was rejected. Phasing inside the part: the
observation flow and `include_usage` injection land first so early soak
already has estimate-aware placement; the contention fit, C1–C4, and §6.7
follow. The invariance constraint holds throughout: a fast-idle owner must
beat a busy-slow owner, and a known ceiling must never be blackholed by an
estimate timeout.

## Part 4 — operator surfaces

- Desktop engine settings: editable Ollama parallel launch field
  (`OLLAMA_NUM_PARALLEL`) — the operator-declared rung of the ladder. The
  manifest-driven `editable_launch` system already ships (all four manifests
  declare controls; `launch.go` validates the editable policy before launch;
  the desktop renders and edits the launch text). This is one declared
  control in `ollama.json` plus validation/round-trip/restart tests — and
  once declared, the value rides the supervised process env that rung 2
  reads.
- Availability token: per-user read-only bearer for the endpoint —
  add/gate/rotate/revoke in the proxy, shown once in Settings → Service.
  New infrastructure: the proxy today has no bearer auth (mTLS ingress only).

## Part 5 — soak instrumentation and metrics

A recorder (repo script + launchd/cron doc) on the hub, e.g. hourly:
`routing-baseline` deltas since last run, `routing/diagnostics` snapshots,
and `GET /v1/capacity` captures (which also proves the endpoint keeps
honest), appended to a long-lived NDJSON store outside the rotating desktop
log. Weekly report metrics:

- (a) dispatch distribution across owners per multi-owner model vs the
  stage-1 1:3 baseline — busy-slow-over-fast-idle regressions visible;
- (b) congestion: 429 rate, `Retry-After` adherence (client retries →
  success?), engine-queue wait tails;
- (c) knowledge coverage: fraction of model-time where every owner states a
  known ceiling — the readers' own scoreboard;
- (d) stability invariants: 502s and scheduler demotions must stay zero.

**Checkpoint 2 keeps its addendum definition** as the gate between the
estimator work and the soak: per-node aggregate throughput vs solo rate,
estimate-error distribution, and fraction of decisions with unknown
estimates, run against the multi-engine cluster (the R-D stand-up is largely
satisfied by arcturus's four engines, pending the same-instance
reconciliation; the coverage verification pass is a planned task ahead of
it). Failure at checkpoint 2 stops the next stage, per the addendum.

Soak success/failure = the user's definition quoted in Intent. The mixed
fleet (peers on the old build) is a feature of the soak: live interop under
weeks of real traffic. Strata-layered soak (routing branch over the strata
branch) is planned after Part 1 completes, per the user.

## Part 6 — placement extras (stage-4 seeds)

Lands after Part 3's estimates exist (the gates rank against them) and
before the soak begins, so the soak exercises final behavior.

- **§6.10 context gate, soft→hard.** A request carries a cheap local token
  estimate; owners whose *stated* context cannot fit it are excluded from
  ranking. Absent context is unknown and never excludes — absent ≠ zero
  applies to gates exactly as it applies to routing. llama.cpp `/tokenize`
  may sharpen the estimate where it already helps; PAIR never takes a
  tokenizer dependency.
- **VRAM cold-load gate (addendum [OPEN]; proposal adopted: build).** Ranks
  `downloaded && !loaded` owners against `total − used_known` with the
  known-ness flag: a cold load is only predicted serviceable when the
  model's footprint fits the memory the node can *state* it has free;
  unknown memory never blocks. Stage 1's measured cold rows (≈35 s
  first-generation on sm_75) make the gate actionable.
- **Federated `/v1/models` enrichment.** Rows gain slot/context fields, and
  the enriched `owned_by:"pair"` entries carry them. The enrichment must
  preserve the dedupe rule the federated catalog was closed on (one row per
  model id, by design): the fields describe the cluster aggregate the
  endpoint also reports (`at least` + unknown counts), never a per-row
  owner breakdown.
- **§6.8 session affinity.** Sticky turns keyed by `prompt_cache_key`, then
  `x-session-id`, then a bounded first-N-bytes hash; the spec's
  proxy-front-rotation rule applies; effectiveness is evidenced via
  `prompt_eval_cached_count`/`n_prompt_tokens_cache`. Affinity is a ranking
  preference inside predicted-seconds, never a reservation: an owner whose
  slots are *known* full is not held open for its session.

## Verification

Unit: per-reader decode pins (fake engine; never-zero rules; argv parse
hostility — flag absent ⇒ unknown), LM Studio decode pinned to the
live-captured shape with per-row hostility, derived-rung falsifier tests
(proxy projection), endpoint projection tests (unknown never summed,
provenance rules, pagination), observation-flow exclusion tests, context-gate
exclusion tests (unknown context never excludes), VRAM-gate known-ness tests
(unknown memory never blocks), affinity preference tests (never holds a
known-full owner for a session).
Cross-process: endpoint contract via `services/tests`; the streaming interop
test for `include_usage` injection and strip-back against a real streaming
client (addendum-mandated, hard requirement); `/v1/models` enrichment pins
(dedupe preserved; fields absent, never zero, for unknown); mixed-version
interop unchanged (old peers keep name-only records).
Desktop: bridge + settings surfaces, `typecheck`, `dead-code:check`,
`service-contracts:check` for the capacity-row tag and any RPC surface that
moves. Live: coverage verification pass per Part 1, then Checkpoint 2 per
Part 5. Ship-time: release-intent recomputed across the whole branch;
`services/versions.json`/`CHANGELOG.md` remain automation-owned.

## Left to the plan

Endpoint path/query names; token storage location + rotation UX details; the
§6.6 observation notification's message shape and its privacy story (the
keying tuple plus numbers only — no prompt, model content, or identifiers;
pin in the spec); predicted-seconds estimator specifics (window, floor,
exploration discount form); the recorder's schedule and retention; LM
Studio/vLLM live-validation bursts mirrored per engine; when the `~/.nvpair`
vs desktop-instance reconciliation happens (first step of the coverage
verification pass); stage-4 specifics — the affinity hash's bound, the
context gate's token-estimate form, the VRAM cold-cost source (measured cold
rows vs model download size), and the federated `/v1/models` field names.
