<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# PAIR Routing: Capability, Capacity, and Admission

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

Status: draft for approval. Decisions attributed below: **[YOURS]** was decided by the
requester in conversation; **[MY CALL]** is a proposal the author made and a builder
should treat as changeable only with the requester; **[OPEN]** is left to the builder.

---

## 1. Intent and why

PAIR's routing today answers one question — "which node has the fewest jobs" — and the
consequence is visible in real clusters: requests pile onto the least capable node while
faster machines idle, and a capable node that is merely busy gets punished as though it
were broken.

The objective is to place each inference request on **the most capable node that is
actually available at the moment of decision**, in clusters that are heterogeneous by
hardware, by engine, and by model placement, without tailoring to any particular
cluster. **[YOURS]**

Three facts make this possible and were the basis for the design:

1. Engine-side concurrency limits are **structural** and can be read, not learned.
2. Engine speed is **not** predictable from hardware assumptions — a node that spills
   layers into system memory is bandwidth-bound and can report 100% utilization while
   delivering few tokens. Speed must be **learned from completed work**. **[YOURS]**
3. Learned speed is meaningless unless the observation is labelled with the concurrency
   under which it was taken. Averaging per-response TPS across concurrent requests
   understates a node by roughly its concurrency level, and routing then avoids the node
   exactly when it is most efficient. **[YOURS]**

A secondary intent: make the same facts available to clients, so an agent can ask "which
models exist in this cluster and how many slots does each have" before it fans out
subagents.

## 2. Goals

- Route to the most capable **available** node, where availability is a constraint and
  capability is a continuous estimate.
- Stop dispatching to a node the routing layer can see is at capacity for that model,
  when another owner has room.
- Learn per-(node, model) decode and prefill rates, normalized by concurrency, and use
  them to predict seconds rather than to count jobs.
- Prefer a node that already holds the model loaded, expressed as a time cost inside the
  same arithmetic rather than as a preference tier. **[YOURS]**
- Keep multi-turn and agent traffic on the node that holds its prefix cache.
- Gate or demote nodes that cannot serve the request's context size.
- Report, rather than assume, how much engine traffic bypasses PAIR.
- Give agents a machine-readable view of cluster models and free slots.

## 3. Non-goals

- **No pool-wide GPU memory, no splitting one request or one model across nodes.**
  Documented product non-goal (`docs/overview.mdx:158-169`).
- **No rerouting of work already accepted by an engine.** See §5 and stage 3 trigger.
- **No network-reachable endpoint.** Loopback-only ingress is permanent
  (`docs/getting-started.mdx:520-524`).
- **No TypeScript scheduler or load balancer** (`.cursor/rules/proxy-inference-routing.mdc:60-68`).
  The desktop renders; it does not decide.
- **No VRAM-based ranking.** See §6.10.

## 4. Anti-goals (what makes this a failure even if it works)

1. **Blackholing a node.** Any counter that can be incremented and lost must never be
   able to permanently exclude a node. Every existing load mechanism in PAIR has a
   documented failure in the opposite direction — a counter that cannot decrease makes a
   node look permanently idle and attracts everything (`shared/schedulerwire/schedulerwire.go:39-46`).
   A hard ceiling inverts that failure into an outage on the affected model.
2. **A self-confirming estimate.** Routing must not degrade a node's measured rate
   because routing gave it bad work, then avoid it for being slow.
3. **Turning a wait into a failure.** If a model has one owner and that owner is
   saturated, the request must wait as it does today, not receive a 502.
4. **Silent wrongness.** A wrong estimate must be visibly labelled as an estimate, with a
   sample count, and must never be able to make an unmeasured node look fast.
5. **Ranking thrash.** A policy that recomputes on every sample and reorders on every
   recompute will oscillate.

## 5. Inherited constraints (verified, with citations)

- **Routing is owned by the proxy per request.** `docs/architecture.mdx:330-332`: the
  proxy "does not produce a single winner. It produces an ordered failover list … then
  walks it." The scheduler is policy and holds no socket (`nvpair-job-scheduler/spec.md:22-26`).
- **The scheduler is model-blind and hardware-blind.** It receives a deliberately
  hardware-stripped node snapshot (`nvpair-ui-broker/broker.go:2503-2533`,
  `desktop`-only projection at `nvpair-ui-broker/discovery.go:408`) and decodes only
  `{id, hostUuid}` (`nvpair-job-scheduler/state.go:38-41`). Model eligibility is enforced
  only in the proxy (`proxy.go:2079-2087`).
- **Per-model metadata is name-only everywhere.** `DirectoryNode.Models`,
  `ModelsByEngine`, `LoadedByEngine`, `DownloadedByEngine` are `[]string`
  (`shared/noderec/noderec.go:644-671`); `modelrequest.LocalInventory.Models` is
  `[]string`; engine-manager's `/v1/models` result is name-only
  (`nvpair-engine-manager/models.go:57-66`).
- **PAIR never reads an inference response body.** No match for `eval_count`, `usage`,
  `completion_tokens`, or `timings` anywhere in `services/**/*.go`. The only byte read is
  the one-byte commit peek in `awaitFirstBody` (`proxy.go:706-752`).
- **Nothing persists per-request timing.** `RequestEvent` carries `duration_ms` and
  `ttfb_ms` (`proxy.go:138-148`), is relayed verbatim, and is explicitly not consumed
  (`desktop/docs/service-contract-exceptions.json:16-17`).
- **PAIR does not know engine concurrency or context today**, although it *writes*
  `--max-model-len` and `--max-num-seqs` for vLLM at each start and has a flag reader
  (`launchFlagValue`, `nvpair-engine-manager/launchauto.go:104-178`). Only
  `OLLAMA_HOST`/`OLLAMA_ORIGINS` are declared controls for Ollama
  (`manifests/ollama.json:9-15`); other options are documented as opaque
  (`docs/engine-settings.mdx:104-120`).
- **`node-settings` is not a metric store**: fixed five-field schema, unknown JSON keys
  dropped on load (`nvpair-node-settings/manager.go:40-76`).
- **The scheduler "owns no durable state"** (`nvpair-job-scheduler/spec.md:26`), while the
  broker already persists and replays (workload terminals, cap 10 000 / 7 days,
  `workloadstore/persistence.go:17-26`; `replayTelemetryToScheduler`,
  `nvpair-ui-broker/telemetry.go:185-203`).
- **Measured per-node data already influences routing** via `NodeTelemetry` → EWMA →
  `gpuPressure` → `node/set-priority`, with a 10 s freshness limit and neutral band 1 for
  missing data (`nvpair-job-scheduler/telemetry.go:14-98`). This is the channel to extend.
- **Change detection ignores measurements on purpose**: `DirectoryNode.Equals` compares
  GPUs by `Name` + `VramBytes` only, so a load change never triggers a directory
  snapshot. New measured fields must stay out of `Equals` or they will cause snapshot
  churn.
- **Frame caps are real**: a marshalled payload that outgrows `jsonrpc.WorkerFrameBytes`
  fails a test; the Ollama model catalog (~1.9 MiB) is the precedent, and the rule is
  "filter or paginate rather than raising the cap again" (`.cursor/rules/model-registry.mdc:65-70`).
- **The proxy's queue is the engine's queue.** PAIR holds an attempt against it and cannot
  end it: the wait for response **headers** is unbounded because the transport sets no
  header timeout, and the deliberate reason given in the code is that a generous wait "also
  covers a cold model load, which is real work rather than a stall, and which **cannot be
  told apart from a queue wait from outside the engine**" (`proxy.go:788-797`). Only the
  first-*content* wait is capped, at 180 s (`firstBodyTimeout`), and burning it stamps a
  120 s demotion (`candidateCooldown`). The 5-dispatch budget and 10-minute job deadline are
  checked **before** a dispatch and never truncate one in flight
  (`maxDispatchAttempts`, `jobDeadline`, `proxy.go:1634-1636,1653-1660`). Engines defer
  silently — llama.cpp sends no headers until a slot is assigned, and Ollama's warm path
  bypasses `OLLAMA_MAX_QUEUE` and waits indefinitely for a slot (`server/sched.go`).
- **A busy-but-healthy cluster currently ends in a 502.** With every owner saturated, PAIR
  spends 180 s per attempt, demotes each healthy node for 120 s as though it were broken,
  and answers 502 with `Retry-After: 1` when the budget runs out
  (`proxy.go:2038-2046`). That is the concrete shape of anti-goal #3, and it is what §6.3's
  capacity feed is really buying: once PAIR knows a node's slots, a long header wait on an
  *unsaturated* node can honestly be read as a cold load.
- **Cooldown confuses queued with hung.** A candidate that burns the 180 s first-content
  budget is demoted for 120 s (`firstBodyTimeout`, `candidateCooldown`,
  `proxy.go:797-805`), so a fast node with a queue is pushed behind an idle slow node.
- **Exclusion must never empty the candidate set.** Existing doctrine: "demotion, not
  exclusion", with a least-loaded-cooling fallback (`proxy.go:2299-2301`, `demoteCooling`
  `proxy.go:2380-2397`).
- **Unrelated in-flight work.** The unmerged `origin/feature/global-facade-routing` branch
  adds a cross-engine router persona in the same process that indexes the same routing
  overlays and shares the same capacity ledger, and its own notes call the ledger key's
  granularity an open question. Any ledger this design creates must be the one that branch
  reuses, or the two will diverge. §12 records the decision: one ledger, keyed per
  `(engine, model)` as §6.5.1 defines, and that branch adapts to it.

### Engine surface (verified December 2026)

| Engine | Concurrency / queue visibility | Refusal behavior | Per-request token accounting |
|---|---|---|---|
| llama.cpp | `--metrics` → `llamacpp:requests_processing`, `llamacpp:requests_deferred`; `GET /slots?fail_on_no_slot=1` → 503 snapshot (reserves nothing) | Defers silently; no headers until a slot is assigned | `timings` in non-streaming; `timings_per_token` param exists |
| Ollama | **None.** No shipped `/metrics` (upstream PRs still open). `/api/ps` shows loaded models, not queue depth | `503 server busy… maximum pending requests exceeded` **only on the load/reload path**; warm-model requests wait unbounded; MLX runner has a bounded admission queue and returns 503 | `eval_count`, `eval_duration`, `prompt_eval_count`, `prompt_eval_cached_count`, `load_duration` in the final `done: true` chunk; no `Retry-After` |
| vLLM | `/metrics` → `num_requests_running`, `num_requests_waiting`, `gpu_cache_usage_perc`, cumulative `generation_tokens_total` | Queues subject to `--max-num-seqs` | `usage` requires `stream_options.include_usage` |

Structural limits readable from launch config: llama.cpp `--parallel` (with `n_ctx /
n_parallel` per slot unless `--kv-unified`); Ollama `OLLAMA_NUM_PARALLEL` (default 1; MLX
auto-selects 1/2/4/8), `OLLAMA_MAX_LOADED_MODELS`; vLLM `--max-num-seqs`,
`--max-model-len`. The table covers three of the five engines `engines.Names()` returns
(`shared/engines/engines.go:142-191`); §6.3 covers LM Studio and Strata.

## 6. Design

### 6.1 Shape (Approach A)

Facts travel to the scheduler; the scheduler decides the order; the proxy applies it.

```
engine-manager ─┐ ceilings, context, loaded state, native counters
                ├─► discovery / NodeTelemetry ─► broker ─► scheduler ─► schedule:priority
proxy ───────────┤ completed-request observations                                │
                 └ (in-flight, observations)                          broker fans node/set-priority
```

The sanctioned exception, unchanged in kind: the proxy continues to add **its own
in-flight dispatches since the last snapshot** to its view, because capacity changes
faster than a 1 s reconcile and the mechanism already exists
(`priorityReservations`, `proxy.go:2240-2317`). This is bookkeeping about the proxy's own
actions, not a second opinion about cluster policy.

### 6.2 The shared record: three scopes, not one

Ceilings are **not** uniformly per-model, and treating them as per-model is a correctness
bug, not a simplification. Verified December 2026 from the engines' own documentation:

| Engine | Slot ceiling scope | Evidence |
|---|---|---|
| llama.cpp | **process** | `-np, --parallel N` = "number of **server** slots" — one pool for the process. Its router mode (`--models-dir`, `--models-max`, default 4 models) serves several models from that one pool |
| vLLM | **process** | `--max-num-seqs` is per engine instance |
| Ollama | **model** | `OLLAMA_NUM_PARALLEL` = "maximum number of parallel requests **each model** will process"; `OLLAMA_MAX_LOADED_MODELS` (default 3 per GPU) is a separate residency cap; different models run on different runners and genuinely overlap |
| LM Studio | **model** | "Max Concurrent Predictions" is a per-model load parameter, default 4 on the llama.cpp runtime |
| Strata | unknown | — |

A single `ceiling` field on a per-model record therefore over-admits: one llama.cpp process
with `-np 4` serving two models would look like 4 free slots **each**, PAIR would put 8
requests against 4 slots, and the engine would defer them silently — the precise harm this
design exists to remove, self-inflicted.

So capacity is recorded at two scopes, with the node as the third and outermost:

```
EngineCapacity {                      // one per (node, engine process)
  engine            string
  slots_total       int               // process-wide: -np / --max-num-seqs; model-blind
  slots_in_use      int               // engine-reported where reportable
  ctx_pool          int               // tokens available to the process (--kv-unified pool)
  models_max        int               // llama.cpp --models-max, OLLAMA_MAX_LOADED_MODELS
}

ModelCapacity {                       // one per (node, engine, model)
  model             string
  loaded            bool              // resident now (replaces the LoadedByEngine name list)
  slots_share       int               // slots this model may use: the whole process pool for
                                      // llama.cpp/vLLM, its own setting for Ollama/LM Studio,
                                      // never greater than slots_total
  in_flight_engine  int               // engine-reported, when the engine can report it
  in_flight_pair    int               // scheduler's count of PAIR-routed requests
  ctx_total         int               // tokens this engine allocated for the model
  ctx_per_slot      int               // tokens one sequence can actually use
  rate              *RateEst
  samples           int
  observed_at       int64
}

RateEst {
  decode_solo       float64  // tokens/s at concurrency 1
  decode_contention float64  // k in rate(c) = r0 / (1 + k(c-1))
  prefill           float64  // uncached prompt tokens/s
  cache_ratio       float64  // 0..1 observed prefix-cache reuse
  load_seconds      float64  // observed cold-load cost, 0 when always warm
  output_tokens     float64  // EMA of output length for this model
}
```

**The free-slot constraint is evaluated at both inner scopes and needs both to pass**: a free
`slots_share` for that model, and a free slot in the owning `EngineCapacity`. The process
scope is the physical truth; the per-model number is an allocation inside it. `expected_
concurrency` reads the process pool, which is also why the node total in §6.5.1 stays. Either
scope unknown means that scope's constraint does not apply, per §6.3.

One consequence worth naming: llama.cpp's router mode can load and unload models **inside one
process** on demand, with LRU eviction under `--models-memory-margin`. So `loaded` is not
merely a start/stop bit — models appear and vanish inside a running engine, and PAIR's
residency view must be able to notice that, which is §6.4's event wake.

Migration rule: these **replace** the `[]string` inventories. No legacy path, per
`no-legacy-fallbacks`; the old fields are deleted in the same change, and every consumer
is updated together (`.cursor/rules/services-change-propagation.mdc:36-44`).

**[MY CALL]** on exact naming and on the two-scope split; the split itself follows from the
table above and is not a preference.

### 6.2.1 Model identity is the precondition, and it is not derivable

Everything downstream depends on one predicate: *these two nodes serve the same model.*
**There is no canonical model identity in `develop`.** The entire cross-node identity surface
is a single function — `normalizeModel` (`nvpair-proxy/engines.go:307-337`) — plus a
two-value enum (`impliedLatestTag` / `exactID`, `engines.go:74-83`). Ollama is the one engine
that gets namespace, tag, and case folding; **LM Studio, llama.cpp, vLLM and Strata are
`exactID`, where the function is the identity function** (`engines.go:309`). Everywhere else,
model identity is Go string equality over whatever the engine's own list endpoint returned,
unmodified (`nvpair-engine-manager/models.go:314-345` extracts a declared JSON field verbatim;
the only path→id rewrite in the repo is the HF-cache directory reversal at
`hfcache.go:83`).

Consequences for the `≥ 2 owners` gate, both directions, verified:

**False owners.** Two vLLM nodes launched with the same `--served-model-name` advertise an
identical string while running different models — and PAIR knows the real `--model` (it reads
it at `models.go:158`, and `models_test.go:467-482` is this exact case) but never compares it
across nodes. HF repo namespaces collapse revisions. Case variants collapse for Ollama
(`hf.co/Org/Model:Q4_K_M` → `hf.co/org/model:q4_k_m`, pinned at `engines_test.go:159`) and
*do not* collapse for llama.cpp, where a case mismatch is a hard 502 with zero upstream dials
(`tests/llamacpp_interop_test.go:150-151`). And a manual entry plus its discovered record for
one physical machine yields two owners, because `resolveCandidates` filters owners at
`proxy.go:2079-2087` and dedupes by resolved backend host only later at `:2104`/`:2161` —
while `noderec.go:613-626` states outright that "a separate DiscoveryRecordID means a
separate candidate to track, **not proof of a different physical machine**."

**Missed owners.** The canonical case never matches: Ollama's
`hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M` normalizes to `hf.co/qwen/qwen3-8b-gguf:q4_k_m` while
llama.cpp's `Qwen/Qwen3-8B-GGUF:Q4_K_M` is returned byte-for-byte. Same for the identical
GGUF file seen as `Repo-GGUF:Q4_K_M` by llama.cpp and as
`owner/repo/Model-Q4_K_M.gguf` by LM Studio — and LM Studio's own id form is documented as
unstable, "the OpenAI-compatible `/v1/models` id, an owner/repo pull key, or an on-disk path"
(`nvpair-engine-manager/lmsdelete.go:14-16`). **No cross-engine model match in `develop`
succeeds.**

**Nothing weight-derived reaches the inventory.** Ollama's `digest` is already parsed
(`proxy.go:1092`) and used only to `slog.Warn` about conflicting digests
(`proxy.go:1177-1184`) — and it is a manifest digest, which cannot match a GGUF file hash.
Real byte counts are computed for HF-cache engines (`hfcache.go:26,124`) and then dropped by
`extractStringsResult`, which keeps only the declared `id` field. `weightformat.go:53` yields
`model_type` plus quant format — family granularity, exactly the granularity that would rank a
7B and a 70B as competitors — and there is no GGUF header parser at all. There is also no
field on `ModelsResult` or `DirectoryNode` that *could* carry any of it.

**So identity has to be declared, not derived, and the gate has to be conservative.**
**[MY CALL]** Ranking fires only where PAIR can *prove* co-ownership. A false second owner is
worse than no ranking at all: no ranking is today's behavior, whereas a false one moves
traffic to a different machine's GPU with confidence, which is anti-goal #1 wearing a
plausible face.

Two things are worth taking from `origin/feature/global-facade-routing`, which reaches this
same wall and chooses declaration over derivation:

- **The provider key `(nodeID, engine, nativeName)`** in its `router_catalog.go`
  `appendProviders`. This fixes the manual-plus-discovered double count and is worth adopting
  regardless of how identity is settled — an owner count that counts one GPU twice makes
  every capacity number downstream meaningless.
- **Operator-declared aliases**: `noderec.ModelAlias{Name, Model}` on `DirectoryNode`, with
  three ordered resolution passes — exact name, then per-engine normalization, then declared
  alias. That branch explicitly rejects automatic weights identity and names the reason: two
  engines hosting the same weights advertise different digests, so digest dedupe "would delete
  a real second provider and make the failover set depend on which host answered the list
  first." Its docs are equally blunt that "the same weights may be installed under a
  different ID on a different engine" and "model aliases fix both."

**Scope hedge if no identity layer ships first**: restrict ranking to owners on the **same
engine**, where `normalizeModel` is already sound. Ranking would then fire for two Ollama
nodes serving `qwen3:latest` and never for Ollama-versus-llama.cpp. That is a real
limitation — heterogeneous duplication is precisely the configuration the feature exists for —
but it is honest, and it is never wrong. **[MY CALL]** prefer this over ranking on raw
cross-engine strings, which would fire mostly on accidents.

### 6.3 Producers

**engine-manager** becomes the authority for ceilings, context, and loaded state.
**[MY CALL]** engine-manager rather than node-info: ceilings are engine-identity
knowledge, and `node-info` deliberately knows nothing about engines (GPUs, CPU, memory,
identity only). Note that today's manifests carry **no** concurrency or context controls at
all — llama.cpp fixes `--sleep-idle-seconds/--metrics/--host/--port/--cors-origins` (the
`--metrics` entry is new: it is what makes `/metrics?model=X` answer at all, and it is deliberately
non-removable by the operator), LM Studio only
`--port/--bind/--cors`, Strata only `--access/--port`. **[MY CALL]** PAIR does **not** write a
concurrency default for an engine whose ceiling it cannot read back. A written default is a
claim about the memory headroom of a machine PAIR has not measured, and the unknown-ceiling
policy below already handles the case honestly by declining to constrain that node rather than
guessing.

**Launch args are not the source they appeared to be**, and this reorders the work. The
effective argv of a managed engine lives only in the in-memory `exec.Cmd`
(`nvpair-engine-manager/lifecycle.go:370`, `proc.go:65-68`); it is never persisted, `st.proc`
is **nil** for an adopted engine (`status.go:322-326`) and for a command-mode engine like LM
Studio (`lifecycle.go:424-426`), `/proc/<pid>/cmdline` is read in exactly one place for a
three-argument prefix comparison and only on Linux (`proc_unix.go:118-137`), macOS has no
`/proc` at all (`proc_unix.go:98-109`), and only `LaunchText`/`LaunchArgs` — the user's
*intent*, not the live process — survive an engine-manager restart
(`launchmodel.go:58`, `registry.go:176`). So `launchFlagValue` (`launchauto.go:155-178`) can
corroborate a ceiling for a PAIR-launched engine that is still running under the same process,
and for nothing else. **[MY CALL]** ceilings and context come **from engine surfaces**, argv is
a cross-check, and the unknown-ceiling policy below is the **common** path, not the exception:
an adopted Ollama — the normal PAIR setup — has no concurrency surface whatsoever.

The second hard constraint: a manifest action can declare exactly **one string field per
element** (`registry.go:429-446`, and `extractStringsResult` discards everything else,
`models.go:314-345`), so a numeric ceiling cannot be declared at all — it needs a Go reader.
The template is `readRunningEngineVersion` (`engine_update_check.go:114-124`), which already
fetches llama.cpp `/props` for version detection and then decodes it into a version-only
struct (`llamacpp_update.go:143`). Reading `/props` properly is still the cheapest real
ceiling source in the tree, but the recorded build says it is **per model, not per process**
(see the router-mode note below), and no code reads `/slots` or `/metrics` today.

Per-engine sources, verified December 2026:

| Engine | Ceiling | Context | Loaded | In-flight / queued |
|---|---|---|---|---|
| llama.cpp (b11146, recorded from the pinned tag — see the router-mode note) | `GET /props?model=X` → `total_slots` (it *is* `params.n_parallel`, `server-context.cpp:4614`); model-less `/props` reports **no** `total_slots`, no `n_ctx`, no `busy`. `--parallel` in argv corroborates only for a PAIR-started engine still running | `/props?model=X` → `default_generation_settings.n_ctx` (= `meta.slot_n_ctx`, the per-slot window, `server-context.cpp:4606`). **There is no process-wide pool and no `kv_unified` in any JSON document at this tag** — `kv_unified` exists only in params and log lines, so engine-level `ctx_pool` is unknown for llama.cpp and must never be synthesized | `GET /models` → `status.value` ∈ `loading/loaded/sleeping/downloaded/downloading/unloaded` (`server-models.cpp:2037-2110`); `is_sleeping` on child props | `--metrics` (PAIR now sets it): `llamacpp:requests_deferred` is the queue fact. `llamacpp:requests_processing` exists and is deliberately **not** used for usage — `/slots` rows are the authority. `/slots?model=X` rows carry `is_processing` (which literally is `state != SLOT_STATE_IDLE`, `server-context.cpp:467,693`); `/slots` also accepts `fail_on_no_slot` (`server-context.cpp:4759-4760`) |
| Ollama | **Unknown for an adopted Ollama**, which is the normal setup: no `/metrics`, no concurrency surface, and `OLLAMA_NUM_PARALLEL` is unreadable in an adopted process. Known only where PAIR wrote the env itself | same limitation; `OLLAMA_CONTEXT_LENGTH` and per-model `num_ctx` are unreadable externally | `/api/ps`, `ModelsByEngine` | **None.** Warm-model requests wait unbounded |
| vLLM | `--max-num-seqs` (PAIR may have written it, `AutoLaunch`) | `--max-model-len` (PAIR may have written it) | served-model-name inventory | `/metrics`: `num_requests_running`, `num_requests_waiting`, `gpu_cache_usage_perc` |
| LM Studio | per-model load parameter, **not a launch flag**: `lms ps --json` → `parallel`, or native `GET /api/v1/models` | same, `contextLength` / `maxContextLength` | `lms ps --json` → `status` | `lms ps --json` → `queued`; native `/v1/chat` responses carry tokens/s and TTFT |
| Strata | **unknown** | unknown | inventory only | unknown |

**Router mode is the only mode PAIR launches (recorded 2026-12-16 against `b11146`).** PAIR starts
llama.cpp with no `--model` and loads models through `/models/load`, and the build classifies a server
with no model argument as a router (`server.cpp:139`), which is also why the existing readiness probe
matches `role: "router"`. Two consequences bind every reader:

1. **Capacity surfaces are model-scoped.** Model-less `/slots` and `/metrics` answer `400` ("model
   name is missing from the request", `server-models.cpp:1877`), so a reader must enumerate `GET
   /models` and then read `/slots?model=X` and `/metrics?model=X` per model. A `/slots` row is
   `{"id","n_ctx","speculative","is_processing"}` plus task keys when occupied — a **bare array**, no
   `{"slots": …}` envelope, no `state` string and no `model` field, so attribution comes from the
   query you sent, never from the row. Note that the "this endpoint can be accessed during sleeping"
   comment at `server-context.cpp:4658` belongs to `/health`, not to `/slots` — `/slots` is the one
   capacity surface that is *not* sleeping-safe (consequence 2 below).
2. **Reading capacity must never wake a sleeping model.** A sleeping model still counts as running
   (`server_model_meta::is_running()`, `server-models.h:94`, corroborated by the comment "child is
   sleeping but still running" at `server-models.cpp:1460`), so the router does not refuse a
   `?model=` request for it — it proxies, and that same comment states the consequence: "new
   request will wake it up".
   A `/slots` read therefore queues until the child wakes, silently defeating
   `--sleep-idle-seconds 300` and burning VRAM on every sweep. Two surfaces are safe by construction:
   `/props` is built from meta and params only — “do NOT use ctx_server here, otherwise it’s not
   possible to use this during sleep” (`server-context.cpp:4599-4643`) — and `/metrics` branches on
   `queue_tasks.is_sleeping()` to render `cached_metrics` without enqueueing a task
   (`server-context.cpp:4674-4689`). Only those two may be touched for a sleeping model, and a
   sleeping model reports zero in-flight, because sleep is reached only through idleness. Child props
   also advertise `endpoint_slots` / `endpoint_props` / `endpoint_metrics` booleans
   (`server-context.cpp:4624-4626`), so a reader can learn whether metrics are enabled instead of
   probing with a request; PAIR does not need that today, and the recorded 400 remains the authority.

**Known gap in the sleeping-model rule (recorded 2026-12-16, stage-2).** The reader enforces rule 2 from a
**snapshot**: it reads `GET /models`, sees `status.value == "loaded"`, and only then issues
`/slots?model=X`. A model whose `--sleep-idle-seconds` fires *inside* the reader's own budget — after the
status read, before the proxied `/slots` lands — is then woken by what was meant to be a pure observation.
The window is one round-trip wide per model and bounded by `capacitySweepTimeout`, so it is rare, but it is
real and it is the one outcome rule 2 exists to prevent. Closing it needs a bounded **per-request** timeout
on the proxied read, so a queued `/slots` aborts rather than waking — not a second status check, which only
narrows the same window. Accepted for stage 1: the failure mode is one model sleeping later than it would
have, never a wrong capacity number, and `Loaded` is unaffected. It is a measurement obligation on the
stage-1 baseline, not a correctness gate.

A side effect worth recording: the router merges its own argv into every model child and
`unset_reserved_args` (`server-models.cpp:469-485,726`) does not strip `--metrics` or `--parallel`,
which is what makes `/metrics?model=X` answer at all once PAIR passes the flag.

LM Studio matters more than its manifest suggests: with the llama.cpp runtime (v2.0.0+) it
defaults to 4 concurrent predictions with a unified KV cache, and `lms ps --json` reports
`status`, `queued`, `parallel`, `contextLength` — one of the richest surfaces available.
Its MLX backend has no parallelism yet, so an Apple-Silicon LM Studio is effectively
ceiling 1 with a queue. **[MY CALL]** prefer the native REST API and fall back to the CLI
on the local node; never require the CLI.

**Unknown ceiling policy**: where PAIR cannot read a slot ceiling — either scope, the process
pool or the model's share (Strata, foreign or older engines, a manually-added node that is
not PAIR-managed) — that scope's free-slot constraint does **not** apply to that node. PAIR
never throttles on a guess — that is anti-goal #1. §6.7's TTFB divergence is the only signal
for those nodes. **[MY CALL]**, confirm while reading.

The proxy produces completed-request observations (§6.6) and is the only source for
`in_flight_pair`.

Slot-count semantics: PAIR's counts govern PAIR-routed work. When `in_flight_engine`
exceeds `in_flight_pair`, the excess is external load and reduces available slots at both
scopes.
Failures degrade to "not reported", never to zero — the rule that produced
`gpuUtilizationKnown` after a fabricated zero made one node the freest in the cluster and
it took 94% of traffic.

### 6.4 Transport: two classes, because volatility differs

There is currently **no** channel that can carry per-(node, model) state for a *remote*
node at telemetry speed. `NodeTelemetry` is one float per node and is produced by the
scanner polling the peer's `node-info`, which knows nothing about engines
(`nvpair-node-scanner/daemon.go:214-218`); the only cross-node per-model path is the
scanner's peer poll of engine-manager `/v1/models` on a **15 s** sweep
(`peerRefreshInterval`, `daemon.go:202-212`), and it lands in the directory, not in
telemetry. Two classes fix that rather than one.

**Class A — inventory (directory channel, ~15 s + event wake).** The structured config
fields: `EngineCapacity.slots_total`/`ctx_pool`/`models_max`,
`ModelCapacity.slots_share`/`ctx_total`/`ctx_per_slot`, and the model's existence and
`loaded` state. These ride the channel that already carries the model
inventory — the scanner's peer fetch of engine-manager, extended to return structured
entries instead of name lists — so there is no new coupling and, critically, **the proxy
already receives them**. Consequences that must be built this way:

- The four name lists are **replaced in place** by structured entries on the same channel.
  There is no second inventory, and the proxy's hard owner gate
  (`nodeAdvertisesModel`, `proxy.go:2463`) is rewritten to read structured entries in the
  same change. **[MY CALL]**
- `DirectoryNode.Equals` **keeps** comparing existence and `loaded` — a model appearing,
  disappearing, or being evicted by `keep_alive` *is* a directory change and must
  republish. What must stay out of `Equals` is only the volatile counters (§6.4 Class B),
  so the existing "measurement-only updates never trigger a snapshot" rule
  (`noderec.go:694-700`) survives in its original intent.
- Class A's staleness is the inventory staleness PAIR already tolerates for eligibility.
  A residency change on a peer can lag one sweep; the local node is event-driven because
  engine-manager already emits `engine:models-changed`. **[MY CALL]** add an event wake so
  a residency change shortens the peer-visible delay rather than waiting out 15 s.
- The single-owner in-flight throttle (§6.9) is therefore **in scope for stage 2**: the
  proxy has the ceiling from Class A and needs nothing else.

**Class B — counters (new, ~2 s).** `in_flight_engine`, queue depth, and KV-cache usage.
These go on a **new short-interval fetch added to the scanner's existing 2 s peer loop**
(same pinned-peer set, same jitter, same address memory, same budget), reading a new
tiny engine-state endpoint exposed by engine-manager from the per-engine counters above.
Cost is one extra small request per peer per 2 s. **[MY CALL]** — rejected alternatives:
extending the 15 s inventory (far too stale for a constraint); routing engine state
through `node-info` (would couple a deliberately engine-agnostic worker to engine
knowledge); and a new push channel (no cross-node push precedent outside the
workload-manager's broadcast, and it would need its own ordering and replay).

Class B **does not reach the proxy** — the broker fans telemetry to the scheduler only, and
that stays true. The consequence is explicit and accepted: the free-slot constraint is
applied by the scheduler against data that is ~2–3 s old, corrected locally by the proxy's
own reservations. Cross-machine burst collisions are therefore still possible and remain
documented behavior, not a solved problem (`docs/architecture.mdx:489-495`). No hard
exclusion may be based on a Class B value that has gone stale; staleness degrades to
unknown, which is unconstrained.

Both classes are **additive**, with the discipline already used for `gpuUtilizationKnown`:
a frame from an older node decodes as *unknown*, never as zero. The broker stops
hardware-stripping the scheduling snapshot, or adds these explicit fields to it, and
re-authorizes at fan-out time as `currentTelemetrySource` does today
(`nvpair-ui-broker/telemetry.go:165-180`).

**Payload budget**: capacity *facts* are published broadly — every model on every routable
node, since they are a handful of integers per model — while the *ranked lists* are the
thing kept narrow (§6.5). Verify against the frame-cap test; paginate rather than raising
the cap.
**Durability**: the learned-rate table is persisted by the **broker** (precedent: workload
terminal persistence with atomic rotation) and replayed to the scheduler on respawn, next to
`replayTelemetryToScheduler`. **[MY CALL]**, because the scheduler owns no durable state.

### 6.5 The scheduler's policy: predicted seconds

The scheduler ranks by predicted wall-clock seconds for the request class, replacing
`pending + gpuPressure` as the primary key (`schedule.go:112-118`).

```
predicted(n, req, model) =
      load_penalty(n, model)          // 0 if loaded; else rate.load_seconds, or a prior;
                                      // never a discount for ON-but-serving-elsewhere (§6.5.2)
    + max(prompt_est - cache_est, 0) / rate.prefill
    + output_est                      / decode_rate(n, model, expected_concurrency + 1)

decode_rate(n, model, c) = rate.decode_solo / (1 + rate.decode_contention * (c - 1))
```

- `output_est`: `max_tokens` when the request carries it, else `rate.output_tokens`, else a
  global prior. `prompt_est` per §6.11.
- `expected_concurrency` = `max(in_flight_engine, in_flight_pair) + 1`, and the proxy's
  own reservations are added on top at dispatch time.
- **Hard constraint before scoring, applied by the scheduler.** A node with no free slot
  for that model is simply absent from that model's list. The proxy needs **no** capacity
  counters to honor it — it receives an already-constrained order, which is what keeps the
  policy/data-plane split intact. The never-empty rule is kept verbatim from existing
  doctrine (`proxy.go:2299-2301`, `demoteCooling` `proxy.go:2380-2397`): if every owner is
  saturated, the scheduler emits the full owner list, ranked by earliest expected slot
  release. **[YOURS]** the consequence: a saturated single-owner model queues as it does
  today and the client retries on timeout.
- **Node-wide ranking survives, as the same function with the model terms absent.** It is
  the order for paths that have no model key: model-less inference routes, owners the
  scheduler's snapshot never mentioned, manual entries, and the cluster router's hop
  ordering. This is one ranking function at two scopes, not two policies; `pending`
  continues to be computed as the load term inside it, and the old
  `pending + gpuPressure` comparator is deleted rather than kept alongside. **[MY CALL]**
- **Tie-breaks, in order**: free slots descending, then `gpuPressure` (now a
  secondary signal), then stable UUID. Determinism is preserved; it is what made cold
  start predictable (`docs/architecture.mdx:339-342`).
- **Unknown estimates never win.** A node with no rate estimate is ranked after every
  estimated node at comparable load, mirroring the "neutral rather than idle" doctrine of
  `unknownGPUPressure` (`telemetry.go:85-90`). Freshness expiry degrades to unknown, never
  to zero.
- **Emission scope and cadence**: per `(engine, model)` ordered node lists, emitted only
  for models with ≥ 2 owners and recent demand; only when order, capacity, or estimates
  changed; forced re-emit on the existing tick.

#### 6.5.1 Snapshot identity is per key, all the way down

Per-model lists break three things that are deliberately node-wide today, and each must be
re-keyed in the same change. The earlier claim that this needs "no wire change" was wrong
and is withdrawn: the per-engine envelope makes the shape additive, but the identity
semantics change.

| Today | Required |
|---|---|
| `schedulerwire.Priority` carries **one** `Generation`, and applying a snapshot clears **all** reservations (`proxy.go:2707-2750`) | Generation is minted per `(engine, model)` key; applying key *A* clears only key *A*'s reservations, or the undercount that `Generation` exists to prevent returns along a new axis (`schedulerwire.go:28-46`) |
| The broker dedupes **process-wide** because one recompute emits identical per-engine copies (`SameRanking`, `broker.go:1925-1990`) | Dedupe is per key. Two models' frames differ legitimately, so content equality no longer means "duplicate" |
| `repushPriority` sends one cached snapshot on proxy respawn | Repush per live key the proxy needs, still bypassing the generation gate as today |
| One `p.priority` and `priorityReservations map[string]int`, argmin over that list (`proxy.go:2240-2317`) | Reservations keyed `(node, model)`. `reserveCandidate` argmins within the request's key |

Model-keyed reservations also mean a burst of two different models against the same GPU is
still visible to itself per model but no longer cross-model. Keep the process-wide
node total alongside as an input to `expected_concurrency`, or the ledger loses the
cross-engine contention it was built to see. **[MY CALL]**

The re-keying above is in-process work, not distributed-systems work: there is **one** proxy
process hosting every facade — "One supervisor for every engine. That is what puts the
estimated-work reservations of all facades in one place" (`nvpair-ui-broker/broker.go:2295-2297`)
— and the broker's fan-out dedupes by process handle for exactly that reason
(`livePriorityTargets`, `broker.go:1989-2010`). One ledger, one process, N keys.

- **Anti-oscillation**: hysteresis on the constraint — a node must be reported free for one
  full observation interval before it becomes eligible again — and stale-estimate
  **optimism**, not rotation. Refreshing an estimate must not be allowed to reorder the
  published list (that would mint a generation and clear reservations on every tick, which
  is the exact undercount `Generation` was introduced to stop), must not be a random
  choice inside the proxy, and must never dispatch into a saturated node. So exploration is
  a term *inside* `predicted_seconds`: an eligible node whose estimate is older than a
  threshold gets a bounded discount, decaying as the estimate ages, applied only to nodes
  that already passed the constraint. Policy stays entirely in the scheduler. **[MY CALL]**
  the discount curve.

##### 6.5.2 The load term must not chase a cold node

There is **no** per-model "load this here" intent in the tree: the persisted ON intent is
per-engine (`engine-state.json`, `nvpair-engine-manager/desiredstate.go:16-24`), it governs
**eligibility** (advertise the owner or don't — `nvpair-ui-broker/advertiser.go:313-352`,
`nvpair-proxy/modelrequest.go:404-431`), and request-triggered loading is a *consequence* of
placement, never an input to it. So ranking does not override a user directive. What it can do
is worse, and one case is destructive:

- **C4 — evicting a warm model is the real hazard.** On vLLM, preparing a not-loaded model
  calls `changeLaunchModel`, which **drains active responses including streams and replaces
  whatever is loaded** (`nvpair-engine-manager/launchmodel.go:186-190`,
  `nvpair-proxy/modelrequest.go:20-91`), because vLLM serves one model per process
  (`docs/engine-lifecycle.mdx:116`). If the load term treats "engine is ON here, it is cheap
  to make warm" as an attraction, every request for model B evicts model A on the machine the
  user deliberately turned on. **[MY CALL]** therefore a hard rule: **ON-and-already-serving >
  cold-and-empty > ON-but-serving-something-else**, and the last is a strict penalty, not a
  discount. The codebase already treats switching as expensive and serialized; the scoring
  must agree.
- **C3 — "starting" is not "cheaply loadable."** Documented behavior is that requests go to
  another machine while vLLM is off **or still loading after you turned it back on**
  (`docs/engine-lifecycle.mdx:143-146`), and a starting engine answers preparation with 503
  which the proxy fails over (`nvpair-engine-manager/modelrequest.go:76-78`,
  `nvpair-proxy/spec.md:760-761`). A node scored as warm-soon converts a documented
  send-elsewhere into a block on the 10-minute preparation budget. So `AwaitingModel` and
  `Starting` must be readable signals, and neither may be scored as a discount.
- **C2 — the eligibility gate stays ahead of the score.** For an enabled vLLM, the advertised
  list **is** the on-disk cache, not residency (`nvpair-engine-manager/models.go:143-149`,
  `spec.md:688-692`), so a cold node is already a co-owner today, and a stale snapshot can
  produce a 404 that only then fails over. A cold-preferring scorer raises the frequency of
  that path. `nodeAdvertisesModel` (`proxy.go:2463`) remains a hard gate; scoring never
  promotes a non-owner (`docs/architecture.mdx:334-336`).
- **C1 — the honest product cost.** Two ON nodes with the model cached are both owners, and
  today they are ranked by `pending + gpuPressure` alone. Preferring the resident one is
  exactly what the load term is for and violates nothing — nothing in `docs/` promises the ON
  node keeps serving a model it was not chosen for. But vLLM never self-evicts
  (`docs/engine-lifecycle.mdx:151-152`), so the starved node holds memory serving nothing. The
  agent-facing state (§6.12) should show "resident here, not chosen" rather than pretend it
  away.

What this costs in plumbing: **the proxy cannot see residency at all today.**
`LoadedByEngine` is produced (`nvpair-engine-manager/models.go:208`) and carried to the UI
(`nvpair-ui-broker/discovery.go:114,459`) but is dropped by `subscribedToNode`
(`proxy.go:2774-2791`) and has no field on the proxy's routable `Node`
(`nvpair-proxy/discovery.go:33-62`). §6.4's Class A fixes this by construction, since
`loaded` rides the inventory channel; C3/C4 additionally need the engine's
`enabled`/`awaiting_model`/`serving_model` state to travel, which nothing carries across
nodes today — for a peer, OFF is visible only as absence.


### 6.6 Learning rates

Observations flow proxy → broker → scheduler; the scheduler fits and publishes. This keeps
policy in the scheduler: the proxy reports what happened, it does not decide what it means.

Each completed request contributes: `model`, `engine`, `node`, wall duration, PAIR's
concurrency for that node over the request's life, prompt/output/cached token counts
where available, TTFB, and whether the request saw a cold load or a failover.

Token accounting by engine: Ollama native (including Ollama's OpenAI-compat path, which
populates the fields in the final chunk) gives everything, including `load_duration` and
`prompt_eval_cached_count`. llama.cpp gives `timings` non-streaming. vLLM gives `usage`
only with `stream_options.include_usage`. **[MY CALL]**: parse response bodies **only** to
extract these numeric fields, in a dedicated bounded reader with a size cap, and never
retain, log, or forward content — the existing logging rule forbids prompts, messages,
request bodies, stream chunks, and full responses, and this stays compliant by keeping
only integers.

**Streaming usage is injected — decided by the requester.** For OpenAI-dialect streaming
requests that did not set `stream_options`, PAIR adds `{"include_usage": true}` so
llama.cpp and vLLM become estimable. The rules that keep this safe:

- Never override a client's own `stream_options`, in either direction.
- Never inject into Ollama-native (`eval_count` already present in the final chunk) or
  Anthropic-dialect (`message_delta` already carries usage) streams.
- **The injected usage chunk must not reach the client.** OpenAI usage chunks are a
  trailing event with an empty `choices` array, and clients that did not ask for usage
  frequently mishandle them. PAIR parses the terminal chunk, takes the numbers, and
  forwards the stream as if the chunk had never arrived, so the client receives exactly the
  byte stream it requested. **[MY CALL]** — this is the part most likely to be implemented
  wrong, so it needs an interop test against a real streaming client as well as a unit test.
- Injection is a routing-metric facility, so it must be one switch in one place and
  disableable without a rebuild. **[MY CALL]**

Concurrency labeling is the part that must not be wrong: record the set of overlapping
requests per node over the sample window and use the mean concurrency, not the count at
completion. Exclusions — drop the sample, do not discount it:

- `load_duration` above a threshold, or a model swap during the request
- the attempt spanned a failover, a reservation move, or a retry
- output shorter than a floor (noise), or the request errored or truncated
- `in_flight_engine` disagreed with `in_flight_pair` by more than one
- the node's telemetry was invalid or stale at receipt

Fitting: an EMA per `(node, model, concurrency bucket)` for the first few buckets, and a
one-parameter contention fit for the tail; fall back to solo rate alone while samples are
sparse, and publish `samples` so consumers can see thin data. Estimates expire on
freshness, like GPU telemetry.

### 6.7 Detecting traffic that bypasses PAIR

Do not assume most traffic is PAIR-routed; measure it. Two cheap signals:

- `in_flight_engine` minus `in_flight_pair`, where the engine reports at all.
- **TTFB divergence**: keep a rolling TTFB per `(node, model)` from the `RequestEvent`s
  PAIR already emits and currently discards. When PAIR's own requests to a node slow down
  while PAIR's count is low, that gap is external load → lower the effective ceiling.

Both feed an operator-visible number ("≈N tokens/sec arriving outside PAIR"), which also
answers the documented limitation that only PAIR-routed work is visible
(`docs/architecture.mdx:480-482`). **[MY CALL]** TTFB is retained in the broker in
aggregate only; per-request timing is not stored.

### 6.8 Session affinity for prefix reuse

The marker already exists and is already sent by real clients: `prompt_cache_key` in the
body (OpenAI dialect; OpenCode and Codex CLI send it) and the `x-session-id` header
convention. Preference order: `prompt_cache_key`, then `x-session-id`, then a fallback hash
of the first N bytes of the request's system + first message. **[MY CALL]** N is a constant
to pick after measurement, not a value to defend.

Rule: if a session's previously-used node is still eligible — it advertises the model, has
a free slot, and fits the context — move it to the front of that request's list. Otherwise
route normally. Benefit is measurable from `prompt_eval_cached_count` (Ollama) and
`n_prompt_tokens_cache` (llama.cpp per slot), so the feature ships with evidence rather
than assertion.

Note the asymmetry with a hard ceiling: affinity raises the value of a free slot on the
warm node, so a session's requests should be able to preempt *queue position* (be admitted
ahead of a cold-starting request from another session), never a running request. **[OPEN]**
whether queue-position priority is worth the complexity in stage 4.

This is the one place the policy/data-plane split bends: the affinity decision happens
per-request in the proxy. It is written into the scheduler's contract as a sanctioned
rule, in the same way reservations already are, and it is bounded: the proxy may rotate
the front of a published list to a node that already holds the session's prefix, provided
that node remains eligible and unsaturated. **[MY CALL]**

### 6.9 Single-owner models

A model with one routable owner gets **no ranking and no exclusion**: dispatch to that
owner and wait, exactly as today, with the slot ceiling controlling only how many PAIR will
have in flight there at once, not rejecting. **[YOURS]** The consequence, accepted explicitly:
work already inside an engine's queue cannot be moved or canceled by PAIR.

"Queues as today" needs its real behavior stated, because it is worse than it sounds
(§5): under saturation PAIR spends 180 s per attempt, demotes each healthy owner for 120 s as
though it were broken, and after 5 dispatches or 10 minutes answers **502 with
`Retry-After: 1`** (`proxy.go:2038-2046`). So today's "wait" ends in a failure the client
cannot distinguish from an outage. Once ceilings exist, PAIR can tell the two cases apart and
 owes the requester an explicit choice, and this is the one place the design should consider
**429 rather than 502**: a saturated-but-healthy owner is backpressure, not a failure.
**Decided by the requester: an honest early `429 + Retry-After`, not the 10-minute hang.**
The rules that keep this from becoming anti-goal #3: it is emitted **only** when every owner
of the model is *known* to be at capacity — an unknown ceiling stays unconstrained and simply
waits — the never-empty rule still applies, so a saturated single-owner model is a 429 rather
than a 502, and `Retry-After` is computed from observed queue depth and service time
(`§6.11(2)`) rather than the hardcoded `"1"`. A busy cluster therefore answers with
backpressure the client can act on, and healthy nodes stop being demoted for being busy.
The one residual risk is a client that treats 429 as fatal rather than retryable; PAIR cannot
know that, so the stage-2 rollout should report 429 counts, and `docs/` should say plainly
that a saturated cluster now answers 429. **[MY CALL]** the status change is a user-visible
behavior change and belongs in the pull request's `pair-release-intent:v1` description so it
reaches the changelog.

If that later becomes insufficient, the trigger for a PAIR-owned queue (roadmap "Inference
request queuing") is one of: wanting preemption, wanting visible queue position, or
wanting multi-tenant fairness. **[MY CALL]** not before then.

#### 6.9.1 No PAIR-managed queue — decided

The requester raised a PAIR-managed queue and dropped it after weighing it: the pull was
"the engine's queue is the wrong place to wait," which traced back to the observed harm —
the slowest node receiving most of the traffic — and that is a **state-accuracy and
placement** problem, not a queueing problem. Recorded reasons, because "why not" is the
first thing a future builder will ask:

1. **For engines that batch continuously, the engine's queue is where batching happens.**
   llama.cpp with `--parallel`, vLLM's scheduler, and LM Studio's default 4 concurrent
   predictions all admit a resident request into a batch in flight; a request parked in PAIR
   cannot join it. PAIR-side deferral would cut throughput on exactly the engines whose
   ceiling is greater than 1. It is neutral-or-better only at ceiling 1 (Ollama's default,
   LM Studio's MLX backend), so a queue would need a per-engine policy and a measurement to
   justify each side.
2. **Its admission gate is a leakable counter, and that primitive does not exist yet.** The
   proxy bounds nothing inbound — no `MaxConnsPerHost`, no semaphore, no request-rate limit
   anywhere (`proxy.go:814,875-876` set only idle-connection limits). A queue's slot ledger
   is the same counter as §6.5's reservations with higher stakes: a leaked slot is a queued
   request that never starts, which is anti-goal #1 rather than a merely suboptimal
   placement. Stages 1–2 build that primitive; a queue depends on it.
3. **Cancellation becomes PAIR's job.** A client disconnect cancels a *queued* llama.cpp
   task today, so engine queues self-clean against abandonment. Park work in PAIR and PAIR
   must detect every abandoned agent request and evict it, or dead waiters hold slots ahead
   of live ones.
4. **It swallows the measurement the rest of the design runs on.** PAIR's TTFB is both the
   external-load detector (§6.7) and a sample-labeling input (§6.6). Once PAIR's own wait is
   inside TTFB, "the engine was busy" and "PAIR was holding it" are indistinguishable unless
   every sample records which queue it waited in.
5. **Two queues, two answers to "where is my request"** — and which queue a request waits in
   would be decided by whether a slot happened to look free on arrival. That is the
   one-canonical-path rule with a debugging tax on top.
6. **Bound or leak, both ends are regressions.** Bounded converts a wait into a 429, which is
   anti-goal #3 and the behavior the requester explicitly ruled out for single-owner models.
   Unbounded is today's behavior with more machinery and the power to reorder.
7. **Ordering the queue is scheduling in the data plane.** Admission at slot-release time is
   continuous per-waiter placement, which is exactly the split §6.1 preserves.
8. **Its remaining benefits have no referent yet.** No per-agent identity at ingress for
   fairness to be *between*, no policy for whose started work gets preempted, no surface for
   a visible position. Each is its own feature.

What stage 2 does instead is take the load-bearing fifth of a queue and leave the rest: a
bounded in-flight count per `(node, model)`, checked at the proxy, waiting rather than
rejecting. The reopen conditions above stand, plus one measured finding that would flip
reason 1: engine-side deferral demonstrated to be the bottleneck on a **ceiling-1** engine.

### 6.10 VRAM, pressure, and context — what each is used for

- **VRAM occupancy is never a ranking input.** Model residency dominates it, so a
  loaded-and-idle node is indistinguishable from a saturated one, and nodes whose models
  spill into system memory read saturated permanently. **[YOURS]**
- VRAM is used **only** as a gate on cold loads: can this model load here at all, and how
  much KV room survives afterwards. Note the data gap: VRAM *free* is never produced today,
  and on Linux without `nvidia-smi`, "used" is host RAM
  (`nvpair-node-info/main.go:244-252`), so this gate must be built on
  `total - used_known` with an explicit known-ness flag, or not at all. **[OPEN]**
- **GPU pressure stays a secondary tie-break**, not a capacity measure. Keep the
  "unmeasured is never zero" rule (`shared/noderec/gpuutilization.go:8-15`) and keep
  pressure's neutral-1 fallback.
- **Context size**: `ctx_per_slot` is the honest limit (llama.cpp divides `n_ctx` across
  `--parallel`; Ollama allocates by VRAM tier and accepts per-request `num_ctx`; vLLM uses
  `--max-model-len`). Because PAIR has no tokenizer, request size is estimated; llama.cpp
  exposes `/tokenize`, Ollama does not. **[MY CALL]** ship the gate soft (demote nodes that
  cannot fit) before hard (exclude), and only go hard where the estimate is confident and
  the shortfall is large. Context and slot counts are surfaced on PAIR's `/v1/models` — the
  federated list is byte pass-through (`proxy.go:1087-1097`), so engine-supplied fields
  already survive; PAIR-synthesized local entries (`owned_by: "pair"`,
  `modelrequest.go:360-370`) must be enriched to match.

### 6.11 Fixes to existing mechanisms

These are cheap, independent of the rest, and each removes a documented wrong behavior:

1. **Cooldown trigger.** A first-content timeout must not stamp a demotion when the node
   is known-saturated; saturation is a capacity fact, not evidence of a broken node. With
   ceilings in place the demotion is reserved for genuine no-response evidence, and the
   180 s/120 s pair is retuned so a queued-but-healthy node is never punished. The
   motivating case is LM Studio and Ollama with a single prediction slot: headers arrive at
   once, the first content byte arrives after the whole generation ahead of it finishes,
   and a healthy node is demoted for two minutes.
2. **Observed `Retry-After`.** Replace the hardcoded `"1"` (`proxy.go:2042`) with
   `queue_depth × observed service time` when estimates exist, and always when PAIR itself
   returns a 429. Ollama sends no `Retry-After` at all, so this is added value rather than
   pass-through.
3. **Saturated-node handling.** Implement the constraint in §6.5 and keep
   `reserveCandidate`'s structure: it remains an argmin over the scheduler's published
   order, now scoped to the request's `(engine, model)` key, with the proxy's reservations
   added and checked against the ceiling it received on Class A. The proxy learns no new
   cluster opinion; it counts its own dispatches.
4. **`NodeRank.Rank`** is on the wire but never read in production
   (`proxy.go:2714-2728`). Either make the proxy consume it or delete it; do not add a
   third unused field. **[MY CALL]** delete it, since order is the contract.

### 6.12 Agent-facing cluster state

A loopback-only, token-authenticated read surface exposing models × nodes × free slots ×
context, with sample counts and explicit unknown markers, paginated under the frame cap.
Two shapes, both wanted, different costs: fields on the existing federated `/v1/models`
(almost free, per-engine, and an agent must fan out across facades itself), and one
cross-engine endpoint answering "whoever serves this model" (needs the catalog idea from
`origin/feature/global-facade-routing`). **[MY CALL]** build the cross-engine endpoint on
loopback with a per-user token, and reconcile with that branch rather than duplicating its
catalog. **[OPEN]** authentication UX for the token.

Scope note: this is the first time cluster state leaves the broker-IPC-to-desktop path. It
exposes node names, model names, and utilization to any process holding the token, which
is a smaller exposure than a network-reachable inference endpoint but the same door. The
requester has accepted the direction; the exact trust boundary is the builder's to
implement conservatively.

## 7. Sequencing

Each stage ships dark or harmless before the next changes placement.

0. **Prerequisite, as its own pull request.** Land the model-alias substrate cherry-picked
   from `feature/global-facade-routing` — `35f8bcf` + `6bab249` + `a39edf9`, ~763 lines across
   ~14 backend files (§12.2) — onto a `develop`-based branch. Stage 1's owner counts and
   §6.4's Class A channel both sit on top of it, and doing it separately is what keeps every
   later stage's diff reviewable.

1. **Truth.** Structured per-model records end to end; ceilings at both scopes from config;
   native counters where available; stop stripping hardware from the scheduling snapshot;
   capture TTFB and add `model` to `RequestEvent`; fix §6.11(1); extend `testdata/fakeengine`
   with observable per-model slot and queue state (§8.2); ship the two instruments in §8.1,
   because a stage whose output nobody can read is not a measurement. Ranking unchanged.
   Ship, and *measure the cluster* before any policy change.
2. **Constraint.** Free-slot constraint applied by the scheduler, so the proxy applies an
   already-constrained order; `(node, model)` reservations and the local ceiling check on the
   proxy's own dispatches, which covers single-owner models too (§6.4 Class A); observed
   `Retry-After`. This stage alone should fix "one node takes most of the traffic" without
   any learned value.
3. **Capability.** Observation channel, rate tables with concurrency normalization,
   predicted-seconds ranking, unknown-never-wins, stale-estimate optimism.
4. **Placement extras.** Context gate soft→hard, session affinity, agent-facing state,
   desktop display of slots and context.

Spike before stage 3 (throwaway, no tests, labeled): does closing the connection cancel
generation in Ollama, llama.cpp, and vLLM? Evidence exists that a disconnect cancels a
**queued** llama.cpp task (`server-queue.cpp`), while PAIR's own spec records that
cancellation of a **started** attempt is "unverified, plausible, engine-specific, and
never measured" (`nvpair-proxy/spec.md:495-512`). The answer bounds what any future reroute
could cost in wasted GPU work.

## 8. Verification

Evidence that the change worked, all obtainable from data this design already creates:

- **Dispatch distribution across owners** of multi-owner models: the least capable node's
  share should fall and the most capable unsaturated node's should rise, without any node
  blackholing another.
- **Wasted dispatch rate**: dispatches that fail before commit, and 429/503 counts. Should
  fall once saturation is a constraint rather than a discovery.
- **Per-node aggregate throughput** (tokens/s), which is what proves the concurrency
  normalization worked: it should be *closer to* the solo rate on busy nodes than
  per-request TPS is.
- **Prefix-cache reuse** (`prompt_eval_cached_count`, `n_prompt_tokens_cache`) before and
  after affinity.
- **Estimate quality**: predicted-vs-actual seconds, reported as error distribution, and
  the fraction of decisions made with unknown estimates.
- **Cross-process interop tests** for the new wire fields, including an older-node frame
  decoding as unknown rather than zero, and generation/redelivery behavior.
- Full gates: `make check`, `npm run dead-code:check`, `npm run service-contracts:check`.

### 8.1 Stage 1 needs an instrument, and one field that does not exist

Stage 1 is "ship the truth, change no ranking, measure the cluster" — so it needs a consumer,
or the stage means nothing. Checked against what exists:

**Already measurable, zero code.** The desktop bridge logs every relayed notification's
method *and params* and writes **every level, unfiltered** to `logs/nvpair.jsonl`
(`desktop/src/electron/service-bridge/modular-supervisor.ts:1175-1183`,
`desktop/src/shared/utils/log.ts:62-102,149-151`), so `proxy/request`'s `node_id`, `status`,
`duration_ms` and `ttfb_ms` (`nvpair-proxy/proxy.go:1524-1534`) already persist on every
request regardless of log level. The Jobs UI already shows per-`(node, model)` queued and
running counts (`WorkloadListView.tsx`, `NodeCardDetails.tsx:124`), which *is*
`in_flight_pair`. And the scheduler's order is visible from an always-on line
(`proxy.go:2989`) plus `slog.Info("emitted priority", "nodes", order)`
(`nvpair-job-scheduler/schedule.go:150`). That covers §8's dispatch-distribution and TTFB
metrics without touching code — with the caveat that a 100 MB rotating log is an audit feed,
not a metrics store, and must not become one.

**Not measurable today.** The new facts — ceiling, `in_flight_engine`, queue depth, context —
ride no wire type, no log line, no file, so nothing can falsify them against engine reality.
The proxy's own `priorityReservations` and `coolUntil` are invisible at **every** log level,
because no line prints them. And `scheduler:get-status` already returns exactly the interesting
structure — per-engine `emitted: [{id, pending, gpuPressure, rank}]`
(`nvpair-job-scheduler/manager.go:152-155`, `schedule.go:153-173`) — but has **no caller and
no broker relay**: it is reachable only by hand-piping JSON-RPC to a child's stdin.

**One missing field blocks the verification itself.** `RequestEvent` carries path and method
but **no `model`** (`nvpair-proxy/proxy.go:138-148`), so per-`(node, model)` TTFB and dispatch
splits cannot be made from the log feed — which is both §8's evidence and §6.6's observation
channel. Adding `model` is a wire change and belongs in stage 1. **[MY CALL]**

**Two cheap instruments, each with in-repo precedent** **[MY CALL]**, both in stage 1:

1. **One coalesced periodic debug line** dumping the applied snapshot with its rank values,
   the reservation ledger, and cooling stamps, plus `model` and the ordered candidate IDs on
   the routing debug line (extend `resolveCandidates resolved`, `proxy.go:2200-2202`, which
   today prints counts only). Precedent for coalesced periodic reporting is
   `nodeactivity.Reporter` (`proxy.go:483-504`); routing detail below info is required anyway
   (`nvpair-proxy/spec.md:707-710`), and operators are already told to flip to debug and
   capture (`docs/troubleshooting.mdx:174-176`). Because the desktop already captures backend
   stderr, this is a surface with no new plumbing.
2. **One read-only diagnostic RPC** on the proxy returning the capacity view, plus a broker
   relay for the orphan `scheduler:get-status`. The broker already holds the last full
   `Priority` including per-node ranks in memory (`cachePrioritySnapshot`,
   `broker.go:1935-1946`) and already answers `<engine>-proxy:get-status` itself
   (`engineproxy.go:577-586`), and the desktop already calls a read-only proxy method through
   the relay (`nodes/list`, `modular-supervisor.ts:1055-1067`) — so this is a `case`, not a
   subsystem. The TUI is an equally cheap caller (`nvpair-tui/ui/proxystatus.go:139-152`).

A desktop view stays in stage 4 as planned: (1) and (2) answer every §8 question without the
desktop deciding anything, which is the rule in §3.

Precedent that this whole shape is acceptable here: `node/activity` is a pure evidence channel
consumed by one internal worker and rendered nowhere
(`service-contract-exceptions.json:22`), and the `gpuUtilizationKnown` series shipped an
additive wire fact with the cross-version ranking behavior pinned **by test before anything
relied on the value** — verified by tests and logs, not screens.

### 8.2 What is provable today, and the one thing that is not

Checked against the existing suites. The **decision** half of every stage is already
testable with no new harness:

- Scheduler ranking is driven in-memory with frame-level assertions over real ingestion
  paths (`nvpair-job-scheduler/schedule_test.go:112,176`), and the interop twin feeds raw
  frames to the real scheduler binary (`tests/scheduler_interop_test.go:40,113`).
- The proxy's candidate order is **already model-parameterized**
  (`nvpair-proxy/priority_test.go:39-46,84`), and the reservation suite covers convergence,
  generation idempotency, and failover order (`nvpair-proxy/reservation_test.go`).
- Three independent placement oracles count which fake engine received a request, including
  one with two real cluster managers over mTLS
  (`tests/model_routing_interop_test.go:50`, `tests/scheduler_interop_test.go:274`,
  `tests/secure_inference_test.go:242`). The burst harness runs on a private port block and
  **cannot skip itself**, which is where the new tests must live: the pre-existing routing
  interop test vanishes silently when a default facade port is busy
  (`model_routing_interop_test.go:51-53`).
- Additive-field compat has an exact existing pair to copy — decode-as-absent-not-zero plus
  the consumer-side twin (`shared/schedulerwire/schedulerwire_test.go:14-23`,
  `nvpair-proxy/reservation_test.go:191-203`) — as does the frame-budget check
  (`nvpair-engine-manager/catalog_test.go:124-137`).

The gap is the **input**, and it is worth stating plainly: PAIR reads no engine slot or
queue surface today — there is no `/slots` or `/metrics` reader anywhere in `services/`. So
"engine-reported slot truth" ships verified against a fake, not against a saturated engine.
The honest mitigation is existing infrastructure: `nvpair-engine-manager/testdata/fakeengine`
is already a stateful fake engine with test-controlled residency (`/testctl/loaded`,
`testdata/fakeengine/main.go:32-42,536-539`); stage 1 extends it to carry per-model
`slots_total`/`slots_in_use`/queue depth so every capacity reader and the constraint itself
are tested against a fake with observable state, skip-free. **[MY CALL]** that extension is
part of stage 1, not an afterthought — the alternative is a stage-2 behavior whose only
evidence is a hand-written ranking table.

## 9. Risks

| Risk | Mitigation |
|---|---|
| A leaked in-flight count blackholes a node | Counts bounded by request lifetime with a maximum age; reconciled against engine counters where they exist; stale-estimate optimism eventually re-tests a node once it regains a slot |
| Learned estimate poisoned by load placement | Concurrency labeling; strict exclusions; unknown never wins |
| **Estimates are engine-asymmetric**: streaming llama.cpp/vLLM traffic may yield no token counts at all, so those nodes stay unestimated and permanently outranked by Ollama-served nodes | Resolved: PAIR injects `stream_options.include_usage` and strips the terminal usage chunk (§6.6, §12). Residual risk is a client that mishandles the injected round trip, so it needs an interop test |
| **Design lands against files from unmerged branches** | Resolved: targets `develop`; prerequisites land first, competing branches are rebased as a matter of standing practice (§12) |
| Payload size exceeds frame caps | Rank only multi-owner models with demand; paginate; keep the existing frame test green |
| 1 s scheduler cadence too slow for capacity | Proxy's sanctioned reservations cover the local burst; capacity-change events trigger recompute, as workload events do today |
| Oscillation across a tie | Hysteresis on the constraint; stable UUID tie-break retained; hysteresis retained on pressure |
| Divergence from `feature/global-facade-routing` | Reconcile before stage 2; one ledger, one catalog |
| **The `≥ 2 owners` gate fires on accidents and misses the real case**, because there is no model identity in `develop` (§6.2.1) | Rank only where co-ownership is provable: same-engine owners today, declared aliases when an identity layer lands (§12.2). Never rank on raw cross-engine string equality |
| **The load term evicts a warm model**: seeking an "ON but cold" node triggers a drain-and-switch on vLLM, replacing whatever was loaded (§6.5.2 C4) | Hard ordering `serving > empty > serving-something-else`, with the last a strict penalty; `starting`/`awaiting_model` never discounted (C3); eligibility gate stays ahead of scoring (C2) |
| **Ceilings treated as per-model where they are per-process** (llama.cpp `-np`, vLLM `--max-num-seqs`) | Two-scope record and a constraint that must pass at both (`EngineCapacity` / `ModelCapacity`, §6.2) |
| **Stage 1's honest output may be mostly "unknown"**, because the readable ceiling surfaces are absent where clusters actually run: an adopted Ollama exposes no concurrency surface, Strata exposes none, and llama.cpp `/metrics` is opt-in behind a flag PAIR does not set today. Then the §6.5 constraint fires only on engines where PAIR itself wrote the limit. | Establish per engine which surface is readable *before* sizing stage 2 (stage 1's measurement is exactly this). Where a ceiling is unknowable, ranking still benefits from §6.6's learned rates and §6.7's TTFB divergence, which need no ceiling at all |
| Trust boundary of the agent endpoint | Loopback only, per-user token, no inference path exposure |

## 10. Left to the builder

- Exact type and method names, and the exact frame names for §6.4's two classes (the split
  itself and what each carries are decided). **[OPEN]**
- Bucketing and decay constants, the stale-estimate optimism curve, sample floors,
  cold-load threshold. Ship values, document them as tunable. **[OPEN]**
- Storage layout for the persisted rate table. **[OPEN]**
- Token-count estimation method and the per-engine factors for it. **[OPEN]**
- Desktop presentation of slots and context (which surfaces, which chart). **[OPEN]**
- Test decomposition per stage; the interop cases named in §8 are required, the rest follow
  PAIR test style (`.agents/skills/pair-test-style/SKILL.md`).

## 11. Repository obligations for every stage

Go formatting on all changed files; SPDX headers on new files; additive wire changes with
old nodes decoding to unknown, never zero; no legacy fallback left behind; no routing
logic in TypeScript; broker relay, bridge, every consumer, tests, and docs updated in the
same change; `npm run service-contracts:write` for method changes (never edit
`desktop/docs/services-api.md` by hand); a bump declared per changed binary in the
`pair-release-intent:v1` block; `git commit -s`; `make check`,
`npm run dead-code:check`, and `npm run service-contracts:check` clean.

## 12. Decisions from the requester

Three questions were raised and all three are answered (§12.1). §12.2 records how the last
one — which model-identity layer ranking sits on — resolved once the branch's status was known.

### 12.1 Resolved

1. **Streaming usage injection is approved** — option (a). Ollama reports token counts on
   streaming responses; llama.cpp reports `timings` only non-streaming; vLLM reports `usage`
   only if the request asked for it. Left alone, llama.cpp and vLLM nodes would stay
   permanently unestimated under streaming traffic and "unknown never wins" would become a
   permanent ranking penalty on those engines regardless of hardware. PAIR therefore injects
   `stream_options.include_usage` into OpenAI-dialect streams that did not set it, and strips
   the resulting terminal usage chunk so the client receives exactly the stream it asked for.
   The full rules are in §6.6.
2. **This design targets `develop`, so a pull request can be opened against it.** The
   working-tree GPU-provenance edits (`gpuUtilizationKnown`,
   `services/shared/noderec/gpuutilization.go`) are the same telemetry channel this design
   extends and the same provenance discipline §6.3–§6.4 cite; whether they arrive as a
   merged prerequisite or as part of this branch, they land first and this design builds on
   them. Competing work that reaches `develop` first — `feature/global-facade-routing`
   above all, since its cluster router joins the reservation ledger and orders hops from
   `PriorityList()`, i.e. the machinery of stages 2 and 4 — is handled by updating this
   branch until its conflicts are gone. That is already the standing practice here, because
   pull requests are not merged quickly, and it is accepted as ongoing cost rather than a
   risk to design around. **[MY CALL]** where a conflict is not mechanical, the reservation
   keying in §6.5.1 wins and the router is adapted to it, since stage 2's per-`(engine,
   model)` ledger is the reason that key exists.
3. **Total saturation answers `429 + Retry-After`, not a silent hang.** Chosen over keeping
   today's behavior (wait up to 10 minutes, demote every healthy owner for being busy, then
   502) and over 502 outright, on the ground that a known-full cluster is backpressure rather
   than a failure. The guardrails are in §6.9: only when every owner is *known* to be at
   capacity, never on an unknown ceiling, with `Retry-After` computed rather than hardcoded.
   This is a user-visible behavior change and is called out for the changelog.

### 12.2 Open: which model-identity layer does ranking sit on?

Raised after §12.1 was resolved, by the review in §6.2.1. It is the only remaining question,
and it decides whether stage 3 ever fires on a real cluster.

`feature/global-facade-routing` turns out to hold the identity answer, not just a competing
router: operator-declared `ModelAlias` records plus three-pass resolution (exact → per-engine
normalization → alias) and a `(nodeID, engine, nativeName)` provider key. If ranking ships on
`develop`'s current string equality, the `≥ 2 owners` gate will be satisfied mostly by
accidents — `--served-model-name` collisions, case variants, a manual entry double-counting
its own discovered record — and will miss the one configuration the feature exists for: one
model deliberately duplicated across heterogeneous engines.

Three ways out:

- **(a) Land or merge that branch's alias layer first, and build ranking on declared names.**
  The only proposal in the repo that crosses the Ollama/GGUF/vLLM-alias gap, already
  implemented and documented. Cost: a ~14k-line unmerged dependency in front of stage 3, and
  its own notes say the ledger key's granularity is still open, so §6.5.1 has to be settled
  with it rather than against it.
- **(b) Land a minimal identity layer inside this design** — the `(node, engine, nativeName)`
  provider key plus a declared alias carrier — deliberately in the branch's shape so that
  branch rebases onto it. Cost: two implementations of one idea until they converge, and
  operator-visible alias configuration becomes part of *this* change's scope.
- **(c) Scope stage 3 to same-engine owners only.** No identity work, no new operator
  surface, and it is never wrong. Cost: ranking never fires across engines, which for a
  mixed cluster means it mostly does not fire.

**[MY CALL]** (a) if that branch is going to land anyway — one ledger, one catalog, one
identity story, and this design gets the harder half for free; otherwise (b), because (c)
ships a capability router that is silent on exactly the clusters the design was written for.
What only the requester can answer is the branch's fate and appetite: is
`feature/global-facade-routing` on its way to `develop`, blocked, or superseded — and is it
acceptable for this work to depend on it?

**Answered: the branch is blocked with an unknown merge timeline, and the requester will
accept depending on it.** That changes the shape of the recommendation, because the measured
cost of depending on it is not the 14k lines — it is 763:

| | files | insertions |
|---|---|---|
| Whole branch (`origin/develop...origin/feature/global-facade-routing`) | 105 | 14,367 |
| Identity substrate only — `35f8bcf` aliases on the node record | 2 | 79 |
| `6bab249` persist them in `node-settings` | 3 | 308 |
| `a39edf9` announce/track them through engine-manager and the scanner | 11 | 376 |
| **Total needed** | **~14** | **~763** |

Everything else in the branch is the cluster router itself (its tests alone are ~2,200 lines),
the desktop alias editors, broker router supervision, and docs — none of which stage 1–4 needs.
Two facts matter for the choice. The branch is **0 commits behind `develop`** and was rebased
onto its tip, so staleness is not the objection. And those ~14 files are precisely the ones
this design must edit: `noderec.go` (+70, the `Aliases` field and its `Equals` handling),
the scanner's peer-inventory path (which is exactly §6.4's Class A channel), engine-manager's
`/v1/models` surface (§6.3), `proxy.go` (+174), `broker.go` (+182). Working in parallel on the
same 14 files guarantees the conflict we are trying to avoid.

**[MY CALL]** therefore: do **not** base this work on the blocked branch. Cherry-pick those
three commits onto a `develop`-based branch and land them as a small, independently
reviewable prerequisite — the alias substrate is backend-only, so it needs no renderer change —
then build stages 1–4 on top. Reasons: a 763-line backend PR is reviewable while a 14k-line PR
that also contains the disputed router is not; it flips the dependency, because when the
blocked branch returns it rebases onto the identity layer that is already merged instead of
the reverse; and it keeps this design's staged, dark-ship PRs small, which is the only shape
with a chance of landing while upstream is slow. Keep the shapes byte-identical to the branch
so whichever side rebases second does it mechanically. For measuring on a real cluster before
any of it merges, keep a local branch that merges the full feature branch — measure there,
ship from `develop`.
