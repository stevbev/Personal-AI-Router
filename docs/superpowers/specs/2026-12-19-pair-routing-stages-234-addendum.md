<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stages 2–4 addendum — amendments from the stage-1 live run

Design doc for implementing routing spec §7 stages 2, 3, and 4. The base design
is `2026-12-13-pair-routing-capability-and-capacity-design.md` (the **spec**);
this addendum carries only what changed since it was written — decisions and
findings — and closes some items it left open. Where this document and the spec
disagree, this document wins; everything else in the spec stands as written,
including its `[YOURS]` acceptances and `[MY CALL]` proposals.

## 1. Requester decisions (2026-12-19)

- **All remaining stages ship on one branch/PR**: stages 2 (Constraint), 3
  (Capability), and 4 (Placement extras) all land on
  `feat/routing-capacity-truth` alongside stage 1. The requester chose
  this over the spec's per-stage PR sequencing with knowledge of what that
  sequencing bought (per-stage dark ships, per-stage measurement gates,
  smaller review units). Mitigations that replace what per-PR staging gave:
  1. **Stage-grouped commits in spec order** — every Constraint task lands
     before the first Capability task; reviewers can review stage slices.
  2. **On-branch measurement checkpoints**: after each stage group completes,
     the live cluster is re-measured with the §8 verification metrics before
     the next stage group starts. A checkpoint failure stops the next stage,
     exactly as a failed dark-ship would have.
  3. The **single release-intent block** covers the union: the 429 status
     change (§6.9), agent-facing state exposure (§6.12), and every touched
     binary. Changelog prose must describe the final shipped behavior, not
     per-stage behavior.

## 2. Amendments from the stage-1 baseline
(recorded in `docs/superpowers/plans/2026-12-15-stage1-cluster-baseline.md`
and the SDD ledger; T14-* IDs refer to it)

1. **One primitive closes two spec items.** The §6.3 sleeping-model race and
   the measured F1 hang (old-build engine held forwarded requests 2.6–72+ s
   with zero bytes; clients ate full timeouts) are both *proxied reads that
   can park silently on an engine*. **Amendment**: stage 2 builds one
   **bounded per-request timeout on proxied engine touches** (capacity reads
   and inference attempts alike); inference-attempt holds feed the same
   failover path so a silent engine is excluded, not waited on. The old-build
   tail stays invisible to no one afterwards.
2. **M8 (spread equality) is the spec's target, confirmed on hardware**: with
   free slots at the capacity-backed owner, 1 of 4 requests went local and 3
   to a no-capacity peer. Stage 2's scheduler-side constraint (§6.5, §6.11(3))
   is the fix; §8's "least capable node's share should fall" is the
   verification.
3. **Class A "replace in place" means precedence, not deletion.** The stage-1
   R35 ruling (recorded permanent) keeps the three per-engine name maps as
   deferral carriers for peers that publish no capacity map. The owner gate
   already reads structured entries first with name-list deferral; stage 2
   does **not** delete the maps. Any task phrased as "delete the four name
   lists" is out of scope permanently.
4. **Keepalive defeats sleep — proposed fix.** Measured: peer `/health`
   keepalives are forwarded to the local engine ~2–3×/minute, so
   `--sleep-idle-seconds` never matures on a joined node and stage 3/4's
   residency logic (load term, §6.10, §6.8) operates on engines that are
   always warm. **Proposal [MY CALL — requester may veto at plan approval]**:
   in stage 2, the proxy answers keepalive `/health` from cached
   `local backend` state instead of forwarding it, restoring honest idle
   semantics. Risk: `loaded` rows begin flipping with real sleep — which is
   exactly the signal the later stages need, and Class A already carries
   `loaded`.
5. **`observedPeakPair` is unbounded until proxy restart** (ledger OBL-32).
   Bound it before stage 2's checkpoint as an idle-TTL drop (resolution 4.1);
   peaks stay advisory and proxy-local — they never become a scheduler input.
6. **Measurement plumbing first**: fold the baseline's log-tabulation parser
   into `scripts/` (OBL-31) as stage 2's first task — every checkpoint,
   including §8's dispatch-distribution metric, depends on it.
7. **Cluster readiness**: stage-2+ checkpoints need a responsive second
   llama.cpp owner, so peer nodes must be updated to branch builds before the
   first checkpoint (the mixed-fleet state is now fully recorded and no
   longer needed live; keep the canopus log bundle until merge).

## 3. Scope, by stage (spec task seeds; citations normativity)

**Stage 2 — Constraint.** §6.5's hard pre-scoring constraint in the
scheduler; §6.5.1's per-`(engine, model)` re-keying (generation mint,
reservation clearing, broker dedupe, respawn repush, reservations keyed
`(node, model)` with the process-wide node total retained for
`expected_concurrency`); hysteresis + bounded exploration discount inside
predicted-seconds (curve `[MY CALL]`); never-empty rule kept verbatim;
§6.11(1–4) (cooldown trigger vs saturation, observed `Retry-After`,
`reserveCandidate` ceiling check on Class A, delete `NodeRank.Rank`);
§6.9 single-owner in-flight throttle + **429 when every owner is *known*
saturated** (unknown ceiling still waits; release-intent bullet required);
Class A event wake on `engine:models-changed` for peer-visible residency;
amendment-1 timeout primitive; amendment-4 keepalive-from-cache;
amendment-5 peak-pair bound as an idle TTL (advisory only per 4.1);
OBL-31 parser; per-key `schedulerwire` snapshot identity (stage-1 plan
marked it stage 2); provider key `(nodeID, engine, nativeName)` plus
manual/discovered dedupe **before** the per-key ledger (resolution 4.5);
OBL-20 scanner-emit fix off `peerMu` (resolution 4.3); generation-scoped
`saturated` + `retryAfter` fields on the priority frame (resolution 4.4);
vLLM per-model capacity rows and the LM Studio reader (R-B).
**Checkpoint 1**: §8 dispatch distribution + 429/502 counts + wasted
dispatch rate on the updated cluster.

**Stage 3 — Capability.** §6.6 observation flow proxy→broker→scheduler with
the exclusions list; streaming `include_usage` injection with the strip-back
rule (interop test against a real streaming client is a hard requirement,
not optional); EMA buckets + contention fit + published `samples`; §6.5
predicted-seconds ranking replacing `pending + gpuPressure` (one function,
two scopes; node-wide path keeps model terms absent); unknown-never-wins;
`C1–C4` load-term rules including the strict `ON-but-serving-elsewhere`
penalty — which requires `enabled/awaiting_model/serving_model` to travel
cross-node (new Class A/B payload work); §6.7 external-load detection
(`in_flight_engine − in_flight_pair`, TTFB divergence in aggregate only);
§6.4 Class B ~2 s counter fetch.
**Spike before stage 3** (spec-mandated, throwaway, labeled): does closing
the connection cancel generation in llama.cpp (measurable on the hub now),
Ollama, vLLM (only if engines run for the checkpoint; otherwise recorded
unknown).
**Checkpoint 2**: per-node aggregate throughput vs solo rate; estimate-error
distribution; fraction of decisions with unknown estimates. Runs against
the R-D multi-engine cluster; stand-up is a planned task in this group.

**Stage 4 — Placement extras.** §6.10 context gate soft→hard (token estimate;
llama.cpp `/tokenize` only; never a tokenizer dependency); VRAM cold-load
gate on `total − used_known` with known-ness flag (**[OPEN] spec: build it or
skip it** — proposal [MY CALL]: build it gated on `downloaded && !loaded`
rows only, since stage 1's cold rows make it actionable); slot/context
fields surfaced on federated `/v1/models` incl. enriched `owned_by:"pair"`
entries; §6.8 session affinity (`prompt_cache_key` → `x-session-id` →
bounded first-N-bytes hash; proxy-front-rotation rule; evidence via
`prompt_eval_cached_count`/`n_prompt_tokens_cache`) — **[OPEN] queue-position
preemption: proposal is skip** (no referent yet by §6.9.1 logic);
§6.12 agent-facing read surface: loopback, per-user token, models × nodes ×
free slots × context with sample counts and unknown markers, frame-cap
pagination — **resolves the user's "availability endpoint" ask inside this
branch**, per-engine scope only, no merged cross-engine catalog (R-C); **[OPEN] token UX: proposal — read-only token shown once in
Settings → Service with rotate/revoke, no network exposure.**

## 4. Builder-check resolutions (coordinator's calls, 2026-12-19)

A builder check against spec+addendum surfaced nine questions; five were
decidable here and are settled as follows. The remaining four were requester
decisions, answered 2026-12-19 and recorded in §5.

4.1 **`observedPeak` is advisory, proxy-local, never a ceiling.** It never
counts as a *known* ceiling for the §6.9 429 gate and gets no proxy→broker→
scheduler path in this branch. Unknown-ceiling owners stay unconstrained by
the scheduler **per spec** (§6.3 unknown-ceiling policy) — so amendment 2's
claim about M8 narrows honestly: stage 2's scheduler constraint fixes the
spread across *known-ceiling* owners only. A peak of 0 (fresh restart) means
unconstrained, never blackholed. The unbounded-growth fix is an idle TTL drop
(entries untouched for one hour); a live peak never rotates out.

4.2 **Amendment 1 splits into two primitives; no new bound where capacity is
unknown.** (i) *Capacity reads*: per-model proxied reads get a bounded
timeout with **row-granular staleness** — one hung `/slots?model=` ages that
model's row toward unknown; the sweep publishes the other rows normally. The
"failed sweep publishes nothing" whole-sweep behavior is retained for
connection-level failure only. (ii) *Inference attempts*: the discriminator
is the Class A counter set. On a **known-ceiling** node reporting free slots
but returning zero bytes, silence past `T = max(45 s, 4 × rolling TTFB for
that node+model)` fails the attempt and stamps the genuine-unresponsive
cooldown (§6.11(1) forbids the stamp only for *known-saturated* nodes —
silent-and-empty is exactly the no-response evidence the demotion is for).
On **unknown-ceiling** nodes nothing changes: the existing 180 s
first-content cap plus failover governs, because a cold load genuinely
cannot be told from a queue wait from outside the engine, and §6.9 requires
waiting. F1's client-facing harm shrinks via 4.4's backpressure and honest
changelog instead of a blind bound.

4.3 **The shipped single 2 s directory channel IS the §6.4 transport.**
Stage 1's implementation (ceilings and counters on the directory channel,
delivered to proxy/TUI/scheduler, receipt-time aging) supersedes the spec's
two-channel split; building the second channel now would be a redundant
subsystem. Spec §6.4/§5 Class-A/B wording is restated accordingly: stage 3's
"Class B fetch" task shrinks to *carrying the new facts* (KV-cache usage,
`enabled/awaiting_model/serving_model` for C1–C4) on the existing channel.
Consequence accepted: **OBL-20 becomes stage-2 work** — the scanner must stop
emitting capacity into a synchronous stdio write while holding `peerMu`, now
that the cadence is 2 s per node.

4.4 **The 429 is the scheduler's decision, executed by the proxy.** The
scheduler is the only process holding both the owner set and ceilings, so the
per-`(engine, model)` priority frame gains two generation-scoped fields
(§6.5.1 rules apply): `saturated` (true only when *every* owner has a known
ceiling and zero free slots — unknown never implies saturated) and a
`retryAfter` hint. The proxy 429s only on that marker and echoes the hint in
`Retry-After`; stage 2's hint is `queue_depth × default_service_time` with
`default_service_time` a small engine-class table [MY CALL], refined from
observed service time once stage 3's estimates exist. No hardcoded `"1"`
survives.

4.5 **The `(nodeID, engine, nativeName)` provider key and manual/discovered
dedupe land in stage 2, before the per-key ledger.** §6.2.1 calls it worth
adopting regardless, and owner counts are load-bearing the moment stage 2
mints per-key reservations and the `saturated` marker — a manual entry
shadowing a discovered record double-counts one GPU and can make "every
owner full" true about half-empty hardware (anti-goal #1 by a side door).

## 5. Requester decisions from the builder check (2026-12-19)

R-A **Cross-engine identity is out of scope for this branch.** Routing
identity is same-engine name equality: stage 2's keys are
`(engine, nativeName)`, and owner counts, reservations and the `saturated`
marker are per-engine facts. The spec §12.2 fallback (option (c)) is
accepted here knowingly, and the changelog states that PAIR does not
connect a model across engines. Any future alias layer resolves *before*
these keys, so adopting it later re-keys nothing. The dormant alias
substrate (storage without resolution) stays as it is — not extended, not
deleted (its dead wire constants are already OBL-32).

R-B **Capacity coverage: llama.cpp (shipped) plus vLLM per-model rows plus
an LM Studio reader land on this branch**, as stage 2 reader tasks — the
constraint system constrains only what reports, and the requester wants
more than llama.cpp covered. vLLM's rows come from state the reader
already fetches (one model per process, so the rows are the served model
carrying the counters' slot usage); LM Studio needs a new reader (native
API / `lms`). Custom engines and Ollama keep reporting unknown;
custom-engine detection stays a follow-up. The changelog states coverage
per engine.

R-C **The availability endpoint ships per-engine** (§6.12 surface:
loopback, per-user token, models × owning nodes × free slots with
unknown-markers and frame-cap pagination). No cross-engine merged catalog
on this branch — it would need the blocked global-facade-routing catalog,
and R-A identity is its precondition anyway.

R-D **Checkpoints run against a full multi-engine cluster.** Checkpoint 1
may run on the two branch-build llama.cpp owners. Before checkpoint 2 and
the stage-3 spike, the cluster gains branch-build Ollama and vLLM owners
(and LM Studio wherever a checkpoint host runs it); metrics whose engine
is not stood up are recorded as explicit unknowns, never guessed. Cluster
stand-up is a planned task in the stage-3 group, not an ad-hoc
prerequisite.

## 6. What the builder still must not do

- No PAIR-managed queue (§6.9.1 decided; reopen conditions only).
- No deletion of the three name maps (R35 permanent).
- No capacity inference — read facts or report unknown (R41 class rules;
  sweeps and this design's new fetches must never wake engines).
- No rerouting of work already accepted by an engine (spec §3).
- VRAM occupancy never ranks (§6.10 [YOURS]).
