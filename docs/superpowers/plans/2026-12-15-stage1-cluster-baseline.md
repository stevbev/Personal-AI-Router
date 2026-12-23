<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage-1 cluster baseline — measurement record

Run date: 2026-12-18. Guided run per
[`stage1-baseline-runbook`]; executed task-by-task on branch
`feat/routing-capacity-truth` after Tasks 1–13 review. Hub node: **arcturus**
(Apple M2 Max, macOS, branch build via `npm start`, debug logging). Peers ran a
custom build incorporating the local-custom-engine and global-routing-facade
branches over a pre-capacity services base (Services v2.15.0-era): **canopus**
(Windows 11), **sirius**, **sagittarius** (macOS), **bellatrix** (Windows),
**stb-mbp** (macOS).

This record is stage-2 evidence: what the stage-1 directory, capacity reader,
ownership gate, and proxy actually do on real hardware — including where they
cannot, because the cluster could not produce the state.

## Topology and directory facts (Phase 1–3)

- Six nodes visible on the hub; discovery, remote engine-status sweeps, and
  capacity enrichment operate at their published cadences with zero wire errors
  between the branch build and the v2.15.0-era peers.
- Test model: `mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M` loaded on **two owners**:
  - **arcturus** (branch build): record carries `modelsByEngine`,
    `loadedByEngine`, and `capacityByEngine` with `slotsTotal=4`,
    `slotsShare=4`, `contextPerSlot=32768`, `loaded:true`, `downloaded:true`,
    fresh `observedAtUnix` (30 s sweep).
  - **canopus** (old custom build): name list only (`modelsByEngine.llamacpp`),
    **no capacity map at all** — R35 deferral regime row 2, on real hardware.
- The user-facing `custom` engine models (`unsloth-ud-iq4_xs-v31`,
  `qwen4-35b-a3b-*`) appear in peers' `modelsByEngine` and are therefore
  directory-visible; they simply carry no capacity rows. The spec §9 worry —
  real traffic behind entirely non-reporting interfaces — is **narrower than
  feared**: name lists carry the models; only capacity truth is absent.

## Mixed-version coexistence (Phase 1) — PASS with one negative finding

1. **Old-peer records accepted**: all five old-build peers hold records on the
   branch hub (`identityVerification: pinned`), `modelsByEngine` maps route
   through the per-engine channels, and nothing is inferred from any flat union
   (Task 13's deletion is inert to old peers by design — they never sent the
   key the new build reads).
2. **Per-engine lists route**: live proof — a request for the test model
   resolved `candidates=2 eligible=2 candidate_ids=[arcturus canopus]`, with
   canopus present purely via its name list (no capacity rows).
3. **No `no node advertising` false rejects** for served models at any point.
4. **Not re-checked after update** — the run stopped with peers un-updated
   (post-update spot check skipped by user decision; the transition is covered
   by the interop tests and CI instead).

**Negative finding F1 (rolling-upgrade hazard, corrected after peer-log
root-cause):** a burst against the two-owner model produced correct
least-in-flight *routing* across the two advertising owners — the hub kept
four attempts local and forwarded
4 to canopus — but every request the old-build peer held went to a
client-visible hang. canopus's ingress logs prove the requests **arrived and
were forwarded to its local engine** (`cluster ingress upstream error
target=127.0.0.1:8081 err="context canceled"` within 35 ms of the hub's
cancels); canopus's engine reported installed/enabled/running/healthy
throughout. Later tests completed via the same path: one request **200 in
2.6 s**, one **200 after 71.9 s**, one never within 120 s. The failure class
is therefore *not* transport (new→old mTLS forwarding is verified working) but
the **old-build owner's cold/slow engine with no telemetry**: with no capacity
map, the hub cannot exclude the peer, cannot see its load or wake state, and
waits silently while the engine holds the connection. Stage-2 sizing must
assume deferral-regime owners are latency-capable by hundreds of ms to
tens-of-seconds-or-worse, with no signal to gate on.

## Dispatch behavior (Phase 3)

- **Multi-owner routing**: verified live (candidates, eligible, and selection
  across the capacity-row owner and the name-list owner; failover log shows
  `target=127.0.0.1:8081` and `target=192.168.67.160:8080`).
- **Spread shape (finding M8)**: a 4-request parallel burst with ≥3 hub slots
  free routed approximately 1:3 hub:canopus. A deferral (no-capacity) owner is
  treated as roughly *equal* to the capacity-backed owner — no
  fill-capable-first behavior. Recorded as-is; stage 2 decides whether this is
  the desired constraint.
- **Clean dispatch-share table**: **NOT MEASURED — cluster-limited.** The only
  available second owner was the old-build node whose engine responded in
  2.6–72+ s; a responsive two-owner share needs both nodes current, and the
  run stopped before updates. The distribution decision machinery is proven;
  steady-state share and per-owner ttfb percentiles are not.
- **Peak vs ceiling**: hub-side `observedPeak` map (reporting only — no
  gating ships this stage) tracked concurrency per
  owner correctly — `arcturus peak=1`, `canopus peak=2` for the test model,
  both within `slotsTotal=4`; `cooling=null`, `reservations=[]` throughout;
  **no peak-above-ceiling events** (the stage-1 bug tripwire) observed. The
  8-wide burst's own snapshot window is embedded twice-escaped in relayed
  broker lines and was not tabulated (harness gap, below).
- **Unowned rejection**: `502` with
  `reason="no node advertises requested model"`, `candidates=0 known=2`, and
  **zero engine traffic** for the request — counted, honest, no queue.

## Sleep observation R28 (Phase 4) — CLEAN NEGATIVE, by mechanism

PAIR launches managed llama.cpp with `--sleep-idle-seconds 300 --metrics`
(manifest `fixed_args`). In a joined cluster the sleep path **never fires**:
peer `/health` keepalives are forwarded into the local engine at 2–3 per
minute sustained (85–109/hour measured), and the hub capacity rows showed
`loaded:true` with `slotsInUse:0` ~3 h after the last inference — a 95 ms wake
confirmed the model never left memory. Therefore:

- The R28 stale-`loaded` race is **unreachable on joined nodes** as currently
  instrumented; sleep semantics are single-node/isolated-engine
  infrastructure.
- If stage 2 wants idle-sleep to matter, keepalive probes must be exempted
  from the idle clock or idle must be measured per inference-touch.

## Coverage table (capacity reader, real hardware)

| regime | state | evidence |
| --- | --- | --- |
| llama.cpp, capacity-reporting owner | measured | `slotsTotal=4`, loaded+downloaded rows, fresh timestamps, 30 s cadence (hub) |
| old-build peer (pre-capacity) | measured | name-list-only record; routing via R35 deferral verified live |
| `custom` (non-reporting) engine models | directory-visible | present in `modelsByEngine`; no capacity rows; routable only from owning node's build |
| cold row (downloaded, unloaded) | **not measured — cluster-limited** | would require a second unloaded GGUF in the managed cache; run stopped before |
| Ollama (no-op reader) | not measured | cluster limitation accepted; expected finding ("reports nothing") from unit coverage only |
| sleep/wake rows | measured (negative) | never fires in-cluster (above) |

## Operational notes (for the next run)

- `collect-logs.ps1` requires the collector binary or module beside it — it
  fails on Windows nodes without a Go checkout. Workaround used: copy
  `%LOCALAPPDATA%\Nvidia Corporation\Personal AI Router\logs\*` directly.
  Worth a script fix (fallback to raw-copy) in a later change.
- Service-bridge relayed broker lines double-escape embedded JSON
  (`engines="…\"…"`); a robust tabulation harness must unquote once per
  nesting level. Analysis code for this run lives only ad hoc — fold the
  parser into `scripts/` before the next measurement run (OBL-31).
- Dispatcher endpoint mapping: per-engine facades listen locally per engine
  (`--backend llamacpp` → 8080, ollama → 11434, lmstudio → 1234, vllm → 8000);
  `--list-models` without `--backend` queries Ollama only and honestly 503s
  when that engine has no backend.

## Evidence locations

- Hub debug stream: `nvpair.jsonl` under
  `~/Library/Application Support/Nvidia Corporation/Personal AI Router/logs/`.
- canopus bundle (old-build state preserved pre-update): `~/_testing/pair-canopus-logs/`.
- Full rulings, measurement IDs, and OBL list: SDD ledger
  `progress.md` (entries T14-M1…M9, T14-F1/F2, R41, R35 table).

## Verdict for stage 2

Stage 1's load-bearing claims held on hardware: capacity rows arrive fresh and
complete from reporting engines; the owner gate prefers capacity-backed
evidence and defers correctly to name lists; the in-flight ledger balances
owners and `observedPeak` reports concurrency per owner honestly — but
capacity-gated admission is stage 2 by plan (OBL-27), so nothing in stage 1
filters on ceilings;
rejections are honest and counted; no queue was observed anywhere. The two
open evidence gaps are both cluster-limited, not code-suspect: a clean
two-owner dispatch-share (needs both owners current) and cold-row emission
(needed an unloaded cached model). The single real defect-shaped finding is
F1's mixed-fleet hang: **old peers are routable but unmeasurable, and the new
proxy has no timeout policy that saves clients from their engines.** Stage 2
should size constraints assuming deferral-regime owners with multi-second
first-byte tails and carry F1 into the changelog as rolling-upgrade guidance.

## Stage 2 — Constraint checkpoint (Checkpoint 1)

**Status: PENDING — fleet-prep runbook recorded; no numbers exist yet.** When a
metric cannot be run, it is recorded here as an unknown with the reason, never
skipped silently. Per the plan (Task 17), a failing metric stops stage 3.

### Cluster roster (record state BEFORE any numbers — plan Step 1)

| Role | Node | Build | Engine | Notes |
| --- | --- | --- | --- | --- |
| Hub | arcturus | branch dev instance (user-run) | llama.cpp facade :8080, ollama :11434 | macOS |
| Second owner | Debian node (Turing) | branch build, headless | managed llama.cpp, test model | see fitness below |
| Not participating | canopus + busy peers | old build — DO NOT UPDATE | custom engine / strata (branch lacks) | mixed-fleet members by circumstance |

Ollama / vLLM / LM Studio capacity rows: **recorded unknowns** at this
checkpoint (R-D permits; two llama.cpp owners are the stated minimum).

Second-owner node fitness (verified 2026-12-23): Debian amd64, Quadro T2000
Max-Q 4 GB (sm_75), driver 620.70.10 (CUDA UMD 13.5, backward-compatible with
the manifest's b11146 ubuntu-cuda-12.8 artifacts). The b11146 release build
carries `75-virtual` PTX (ggml-cuda default arch set) → works via first-run
JIT. Test model `mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M` ≈ 0.4 GB weights +
≈ 96 MB KV per 8K slot → `--parallel 4` fits with headroom despite the
gnome-shell display co-tenant. First engine launch after install is slow
(PTX JIT) — **warm up before any timed run** or cold-JIT lands in the TTFB
medians.

### Runbook (Debian second owner)

1. Prereqs: git, `jq`, Go ≥ 1.25 (`docs/building.mdx`).
2. `git clone -b feat/routing-capacity-truth`, then stage the standalone
   bundle: `make build-services` (binaries → `services/build/bin/`).
3. Start headless via the terminal interface — it supervises its own broker
   (`docs/building.mdx` §Run Without the Desktop Application):
   `./build/bin/nvpair-tui`.
4. Pair to the hub from the TUI's cluster nodes view (invite/approve).
5. Add the managed llama.cpp engine, load the test model, let it warm once.
6. Verify the peer emits capacity rows (hub-side `routing/diagnostics` or the
   directory rows; TUI node detail also shows the per-engine rows).
7. Fill the roster table above (builds, facades, `--parallel` values) — first
   commit of the checkpoint record.

### Measurement steps (fill at run time)

- **Dispatch distribution (plan Step 2):** 4–8 concurrent burst, model
  resident on hub + Debian while hub is loaded-but-free; tabulate
  `node scripts/routing-baseline.mjs`. **Method deviation (recorded):** the
  stage-1 T14-M8 1:3 skew baseline was measured hub↔canopus; this run is a
  different hardware pair, so the comparison is directional (skew falls, no
  node blackholed), not same-pair. Value: ______
- **Saturation (plan Step 3):** single-owner `--parallel 1`, N=3 clients →
  429s with sane `Retry-After` (never 502; exhaustion answers 503), zero
  cooldown demotions. Then brief scanner kill on the owner → NO 429s, waits
  resume. Values: ______
- **Sleep maturity (plan Step 4):** 15 min idle, keepalives flowing →
  `--sleep-idle-seconds` matures on the joined node. Value: ______

### Tooling cautions carried into this run

- `routing-baseline.mjs` totals: count model-tagged 429 rows that lack
  `node_id`; skips are NOT passes (name every skip class, incl. port-1234
  conflicts).
