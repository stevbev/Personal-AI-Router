<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# nvpair-job-scheduler

## Purpose

Ranks the cluster's nodes least-loaded-first and publishes that ordering to the
routing proxies. It is the **priority** input to proxy auto-routing: the proxies
own the actual per-request decision, and this component only tells them what
order to prefer.

The ranking combines node-wide pending workload with a coarse, smoothed GPU
pressure signal. It is not VRAM-capacity- or latency-aware.

## Communication

Bidirectional newline-delimited JSON-RPC 2.0, one object per `\n`. Stdio by
default; `--ipc <path>` switches to a Unix domain socket or Windows named pipe.

The scheduler is supervised by `nvpair-ui-broker`. It holds no listening socket
of its own and never talks to another node — it consumes the broker's cluster
view and hands rankings back for relay to the proxies.

## CLI flags

| Flag | Default | Description |
| --- | --- | --- |
| `--ipc <path>` | _(stdio)_ | IPC endpoint: Unix socket or Windows named pipe |
| `--interval <duration>` | `1s` | Reconciliation cadence; floor is `200ms` |
| `--log-level <level>` | `info` | One of `error` / `warn` / `info` / `debug` |
| `--version` | | Print version and exit |

## Inputs

The broker forwards these notifications:

| Notification | Effect |
| --- | --- |
| `discovery:nodes-changed` | Replaces the eligible node set |
| `workloads:upsert` | Adds or updates a workload in the catalog |
| `workloads:remove` | Drops a workload from the catalog |
| `scheduler:telemetry` | Updates one node's maximum GPU utilization and sample age |

A workload counts as pending when its state is `queued` or `running`. Pending
work is attributed to the node in its `scheduledOn` field; work that has not been
placed yet counts toward no node.

## Ranking

Fresh maximum-GPU utilization is smoothed with an EWMA (`alpha = 0.35`) and
mapped to pressure units: 0 below 40%, 1 from 40–69%, 2 from 70–84%, and 3 at
85% or above. Downward transitions use 35%, 65%, and 80% thresholds to avoid
rank thrash. Invalid, missing, or older-than-10-second telemetry contributes a
neutral pressure of 1.

Nodes are sorted by `pending + gpuPressure`, then lower GPU pressure, then
stable node ID. Pending counts include **all** engines together, so work through
one facade affects every other facade's ordering.

Rankings are recomputed when the node set, catalog, or effective pressure
changes, and reconciled on the interval timer. A ranking is only emitted when
the order, pending counts, or pressure actually changed.

## Output

One `schedule:priority` notification per engine (`ollama`, `lmstudio`,
`llamacpp`):

```json
{
  "jsonrpc": "2.0",
  "method": "schedule:priority",
  "params": {
    "engine": "ollama",
    "nodes": ["node-a-uuid", "node-b-uuid"],
    "ranks": [
      { "id": "node-a-uuid", "pending": 0, "gpuPressure": 0 },
      { "id": "node-b-uuid", "pending": 3, "gpuPressure": 2 }
    ]
  }
}
```

The broker relays each snapshot to the matching proxy as `node/set-priority`.
All engines currently receive the same node-wide ordering; the per-engine
envelope exists so the routing contract can diverge later without a wire change.

Each proxy then adds its own reservations for in-flight requests whose workload
feedback has not arrived yet, so a burst of concurrent requests does not all
pile onto the node that was least-loaded at ranking time.

## Per-key model ordering

Alongside the node-wide ranking the scheduler emits one
`schedule:model-priority` frame per `(engine, model)` key that has demand. The
frame is that key's constrained order — the owners that serve the model, in the
order the proxy should prefer for it:

```json
{
  "jsonrpc": "2.0",
  "method": "schedule:model-priority",
  "params": {
    "engine": "ollama",
    "model": "llama3:8b",
    "nodes": ["node-b-uuid", "node-a-uuid"]
  }
}
```

A key's frame is emitted only when all of these hold:

- **Demand** — a pending catalog workload for the key now, or a previous
  emission within the 60-second demand window. A key with neither is dropped.
- **At least two fresh owners** — owners whose capacity record is fresh enough
  to rank. One owner, or only stale/unknown records, emits nothing, and the
  proxy keeps routing that model on the node-wide order.
- **A changed frame** — the order, saturation verdict, or retry hint differs
  from the last emitted one (a forced tick re-emits regardless).

On the free list, owners are ordered by predicted seconds: every owner with a
fresh, usable observation fit is priced for a representative request — the
model's observed token priors, else a 256-token output prior — plus the load
penalty its row's stated engine-state facts earn, and the cheapest first. The
load penalty follows the design spec's §6.5.2 C1–C4: a cold-load prior (the
35 s measured first-generation figure) when the row states the model
downloaded but not loaded and nothing the engine states disqualifies it;
nothing when the engine states it is awaiting the model (a starting engine is
unpenalized-unknown, never cheaply loadable) or states it is OFF (the
eligibility gate owns OFF engines); and a strict penalty — five times the
key's slowest estimated term, so it exceeds any in-model term by
construction — when the engine states it is ON and serving a different model,
because routing there would evict whatever it serves (vLLM never self-evicts).
The gates fire only on stated facts: a row that states no engine-state facts
keeps the download-only behavior exactly, and absence is never a statement.
Owners without a usable estimate rank after every
estimated owner (never ahead, never absent), ordered by the node-wide load
term (`pending + gpuPressure`) so a deterministic order always survives; ties
break by free slots descending, then GPU pressure, then stable node ID. The
node-wide ranking keeps that load term: with the model terms absent the
predicted-seconds comparator degenerates to exactly it.

The order is **never empty**: when every owner states it is full the frame still
lists them, ordered by earliest expected release, and carries `saturated: true`
with a `retryAfterSeconds` hint (both fields are omitted on an unsaturated
frame). `saturated` is set only when every owner's record is fresh and states a
ceiling at capacity; one unknown or aged ceiling forces `saturated: false`, so
the proxy never answers a 429 it cannot justify.

The broker relays each frame to the matching proxy as `model/set-priority`,
minting a per-key generation (see its README). The proxy scopes that model's
dispatch to the frame and, when `saturated`, answers a pre-dispatch 429.

The proxy's `observedPeak` routing diagnostic — the highest simultaneous
dispatch count it has seen per `(node, model)` — is advisory and proxy-local:
it is never a scheduler ranking input, and nothing may feed it back into
scheduling decisions (resolution 4.1).

Capacity coverage differs per engine, and frames only rank what engines
actually state: LM Studio rows carry name+loaded facts only — its recorded
`/api/v1/models` surface states no capacity numbers (no parallelism, context
length, queue, or running count), and that reader was built from the repo's
recorded API knowledge rather than an independent capture — while vLLM rows
carry served-model, slots, context, and in-flight counters.

## Requests

| Method | Result |
| --- | --- |
| `scheduler:get-status` | `{ interval_ms, engines: { <engine>: { engine, emitted, lastEmittedAt } }, capacity: { <hostUuid>: { <engine>: EngineCapacity } }, estimates: { <engine>: { <model>: { <hostUuid>: { samplesPerBucket, soloRate, contention, usable, lastSeen } } } } }` — `estimates` publishes the rate fit per key: bucket sample counts, the solo anchor and contention coefficient once the P-B1/P-B2 gates clear, and the newest sample's stamp; keys whose samples aged past the freshness window are absent |
| `scheduler:get-interval` | `{ interval_ms }` |
| `scheduler:set-interval` | `{ interval_ms }` — values below the `200ms` floor are clamped |
| `scheduler:tick` | `{ ticked: true }` — forces an immediate recompute |
| `shutdown` | `null`, then exits |

`applog`'s log-level method is also handled, so verbosity can be changed at
runtime without a restart.

The desktop application does not call these methods; it consumes the routing
behavior they produce. They exist for the broker and for diagnostics.

## Notifications emitted

| Notification | Meaning |
| --- | --- |
| `ready` | `{ version }` — startup handshake for the supervisor |
| `schedule:priority` | A changed node-wide ranking for one engine |
| `schedule:model-priority` | A changed per-key constrained order for one `(engine, model)` with demand |

## Testing

```bash
go test ./...
```

## See also

- [`../nvpair-ui-broker/README.md`](../nvpair-ui-broker/README.md) — the
  supervisor that feeds this component and relays its output
- [`../nvpair-proxy/README.md`](../nvpair-proxy/README.md) — how the ordering
  is consumed at request time
- [`../nvpair-workload-manager/README.md`](../nvpair-workload-manager/README.md)
  — where workload state originates
- [`../VERSIONING.md`](../VERSIONING.md) — SemVer bump rules

## Delivery failures

The last-emitted snapshot and timestamp are updated only after the local
JSON-RPC notification write succeeds. A failed update leaves the previous
successful snapshot intact, so ordinary reconciliation retries changed ranks
without requiring another workload event. Each engine is tracked independently;
a successful delivery is not repeated merely because another engine failed.
