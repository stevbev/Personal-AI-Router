#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * checkpoint2 — the Checkpoint 2 benchmark driver (block 2A, Task 10).
 *
 *   node scripts/checkpoint2.mjs --fifo <broker-in-fifo> --rpc-out <broker-out-file> \
 *     [--err-log <broker-stderr-file>] [--only <engine>[,<engine>...]]
 *
 * Drives per-engine concurrency ladders (1, 2, 4, 8) against the hub's
 * engine facades over POST /v1/chat/completions and captures the three
 * Checkpoint 2 metrics (addendum definition):
 *
 *   1. per-node aggregate throughput vs the solo rate, across levels —
 *      the estimator's concurrency-normalization invariant, measured on
 *      the same node across the ladder;
 *   2. the predicted-vs-actual seconds distribution — §6.5's formula
 *      priced from the scheduler status estimates captured at the run's
 *      midpoint, against the driver's own measured walls;
 *   3. the fraction of decisions with unknown estimates — read off the
 *      estimates surface and the emitted-frames cadence; honest UNKNOWN
 *      where no decisions were made to sample.
 *
 * Method, pinned:
 *
 *   - Every ladder request is stream:true with the client's own
 *     stream_options.include_usage=true. The client-set option means the
 *     proxy does not inject (never overridden in either direction), the
 *     engine's terminal usage record reaches the client, and the proxy's
 *     tail parser still observes it — so the estimator learns from the
 *     very traffic being measured, and the driver reads exact token
 *     counts. Non-streaming requests produce no observations at all
 *     (ruling R2A-6), so they would feed nothing.
 *   - Fixed prompt (the connection-close spike's seeded greedy variant —
 *     proven not to let the small models stop early), max_tokens 256,
 *     temperature 0. Warmup (2 sequential requests per engine, the first
 *     possibly a cold load) is recorded and EXCLUDED from the metrics.
 *   - A level fires all of its requests through a concurrency-c semaphore
 *     (c in flight, held across the level). Per request: TTFB (first SSE
 *     data event), wall, completion/prompt tokens, finish_reason. Per
 *     level: wall (first start to last end), aggregate tokens/s (summed
 *     completion tokens over wall), the per-request decode-TPS
 *     distribution (tokens over wall-minus-TTFB — the estimator's own
 *     decode-span definition), the TTFB distribution, the 429/Retry-After
 *     backpressure counts, and the time-weighted mean concurrency the
 *     level actually held.
 *   - ollama's stated ceiling is 2 (OLLAMA_NUM_PARALLEL=2): at c=4/8 the
 *     proxy's bounded slot wait fires and over-capacity requests answer
 *     429+Retry-After or queue. That is backpressure DATA, recorded per
 *     request, never treated as a driver failure.
 *   - Predicted seconds mirror the scheduler's predictedSecondsLocked:
 *     uncached/prefill + outputEst/(soloRate/(1+contention*(c-1))) with
 *     the P-B4 staleness curve. The status surface does not publish the
 *     prefill rate, so the driver reconstructs it the way the scheduler
 *     derives its own — bucket-1 prompt tokens over bucket-1 TTFB, from
 *     the driver's own warmup+level-1 samples, cold loads (>60 s TTFB,
 *     the observation load cap) excluded. prompt_est uses P-B5's
 *     (len+3)/4 over the serialized messages; output_est = max_tokens;
 *     cache_est = 0; expected_concurrency = level − 1 (the peers in
 *     flight), so decode concurrency = c. Only the levels AFTER the
 *     midpoint (4, 8) are priced: out-of-sample for the fit, which never
 *     saw buckets 4/5. Every assumption is restated in the run record.
 *   - Scheduler status and routing/diagnostics are read over the broker
 *     link the same way the soak recorder does: one JSON-RPC line to the
 *     --fifo, the matching response found by id in --rpc-out.
 *   - LM Studio is preflighted but never fired: its rows read not-loaded
 *     and the hub rule is never to provoke a cold load. Its Checkpoint 2
 *     rows are recorded UNKNOWN from the preflight evidence.
 *
 * Output is NDJSON on stdout — counts, timings, model/engine/node ids,
 * and fixed error strings only, never prompts, response bodies, or
 * content (the repo logging rule applies to this driver's own feed).
 * Progress goes to stderr. No dependencies; plain node.
 */

import constants from 'node:constants'
import { closeSync, openSync, readSync, statSync, writeSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const LEVELS = [1, 2, 4, 8]
const REQUESTS_PER_LEVEL = { 1: 6, 2: 6, 4: 8, 8: 8 }
const WARMUP_REQUESTS = 2
const MAX_TOKENS = 256
const REQUEST_TIMEOUT_MS = 120_000
const RPC_TIMEOUT_MS = 15_000
const RPC_POLL_MS = 250
const RPC_SCAN_TAIL_BYTES = 16 * 1024 * 1024
const PREFLIGHT_WAIT_MS = 240_000
const PREFLIGHT_POLL_MS = 5_000
const HTTP_TIMEOUT_MS = 10_000
// Mirrors the scheduler's observation load cap: a bucket-1 sample whose
// TTFB spans a cold load must not stand in for the prefill rate.
const COLD_LOAD_EXCLUSION_MS = 60_000

// The scheduler's fit constants, mirrored by the driver's prediction
// arithmetic (observations.go: observationFreshness, estimateStaleness*).
const ESTIMATE_FRESHNESS_MS = 10 * 60 * 1000
const STALENESS_GROWTH_START_MS = 5 * 60 * 1000
const STALENESS_PENALTY_CAP = 0.25

const USAGE = `Usage: node scripts/checkpoint2.mjs --fifo <broker-in-fifo> --rpc-out <broker-out-file> [--err-log <broker-stderr-file>] [--only <engine>[,<engine>...]]

Checkpoint 2 benchmark driver: concurrency ladders (1,2,4,8) per engine
over the facades, scheduler estimates at the run midpoint, the three
addendum metrics. NDJSON on stdout, progress on stderr.`

// The benchmark set the task brief enumerates (loaded models as of the
// last hub check; ollama's model is re-warmed by the driver's warmup if
// the engine's own keep-alive evicted it in between — disclosed, not
// hidden). LM Studio is preflight-only: its rows read not-loaded and the
// hub rule is never to provoke a cold load.
const BENCHMARK_TARGETS = [
    { engine: 'llamacpp', facadePort: 8080, model: 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M' },
    { engine: 'ollama', facadePort: 11436, model: 'qwen2.5-coder:0.5b' },
    { engine: 'vllm', facadePort: 8000, model: 'kjarni-ai/Qwen2.5-0.5B-Instruct' }
]
const PREFLIGHT_ONLY = [{ engine: 'lmstudio', facadePort: 1234 }]

// The connection-close spike's seeded greedy variant: small models answer
// and quit on an open-ended prompt; the seeded sequence keeps them
// generating to the cap.
const COUNT_PROMPT =
    'Count from 1 to 250, writing exactly one number per line. ' +
    'Do not stop early, do not summarize, do not write code. Continue the sequence:\n' +
    Array.from({ length: 80 }, (_, i) => i + 1).join('\n') +
    '\n'

const MESSAGES = [{ role: 'user', content: COUNT_PROMPT }]
// P-B5's token estimate over the serialized messages text.
const PROMPT_EST = Math.floor((Buffer.byteLength(JSON.stringify(MESSAGES)) + 3) / 4)

let seqCounter = 0
const log = obj => console.log(JSON.stringify({ ts: new Date().toISOString(), ...obj }))
const note = msg => console.error(`[cp2] ${msg}`)
const sleep = ms => new Promise(r => setTimeout(r, ms))

function nextSeq() {
    seqCounter += 1
    return seqCounter
}

/* ------------------------------------------------------------------ *
 * Broker-link RPC (same mechanism as the soak recorder's capture)
 * ------------------------------------------------------------------ */

function readRange(file, start, length) {
    const buffer = Buffer.alloc(length)
    let filled = 0
    let fd
    try {
        fd = openSync(file, 'r')
        while (filled < length) {
            const read = readSync(fd, buffer, filled, length - filled, start + filled)
            if (read <= 0) break
            filled += read
        }
    } catch {
        return null
    } finally {
        if (fd !== undefined) closeSync(fd)
    }
    return filled === length ? buffer.toString('utf8') : null
}

function findResponseLine(file, id) {
    let size
    try {
        size = statSync(file).size
    } catch {
        return null
    }
    const start = Math.max(0, size - RPC_SCAN_TAIL_BYTES)
    const text = size === start ? null : readRange(file, start, size - start)
    if (text === null) return null
    for (const line of text.split('\n')) {
        if (!line.includes(id)) continue
        try {
            const frame = JSON.parse(line)
            if (frame !== null && typeof frame === 'object' && frame.id === id) return line
        } catch {
            /* torn or unrelated: keep looking */
        }
    }
    return null
}

async function callRpc(options, method) {
    const id = `checkpoint2-${Date.now()}-${process.pid}-${nextSeq()}`
    const request = `${JSON.stringify({ jsonrpc: '2.0', id, method })}\n`
    let fd
    try {
        fd = openSync(options.fifo, constants.O_WRONLY | constants.O_NONBLOCK)
        if (writeSync(fd, request) < request.length) return { ok: false, error: 'unreachable' }
    } catch {
        return { ok: false, error: 'unreachable' }
    } finally {
        if (fd !== undefined) closeSync(fd)
    }
    const deadline = Date.now() + RPC_TIMEOUT_MS
    for (;;) {
        const line = findResponseLine(options.rpcOut, id)
        if (line !== null) {
            try {
                const frame = JSON.parse(line)
                if (frame.error !== undefined && frame.error !== null) {
                    return { ok: false, error: 'rpc-error', code: frame.error.code }
                }
                return { ok: true, result: frame.result }
            } catch {
                /* keep polling */
            }
        }
        if (Date.now() >= deadline) return { ok: false, error: 'no-response' }
        await sleep(RPC_POLL_MS)
    }
}

/* ------------------------------------------------------------------ *
 * HTTP helpers
 * ------------------------------------------------------------------ */

async function getJson(url) {
    try {
        const res = await fetch(url, { signal: AbortSignal.timeout(HTTP_TIMEOUT_MS) })
        if (!res.ok) return { ok: false, status: res.status }
        return { ok: true, doc: await res.json() }
    } catch {
        return { ok: false, error: 'unreachable' }
    }
}

/**
 * One streaming chat-completion request. The client carries its own
 * stream_options.include_usage, so the proxy neither injects nor strips
 * and the driver reads the engine's exact token counts off the terminal
 * usage record. Returns the request record: status, TTFB (first SSE data
 * event), wall, tokens, finish_reason, and fixed error strings — never
 * response bodies.
 */
async function oneRequest(facadeUrl, model) {
    const body = {
        model,
        messages: MESSAGES,
        max_tokens: MAX_TOKENS,
        temperature: 0,
        stream: true,
        stream_options: { include_usage: true }
    }
    const rec = { seq: nextSeq(), engine: null, model }
    const t0 = Date.now()
    rec.startMs = t0
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS)
    try {
        const res = await fetch(`${facadeUrl}/v1/chat/completions`, {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify(body),
            signal: controller.signal
        })
        rec.status = res.status
        if (!res.ok) {
            const retryAfter = res.headers.get('retry-after')
            if (retryAfter !== null && /^\d+$/.test(retryAfter)) rec.retryAfterS = Number(retryAfter)
            await res.arrayBuffer().catch(() => {})
            rec.wallMs = Date.now() - t0
            return rec
        }
        let ttfbMs = null
        let completionTokens = null
        let promptTokens = null
        let finishReason = null
        let buf = ''
        const decoder = new TextDecoder()
        for await (const chunk of res.body) {
            buf += decoder.decode(chunk, { stream: true })
            let nl
            while ((nl = buf.indexOf('\n')) >= 0) {
                const line = buf.slice(0, nl)
                buf = buf.slice(nl + 1)
                const trimmed = line.trim()
                if (!trimmed.startsWith('data:')) continue
                const data = trimmed.slice(5).trim()
                if (data === '' || data === '[DONE]') continue
                if (ttfbMs === null) ttfbMs = Date.now() - t0
                try {
                    const evt = JSON.parse(data)
                    const choice = Array.isArray(evt.choices) ? evt.choices[0] : undefined
                    if (choice !== undefined && typeof choice.finish_reason === 'string') {
                        finishReason = choice.finish_reason
                    }
                    if (evt.usage !== null && typeof evt.usage === 'object') {
                        if (typeof evt.usage.completion_tokens === 'number') completionTokens = evt.usage.completion_tokens
                        if (typeof evt.usage.prompt_tokens === 'number') promptTokens = evt.usage.prompt_tokens
                    }
                } catch {
                    /* a data line that is not JSON carries nothing measurable */
                }
            }
        }
        rec.ttfbMs = ttfbMs
        rec.completionTokens = completionTokens
        rec.promptTokens = promptTokens
        rec.finishReason = finishReason
        rec.wallMs = Date.now() - t0
        return rec
    } catch {
        rec.error = controller.signal.aborted ? 'timeout' : 'fetch-error'
        rec.wallMs = Date.now() - t0
        return rec
    } finally {
        clearTimeout(timer)
    }
}

function semaphore(n) {
    let active = 0
    const queue = []
    return {
        acquire: () =>
            new Promise(resolveAcquire => {
                if (active < n) {
                    active += 1
                    resolveAcquire()
                } else {
                    queue.push(resolveAcquire)
                }
            }),
        release: () => {
            const next = queue.shift()
            if (next !== undefined) next()
            else active -= 1
        }
    }
}

/* ------------------------------------------------------------------ *
 * Measurement helpers
 * ------------------------------------------------------------------ */

function percentile(sorted, p) {
    if (sorted.length === 0) return null
    const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length))
    return sorted[idx]
}

function distribution(values) {
    const sorted = [...values].sort((a, b) => a - b)
    if (sorted.length === 0) return { n: 0 }
    return {
        n: sorted.length,
        min: sorted[0],
        p25: percentile(sorted, 25),
        p50: percentile(sorted, 50),
        p75: percentile(sorted, 75),
        max: sorted[sorted.length - 1]
    }
}

/** The per-request decode rate: tokens over (wall − TTFB), the estimator's own decode-span definition. */
function decodeTps(rec) {
    if (rec.status !== 200 || rec.completionTokens === null || rec.ttfbMs === null) return null
    const decodeMs = rec.wallMs - rec.ttfbMs
    if (decodeMs <= 0) return null
    return (rec.completionTokens * 1000) / decodeMs
}

/* ------------------------------------------------------------------ *
 * Prediction arithmetic — the driver's mirror of predictedSecondsLocked
 * ------------------------------------------------------------------ */

function predictedSeconds(fit, ageMs, outputEst, expectedConcurrency, prefillRate) {
    if (fit === null || fit.usable !== true) return { ok: false, reason: 'no-usable-estimate' }
    if (ageMs >= ESTIMATE_FRESHNESS_MS) return { ok: false, reason: 'stale-past-freshness' }
    let secs = 0
    // uncached > 0 always for this driver (cache_est = 0 this block)
    if (!(prefillRate > 0)) return { ok: false, reason: 'no-prefill-rate' }
    secs += PROMPT_EST / prefillRate
    const decodeConcurrency = Math.max(expectedConcurrency, 0) + 1
    const decodeRate = fit.soloRate / (1 + fit.contention * (decodeConcurrency - 1))
    if (!(decodeRate > 0)) return { ok: false, reason: 'no-decode-rate' }
    secs += outputEst / decodeRate
    if (ageMs > STALENESS_GROWTH_START_MS) {
        secs *= 1 + STALENESS_PENALTY_CAP * ((ageMs - STALENESS_GROWTH_START_MS) / STALENESS_GROWTH_START_MS)
    }
    return { ok: true, secs }
}

/** The fit for one (engine, model) out of a status estimates section. */
function pickFit(estimates, engine, model) {
    const byModel = estimates?.[engine]?.[model]
    if (byModel === undefined || byModel === null) return null
    const hosts = Object.entries(byModel)
    if (hosts.length === 0) return null
    // This hub's observations all come from arcturus; if a second host
    // ever appears, the sample-richest key is the one this node's
    // traffic fed, and the record discloses the pick.
    let best = hosts[0]
    for (const candidate of hosts.slice(1)) {
        const bestSamples = best[1].samplesPerBucket?.reduce((a, b) => a + b, 0) ?? 0
        const candidateSamples = candidate[1].samplesPerBucket?.reduce((a, b) => a + b, 0) ?? 0
        if (candidateSamples > bestSamples) best = candidate
    }
    return { host: best[0], fit: best[1], hostCount: hosts.length }
}

/**
 * The prefill-rate reconstruction: bucket-1 prompt tokens over bucket-1
 * TTFB, from the driver's own warmup + level-1 samples — the scheduler's
 * own derivation (estimatePrefillRate), with cold loads excluded the way
 * the observation intake excludes them.
 */
function reconstructPrefillRate(bucket1Records) {
    let sumPrompt = 0
    let sumTtfb = 0
    for (const rec of bucket1Records) {
        if (rec.status !== 200 || rec.promptTokens === null || rec.ttfbMs === null) continue
        if (rec.ttfbMs <= 0 || rec.ttfbMs > COLD_LOAD_EXCLUSION_MS) continue
        sumPrompt += rec.promptTokens
        sumTtfb += rec.ttfbMs
    }
    if (sumPrompt <= 0 || sumTtfb <= 0) return null
    return (sumPrompt * 1000) / sumTtfb
}

/* ------------------------------------------------------------------ *
 * Preflight
 * ------------------------------------------------------------------ */

async function waitForFacade(url) {
    const deadline = Date.now() + PREFLIGHT_WAIT_MS
    for (;;) {
        const models = await getJson(`${url}/v1/models`)
        if (models.ok) return models.doc
        if (Date.now() >= deadline) return null
        await sleep(PREFLIGHT_POLL_MS)
    }
}

async function preflightEngine(options, entry) {
    const url = `http://127.0.0.1:${entry.facadePort}`
    const doc = await waitForFacade(url)
    if (doc === null) {
        log({ kind: 'preflight', engine: entry.engine, port: entry.facadePort, ready: false, error: 'facade-unreachable' })
        return null
    }
    const rows = Array.isArray(doc.data) ? doc.data : []
    const info = { kind: 'preflight', engine: entry.engine, port: entry.facadePort, ready: true, models: rows.map(r => r.id) }
    // Loaded-state evidence per engine's own surface.
    if (entry.engine === 'llamacpp') {
        info.rowStates = rows.map(r => ({ model: r.id, state: r.status?.value ?? null }))
    } else if (entry.engine === 'lmstudio') {
        const native = await getJson(`${url}/api/v0/models`)
        info.nativeStates =
            native.ok && Array.isArray(native.doc.data)
                ? native.doc.data.map(r => ({ model: r.id, state: r.state ?? null }))
                : 'unreadable'
    } else if (entry.engine === 'ollama') {
        const ps = await getJson(`${url}/api/ps`)
        info.resident = ps.ok && Array.isArray(ps.doc.models) ? ps.doc.models.map(m => m.name ?? m.model) : 'unreadable'
    } else if (entry.engine === 'vllm') {
        // vLLM serves its launched model; a /v1/models row is the served model.
        info.served = rows.map(r => r.id)
    }
    const capacity = await getJson(`${url}/v1/capacity`)
    info.capacity = capacity.ok ? capacity.doc : { error: capacity.error ?? `http-${capacity.status}` }
    const diagnostics = await callRpc(options, `${entry.engine}-proxy:routing/diagnostics`)
    info.diagnostics = diagnostics.ok ? diagnostics.result : { error: diagnostics.error }
    log(info)
    return info
}

/* ------------------------------------------------------------------ *
 * The ladder
 * ------------------------------------------------------------------ */

async function runWarmup(url, model, engine) {
    const records = []
    for (let i = 0; i < WARMUP_REQUESTS; i++) {
        const rec = await oneRequest(url, model)
        rec.kind = 'warmup'
        rec.engine = engine
        log(rec)
        records.push(rec)
    }
    return records
}

async function runLevel(url, model, engine, concurrency) {
    const sem = semaphore(concurrency)
    const count = REQUESTS_PER_LEVEL[concurrency]
    const records = await Promise.all(
        Array.from({ length: count }, async () => {
            await sem.acquire()
            try {
                return await oneRequest(url, model)
            } finally {
                sem.release()
            }
        })
    )
    for (const rec of records) {
        rec.kind = 'level'
        rec.engine = engine
        rec.concurrency = concurrency
        log(rec)
    }
    return records
}

function levelSummary(engine, model, concurrency, records) {
    const ok = records.filter(r => r.status === 200)
    const throttled = records.filter(r => r.status === 429)
    const failed = records.filter(r => r.status === undefined || (r.status !== 200 && r.status !== 429))
    const firstStart = Math.min(...records.map(r => r.startMs))
    const lastEnd = Math.max(...records.map(r => r.startMs + r.wallMs))
    const wallMs = lastEnd - firstStart
    const tokens = ok.reduce((sum, r) => sum + (r.completionTokens ?? 0), 0)
    const tpsValues = ok.map(decodeTps).filter(v => v !== null)
    const ttfbValues = ok.map(r => r.ttfbMs).filter(v => v !== null)
    const busyMs = ok.reduce((sum, r) => sum + r.wallMs, 0)
    return {
        engine,
        model,
        concurrency,
        requests: records.length,
        ok: ok.length,
        throttled429: throttled.length,
        retryAfterS: throttled.map(r => r.retryAfterS ?? null),
        failed: failed.length,
        failedKinds: failed.map(r => r.error ?? `http-${r.status}`),
        wallMs,
        completionTokens: tokens,
        aggregateTps: wallMs > 0 ? (tokens * 1000) / wallMs : null,
        meanTps: tpsValues.length > 0 ? tpsValues.reduce((a, b) => a + b, 0) / tpsValues.length : null,
        tpsDistribution: distribution(tpsValues),
        ttfbMsDistribution: distribution(ttfbValues),
        heldMeanConcurrency: wallMs > 0 ? busyMs / wallMs : null,
        finishReasons: ok.map(r => r.finishReason ?? null)
    }
}

async function runEngine(options, target, only) {
    const { engine, facadePort, model } = target
    const url = `http://127.0.0.1:${facadePort}`
    note(`${engine}: warmup + ladder on ${model}`)
    log({ kind: 'engine-start', engine, model, facadePort, promptEst: PROMPT_EST, maxTokens: MAX_TOKENS })

    const warmup = await runWarmup(url, model, engine)

    const levels = new Map()
    let midStatus = null
    let midFetchedAt = null
    for (const c of LEVELS) {
        const records = await runLevel(url, model, engine, c)
        levels.set(c, records)
        const summary = levelSummary(engine, model, c, records)
        log({ kind: 'level-summary', ...summary })
        if (c === 2) {
            // The run midpoint: capture the estimates the remaining levels
            // are priced from.
            const status = await callRpc(options, 'scheduler:get-status')
            midFetchedAt = Date.now()
            midStatus = status.ok ? status.result : null
            log({
                kind: 'status-mid',
                engine,
                model,
                ok: status.ok,
                error: status.ok ? undefined : status.error,
                estimates: status.ok ? status.result?.estimates ?? null : undefined,
                engines: status.ok ? status.result?.engines ?? null : undefined
            })
        }
    }

    const endStatus = await callRpc(options, 'scheduler:get-status')
    log({
        kind: 'status-end',
        engine,
        model,
        ok: endStatus.ok,
        error: endStatus.ok ? undefined : endStatus.error,
        estimates: endStatus.ok ? endStatus.result?.estimates ?? null : undefined,
        engines: endStatus.ok ? endStatus.result?.engines ?? null : undefined
    })
    const capacityEnd = await getJson(`${url}/v1/capacity`)
    log({ kind: 'capacity-end', engine, model, doc: capacityEnd.ok ? capacityEnd.doc : { error: capacityEnd.error ?? `http-${capacityEnd.status}` } })

    /* ---- Metric derivations ---- */

    // Solo rate: the c=1 level's pooled decode rate (summed tokens over
    // summed decode spans) — the same definition the fit's anchor uses.
    const level1 = levels.get(1) ?? []
    let soloTokens = 0
    let soloDecodeMs = 0
    const soloTpsValues = []
    for (const rec of level1) {
        const tps = decodeTps(rec)
        if (tps === null) continue
        soloTokens += rec.completionTokens
        soloDecodeMs += rec.wallMs - rec.ttfbMs
        soloTpsValues.push(tps)
    }
    const soloPooledTps = soloDecodeMs > 0 ? (soloTokens * 1000) / soloDecodeMs : null

    // The prefill reconstruction over every bucket-1 sample this driver
    // made: warmup + level 1.
    const prefillRate = reconstructPrefillRate([...warmup, ...level1])

    // The midpoint fit for this (engine, model).
    const picked = pickFit(midStatus?.estimates, engine, model)
    const fit = picked?.fit ?? null
    const fitAgeMs = fit !== null && midFetchedAt !== null ? midFetchedAt - fit.lastSeen : null

    // Predicted-vs-actual for the post-midpoint levels (out-of-sample).
    const errors = []
    let predictedUnknown = 0
    for (const c of [4, 8]) {
        for (const rec of levels.get(c) ?? []) {
            if (rec.status !== 200) continue
            const actualS = rec.wallMs / 1000
            if (!(actualS > 0)) continue
            const predicted = predictedSeconds(fit, fitAgeMs ?? 0, MAX_TOKENS, c - 1, prefillRate)
            if (!predicted.ok) {
                predictedUnknown += 1
                continue
            }
            errors.push({
                seq: rec.seq,
                concurrency: c,
                predictedS: predicted.secs,
                actualS,
                errorRatio: (predicted.secs - actualS) / actualS
            })
        }
    }

    // The invariant: at c>=4 the node aggregate must sit closer to the
    // solo rate than the per-request rate does.
    const invariant = {}
    for (const c of [4, 8]) {
        const summaryRecords = levels.get(c) ?? []
        const ok = summaryRecords.filter(r => r.status === 200)
        if (ok.length === 0 || soloPooledTps === null || soloPooledTps <= 0) {
            invariant[`c${c}`] = 'UNKNOWN-no-data'
            continue
        }
        const wallMs = Math.max(...summaryRecords.map(r => r.startMs + r.wallMs)) - Math.min(...summaryRecords.map(r => r.startMs))
        const aggTps = wallMs > 0 ? (ok.reduce((s, r) => s + (r.completionTokens ?? 0), 0) * 1000) / wallMs : null
        const tpsValues = ok.map(decodeTps).filter(v => v !== null)
        const meanTps = tpsValues.length > 0 ? tpsValues.reduce((a, b) => a + b, 0) / tpsValues.length : null
        if (aggTps === null || meanTps === null) {
            invariant[`c${c}`] = 'UNKNOWN-no-data'
            continue
        }
        const aggGap = Math.abs(aggTps / soloPooledTps - 1)
        const perReqGap = Math.abs(meanTps / soloPooledTps - 1)
        invariant[`c${c}`] = {
            aggTps,
            meanTps,
            soloPooledTps,
            aggGapFromSolo: aggGap,
            perReqGapFromSolo: perReqGap,
            aggregateCloserToSolo: aggGap < perReqGap
        }
    }

    const summary = {
        kind: 'engine-summary',
        engine,
        model,
        soloPooledTps,
        soloMeanTps: soloTpsValues.length > 0 ? soloTpsValues.reduce((a, b) => a + b, 0) / soloTpsValues.length : null,
        prefillRateTps: prefillRate,
        fit: fit === null ? null : { host: picked.host, hostCount: picked.hostCount, ...fit, ageMsAtMidpoint: fitAgeMs },
        predicted: {
            n: errors.length,
            unknown: predictedUnknown,
            errorRatio: distribution(errors.map(e => e.errorRatio)),
            rows: errors
        },
        invariant
    }
    log(summary)
    note(`${engine}: done (solo ${soloPooledTps === null ? 'UNKNOWN' : soloPooledTps.toFixed(1)} t/s)`)
    return summary
}

/* ------------------------------------------------------------------ *
 * Emitted-frames cadence (metric 3's decision source)
 * ------------------------------------------------------------------ */

function scanEmissions(options, sinceOffset) {
    if (options.errLog === undefined) return { collected: false }
    let size
    try {
        size = statSync(options.errLog).size
    } catch {
        return { collected: false, error: 'unreadable' }
    }
    const start = Math.max(sinceOffset, size - RPC_SCAN_TAIL_BYTES)
    const text = size === start ? '' : readRange(options.errLog, start, size - start)
    if (text === null) return { collected: false, error: 'unreadable' }
    const lines = text.split('\n').filter(line => line.includes('emitted model priority'))
    return { collected: true, modelPriorityEmissions: lines.length }
}

/* ------------------------------------------------------------------ *
 * Main
 * ------------------------------------------------------------------ */

function parseArgs(argv) {
    const options = { fifo: undefined, rpcOut: undefined, errLog: undefined, only: [] }
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i]
        if (arg === '--fifo' || arg === '--rpc-out' || arg === '--err-log' || arg === '--only') {
            const value = argv[i + 1]
            if (value === undefined) throw new Error(`${arg} needs a value`)
            if (arg === '--fifo') options.fifo = value
            else if (arg === '--rpc-out') options.rpcOut = value
            else if (arg === '--err-log') options.errLog = value
            else options.only = value.split(',').map(s => s.trim()).filter(s => s !== '')
            i++
        } else {
            throw new Error(`unknown argument: ${arg}`)
        }
    }
    if (options.fifo === undefined) throw new Error('--fifo is required')
    if (options.rpcOut === undefined) throw new Error('--rpc-out is required')
    return options
}

async function main(argv) {
    let options
    try {
        options = parseArgs(argv)
    } catch (err) {
        console.error(`${err.message}\n\n${USAGE}`)
        return 2
    }

    const runStartMs = Date.now()
    let errLogOffset = 0
    try {
        errLogOffset = options.errLog !== undefined ? statSync(options.errLog).size : 0
    } catch {
        errLogOffset = 0
    }
    log({ kind: 'run-start', fifo: options.fifo, rpcOut: options.rpcOut, errLog: options.errLog ?? null })

    const statusStart = await callRpc(options, 'scheduler:get-status')
    log({
        kind: 'status-start',
        ok: statusStart.ok,
        error: statusStart.ok ? undefined : statusStart.error,
        result: statusStart.ok ? statusStart.result : undefined
    })

    for (const entry of PREFLIGHT_ONLY) await preflightEngine(options, entry)
    const preflight = new Map()
    for (const target of BENCHMARK_TARGETS) {
        const info = await preflightEngine(options, target)
        preflight.set(target.engine, info)
    }

    const summaries = []
    for (const target of BENCHMARK_TARGETS) {
        if (options.only.length > 0 && !options.only.includes(target.engine)) continue
        const info = preflight.get(target.engine)
        if (info === null || info === undefined || info.ready !== true) {
            log({ kind: 'engine-skipped', engine: target.engine, model: target.model, reason: 'facade-unreachable' })
            continue
        }
        summaries.push(await runEngine(options, target))
    }

    log({ kind: 'emissions', ...scanEmissions(options, errLogOffset) })
    log({
        kind: 'run-end',
        runStartMs,
        runEndMs: Date.now(),
        engines: summaries.map(s => s.engine)
    })
    return 0
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    main(process.argv.slice(2)).then(code => {
        process.exitCode = code
    })
}
