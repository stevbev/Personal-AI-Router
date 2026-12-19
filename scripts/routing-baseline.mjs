#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * routing-baseline — tabulate a desktop nvpair.jsonl log feed into a
 * per-(node, model) routing baseline.
 *
 *   node scripts/routing-baseline.mjs --log <path/to/nvpair.jsonl> [--since <ISO>] [--json]
 *
 * The data source is the desktop log feed: the service bridge logs every
 * relayed broker notification as one structured line — `message` holds the
 * JSON-RPC method, `data` its params — and the proxy's `proxy/request`
 * completion events carry the request metadata this tool needs (node_id,
 * model, status, ttfb_ms). The broker relays those notifications under an
 * `<engine>-proxy:` prefix (e.g. "ollama-proxy:proxy/request"), so both the
 * prefixed and the bare method name match.
 *
 * Only model-tagged requests count (ruling R33): a row is kept when its
 * params carry a non-empty node_id and model, so cluster fan-out rows and
 * rejection rows — which name neither — never enter the tables and never
 * invent a (node, model) fact the proxy did not record.
 *
 * Percentiles are nearest-rank: the p-th percentile is the smallest
 * observed value at or above p% of the samples, so a median/p95 is always a
 * TTFB the proxy actually recorded, never an interpolated one. A group with
 * no TTFB samples reports null, because absent is not zero.
 */

import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const REQUEST_METHOD = 'proxy/request'

const USAGE = `Usage: node scripts/routing-baseline.mjs --log <path/to/nvpair.jsonl> [--since <ISO>] [--json]

Tabulates the relayed proxy/request rows of a desktop nvpair.jsonl feed
per (node, model): request count, status histogram, TTFB median/p95 ms,
and cluster totals (dispatches, 429/502/503 counts).

  --log <path>   nvpair.jsonl to read (required)
  --since <ISO>  only count rows at or after this timestamp
  --json         print the report as JSON`

/**
 * Parse JSONL text into entries. A torn or non-JSON line (rotation can cut
 * the last write) is not a routing fact, so it is skipped rather than
 * failing the whole run.
 */
export function parseLogLines(text) {
    const entries = []
    for (const line of text.split('\n')) {
        if (line.trim() === '') continue
        try {
            entries.push(JSON.parse(line))
        } catch {
            /* skip — an unparseable line carries no request metadata */
        }
    }
    return entries
}

/**
 * Tabulate log-feed entries into { groups, totals }. Pure: the same entries
 * always produce the same report. `options.since` (an ISO timestamp) keeps
 * only rows at or after that time; rows with no parseable `time` cannot be
 * placed in the window and drop out when a window is given.
 */
export function tabulate(entries, options = {}) {
    const sinceMs = options.since === undefined ? undefined : parseIso(options.since)
    const byNode = new Map()
    const statusTotals = { 429: 0, 502: 0, 503: 0 }
    let dispatches = 0

    for (const entry of entries) {
        if (!isModelTaggedRequest(entry)) continue
        if (sinceMs !== undefined && !withinWindow(entry, sinceMs)) continue

        const params = entry.data
        dispatches++
        if (Object.hasOwn(statusTotals, params.status)) statusTotals[params.status]++

        let byModel = byNode.get(params.node_id)
        if (byModel === undefined) {
            byModel = new Map()
            byNode.set(params.node_id, byModel)
        }
        let group = byModel.get(params.model)
        if (group === undefined) {
            group = { requests: 0, statuses: new Map(), ttfbMs: [] }
            byModel.set(params.model, group)
        }
        group.requests++
        group.statuses.set(params.status, (group.statuses.get(params.status) ?? 0) + 1)
        if (typeof params.ttfb_ms === 'number' && Number.isFinite(params.ttfb_ms)) {
            group.ttfbMs.push(params.ttfb_ms)
        }
    }

    const groups = []
    for (const node of [...byNode.keys()].sort()) {
        const byModel = byNode.get(node)
        for (const model of [...byModel.keys()].sort()) {
            const group = byModel.get(model)
            const samples = [...group.ttfbMs].sort((a, b) => a - b)
            groups.push({
                node,
                model,
                requests: group.requests,
                statuses: sortedStatuses(group.statuses),
                ttfb_ms:
                    samples.length === 0
                        ? null
                        : { median: percentile(samples, 50), p95: percentile(samples, 95) }
            })
        }
    }

    return {
        groups,
        totals: {
            dispatches,
            count429: statusTotals[429],
            count502: statusTotals[502],
            count503: statusTotals[503]
        }
    }
}

/**
 * A kept row is a relayed proxy/request completion whose params name both a
 * node and a model (R33) and carry a numeric status. The broker prefixes
 * relayed proxy notifications with the engine-proxy component name, so
 * "ollama-proxy:proxy/request" is the shape the feed actually holds; the
 * bare name matches too.
 */
function isModelTaggedRequest(entry) {
    if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) return false
    const { message, data } = entry
    if (typeof message !== 'string') return false
    if (message !== REQUEST_METHOD && !message.endsWith(`:${REQUEST_METHOD}`)) return false
    if (data === null || typeof data !== 'object' || Array.isArray(data)) return false
    return (
        typeof data.node_id === 'string' &&
        data.node_id !== '' &&
        typeof data.model === 'string' &&
        data.model !== '' &&
        typeof data.status === 'number' &&
        Number.isFinite(data.status)
    )
}

function withinWindow(entry, sinceMs) {
    const time = typeof entry.time === 'string' ? Date.parse(entry.time) : Number.NaN
    return Number.isFinite(time) && time >= sinceMs
}

function parseIso(value) {
    const ms = typeof value === 'string' ? Date.parse(value) : Number.NaN
    if (!Number.isFinite(ms)) throw new Error(`invalid ISO timestamp: ${value}`)
    return ms
}

/** Nearest-rank percentile of an ascending-sorted sample array. */
function percentile(sorted, p) {
    const rank = Math.ceil((p / 100) * sorted.length)
    return sorted[Math.min(sorted.length - 1, Math.max(0, rank - 1))]
}

function sortedStatuses(counts) {
    const out = {}
    for (const status of [...counts.keys()].sort((a, b) => a - b)) {
        out[status] = counts.get(status)
    }
    return out
}

function parseArgs(argv) {
    const options = { log: undefined, since: undefined, json: false }
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i]
        if (arg === '--log' || arg === '--since') {
            const value = argv[i + 1]
            if (value === undefined) throw new Error(`${arg} needs a value`)
            if (arg === '--log') options.log = value
            else options.since = value
            i++
        } else if (arg === '--json') {
            options.json = true
        } else {
            throw new Error(`unknown argument: ${arg}`)
        }
    }
    if (options.log === undefined) throw new Error('--log is required')
    return options
}

function formatReport(report) {
    const lines = []
    if (report.groups.length === 0) lines.push('no model-tagged proxy/request rows found')
    for (const group of report.groups) {
        const statuses = Object.entries(group.statuses)
            .map(([status, count]) => `${status}:${count}`)
            .join(' ')
        lines.push(`${group.node} / ${group.model}`)
        lines.push(`  requests: ${group.requests}   statuses: ${statuses}`)
        if (group.ttfb_ms === null) {
            lines.push('  ttfb_ms: unknown (no samples)')
        } else {
            lines.push(`  ttfb_ms: median=${group.ttfb_ms.median} p95=${group.ttfb_ms.p95}`)
        }
    }
    const { dispatches, count429, count502, count503 } = report.totals
    lines.push(`totals: ${dispatches} dispatches; 429:${count429}, 502:${count502}, 503:${count503}`)
    return lines.join('\n')
}

function main(argv) {
    let options
    try {
        options = parseArgs(argv)
    } catch (err) {
        console.error(`${err.message}\n\n${USAGE}`)
        return 2
    }

    let text
    try {
        text = readFileSync(options.log, 'utf8')
    } catch (err) {
        console.error(`cannot read ${options.log}: ${err.message}`)
        return 1
    }

    let report
    try {
        report = tabulate(parseLogLines(text), { since: options.since })
    } catch (err) {
        console.error(`${err.message}\n\n${USAGE}`)
        return 2
    }

    console.log(options.json ? JSON.stringify(report, null, 2) : formatReport(report))
    return 0
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    process.exitCode = main(process.argv.slice(2))
}
