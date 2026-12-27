#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * capacity-soak — hourly recorder for the stage 3 routing soak.
 *
 *   node scripts/capacity-soak.mjs --log <path/to/nvpair.jsonl> --out <dir> \
 *     --port <facade-port> [--port <facade-port> ...] [--state <path>]
 *
 * Each run samples three kinds and appends them to one NDJSON file per kind
 * per UTC day inside --out:
 *
 *   capacity-YYYY-MM-DD.ndjson   one row per --port: GET
 *                                http://127.0.0.1:<port>/v1/capacity is
 *                                stored opaquely as {capturedAt, port, doc};
 *                                a port that refuses or times out records
 *                                {capturedAt, port, error: "unreachable"}
 *                                and the run continues — an engine-less
 *                                hour must not fail the soak.
 *   baseline-YYYY-MM-DD.ndjson   one row per run with routing-baseline's
 *                                tabulate output for the window
 *                                {capturedAt, since, groups, totals}; no row
 *                                when the window held no model-tagged
 *                                proxy/request rows.
 *   snapshot-YYYY-MM-DD.ndjson   the "proxy routing snapshot" debug lines
 *                                tailing the same window, as {capturedAt,
 *                                generation, engines}; engines passes through
 *                                exactly as the log record carries it (a
 *                                JSON string). A snapshot line that fails to
 *                                parse is skipped, not fatal.
 *   estimates-YYYY-MM-DD.ndjson  OPTIONAL — only when --status-in and
 *                                --status-out are both given (a documented
 *                                sibling kind, block-two Checkpoint 2):
 *                                one scheduler:get-status capture per run,
 *                                stored as {capturedAt, estimates}, the
 *                                estimates section of the status response
 *                                in full (every engine, model, and host).
 *                                The request rides the broker link the
 *                                same way an operator's does: one
 *                                JSON-RPC line appended to the --status-in
 *                                FIFO, the matching response read back
 *                                from --status-out by id. A capture that
 *                                cannot be made records a fixed-error row
 *                                and the run continues: 'unreachable'
 *                                (the FIFO cannot be written — hub down),
 *                                'no-response' (nothing matched within the
 *                                timeout), 'scheduler-error' (the broker
 *                                answered with a JSON-RPC error), or
 *                                'malformed' (the response carried no
 *                                estimates object). Error strings stay
 *                                fixed: response text is never copied in.
 *
 * No double-counting (R67): --state (default <out>/state.json) persists
 * {lastRunUtc}; the next run's window starts there, capped at 25 h back so
 * a hub that slept for a week re-reads hours, not history. State is written
 * only after every row write for the run succeeded, so a failed run is
 * simply repeated. Day files are rewritten atomically (temp + rename).
 *
 * Everything fetched or logged here is operational metadata by construction;
 * fetched docs are still treated as opaque pass-through and only counts are
 * echoed to stdout.
 *
 * Scheduling (macOS hub, hourly at :07):
 *
 *   launchd — save as ~/Library/LaunchAgents/com.nvidia.pair.capacity-soak.plist,
 *   then `launchctl load -w ~/Library/LaunchAgents/com.nvidia.pair.capacity-soak.plist`.
 *   An omitted Hour in StartCalendarInterval means every hour (Hour: *,
 *   Minute: 7); launchd does not expand ~, so the paths are absolute:
 *
 *     <?xml version="1.0" encoding="UTF-8"?>
 *     <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
 *     <plist version="1.0">
 *     <dict>
 *         <key>Label</key>
 *         <string>com.nvidia.pair.capacity-soak</string>
 *         <key>ProgramArguments</key>
 *         <array>
 *             <string>/usr/local/bin/node</string>
 *             <string>/Users/you/Personal-AI-Router/scripts/capacity-soak.mjs</string>
 *             <string>--log</string>
 *             <string>/Users/you/Library/Application Support/NVIDIA PAIR/logs/nvpair.jsonl</string>
 *             <string>--out</string>
 *             <string>/Users/you/pair-soak</string>
 *             <string>--port</string>
 *             <string>11434</string>
 *             <string>--status-in</string>
 *             <string>/Users/you/t9/broker-in</string>
 *             <string>--status-out</string>
 *             <string>/Users/you/t9/broker-out</string>
 *         </array>
 *         <key>StartCalendarInterval</key>
 *         <dict>
 *             <key>Minute</key>
 *             <integer>7</integer>
 *         </dict>
 *         <key>StandardOutPath</key>
 *         <string>/Users/you/pair-soak/launchd.out</string>
 *         <key>StandardErrorPath</key>
 *         <string>/Users/you/pair-soak/launchd.err</string>
 *     </dict>
 *     </plist>
 *
 *   cron fallback (crontab -e):
 *
 *     7 * * * * node /Users/you/Personal-AI-Router/scripts/capacity-soak.mjs --log "$HOME/Library/Application Support/NVIDIA PAIR/logs/nvpair.jsonl" --out "$HOME/pair-soak" --port 11434 --status-in "$HOME/t9/broker-in" --status-out "$HOME/t9/broker-out" >> "$HOME/pair-soak/cron.log" 2>&1
 */

import constants from 'node:constants'
import { closeSync, mkdirSync, openSync, readFileSync, readSync, renameSync, statSync, writeFileSync, writeSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import { parseLogLines, tabulate } from './routing-baseline.mjs'

const SNAPSHOT_MESSAGE = 'proxy routing snapshot'
const WINDOW_CAP_MS = 25 * 60 * 60 * 1000
const FETCH_TIMEOUT_MS = 10_000
const STATUS_TIMEOUT_MS = 15_000
const STATUS_POLL_MS = 250
// The response to a just-written request always lands near the end of the
// broker's output stream; a bounded backward scan keeps the hourly read flat
// even after the stream has grown for weeks. A partial first line simply
// fails to match and is skipped.
const STATUS_SCAN_TAIL_BYTES = 16 * 1024 * 1024

const USAGE = `Usage: node scripts/capacity-soak.mjs --log <path/to/nvpair.jsonl> --out <dir> --port <facade-port> [--port <facade-port> ...] [--state <path>] [--status-in <broker-fifo> --status-out <broker-output>]

Hourly soak recorder: samples GET /v1/capacity per --port, tabulates the
routing baseline for the window since the last run, and tails the proxy's
"proxy routing snapshot" lines, appending one NDJSON day file per kind to
--out. State ({lastRunUtc}, default <out>/state.json) keeps runs from
double-counting window-derived rows; the window is capped at 25 h.

With both --status-in (the broker's stdin FIFO) and --status-out (its
stdout file), each run also captures scheduler:get-status over the broker
link and appends the estimates section to estimates-YYYY-MM-DD.ndjson;
without them the kind is not written. The two arguments must be given
together.`

/**
 * The window's start: the previous run's stamp, floored at the 25 h cap
 * (a hub that slept must not re-read a week) and clamped at the run's own
 * timestamp so a future-dated state file yields an empty window rather than
 * an ever-growing one. A missing or corrupt state is a first run: the cap.
 */
function windowStart(capturedAtMs, lastRunUtc) {
    const floor = capturedAtMs - WINDOW_CAP_MS
    const previous = typeof lastRunUtc === 'string' ? Date.parse(lastRunUtc) : Number.NaN
    if (!Number.isFinite(previous)) return floor
    return Math.min(Math.max(previous, floor), capturedAtMs)
}

function readStateLastRun(statePath) {
    try {
        const state = JSON.parse(readFileSync(statePath, 'utf8'))
        if (state === null || typeof state !== 'object' || Array.isArray(state)) return undefined
        return typeof state.lastRunUtc === 'string' ? state.lastRunUtc : undefined
    } catch {
        return undefined
    }
}

function writeState(statePath, capturedAt) {
    mkdirSync(dirname(statePath), { recursive: true })
    writeViaRename(statePath, JSON.stringify({ lastRunUtc: capturedAt }) + '\n')
}

/**
 * Fetch one facade's capacity document. Any failure — refused, timeout,
 * non-2xx, unparseable body — lands as the pinned unreachable row so an
 * engine-less hour is recorded rather than fatal. The error string is fixed:
 * fetch or body errors may quote response text, and response text is not
 * ours to copy into the feed.
 */
async function fetchCapacity(port, capturedAt) {
    try {
        const response = await fetch(`http://127.0.0.1:${port}/v1/capacity`, {
            signal: AbortSignal.timeout(FETCH_TIMEOUT_MS)
        })
        if (!response.ok) throw new Error(`status ${response.status}`)
        return { capturedAt, port, doc: await response.json() }
    } catch {
        return { capturedAt, port, error: 'unreachable' }
    }
}

/** Read the requested byte range of a file, tolerating short reads. */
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

/**
 * The last line of the broker output that answers our id, or null. The scan
 * is bounded to the file's tail and only lines carrying the id as a
 * substring are parsed, so unrelated traffic (and a torn trailing line)
 * costs nothing and matches nothing.
 */
function findStatusResponse(file, id) {
    let size
    try {
        size = statSync(file).size
    } catch {
        return null
    }
    const start = Math.max(0, size - STATUS_SCAN_TAIL_BYTES)
    const text = start === size ? null : readRange(file, start, size - start)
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

const sleep = ms => new Promise(resolveSleep => setTimeout(resolveSleep, ms))

/**
 * One scheduler:get-status capture over the broker link: append the request
 * to the broker's stdin FIFO, then poll the broker's output for the response
 * with the same id. Every failure mode lands as a fixed-error row — the
 * strings are pinned and response text is never copied in — so an hour
 * without a reachable scheduler is recorded rather than fatal. The FIFO is
 * opened without O_CREAT: a missing hub path is 'unreachable', never a
 * freshly created regular file standing in for it.
 */
async function captureEstimates(capturedAt, options) {
    const id = `capacity-soak-${Date.now()}-${process.pid}`
    const request = `${JSON.stringify({ jsonrpc: '2.0', id, method: 'scheduler:get-status' })}\n`
    let fd
    try {
        fd = openSync(options.statusIn, constants.O_WRONLY | constants.O_NONBLOCK)
        if (writeSync(fd, request) < request.length) return { capturedAt, error: 'unreachable' }
    } catch {
        return { capturedAt, error: 'unreachable' }
    } finally {
        if (fd !== undefined) closeSync(fd)
    }

    const deadline = Date.now() + STATUS_TIMEOUT_MS
    for (;;) {
        const line = findStatusResponse(options.statusOut, id)
        if (line !== null) {
            try {
                const frame = JSON.parse(line)
                if (frame.error !== undefined && frame.error !== null) return { capturedAt, error: 'scheduler-error' }
                const estimates = frame.result?.estimates
                if (estimates !== null && typeof estimates === 'object' && !Array.isArray(estimates)) {
                    return { capturedAt, estimates }
                }
                return { capturedAt, error: 'malformed' }
            } catch {
                /* a line that parsed above cannot fail here; stay defensive */
            }
        }
        if (Date.now() >= deadline) return { capturedAt, error: 'no-response' }
        await sleep(STATUS_POLL_MS)
    }
}

/** One slog key=value attribute: bare token, or a quoted string with
 *  backslash escapes (the applog prefix handler quotes via strconv.Quote,
 *  whose output is JSON-parseable for the payloads the proxy logs). */
const SNAPSHOT_ATTR = /([A-Za-z_][A-Za-z0-9_.]*)=(?:"((?:\\.|[^"\\])*)"|([^\s"]*))/g

/**
 * Pull generation and engines out of a relayed snapshot line — as the record
 * carries them, inventing nothing: generation stays the integer it is, the
 * engines attribute stays the JSON string it is. A line missing either, or
 * whose engines payload is not parseable JSON (a torn write), yields no row.
 */
function parseSnapshotMessage(message) {
    const attrs = new Map()
    for (const match of message.slice(message.indexOf(SNAPSHOT_MESSAGE)).matchAll(SNAPSHOT_ATTR)) {
        if (match[2] !== undefined) {
            try {
                attrs.set(match[1], JSON.parse(`"${match[2]}"`))
            } catch {
                return null
            }
        } else {
            attrs.set(match[1], match[3])
        }
    }
    const generation = attrs.get('generation')
    if (typeof generation !== 'string' || !/^\d+$/.test(generation)) return null
    const engines = attrs.get('engines')
    if (typeof engines !== 'string' || !isJsonArray(engines)) return null
    return { generation: Number(generation), engines }
}

function isJsonArray(text) {
    try {
        return Array.isArray(JSON.parse(text))
    } catch {
        return false
    }
}

function entryWithinWindow(entry, sinceMs) {
    const time = typeof entry.time === 'string' ? Date.parse(entry.time) : Number.NaN
    return Number.isFinite(time) && time >= sinceMs
}

/**
 * Snapshot rows for the window. The same parseLogLines entries feed
 * tabulate and this — the log is parsed once. Relayed stderr always carries
 * a desktop `time`, so a line with no parseable time cannot be placed in a
 * window and drops out, matching tabulate's window semantics.
 */
function snapshotRows(entries, sinceMs, capturedAt) {
    const rows = []
    for (const entry of entries) {
        if (entry === null || typeof entry !== 'object' || Array.isArray(entry)) continue
        if (typeof entry.message !== 'string' || !entry.message.includes(SNAPSHOT_MESSAGE)) continue
        if (!entryWithinWindow(entry, sinceMs)) continue
        const record = parseSnapshotMessage(entry.message)
        if (record === null) continue
        rows.push({ capturedAt, generation: record.generation, engines: record.engines })
    }
    return rows
}

/** Append rows to the day file by rewriting it through a temp + rename. */
function appendDayFile(outDir, kind, day, rows) {
    const file = join(outDir, `${kind}-${day}.ndjson`)
    let existing = ''
    try {
        existing = readFileSync(file, 'utf8')
    } catch {
        /* first run of this kind on this day */
    }
    const text = rows.map(row => JSON.stringify(row)).join('\n') + '\n'
    writeViaRename(file, existing + text)
}

function writeViaRename(file, contents) {
    const tmp = `${file}.tmp-${process.pid}`
    writeFileSync(tmp, contents)
    renameSync(tmp, file)
}

function parseArgs(argv) {
    const options = { log: undefined, out: undefined, ports: [], state: undefined, statusIn: undefined, statusOut: undefined }
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i]
        if (arg === '--log' || arg === '--out' || arg === '--state' || arg === '--port' || arg === '--status-in' || arg === '--status-out') {
            const value = argv[i + 1]
            if (value === undefined) throw new Error(`${arg} needs a value`)
            if (arg === '--log') options.log = value
            else if (arg === '--out') options.out = value
            else if (arg === '--state') options.state = value
            else if (arg === '--status-in') options.statusIn = value
            else if (arg === '--status-out') options.statusOut = value
            else {
                const port = Number(value)
                if (!Number.isInteger(port) || port < 1 || port > 65535) {
                    throw new Error(`--port needs a port number: ${value}`)
                }
                options.ports.push(port)
            }
            i++
        } else {
            throw new Error(`unknown argument: ${arg}`)
        }
    }
    if (options.log === undefined) throw new Error('--log is required')
    if (options.out === undefined) throw new Error('--out is required')
    if (options.ports.length === 0) throw new Error('--port is required (once per facade)')
    if ((options.statusIn === undefined) !== (options.statusOut === undefined)) {
        throw new Error('--status-in and --status-out must be given together')
    }
    return options
}

async function run(options) {
    const start = new Date()
    const capturedAt = start.toISOString()
    const day = capturedAt.slice(0, 10)
    const statePath = options.state ?? join(options.out, 'state.json')
    const sinceMs = windowStart(start.getTime(), readStateLastRun(statePath))
    const since = new Date(sinceMs).toISOString()

    const entries = parseLogLines(readFileSync(options.log, 'utf8'))

    const capacityRows = await Promise.all(options.ports.map(port => fetchCapacity(port, capturedAt)))

    const report = tabulate(entries, { since })
    const baselineRows =
        report.totals.dispatches > 0 ? [{ capturedAt, since, groups: report.groups, totals: report.totals }] : []

    const snapshots = snapshotRows(entries, sinceMs, capturedAt)

    // The estimates capture is this run's own live sample (like capacity),
    // not window-derived: one row per run, never deduped by state.
    const estimatesRows =
        options.statusIn !== undefined ? [await captureEstimates(capturedAt, options)] : []

    mkdirSync(options.out, { recursive: true })
    if (capacityRows.length > 0) appendDayFile(options.out, 'capacity', day, capacityRows)
    if (baselineRows.length > 0) appendDayFile(options.out, 'baseline', day, baselineRows)
    if (snapshots.length > 0) appendDayFile(options.out, 'snapshot', day, snapshots)
    if (estimatesRows.length > 0) appendDayFile(options.out, 'estimates', day, estimatesRows)

    // Only now: a run that failed above re-reads its window next hour.
    writeState(statePath, capturedAt)

    return {
        day,
        since,
        capacity: capacityRows.length,
        baseline: baselineRows.length,
        snapshot: snapshots.length,
        estimates: estimatesRows.length
    }
}

async function main(argv) {
    let options
    try {
        options = parseArgs(argv)
    } catch (err) {
        console.error(`${err.message}\n\n${USAGE}`)
        return 2
    }

    let result
    try {
        result = await run(options)
    } catch (err) {
        console.error(`capacity-soak run failed: ${err.message}`)
        return 1
    }

    console.log(
        `capacity-soak day=${result.day} since=${result.since} ` +
            `capacity=${result.capacity} baseline=${result.baseline} snapshot=${result.snapshot} estimates=${result.estimates}`
    )
    return 0
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    main(process.argv.slice(2)).then(code => {
        process.exitCode = code
    })
}
