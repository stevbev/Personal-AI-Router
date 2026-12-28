#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * routing-telemetry-record — long-horizon recorder for the estimator's
 * scheduler:get-status surface (block 2A, Task 24).
 *
 *   node scripts/routing-telemetry-record.mjs --status-in <broker-in-fifo> \
 *     --status-out <broker-out-file> --out <feed.ndjson> \
 *     [--interval <seconds>] [--once] [--selftest] [--help]
 *
 * Every --interval seconds (default 3600) it calls scheduler:get-status over
 * the broker link and appends ONE NDJSON snapshot document to --out:
 *
 *   { capturedAt, seq, status: <the full get-status result, verbatim> }
 *
 * status is stored untouched — estimates and queueStates (the two sections
 * this recorder exists to capture) plus engines, capacity, interval_ms and
 * any section a later scheduler adds: forward-compatible by construction.
 * A response that arrived but carries neither an estimates nor a
 * queueStates object (or only one of them) is recorded as-is and marked
 * { partial: true, missing: [<absent section names>] } — a partial snapshot
 * never fails the loop, and never blocks the sections that DID arrive.
 * A snapshot that could not be made at all records a fixed-error row,
 * { capturedAt, seq, error }, with error one of the pinned strings
 * 'unreachable' (the FIFO cannot be written — hub down), 'no-response'
 * (nothing matched within the 30 s timeout — a slow scheduler is tolerated,
 * one snapshot is never fatal), 'rpc-error' (the broker answered with a
 * JSON-RPC error) or 'malformed' (the matched result was not an object).
 * Error strings stay fixed: response text is never copied in. seq counts
 * snapshots per recorder run (error rows included) and restarts at 1 each
 * run; capturedAt is the wall clock immediately before the request went out.
 *
 * Transport: exactly the broker stdio JSON-RPC relay the committed
 * capacity-soak --status-in capture and the checkpoint2 driver already use
 * and that ran on the hub: one JSON-RPC line appended to the broker's stdin
 * FIFO, the response with the same id found by tail-scan in the broker's
 * stdout file. The recorder attaches as a UI subscriber exactly as the
 * drive harness did — it owns nothing of the broker and can run beside the
 * hourly soak and any operator UI without interference (every request
 * carries its own id; every scanner matches only its own).
 *
 * The established hub wiring it attaches to (what the drives and the soak
 * ran against; the tail bridge keeps the broker's stdin open for the whole
 * life of the broker, so a recorder that opens/writes/closes the FIFO per
 * snapshot never sends it EOF):
 *
 *   mkfifo "$T9/broker-in"                      # once, if not already there
 *   cd desktop/cli-bin
 *   nohup sh -c 'tail -f -n +1 "$T9/broker-in" | ./nvpair-ui-broker \
 *     --log-level debug <all ten worker paths>' \
 *     > "$T9/broker-out" 2> "$T9/broker-err" &
 *   node scripts/routing-telemetry-record.mjs --status-in "$T9/broker-in" \
 *     --status-out "$T9/broker-out" --out "$T9/estimator-telemetry.ndjson"
 *
 * The FIFO is opened without O_CREAT (with O_APPEND so a regular file
 * standing in for the FIFO is never clobbered): a missing hub path records
 * 'unreachable', never a fresh regular file standing in for it.
 *
 * Scheduling — pick ONE of the three; the recorder never needs the hub's
 * shell, only the two paths:
 *
 *   cron (cron-friendly single snapshot, hourly at :11 — mirrors the
 *   capacity-soak crontab, which runs at :07; --out may name a per-day file):
 *
 *     11 * * * * node /Users/you/Personal-AI-Router/scripts/routing-telemetry-record.mjs --once --status-in "$HOME/t9/broker-in" --status-out "$HOME/t9/broker-out" --out "$HOME/pair-telemetry/estimator-$(date +\%Y-\%m-\%d).ndjson" >> "$HOME/pair-telemetry/cron.log" 2>&1
 *
 *   launchd (one snapshot per hour; save as
 *   ~/Library/LaunchAgents/com.nvidia.pair.routing-telemetry.plist, then
 *   `launchctl load -w` on it; launchd does not expand ~, so paths are
 *   absolute):
 *
 *     <?xml version="1.0" encoding="UTF-8"?>
 *     <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
 *     <plist version="1.0">
 *     <dict>
 *         <key>Label</key>
 *         <string>com.nvidia.pair.routing-telemetry</string>
 *         <key>ProgramArguments</key>
 *         <array>
 *             <string>/usr/local/bin/node</string>
 *             <string>/Users/you/Personal-AI-Router/scripts/routing-telemetry-record.mjs</string>
 *             <string>--once</string>
 *             <string>--status-in</string>
 *             <string>/Users/you/t9/broker-in</string>
 *             <string>--status-out</string>
 *             <string>/Users/you/t9/broker-out</string>
 *             <string>--out</string>
 *             <string>/Users/you/pair-telemetry/estimator.ndjson</string>
 *         </array>
 *         <key>StartInterval</key>
 *         <integer>3600</integer>
 *         <key>StandardOutPath</key>
 *         <string>/Users/you/pair-telemetry/launchd.out</string>
 *         <key>StandardErrorPath</key>
 *         <string>/Users/you/pair-telemetry/launchd.err</string>
 *     </dict>
 *     </plist>
 *
 *   systemd (one long-lived recorder instead of hourly one-shots; a SIGTERM
 *   or SIGINT exits the loop cleanly — no torn row, exit code 0):
 *
 *     [Unit]
 *     Description=PAIR estimator telemetry recorder
 *     [Service]
 *     ExecStart=/usr/bin/node /home/you/Personal-AI-Router/scripts/routing-telemetry-record.mjs --status-in /home/you/t9/broker-in --status-out /home/you/t9/broker-out --out /home/you/pair-telemetry/estimator.ndjson --interval 3600
 *     Restart=always
 *     [Install]
 *     WantedBy=default.target
 *
 * Privacy: these payloads are counts, timings and ids by contract (the
 * get-status result carries estimates, queue statements, ranks and capacity
 * — no prompt, message, or response text anywhere). The feed file is the
 * payload's one home; this script's own stdout/stderr carry only counts,
 * seqs, timestamps and fixed error strings, never payload bodies. Keep it
 * that way in anything you wrap it in.
 */

import constants from 'node:constants'
import { appendFileSync, closeSync, mkdirSync, mkdtempSync, openSync, readFileSync, readSync, rmSync, statSync, writeFileSync, writeSync } from 'node:fs'
import { spawn } from 'node:child_process'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const STATUS_TIMEOUT_MS = 30_000
const STATUS_POLL_MS = 250
// The response to a just-written request always lands near the end of the
// broker's output stream; a bounded backward scan keeps each poll flat even
// after the stream has grown for weeks (capacity-soak's same constant).
const STATUS_SCAN_TAIL_BYTES = 16 * 1024 * 1024
const DEFAULT_INTERVAL_S = 3600
const ID_PREFIX = 'routing-telemetry'
const EXPECTED_SECTIONS = ['estimates', 'queueStates']

const USAGE = `Usage: node scripts/routing-telemetry-record.mjs --status-in <broker-in-fifo> --status-out <broker-out-file> --out <feed.ndjson> [--interval <seconds>] [--once]

Long-horizon estimator telemetry recorder: every --interval seconds (default
3600) captures scheduler:get-status over the broker stdio link (the same
FIFO + response-by-id relay capacity-soak and checkpoint2 use) and appends
one NDJSON document {capturedAt, seq, status} — the full result verbatim —
to --out. Snapshots missing the estimates or queueStates section are recorded
and marked partial; unreachable/no-response/rpc-error/malformed outcomes
record a fixed-error row. One bad snapshot never fails the loop; SIGINT and
SIGTERM shut the loop down cleanly. --once takes a single snapshot and exits
(cron-friendly). --selftest exercises parse, append, partial tolerance and
clean shutdown against synthetic broker files only.`

const sleep = ms => new Promise(r => setTimeout(r, ms))
const isPlainObject = v => v !== null && typeof v === 'object' && !Array.isArray(v)

/* ------------------------------------------------------------------ *
 * Broker-link capture (the capacity-soak / checkpoint2 relay)
 * ------------------------------------------------------------------ */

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
 * The last line of the broker output that answers our id, or null. Only
 * lines carrying the id as a substring are parsed, so unrelated traffic and
 * torn trailing lines cost nothing and match nothing (same scan as the two
 * committed scripts).
 */
function findResponseLine(file, id) {
    let size
    try {
        size = statSync(file).size
    } catch {
        return null
    }
    const start = Math.max(0, size - STATUS_SCAN_TAIL_BYTES)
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

/**
 * One scheduler:get-status capture. Returns { result } | { error:
 * <fixed string> } | null when stopped mid-flight. Every failure is data,
 * never a throw: a slow scheduler is tolerated for the full timeout, then
 * lands as 'no-response'. The FIFO opens O_WRONLY|O_APPEND|O_NONBLOCK and
 * without O_CREAT: no hub path is never fabricated, and the append flag
 * keeps a regular-file stand-in (selftests) from being clobbered at offset 0.
 */
async function captureStatus(options, seq, timeoutMs, stop) {
    const id = `${ID_PREFIX}-${Date.now()}-${process.pid}-${seq}`
    const request = `${JSON.stringify({ jsonrpc: '2.0', id, method: 'scheduler:get-status' })}\n`
    let fd
    try {
        fd = openSync(options.statusIn, constants.O_WRONLY | constants.O_APPEND | constants.O_NONBLOCK)
        if (writeSync(fd, request) < request.length) return { error: 'unreachable' }
    } catch {
        return { error: 'unreachable' }
    } finally {
        if (fd !== undefined) closeSync(fd)
    }

    const deadline = Date.now() + timeoutMs
    for (;;) {
        if (stop.stopped) return null
        const line = findResponseLine(options.statusOut, id)
        if (line !== null) {
            try {
                const frame = JSON.parse(line)
                if (frame.error !== undefined && frame.error !== null) return { error: 'rpc-error' }
                if (isPlainObject(frame.result)) return { result: frame.result }
                return { error: 'malformed' }
            } catch {
                /* a line whose parse failed here is torn: keep polling, the
                   broker's next write may complete the id-match (capacity-soak
                   treats a torn scan the same way) */
            }
        }
        const remaining = deadline - Date.now()
        if (remaining <= 0) return { error: 'no-response' }
        await sleep(Math.min(STATUS_POLL_MS, remaining))
    }
}

/**
 * The snapshot document for one capture outcome. Sections that arrived are
 * kept verbatim; sections that did not are named in missing[] (partial).
 * null (stopped) writes no row at all — a shutdown never leaves a partial.
 */
function buildRow(capturedAt, seq, outcome) {
    if (outcome === null) return null
    if (outcome.error !== undefined) return { capturedAt, seq, error: outcome.error }
    const missing = EXPECTED_SECTIONS.filter(section => !isPlainObject(outcome.result[section]))
    const row = { capturedAt, seq, status: outcome.result }
    if (missing.length > 0) {
        row.partial = true
        row.missing = missing
    }
    return row
}

/**
 * One stdout line of operational metadata — counts only, never a body.
 * The verb is 'captured': the snapshot exists in memory here, whether the
 * append that follows lands it or not. 'recorded' is reserved for the line
 * printed only after the append succeeded.
 */
function summarizeRow(row) {
    if (row.error !== undefined) return `captured seq=${row.seq} error=${row.error}`
    const count = section => (isPlainObject(row.status[section]) ? Object.keys(row.status[section]).length : 'absent')
    return (
        `captured seq=${row.seq} capturedAt=${row.capturedAt} ` +
        `estimates=${count('estimates')} queueStates=${count('queueStates')}` +
        (row.partial === true ? ' partial=true' : '')
    )
}

/* ------------------------------------------------------------------ *
 * The loop
 * ------------------------------------------------------------------ */

async function sleepInterval(ms, stop) {
    const until = Date.now() + ms
    for (;;) {
        if (stop.stopped) return
        const remaining = until - Date.now()
        if (remaining <= 0) return
        await sleep(Math.min(250, remaining))
    }
}

async function recordLoop(options) {
    const stop = { stopped: false }
    const onSignal = signal => {
        if (!stop.stopped) {
            stop.stopped = true
            console.error(`routing-telemetry-record: shutting down on ${signal}`)
        }
    }
    process.on('SIGINT', () => onSignal('SIGINT'))
    process.on('SIGTERM', () => onSignal('SIGTERM'))

    mkdirSync(dirname(resolve(options.out)), { recursive: true })

    const stats = { written: 0, partial: 0, errored: 0, outFailures: 0 }
    for (let seq = 1; ; seq++) {
        const capturedAt = new Date().toISOString()
        const outcome = await captureStatus(options, seq, options.timeoutMs ?? STATUS_TIMEOUT_MS, stop)
        if (outcome !== null) {
            const row = buildRow(capturedAt, seq, outcome)
            console.log(summarizeRow(row))
            try {
                // One appendFileSync per row: the whole document goes out in
                // one write, so a crash can never leave a half row.
                appendFileSync(options.out, JSON.stringify(row) + '\n')
                console.log(`recorded seq=${row.seq}`)
                stats.written += 1
                if (row.partial === true) stats.partial += 1
                if (row.error !== undefined) stats.errored += 1
            } catch {
                // An unwritable --out is logged by kind (never the path or an
                // error body) and retried next tick: a full disk that frees up
                // must not have cost the run.
                stats.outFailures += 1
                console.error(`routing-telemetry-record: could not append to --out (snapshot seq=${seq} lost)`)
            }
        }
        if (options.once || stop.stopped) break
        await sleepInterval(options.intervalS * 1000, stop)
    }

    console.log(
        `routing-telemetry-record: done written=${stats.written} partial=${stats.partial} ` +
            `errors=${stats.errored} outFailures=${stats.outFailures} out=${options.out}`
    )
    return stats.outFailures > 0 ? 1 : 0
}

/* ------------------------------------------------------------------ *
 * Selftest — synthetic broker stand-ins only, never a live hub
 * ------------------------------------------------------------------ */

/** The full synthetic get-status result the responder answers with. */
function fullSyntheticResult(offset = 0) {
    const seen = Date.now() - 4000 - offset
    return {
        interval_ms: 2000,
        engines: { llamacpp: { engine: 'llamacpp', emitted: [], lastEmittedAt: seen } },
        capacity: { 'host-uuid-1': { llamacpp: {} } },
        estimates: {
            llamacpp: {
                'model-a': {
                    'host-uuid-1': { samplesPerBucket: [3, 2, 1, 0, 0], soloRate: 41.5 + offset / 100, contention: 0.12, usable: true, lastSeen: seen }
                }
            }
        },
        queueStates: {
            llamacpp: { 'model-a': { 'host-uuid-1': { inFlightPair: 0, seq: 7 + offset, seenAt: seen, emittedAtUnixMs: seen } } }
        }
    }
}

async function selftest() {
    const dir = mkdtempSync(join(tmpdir(), 'routing-telemetry-selftest-'))
    const reqFile = join(dir, 'broker-in')
    const outFile = join(dir, 'broker-out')
    const feed = join(dir, 'feed.ndjson')
    const checks = []
    const check = (name, ok) => checks.push({ name, ok })
    // Declared outside the try so finally can always stop the synthetic
    // broker — a leaked responder loop would keep this process alive forever.
    const control = { stopped: false }
    let responder = null
    try {
        writeFileSync(reqFile, '')
        writeFileSync(outFile, '')

        // A tiny synthetic broker: watches the request stand-in and answers
        // each new request id with the next planned answer (or nothing, when
        // the plan says silent). Plain files stand in for the FIFO and the
        // broker stdout file — the same stand-in trick capacity-soak's test
        // uses, so id correlation and the tail scan run unmodified.
        const resultWithout = (section, offset) => {
            const result = fullSyntheticResult(offset)
            delete result[section]
            return result
        }
        const plans = [
            [{ id: 'PLACEHOLDER', result: fullSyntheticResult(0) }],
            [{ id: 'PLACEHOLDER', result: resultWithout('queueStates', 0) }],
            [{ id: 'PLACEHOLDER', error: { code: -32000, message: 'scheduler is not ready' } }],
            [{ id: 'PLACEHOLDER', result: 'not-an-object' }],
            [`{"jsonrpc":"2.0","id":"PLACEHOLDER","result":{"estimates":{`, { id: 'PLACEHOLDER', result: fullSyntheticResult(1) }],
            [{ id: 'PLACEHOLDER', result: fullSyntheticResult(1) }],
            null
        ]
        const answered = new Set()
        let planIndex = 0
        responder = (async () => {
            while (!control.stopped) {
                let text = ''
                try {
                    text = readFileSync(reqFile, 'utf8')
                } catch {
                    /* stand-in not readable this tick */
                }
                for (const line of text.split('\n')) {
                    if (!line.includes(ID_PREFIX)) continue
                    let frame
                    try {
                        frame = JSON.parse(line)
                    } catch {
                        continue
                    }
                    const id = frame?.id
                    if (typeof id !== 'string' || !id.startsWith(ID_PREFIX) || answered.has(id)) continue
                    answered.add(id)
                    const plan = planIndex < plans.length ? plans[planIndex++] : [{ id: 'PLACEHOLDER', result: fullSyntheticResult(2) }]
                    if (plan === null) continue
                    const text2 = plan
                        .map(entry => (typeof entry === 'string' ? entry : JSON.stringify(entry)).replace('"PLACEHOLDER"', JSON.stringify(id)))
                        .join('\n')
                    appendFileSync(outFile, text2 + '\n')
                }
                await sleep(50)
            }
        })()

        const options = { statusIn: reqFile, statusOut: outFile }
        const stop = { stopped: false }
        const rows = []
        const capturedBase = new Date().toISOString()
        for (let seq = 1; seq <= plans.length; seq++) {
            const capturedAt = new Date(Date.parse(capturedBase) + seq * 1000).toISOString()
            const outcome = await captureStatus(options, seq, 900, stop)
            rows.push(buildRow(capturedAt, seq, outcome))
        }

        check('full snapshot: sections present, not partial',
            rows[0] !== null && rows[0].partial === undefined && isPlainObject(rows[0]?.status?.estimates) && isPlainObject(rows[0]?.status?.queueStates))
        check('missing queueStates section: recorded, partial, named',
            rows[1]?.partial === true && rows[1]?.missing?.join() === 'queueStates' && isPlainObject(rows[1]?.status?.estimates))
        check('JSON-RPC error response: fixed rpc-error row', rows[2]?.error === 'rpc-error')
        check('non-object result: fixed malformed row', rows[3]?.error === 'malformed')
        check('torn response line beside a complete one: scan recovers',
            rows[4] !== null && rows[4].error === undefined && isPlainObject(rows[4]?.status?.estimates))
        check('answered full snapshot after the torn one: recorded normally',
            rows[5]?.error === undefined && rows[5]?.partial === undefined)
        check('silent scheduler: fixed no-response row within timeout', rows[6]?.error === 'no-response')
        check('every planned outcome produced a row (loop survived them all)', rows.every(row => row !== null))

        for (const row of rows) appendFileSync(feed, JSON.stringify(row) + '\n')
        const feedLines = readFileSync(feed, 'utf8').split('\n').filter(l => l !== '')
        check('feed: one line per snapshot, every line parses', feedLines.length === rows.length && feedLines.every(l => { try { JSON.parse(l); return true } catch { return false } }))
        check('feed: seq strictly increasing from 1', feedLines.map(l => JSON.parse(l).seq).every((seq, i) => seq === i + 1))
        check('feed: verbatim pass-through kept nested sections',
            JSON.parse(feedLines[0])?.status?.queueStates?.llamacpp?.['model-a']?.['host-uuid-1']?.inFlightPair === 0)

        // Clean shutdown: a real child loop, real SIGTERM then SIGINT, the
        // in-process synthetic broker answering it. Interval 0.2 s keeps the
        // child's snapshots cheap; the flag accepts fractions for exactly this.
        const scriptPath = fileURLToPath(import.meta.url)
        const childRun = async (signal, outName) => {
            const childOut = join(dir, outName)
            const child = spawn(process.execPath, [scriptPath, '--status-in', reqFile, '--status-out', outFile, '--out', childOut, '--interval', '0.2'], { stdio: 'ignore' })
            const exited = new Promise(r => child.once('exit', code => r(code)))
            const deadline = Date.now() + 10_000
            for (;;) {
                let seen = 0
                try {
                    seen = readFileSync(childOut, 'utf8').split('\n').filter(l => l !== '').length
                } catch {
                    seen = 0
                }
                if (seen >= 2 || Date.now() > deadline) break
                await sleep(100)
            }
            child.kill(signal)
            const code = await exited
            // Read the feed only AFTER the writer has closed: whatever is on
            // disk then is the final flush, so a parseable tail proves the
            // shutdown left the last row intact (a mid-run poll could miss it).
            let lines = []
            try {
                lines = readFileSync(childOut, 'utf8').split('\n').filter(l => l !== '')
            } catch {
                lines = []
            }
            let parsed = null
            try {
                parsed = lines.map(l => JSON.parse(l))
            } catch {
                parsed = null
            }
            return { code, lines, parsed }
        }
        const termRun = await childRun('SIGTERM', 'feed-term.ndjson')
        check('SIGTERM mid-loop: exit 0; feed re-read after exit parses fully (>= 2 rows incl. the final flush)',
            termRun.code === 0 && termRun.parsed !== null && termRun.lines.length >= 2)
        const intRun = await childRun('SIGINT', 'feed-int.ndjson')
        check('SIGINT mid-loop: exit 0 and a fully parseable post-exit feed', intRun.code === 0 && intRun.parsed !== null && intRun.lines.length >= 1)

        return checks
    } finally {
        control.stopped = true
        if (responder !== null) await responder
        rmSync(dir, { recursive: true, force: true })
    }
}

/* ------------------------------------------------------------------ *
 * Main
 * ------------------------------------------------------------------ */

function parseArgs(argv) {
    const options = { statusIn: undefined, statusOut: undefined, out: undefined, intervalS: DEFAULT_INTERVAL_S, once: false, selftest: false, help: false, timeoutMs: undefined }
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i]
        if (arg === '--status-in' || arg === '--status-out' || arg === '--out' || arg === '--interval') {
            const value = argv[i + 1]
            if (value === undefined) throw new Error(`${arg} needs a value`)
            if (arg === '--status-in') options.statusIn = value
            else if (arg === '--status-out') options.statusOut = value
            else if (arg === '--out') options.out = value
            else {
                const seconds = Number(value)
                if (!Number.isFinite(seconds) || seconds <= 0) throw new Error(`--interval needs a positive number of seconds: ${value}`)
                options.intervalS = seconds
            }
            i++
        } else if (arg === '--once') {
            options.once = true
        } else if (arg === '--selftest') {
            options.selftest = true
        } else if (arg === '--help' || arg === '-h') {
            options.help = true
        } else {
            throw new Error(`unknown argument: ${arg}`)
        }
    }
    if (options.help || options.selftest) return options
    if (options.statusIn === undefined || options.statusOut === undefined) throw new Error('--status-in and --status-out are required (the broker stdin FIFO and stdout file)')
    if (options.out === undefined) throw new Error('--out is required (the NDJSON feed path)')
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
    if (options.help) {
        console.log(USAGE)
        return 0
    }
    if (options.selftest) {
        let checks
        try {
            checks = await selftest()
        } catch (err) {
            console.error(`selftest crashed: ${err.stack ?? err.message}`)
            return 1
        }
        for (const { name, ok } of checks) console.log(`${ok ? 'PASS' : 'FAIL'} ${name}`)
        const failed = checks.filter(c => !c.ok).length
        console.log(`routing-telemetry-record selftest: ${checks.length - failed}/${checks.length} checks passed`)
        return failed === 0 ? 0 : 1
    }
    return await recordLoop(options)
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    main(process.argv.slice(2)).then(code => {
        process.exitCode = code
    })
}
