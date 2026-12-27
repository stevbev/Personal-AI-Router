// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Tests for scripts/capacity-soak.mjs, the hourly soak recorder.
 *
 * The recorder is driven as a CLI (its exit codes and on-disk artifacts are
 * the contract), against a stub HTTP server answering GET /v1/capacity — the
 * Task 6 endpoint is not needed, only its pinned document shape — and a temp
 * nvpair.jsonl fixture in the exact shape the desktop writes:
 *
 *   - a relayed proxy/request completion (what routing-baseline tabulates);
 *   - a "proxy routing snapshot" debug line as the broker-relayed stderr
 *     reaches nvpair.jsonl: the desktop entry's `message` holds the raw
 *     service line `HH:MM:SS.mmm [nvpair-proxy] DEBUG proxy routing
 *     snapshot generation=7 appliedAtUnix=... engines="<json>"` (the applog
 *     prefix handler quotes the engines JSON string with strconv.Quote,
 *     whose escapes are JSON-compatible for this payload).
 *
 * Fixture timestamps are generated relative to "now" because --since comes
 * from the state file capped at 25 h back: rows older than the cap are out
 * of every window by design.
 *
 * The optional status capture is driven with plain files standing in for
 * the broker's FIFO and output stream: the recorder appends its
 * scheduler:get-status request to the first, and the test reads the
 * request back to learn its id, then writes the matching response line to
 * the second. That keeps the id-correlation logic under test without a
 * broker process.
 */

import assert from 'node:assert/strict'
import { execFile, execFileSync } from 'node:child_process'
import { appendFileSync, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import http from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)
const SCRIPT = fileURLToPath(new URL('./capacity-soak.mjs', import.meta.url))

const HOUR_MS = 60 * 60 * 1000
const now = Date.now()
const hoursAgo = hours => new Date(now - hours * HOUR_MS).toISOString()

/** The Task 6 endpoint document, pinned by the plan — stored opaquely. */
const CAPACITY_DOC = {
    engine: 'ollama',
    observedAt: '2026-12-26T09:00:00.000Z',
    nextCursor: null,
    models: [
        {
            model: 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M',
            cluster: { freeSlotsAtLeast: 2, unknownOwners: 0, owners: 1 },
            nodes: [
                {
                    nodeId: 'hub-gpu-01',
                    slotsFree: 2,
                    slotsTotal: 4,
                    queueLength: 0,
                    slotsProvenance: 'engine-stated',
                    contextPerSlot: 8192,
                    sampleAgeMs: 1200,
                    stale: false
                }
            ]
        }
    ]
}

/** The engines attribute payload: capacity already stripped by the proxy. */
const ENGINES_PAYLOAD = JSON.stringify([
    {
        engine: 'ollama',
        order: ['hub-gpu-01'],
        reservations: [{ nodeId: 'hub-gpu-01', count: 1 }],
        cooling: [],
        observedPeak: [{ nodeId: 'hub-gpu-01', model: 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M', peak: 2 }]
    }
])

/** A scheduler status estimates section, in the shape scheduler:get-status
 *  answers: engine → model → host → fit, stored opaquely like the capacity
 *  doc. Buckets run 1..5+ per P-B1. */
const ESTIMATES_DOC = {
    llamacpp: {
        'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M': {
            'hub-gpu-01': {
                samplesPerBucket: [6, 0, 0, 3, 0],
                soloRate: 41.75,
                contention: 0.28,
                usable: true,
                lastSeen: 1798358676000
            }
        }
    },
    ollama: {
        'qwen2.5-coder:0.5b': {
            'hub-gpu-01': {
                samplesPerBucket: [1, 0, 0, 0, 0],
                soloRate: 0,
                contention: 0,
                usable: false,
                lastSeen: 1798358676000
            }
        }
    }
}

function requestLine({ time, model = 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M', ttfbMs = 120 }) {
    return JSON.stringify({
        level: 'verbose',
        time,
        source: 'service-bridge',
        sublevel: 'broker',
        message: 'ollama-proxy:proxy/request',
        data: {
            id: '9f1c2a7e-0001',
            node_id: 'hub-gpu-01',
            model,
            method: 'POST',
            path: '/v1/chat/completions',
            target: 'http://127.0.0.1:11434',
            status: 200,
            duration_ms: 900,
            ttfb_ms: ttfbMs
        }
    })
}

/** One desktop log entry carrying the relayed snapshot stderr line. */
function snapshotLine({ time, engines = ENGINES_PAYLOAD, generation = 7, withEngines = true }) {
    const attrs = [`generation=${generation}`, 'appliedAtUnix=1766743620']
    if (withEngines) attrs.push(`engines=${JSON.stringify(engines)}`)
    return JSON.stringify({
        level: 'verbose',
        time,
        source: 'service-bridge',
        sublevel: 'broker',
        message: `09:00:07.007 [nvpair-proxy] DEBUG proxy routing snapshot ${attrs.join(' ')}`,
        data: { stream: 'stderr' }
    })
}

/** Noise the recorder must ignore without failing: a torn line, unrelated
 *  notifications, and two snapshot-shaped lines that carry no parseable
 *  record (truncated engines JSON, missing engines entirely). */
const NOISE_LINES = [
    '{"level":"verbose","time":"2026-12-26T09:00:08.000Z","source":"serv',
    JSON.stringify({
        level: 'info',
        time: hoursAgo(0.5),
        source: 'service-bridge',
        sublevel: 'lifecycle',
        message: 'Started modular service processes'
    }),
    snapshotLine({ time: hoursAgo(0.5), engines: '[{"engine":"ollama"},' }),
    snapshotLine({ time: hoursAgo(0.5), withEngines: false })
]

function writeFixtureLog(dir, lines) {
    const path = join(dir, 'nvpair.jsonl')
    writeFileSync(path, lines.join('\n') + '\n')
    return path
}

async function startCapacityStub(doc) {
    const server = http.createServer((req, res) => {
        if (!req.url.startsWith('/v1/capacity')) {
            res.writeHead(404)
            res.end()
            return
        }
        res.writeHead(200, { 'content-type': 'application/json' })
        res.end(JSON.stringify(doc))
    })
    await new Promise(resolveListen => server.listen(0, '127.0.0.1', resolveListen))
    return {
        port: server.address().port,
        close: () => new Promise(resolveClose => server.close(resolveClose))
    }
}

/** A port no one listens on: the socket is bound and released for the test. */
async function closedPort() {
    const server = http.createServer()
    await new Promise(resolveListen => server.listen(0, '127.0.0.1', resolveListen))
    const port = server.address().port
    await new Promise(resolveClose => server.close(resolveClose))
    return port
}

/**
 * Wait for the recorder to append its scheduler:get-status request to the
 * status FIFO stand-in and return it parsed. The tests use plain files for
 * the FIFO: the recorder's logic (append a line, poll the output for the
 * id) is identical, and a regular file lets the test read the request back
 * to learn the id it must answer with.
 */
async function waitForStatusRequest(path, timeoutMs = 10_000) {
    const deadline = Date.now() + timeoutMs
    for (;;) {
        try {
            const text = readFileSync(path, 'utf8')
            const line = text.split('\n').find(candidate => candidate.trim() !== '')
            if (line !== undefined) {
                try {
                    return JSON.parse(line)
                } catch {
                    /* a torn read of a line still being written: poll again */
                }
            }
        } catch {
            /* not written yet */
        }
        if (Date.now() >= deadline) throw new Error('the recorder never appended the status request')
        await new Promise(resolveWait => setTimeout(resolveWait, 50))
    }
}

async function runSoak(...args) {
    return execFileAsync(process.execPath, [SCRIPT, ...args], { encoding: 'utf8' })
}

/** All rows of one kind across its day files, oldest file first. */
function readKind(dir, kind) {
    const files = readdirSync(dir)
        .filter(name => name.startsWith(`${kind}-`) && name.endsWith('.ndjson'))
        .sort()
    const rows = files.flatMap(name =>
        readFileSync(join(dir, name), 'utf8')
            .split('\n')
            .filter(line => line !== '')
            .map(line => JSON.parse(line))
    )
    return { files, rows }
}

function isoDay(iso) {
    return iso.slice(0, 10)
}

test('one run writes capacity, baseline, and snapshot rows with the pinned shapes', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [
        requestLine({ time: hoursAgo(1) }),
        snapshotLine({ time: hoursAgo(1) }),
        ...NOISE_LINES
    ])

    await runSoak('--log', log, '--out', dir, '--port', String(stub.port))

    const capacity = readKind(dir, 'capacity')
    const [capacityRow] = capacity.rows
    assert.deepEqual(capacity.files, [`capacity-${isoDay(capacityRow.capturedAt)}.ndjson`])
    assert.equal(capacity.rows.length, 1)
    assert.deepEqual(Object.keys(capacityRow).sort(), ['capturedAt', 'doc', 'port'])
    assert.equal(capacityRow.port, stub.port)
    assert.deepEqual(capacityRow.doc, CAPACITY_DOC, 'the fetched doc is stored opaquely, untouched')
    assert.ok(Number.isFinite(Date.parse(capacityRow.capturedAt)))

    const baseline = readKind(dir, 'baseline')
    assert.deepEqual(baseline.files, [`baseline-${isoDay(capacityRow.capturedAt)}.ndjson`])
    assert.equal(baseline.rows.length, 1)
    const baselineRow = baseline.rows[0]
    assert.deepEqual(Object.keys(baselineRow).sort(), ['capturedAt', 'groups', 'since', 'totals'])
    assert.equal(baselineRow.totals.dispatches, 1)
    assert.deepEqual(
        baselineRow.groups.map(group => [group.node, group.model, group.requests]),
        [['hub-gpu-01', 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M', 1]]
    )
    assert.ok(Number.isFinite(Date.parse(baselineRow.since)))

    const snapshot = readKind(dir, 'snapshot')
    assert.deepEqual(snapshot.files, [`snapshot-${isoDay(capacityRow.capturedAt)}.ndjson`])
    assert.equal(snapshot.rows.length, 1, 'only the parseable snapshot line produced a row')
    const snapshotRow = snapshot.rows[0]
    assert.deepEqual(Object.keys(snapshotRow).sort(), ['capturedAt', 'engines', 'generation'])
    assert.equal(snapshotRow.generation, 7)
    assert.equal(snapshotRow.engines, ENGINES_PAYLOAD, 'engines passes through as the record carries it')

    const state = JSON.parse(readFileSync(join(dir, 'state.json'), 'utf8'))
    assert.deepEqual(Object.keys(state), ['lastRunUtc'])
    assert.equal(
        state.lastRunUtc,
        capacityRow.capturedAt,
        'one run stamps one capturedAt and persists it as lastRunUtc'
    )
})

test('a second run with unchanged state writes nothing new to the baseline and snapshot files', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [requestLine({ time: hoursAgo(1) }), snapshotLine({ time: hoursAgo(1) })])
    const args = ['--log', log, '--out', dir, '--port', String(stub.port)]

    await runSoak(...args)
    const first = {
        baseline: readKind(dir, 'baseline'),
        snapshot: readKind(dir, 'snapshot'),
        capacity: readKind(dir, 'capacity')
    }

    await runSoak(...args)
    const second = {
        baseline: readKind(dir, 'baseline'),
        snapshot: readKind(dir, 'snapshot'),
        capacity: readKind(dir, 'capacity')
    }

    // Window kinds: zero rows added — the state advanced past every logged row.
    assert.equal(second.baseline.rows.length, first.baseline.rows.length)
    assert.equal(second.snapshot.rows.length, first.snapshot.rows.length)
    // The live capacity sample is this run's own fact: one new row, and no
    // other kind of file appeared.
    assert.equal(second.capacity.rows.length, first.capacity.rows.length + 1)
    // Nothing else in the out dir changed shape: the three day kinds, the
    // fixture log, and the state file — no stray or half-renamed temp files.
    assert.deepEqual(
        readdirSync(dir).sort(),
        ['nvpair.jsonl', 'state.json'].concat(
            ['baseline', 'capacity', 'snapshot'].map(kind => readKind(dir, kind).files).flat()
        ).sort()
    )
    // One capacity day file per UTC day the two runs actually touched: the
    // runs themselves can straddle midnight (a 23:59:59 run followed by a
    // 00:00:01 rerun), and deriving the expectation from the recorded rows
    // is what makes that a passing day change rather than a flake.
    const capacityDays = new Set(second.capacity.rows.map(row => isoDay(row.capturedAt)))
    assert.equal(readKind(dir, 'capacity').files.length, capacityDays.size,
        'one capacity day file per UTC day the runs wrote one')
})

test('advancing the state re-reads the window', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const requestTime = hoursAgo(1)
    const snapshotTime = hoursAgo(1)
    const log = writeFixtureLog(dir, [
        requestLine({ time: requestTime }),
        snapshotLine({ time: snapshotTime })
    ])
    const args = ['--log', log, '--out', dir, '--port', String(stub.port)]

    await runSoak(...args)
    await runSoak(...args)
    assert.equal(readKind(dir, 'baseline').rows.length, 1)
    assert.equal(readKind(dir, 'snapshot').rows.length, 1)

    // Roll the state back to just before the window's rows: the next run
    // must re-read them (this is also the manual catch-up lever).
    writeFileSync(join(dir, 'state.json'), JSON.stringify({ lastRunUtc: new Date(Date.parse(requestTime) - 1).toISOString() }))
    await runSoak(...args)

    const baseline = readKind(dir, 'baseline')
    assert.equal(baseline.rows.length, 2, 'the window was tabulated again')
    assert.equal(baseline.rows[1].totals.dispatches, 1)
    assert.equal(baseline.rows[1].since, new Date(Date.parse(requestTime) - 1).toISOString())
    const snapshot = readKind(dir, 'snapshot')
    assert.equal(snapshot.rows.length, 2, 'the snapshot line was tailed again')
})

test('a dead port records an unreachable capacity row and the run still succeeds', async t => {
    const dead = await closedPort()
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [requestLine({ time: hoursAgo(1) }), snapshotLine({ time: hoursAgo(1) })])

    // Resolving (exit 0) IS the assertion that an engine-less hour never
    // fails the soak.
    await runSoak('--log', log, '--out', dir, '--port', String(dead))

    const capacity = readKind(dir, 'capacity')
    assert.equal(capacity.rows.length, 1)
    const row = capacity.rows[0]
    assert.deepEqual(Object.keys(row).sort(), ['capturedAt', 'error', 'port'])
    assert.equal(row.port, dead)
    assert.equal(row.error, 'unreachable')

    assert.equal(readKind(dir, 'baseline').rows.length, 1, 'the run continued past the dead port')
    assert.equal(readKind(dir, 'snapshot').rows.length, 1)
})

test('the status capture stores the estimates section as one row per run', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [requestLine({ time: hoursAgo(1) })])
    const statusIn = join(dir, 'broker-in')
    const statusOut = join(dir, 'broker-out')
    writeFileSync(statusIn, '')
    writeFileSync(statusOut, '')

    const run = runSoak(
        '--log', log, '--out', dir, '--port', String(stub.port),
        '--status-in', statusIn, '--status-out', statusOut
    )
    const request = await waitForStatusRequest(statusIn)
    assert.equal(request.jsonrpc, '2.0')
    assert.equal(request.method, 'scheduler:get-status')
    assert.ok(typeof request.id === 'string' && request.id !== '', 'the request carries an id to match on')
    appendFileSync(
        statusOut,
        JSON.stringify({
            jsonrpc: '2.0',
            id: request.id,
            result: { interval_ms: 1000, engines: {}, capacity: {}, estimates: ESTIMATES_DOC }
        }) + '\n'
    )
    await run

    const estimates = readKind(dir, 'estimates')
    assert.equal(estimates.rows.length, 1)
    const row = estimates.rows[0]
    assert.deepEqual(Object.keys(row).sort(), ['capturedAt', 'estimates'])
    assert.deepEqual(row.estimates, ESTIMATES_DOC, 'the estimates section is stored in full, untouched')
    assert.ok(Number.isFinite(Date.parse(row.capturedAt)))
    // Day-file expectation derived from the captured row (midnight-straddle safe).
    assert.deepEqual(estimates.files, [`estimates-${isoDay(row.capturedAt)}.ndjson`])
})

test('a scheduler error answer records the fixed scheduler-error row', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [requestLine({ time: hoursAgo(1) })])
    const statusIn = join(dir, 'broker-in')
    const statusOut = join(dir, 'broker-out')
    writeFileSync(statusIn, '')
    writeFileSync(statusOut, '')

    const run = runSoak(
        '--log', log, '--out', dir, '--port', String(stub.port),
        '--status-in', statusIn, '--status-out', statusOut
    )
    const request = await waitForStatusRequest(statusIn)
    appendFileSync(
        statusOut,
        JSON.stringify({ jsonrpc: '2.0', id: request.id, error: { code: -32000, message: 'job-scheduler not available' } }) + '\n'
    )
    await run

    const estimates = readKind(dir, 'estimates')
    assert.equal(estimates.rows.length, 1)
    const row = estimates.rows[0]
    assert.deepEqual(Object.keys(row).sort(), ['capturedAt', 'error'])
    assert.equal(row.error, 'scheduler-error', 'the error string stays fixed; the broker message is not copied in')
})

test('an unwritable status FIFO records the fixed unreachable row without failing the run', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [requestLine({ time: hoursAgo(1) })])
    const missingIn = join(dir, 'no-such-broker-in')
    const statusOut = join(dir, 'broker-out')
    writeFileSync(statusOut, '')

    // Resolving (exit 0) IS the assertion: a hub-less hour never fails the soak.
    await runSoak(
        '--log', log, '--out', dir, '--port', String(stub.port),
        '--status-in', missingIn, '--status-out', statusOut
    )

    const estimates = readKind(dir, 'estimates')
    assert.equal(estimates.rows.length, 1)
    const row = estimates.rows[0]
    assert.deepEqual(Object.keys(row).sort(), ['capturedAt', 'error'])
    assert.equal(row.error, 'unreachable')
    assert.equal(existsSync(missingIn), false, 'the missing FIFO is never created in its place')
    assert.equal(readKind(dir, 'capacity').rows.length, 1, 'the run continued past the status capture')
})

test('a status request that is never answered records the fixed no-response row', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [requestLine({ time: hoursAgo(1) })])
    const statusIn = join(dir, 'broker-in')
    const statusOut = join(dir, 'broker-out')
    writeFileSync(statusIn, '')
    // Noise the id match must survive: an older answer for a different id.
    writeFileSync(
        statusOut,
        JSON.stringify({ jsonrpc: '2.0', id: 'capacity-soak-1-1', result: { estimates: ESTIMATES_DOC } }) + '\n'
    )

    // Nobody answers: the run waits out the capture timeout and records it.
    await runSoak(
        '--log', log, '--out', dir, '--port', String(stub.port),
        '--status-in', statusIn, '--status-out', statusOut
    )

    const estimates = readKind(dir, 'estimates')
    assert.equal(estimates.rows.length, 1)
    const row = estimates.rows[0]
    assert.deepEqual(Object.keys(row).sort(), ['capturedAt', 'error'])
    assert.equal(row.error, 'no-response')
})

test('a state older than the 25 h cap re-reads only the capped window', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [
        requestLine({ time: hoursAgo(26), model: 'old-model' }),
        requestLine({ time: hoursAgo(2), model: 'fresh-model' })
    ])
    const statePath = join(dir, 'soak-state.json')
    writeFileSync(statePath, JSON.stringify({ lastRunUtc: hoursAgo(30) }))

    await runSoak('--log', log, '--out', dir, '--port', String(stub.port), '--state', statePath)

    const baseline = readKind(dir, 'baseline')
    assert.equal(baseline.rows.length, 1)
    assert.equal(baseline.rows[0].totals.dispatches, 1, 'the 26 h-old row is past the 25 h cap')
    assert.deepEqual(baseline.rows[0].groups.map(group => group.model), ['fresh-model'])

    const state = JSON.parse(readFileSync(statePath, 'utf8'))
    assert.ok(Number.isFinite(Date.parse(state.lastRunUtc)), 'the custom --state path was written')
})

test('a corrupt state file does not wedge the run', async t => {
    const stub = await startCapacityStub(CAPACITY_DOC)
    t.after(() => stub.close())
    const dir = mkdtempSync(join(tmpdir(), 'capacity-soak-'))
    t.after(() => rmSync(dir, { recursive: true, force: true }))
    const log = writeFixtureLog(dir, [requestLine({ time: hoursAgo(1) })])
    writeFileSync(join(dir, 'state.json'), 'not json at all')

    await runSoak('--log', log, '--out', dir, '--port', String(stub.port))

    assert.equal(readKind(dir, 'baseline').rows.length, 1, 'the run fell back to the capped first-run window')
    assert.ok(JSON.parse(readFileSync(join(dir, 'state.json'), 'utf8')).lastRunUtc, 'state was repaired')
})

test('unknown or missing arguments exit 2 with usage, like routing-baseline', () => {
    const attempts = [
        { args: ['--bogus'], expect: 'unknown argument: --bogus' },
        { args: ['--log', '/dev/null', '--out', '/tmp/x'], expect: '--port' },
        { args: ['--out', '/tmp/x', '--port', '11434'], expect: '--log is required' },
        { args: ['--log', '/dev/null', '--port', '11434'], expect: '--out' },
        { args: ['--log', '/dev/null', '--out', '/tmp/x', '--port'], expect: '--port needs a value' },
        { args: ['--log', '/dev/null', '--out', '/tmp/x', '--port', 'not-a-port'], expect: '--port' },
        { args: ['--log', '/dev/null', '--out', '/tmp/x', '--port', '11434', '--status-in', '/tmp/fifo'], expect: '--status-in and --status-out' }
    ]
    for (const { args, expect } of attempts) {
        assert.throws(
            () => execFileSync(process.execPath, [SCRIPT, ...args], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }),
            err => err.status === 2 && err.stderr.includes(expect) && err.stderr.includes('Usage:'),
            `expected exit 2 mentioning ${JSON.stringify(expect)} for ${args.join(' ')}`
        )
    }
})
