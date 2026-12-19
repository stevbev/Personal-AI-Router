// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test, { after } from 'node:test'
import { fileURLToPath } from 'node:url'

import { parseLogLines, tabulate } from './routing-baseline.mjs'

const SCRIPT = fileURLToPath(new URL('./routing-baseline.mjs', import.meta.url))

/**
 * Fixture in the exact shape the desktop service bridge writes to
 * nvpair.jsonl: every relayed broker notification becomes one structured
 * line, so a relayed proxy/request completion carries message
 * "ollama-proxy:proxy/request" (the broker prefixes proxy notifications
 * with the engine-proxy component name) and the proxy's RequestEvent in
 * data. Metadata only — the feed never carries prompt or response text.
 *
 * Four rows are kept (three for one (node, model) key plus one row for a
 * second model on the same node, proving the pair is the grouping key);
 * the rest is noise the tool must ignore without erroring: a
 * proxy/request-started, a dispatched row with no model (R33), a
 * rejection row that names no node and no model, unrelated relayed
 * methods, and a torn line.
 */
const FIXTURE_LINES = [
    '{"level":"verbose","time":"2026-12-19T14:03:22.114Z","source":"service-bridge","sublevel":"broker","message":"ollama-proxy:proxy/request","data":{"id":"9f1c2a7e-0001","node_id":"hub-gpu-01","model":"mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M","method":"POST","path":"/v1/chat/completions","target":"http://10.0.42.11:11434","status":200,"duration_ms":1834,"ttfb_ms":212}}',
    '{"level":"verbose","time":"2026-12-19T14:03:23.021Z","source":"service-bridge","sublevel":"broker","message":"ollama-proxy:proxy/request","data":{"id":"9f1c2a7e-0002","node_id":"hub-gpu-01","model":"mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M","method":"POST","path":"/v1/chat/completions","target":"http://10.0.42.11:11434","status":429,"duration_ms":12,"ttfb_ms":96}}',
    '{"level":"verbose","time":"2026-12-19T14:03:24.502Z","source":"service-bridge","sublevel":"broker","message":"ollama-proxy:proxy/request","data":{"id":"9f1c2a7e-0003","node_id":"hub-gpu-01","model":"mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M","method":"POST","path":"/v1/chat/completions","target":"http://10.0.42.11:11434","status":502,"duration_ms":3011,"ttfb_ms":150}}',
    '{"level":"verbose","time":"2026-12-19T14:03:25.777Z","source":"service-bridge","sublevel":"broker","message":"ollama-proxy:proxy/request","data":{"id":"9f1c2a7e-0004","node_id":"hub-gpu-01","model":"llama3.2:3b","method":"POST","path":"/api/chat","target":"http://10.0.42.11:11434","status":200,"duration_ms":940,"ttfb_ms":55}}',
    '{"level":"verbose","time":"2026-12-19T14:03:22.101Z","source":"service-bridge","sublevel":"broker","message":"ollama-proxy:proxy/request-started","data":{"id":"9f1c2a7e-0001","node_id":"hub-gpu-01","method":"POST","path":"/v1/chat/completions","target":"http://10.0.42.11:11434"}}',
    '{"level":"verbose","time":"2026-12-19T14:03:26.010Z","source":"service-bridge","sublevel":"broker","message":"ollama-proxy:proxy/request","data":{"id":"9f1c2a7e-0005","node_id":"hub-gpu-01","method":"POST","path":"/v1/chat/completions","target":"http://10.0.42.11:11434","status":200,"duration_ms":88}}',
    '{"level":"verbose","time":"2026-12-19T14:03:26.020Z","source":"service-bridge","sublevel":"broker","message":"ollama-proxy:proxy/request","data":{"id":"9f1c2a7e-0006","method":"POST","path":"/v1/chat/completions","target":"","status":502,"duration_ms":1,"error":"no node advertises requested model"}}',
    '{"level":"verbose","time":"2026-12-19T14:03:26.100Z","source":"service-bridge","sublevel":"broker","message":"errors:update","data":{"errors":[]}}',
    '{"level":"info","time":"2026-12-19T14:03:26.200Z","source":"service-bridge","sublevel":"lifecycle","message":"Started modular service processes"}',
    '{"level":"verbose","time":"2026-12-19T14:03'
]

const FIXTURE_DIR = mkdtempSync(join(tmpdir(), 'routing-baseline-'))
const FIXTURE_PATH = join(FIXTURE_DIR, 'nvpair.jsonl')
writeFileSync(FIXTURE_PATH, FIXTURE_LINES.join('\n') + '\n')
after(() => rmSync(FIXTURE_DIR, { recursive: true, force: true }))

const EXPECTED_GROUPS = [
    {
        node: 'hub-gpu-01',
        model: 'llama3.2:3b',
        requests: 1,
        statuses: { 200: 1 },
        ttfb_ms: { median: 55, p95: 55 }
    },
    {
        node: 'hub-gpu-01',
        model: 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M',
        requests: 3,
        statuses: { 200: 1, 429: 1, 502: 1 },
        ttfb_ms: { median: 150, p95: 212 }
    }
]
const EXPECTED_TOTALS = { dispatches: 4, count429: 1, count502: 1, count503: 0 }

function fixtureReport() {
    return tabulate(parseLogLines(readFileSync(FIXTURE_PATH, 'utf8')))
}

function runCli(...args) {
    return execFileSync(process.execPath, [SCRIPT, ...args], { encoding: 'utf8' })
}

test('tabulate counts relayed proxy/request rows per (node, model)', () => {
    const groups = fixtureReport().groups
    assert.deepEqual(
        groups.map(group => ({ node: group.node, model: group.model, requests: group.requests })),
        [
            { node: 'hub-gpu-01', model: 'llama3.2:3b', requests: 1 },
            { node: 'hub-gpu-01', model: 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M', requests: 3 }
        ]
    )
})

test('tabulate keeps 429 distinct from 502 in the status histogram', () => {
    const qwen = fixtureReport().groups.find(group => group.model === 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M')
    assert.deepEqual(qwen.statuses, { 200: 1, 429: 1, 502: 1 })
})

test('tabulate reports TTFB median and p95 by nearest rank', () => {
    // Samples [96, 150, 212]: nearest-rank p50 is the 2nd value, p95 the
    // 3rd — an interpolated p95 (205.8) would fail this assertion.
    const report = fixtureReport()
    assert.deepEqual(report.groups.find(group => group.model === 'llama3.2:3b').ttfb_ms, { median: 55, p95: 55 })
    assert.deepEqual(report.groups.find(group => group.model === 'mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M').ttfb_ms, {
        median: 150,
        p95: 212
    })
})

test('tabulate totals dispatches and 429/502/503 counts', () => {
    assert.deepEqual(fixtureReport().totals, EXPECTED_TOTALS)
})

test('tabulate keeps median and p95 nearest-rank for an even sample count', () => {
    // Two samples [10, 20]: nearest-rank p50 is the 1st value and p95 the
    // 2nd — the median stays an observed TTFB, never an average of two.
    const report = tabulate([10, 20].map(ttfb => ({
        message: 'ollama-proxy:proxy/request',
        data: { node_id: 'n', model: 'm', status: 200, ttfb_ms: ttfb }
    })))
    assert.deepEqual(report.groups[0].ttfb_ms, { median: 10, p95: 20 })
})

test('tabulate reports unknown TTFB when no row in a group carries it', () => {
    // Absent is not zero: a group whose rows all lack ttfb_ms (upstream
    // errors never reach ModifyResponse) reports null, not 0.
    const report = tabulate([
        { message: 'ollama-proxy:proxy/request', data: { node_id: 'n', model: 'm', status: 502 } }
    ])
    assert.equal(report.groups[0].ttfb_ms, null)
    assert.equal(report.groups[0].requests, 1)
    assert.equal(report.totals.dispatches, 1)
})

test('tabulate ignores other methods, untagged requests, and malformed lines', () => {
    const report = tabulate([
        'not-an-entry',
        null,
        42,
        { message: 'ollama-proxy:proxy/request-started', data: { node_id: 'n', model: 'm', status: 200 } },
        { message: 'errors:update', data: { errors: [] } },
        { message: 'ollama-proxy:proxy/request', data: { node_id: 'n', status: 200 } },
        { message: 'ollama-proxy:proxy/request', data: { model: 'm', status: 200 } },
        { message: 'ollama-proxy:proxy/request', data: 'not-an-object' }
    ])
    assert.deepEqual(report, {
        groups: [],
        totals: { dispatches: 0, count429: 0, count502: 0, count503: 0 }
    })
})

test('tabulate accepts the bare proxy/request method', () => {
    const report = tabulate([
        {
            message: 'proxy/request',
            time: '2026-01-01T00:00:00.000Z',
            data: { node_id: 'n', model: 'm', status: 200, ttfb_ms: 5 }
        }
    ])
    assert.equal(report.totals.dispatches, 1)
    assert.deepEqual(report.groups, [
        { node: 'n', model: 'm', requests: 1, statuses: { 200: 1 }, ttfb_ms: { median: 5, p95: 5 } }
    ])
})

test('tabulate counts rows at or after the since timestamp', () => {
    const rows = ['00:00:00.000', '00:00:00.500', '00:00:01.000'].map((clock, index) => ({
        message: 'ollama-proxy:proxy/request',
        time: `2026-01-01T${clock}Z`,
        data: { node_id: 'n', model: 'm', status: 200 + index }
    }))
    const report = tabulate(rows, { since: '2026-01-01T00:00:00.500Z' })
    assert.equal(report.totals.dispatches, 2)
})

test('the CLI prints the JSON report for a log file', () => {
    const report = JSON.parse(runCli('--log', FIXTURE_PATH, '--json'))
    assert.deepEqual(report, { groups: EXPECTED_GROUPS, totals: EXPECTED_TOTALS })
})

test('the CLI --since filters rows by log time', () => {
    const report = JSON.parse(runCli('--log', FIXTURE_PATH, '--since', '2026-12-19T14:03:24.502Z', '--json'))
    // The 502 row sits exactly at the boundary and stays; the two earlier
    // completions drop out.
    assert.equal(report.totals.dispatches, 2)
    assert.deepEqual(report.groups.map(group => group.requests), [1, 1])
})

test('the CLI exits non-zero when --log is missing', () => {
    // stdio piped so the usage text lands in the error, not the test output.
    assert.throws(
        () => execFileSync(process.execPath, [SCRIPT], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] }),
        err => err.status === 2 && err.stderr.includes('--log is required')
    )
})
