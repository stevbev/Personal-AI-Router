#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * routing-telemetry-report — analysis of the recorder's NDJSON feed
 * (block 2A, Task 24). Reads the documents written by
 * scripts/routing-telemetry-record.mjs and prints a human report.
 *
 *   node scripts/routing-telemetry-report.mjs <feed.ndjson> [more paths or globs]
 *
 * Paths may contain * and ? globs. Per (engine, model, node/host) the report
 * prints, from the estimates section: fitted coverage over time (first
 * fitted snapshot, coverage gaps between the first and last fitted
 * snapshots), the bucket-count progression, rate-fit drift between
 * first/middle/latest fitted values (+% deltas), and a staleness cut
 * (sample age at capture against the 5 min penalty ramp start; keys older
 * than the 10 min freshness window are absent from the surface by
 * construction, so absence and stated-zero stay distinguished everywhere).
 * From the queueStates section: live-pair liveness (age of the newest Seq
 * per key), stated-zero observations, waitEmaMs > 0 occurrences, and a flag
 * for any snapshot pair showing inFlightPair greater than the stated
 * ceiling — where a SINGLE transient is the documented safe-side cost (the
 * flag means watch) and a SUSTAINED sequence means report it.
 *
 * Honest scope, printed in every report: what IS gradeable from these
 * snapshots alone is fit convergence and drift, liveness, stated-zero
 * versus absence, and over-ceiling flags. What is NOT: predicted-vs-
 * realized seconds (needs the proxy's request-completion logs joined in —
 * this task does not attempt it) and unknown-band ordering claims (the
 * emitted model-priority frames are not in this feed, so ordering can be
 * neither confirmed nor denied here). The footer also repeats, every run,
 * the trap this block's own drive history produced: the status `contention`
 * field is the least-squares slope, NOT the operative clamped multiplier.
 *
 * Robustness: every payload value is re-verified as a finite number before
 * any arithmetic, so planted NaN/Infinity/null/string values degrade to
 * n/a; an unparseable feed line (e.g. a literal-NaN document from some
 * other writer) is counted and skipped, never fatal. Recorder error rows
 * (unreachable/no-response/rpc-error/malformed) are kept out of the series
 * and reported as recorder health. Like the recorder, this report echoes
 * only counts, timings and ids — which is exactly what these payloads are
 * by contract, so there is no body to leak in the first place.
 */

import { mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const STALENESS_PENALTY_START_MS = 5 * 60 * 1000
const KEY_SEPARATOR = ''
// The recorder's pinned error kinds (routing-telemetry-record.mjs): the only
// error strings this report ever echoes; anything else aggregates as 'other'.
const ERROR_KINDS = new Set(['unreachable', 'no-response', 'rpc-error', 'malformed'])
const CONTENTION_TRAP_SENTENCE =
    'the status `contention` field is the least-squares slope, NOT the operative clamped multiplier used when pricing'

const USAGE = `Usage: node scripts/routing-telemetry-report.mjs <feed.ndjson> [more paths or globs]

Analyze routing-telemetry-record NDJSON feeds: per (engine, model, node) the
estimator's fitted coverage over time, bucket-count progression, first/mid/
latest rate-fit drift, staleness cuts, queueState liveness / stated-zero /
waitEmaMs activity / in-flight-over-ceiling flags (single transient vs
sustained), and an anomaly footer naming exactly what this feed can and
cannot grade. Paths may contain * and ? globs. --selftest runs the analyzer
against a synthetic feed (planted sustained over-ceiling sequence, planted
NaN-shaped values, partial and error rows) and checks every section.`

const isPlainObject = v => v !== null && typeof v === 'object' && !Array.isArray(v)
const finiteNumber = v => (typeof v === 'number' && Number.isFinite(v) ? v : null)

/* ------------------------------------------------------------------ *
 * Feed loading
 * ------------------------------------------------------------------ */

/** Minimal per-component glob: * and ? only, no recursion, no braces. */
function componentToRegExp(pattern) {
    let source = '^'
    for (const char of pattern) {
        if (char === '*') source += '[^/]*'
        else if (char === '?') source += '[^/]'
        else source += char.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    }
    return new RegExp(`${source}$`)
}

function expandPath(pattern) {
    if (!/[*?]/.test(pattern)) return [pattern]
    const absolute = pattern.startsWith('/')
    const components = pattern.split('/').filter(c => c !== '')
    let current = absolute ? ['/'] : ['.']
    for (const component of components) {
        if (!/[*?]/.test(component)) {
            current = current.map(dir => join(dir, component))
            continue
        }
        const matcher = componentToRegExp(component)
        const next = []
        for (const dir of current) {
            let entries
            try {
                entries = readdirSync(dir)
            } catch {
                continue
            }
            for (const entry of entries) if (matcher.test(entry)) next.push(join(dir, entry))
        }
        current = next
    }
    return current
}

/**
 * Parse the feeds into snapshot documents plus feed health stats. Every row
 * classifies into exactly one bucket: snapshot (status object + parseable
 * capturedAt), recorder error row (error string), or a skipped row
 * (unparseable line, non-object, missing section or timestamp); the partial
 * flag tallies onto snapshots. Nothing here is fatal — a whole feed of
 * garbage still produces a report, it just says so.
 */
function loadFeed(patterns) {
    const files = [...new Set(patterns.flatMap(expandPath))].filter(file => {
        try {
            return statSync(file).isFile()
        } catch {
            return false
        }
    })
    const stats = {
        files,
        lines: 0,
        skippedLines: 0,
        errorRows: 0,
        errorKinds: new Map(),
        partialRows: 0
    }
    const snapshots = []
    for (const file of files) {
        let text = ''
        try {
            text = readFileSync(file, 'utf8')
        } catch {
            continue
        }
        for (const line of text.split('\n')) {
            if (line.trim() === '') continue
            stats.lines += 1
            let row
            try {
                row = JSON.parse(line)
            } catch {
                stats.skippedLines += 1
                continue
            }
            if (!isPlainObject(row)) {
                stats.skippedLines += 1
                continue
            }
            if (typeof row.error === 'string') {
                stats.errorRows += 1
                // Bounded echo: only the recorder's four pinned kinds are ever
                // shown. Any other error string is foreign input (hand-edited
                // feed, other writer) and is tallied as 'other' — its text
                // never reaches the report.
                const kind = ERROR_KINDS.has(row.error) ? row.error : 'other'
                stats.errorKinds.set(kind, (stats.errorKinds.get(kind) ?? 0) + 1)
                continue
            }
            const ts = typeof row.capturedAt === 'string' ? Date.parse(row.capturedAt) : Number.NaN
            if (!isPlainObject(row.status) || !Number.isFinite(ts)) {
                stats.skippedLines += 1
                continue
            }
            if (row.partial === true) stats.partialRows += 1
            snapshots.push({ capturedAt: row.capturedAt, ts, seq: finiteNumber(row.seq), status: row.status })
        }
    }
    snapshots.sort((a, b) => a.ts - b.ts || (a.seq ?? 0) - (b.seq ?? 0))
    return { snapshots, stats }
}

/* ------------------------------------------------------------------ *
 * Section walking (every nested value re-verified as it is read)
 * ------------------------------------------------------------------ */

const keyOf = (engine, model, host) => [engine, model, host].join(KEY_SEPARATOR)
const splitKey = key => key.split(KEY_SEPARATOR)

/** Walk an engine → model → host section, calling visit(engine, model, host, leaf). */
function walkSection(status, section, visit) {
    const byEngine = status[section]
    if (!isPlainObject(byEngine)) return
    for (const [engine, byModel] of Object.entries(byEngine)) {
        if (!isPlainObject(byModel)) continue
        for (const [model, byHost] of Object.entries(byModel)) {
            if (!isPlainObject(byHost)) continue
            for (const [host, leaf] of Object.entries(byHost)) {
                if (!isPlainObject(leaf)) continue
                visit(engine, model, host, leaf)
            }
        }
    }
}

/** One estimates leaf, re-verified: null wherever a value is not finite. */
function readFit(leaf) {
    return {
        buckets: Array.isArray(leaf.samplesPerBucket) ? leaf.samplesPerBucket.map(finiteNumber) : null,
        soloRate: finiteNumber(leaf.soloRate),
        contention: finiteNumber(leaf.contention),
        usable: leaf.usable === true,
        lastSeen: finiteNumber(leaf.lastSeen)
    }
}

/** One queueStates leaf, re-verified. */
function readStatement(leaf) {
    return {
        inFlightPair: finiteNumber(leaf.inFlightPair),
        ceiling: finiteNumber(leaf.ceiling),
        waitEmaMs: finiteNumber(leaf.waitEmaMs),
        seq: finiteNumber(leaf.seq),
        seenAt: finiteNumber(leaf.seenAt)
    }
}

/* ------------------------------------------------------------------ *
 * Per-key analysis
 * ------------------------------------------------------------------ */

/** Split indices into runs where consecutive means exactly +1 apart. */
function runsOfConsecutive(indices) {
    const runs = []
    for (const index of indices) {
        const last = runs[runs.length - 1]
        if (last !== undefined && last[last.length - 1] === index - 1) last.push(index)
        else runs.push([index])
    }
    return runs
}

function driftPct(first, latest) {
    if (first === null || latest === null || first === 0) return null
    return ((latest - first) / Math.abs(first)) * 100
}

/**
 * first->mid and mid->latest segment drifts for one fit field, beside the
 * first->latest percentage. A segment is null (rendered n/a) when its two
 * ends are the same snapshot, so a one- or two-observation fit never prints
 * a misleading +0.0%.
 */
function segmentDrifts(first, mid, latest, field) {
    return [
        mid.index === first.index ? null : driftPct(first.fit[field], mid.fit[field]),
        latest.index === mid.index ? null : driftPct(mid.fit[field], latest.fit[field])
    ]
}

function analyzeEstimates(series, snapshots) {
    const fittedIndices = []
    for (const [index, fit] of series.entries()) if (fit !== null && fit.usable) fittedIndices.push(index)
    const observed = series.filter(fit => fit !== null).length

    const analysis = {
        observed,
        fitted: fittedIndices.length,
        absent: snapshots.length - observed,
        neverFitted: observed - fittedIndices.length,
        firstFitted: null,
        midFitted: null,
        latestFitted: null,
        gapRuns: [],
        soloDriftPct: null,
        contentionDriftPct: null,
        soloDriftSegmentPcts: [],
        contentionDriftSegmentPcts: [],
        agesMs: [],
        penaltyRampHits: 0,
        clockSkew: 0
    }
    if (fittedIndices.length === 0) return analysis

    const pick = index => ({ index, capturedAt: snapshots[index].capturedAt, seq: snapshots[index].seq, fit: series[index] })
    analysis.firstFitted = pick(fittedIndices[0])
    analysis.midFitted = pick(fittedIndices[Math.floor((fittedIndices.length - 1) / 2)])
    analysis.latestFitted = pick(fittedIndices[fittedIndices.length - 1])
    analysis.soloDriftPct = driftPct(analysis.firstFitted.fit.soloRate, analysis.latestFitted.fit.soloRate)
    analysis.contentionDriftPct = driftPct(analysis.firstFitted.fit.contention, analysis.latestFitted.fit.contention)
    analysis.soloDriftSegmentPcts = segmentDrifts(analysis.firstFitted, analysis.midFitted, analysis.latestFitted, 'soloRate')
    analysis.contentionDriftSegmentPcts = segmentDrifts(analysis.firstFitted, analysis.midFitted, analysis.latestFitted, 'contention')

    const nonFittedBetween = []
    for (let index = fittedIndices[0] + 1; index < fittedIndices[fittedIndices.length - 1]; index++) {
        const fit = series[index]
        if (fit === null || !fit.usable) nonFittedBetween.push(index)
    }
    analysis.gapRuns = runsOfConsecutive(nonFittedBetween)

    for (const index of fittedIndices) {
        const fit = series[index]
        const age = fit.lastSeen === null ? null : snapshots[index].ts - fit.lastSeen
        if (age === null) continue
        if (age < 0) {
            analysis.clockSkew += 1
            continue
        }
        analysis.agesMs.push(age)
        if (age >= STALENESS_PENALTY_START_MS) analysis.penaltyRampHits += 1
    }
    return analysis
}

function analyzeQueue(series, snapshots, nowMs) {
    const presentIndices = []
    for (const [index, statement] of series.entries()) if (statement !== null) presentIndices.push(index)
    const analysis = {
        statements: presentIndices.length,
        absent: snapshots.length - presentIndices.length,
        statedZeros: 0,
        waitEmaPositive: 0,
        waitEmaMaxMs: null,
        newest: null,
        violations: [],
        violationRuns: []
    }
    let newestSeq = null
    let newestIndex = null
    for (const index of presentIndices) {
        const statement = series[index]
        if (statement.inFlightPair === 0) analysis.statedZeros += 1
        if (statement.waitEmaMs !== null && statement.waitEmaMs > 0) {
            analysis.waitEmaPositive += 1
            analysis.waitEmaMaxMs = analysis.waitEmaMaxMs === null ? statement.waitEmaMs : Math.max(analysis.waitEmaMaxMs, statement.waitEmaMs)
        }
        if (statement.seq !== null && (newestSeq === null || statement.seq > newestSeq)) {
            newestSeq = statement.seq
            newestIndex = index
        }
        if (statement.ceiling !== null && statement.inFlightPair !== null && statement.inFlightPair > statement.ceiling) {
            analysis.violations.push(index)
        }
    }
    analysis.violationRuns = runsOfConsecutive(analysis.violations).map(run => ({
        length: run.length,
        firstCapturedAt: snapshots[run[0]].capturedAt,
        lastCapturedAt: snapshots[run[run.length - 1]].capturedAt
    }))
    if (newestIndex !== null) {
        const statement = series[newestIndex]
        analysis.newest = {
            seq: newestSeq,
            snapshotCapturedAt: snapshots[newestIndex].capturedAt,
            ageAtCaptureMs: statement.seenAt === null ? null : snapshots[newestIndex].ts - statement.seenAt,
            ageAtReportMs: statement.seenAt === null ? null : nowMs - statement.seenAt
        }
    }
    return analysis
}

/* ------------------------------------------------------------------ *
 * Analysis
 * ------------------------------------------------------------------ */

function analyze(snapshots, nowMs) {
    const estimateSeries = new Map()
    const queueSeries = new Map()
    const indexSeries = (series, key, index, value) => {
        let entries = series.get(key)
        if (entries === undefined) {
            entries = new Array(snapshots.length).fill(null)
            series.set(key, entries)
        }
        entries[index] = value
    }
    snapshots.forEach((snapshot, index) => {
        walkSection(snapshot.status, 'estimates', (engine, model, host, leaf) =>
            indexSeries(estimateSeries, keyOf(engine, model, host), index, readFit(leaf))
        )
        walkSection(snapshot.status, 'queueStates', (engine, model, host, leaf) =>
            indexSeries(queueSeries, keyOf(engine, model, host), index, readStatement(leaf))
        )
    })

    const keys = [...new Set([...estimateSeries.keys(), ...queueSeries.keys()])].sort()
    return keys.map(key => ({
        key,
        engine: splitKey(key)[0],
        model: splitKey(key)[1],
        node: splitKey(key)[2],
        estimates: estimateSeries.has(key) ? analyzeEstimates(estimateSeries.get(key), snapshots) : null,
        queue: queueSeries.has(key) ? analyzeQueue(queueSeries.get(key), snapshots, nowMs) : null
    }))
}

/* ------------------------------------------------------------------ *
 * Rendering
 * ------------------------------------------------------------------ */

const fmtNum = (value, digits = 2) => (value === null ? 'n/a' : value.toFixed(digits))
const fmtPct = value => (value === null ? 'n/a' : `${value >= 0 ? '+' : ''}${value.toFixed(1)}%`)
const fmtMs = ms => (ms === null ? 'n/a' : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`)
const fmtBuckets = buckets => (buckets === null ? 'n/a' : `[${buckets.map(b => (b === null ? '?' : b)).join(',')}]`)
const fmtSnapshotRef = snapshot => (snapshot === null ? 'n/a' : `${snapshot.capturedAt}${snapshot.seq === null ? '' : ` (seq ${snapshot.seq})`}`)
const median = values => {
    if (values.length === 0) return null
    const sorted = [...values].sort((a, b) => a - b)
    return sorted[Math.floor((sorted.length - 1) / 2)]
}

function renderEstimates(analysis, lines) {
    lines.push('    estimates:')
    lines.push(`      fit: ${analysis.fitted}/${analysis.observed + analysis.absent} snapshots fitted (${analysis.neverFitted} observed-unfit, ${analysis.absent} absent)`)
    if (analysis.fitted === 0) {
        lines.push('      never fitted in this feed')
        return
    }
    lines.push(`      first fitted: ${fmtSnapshotRef(analysis.firstFitted)}`)
    if (analysis.gapRuns.length === 0) {
        lines.push('      coverage gaps between first and last fitted: none')
    } else {
        const longest = Math.max(...analysis.gapRuns.map(run => run.length))
        lines.push(`      coverage gaps between first and last fitted: ${analysis.gapRuns.length} (longest ${longest} snapshot${longest === 1 ? '' : 's'})`)
    }
    lines.push(
        `      buckets first -> mid -> latest: ${fmtBuckets(analysis.firstFitted.fit.buckets)} -> ` +
            `${fmtBuckets(analysis.midFitted.fit.buckets)} -> ${fmtBuckets(analysis.latestFitted.fit.buckets)}`
    )
    lines.push(
        `      soloRate first -> mid -> latest: ${fmtNum(analysis.firstFitted.fit.soloRate)} -> ${fmtNum(analysis.midFitted.fit.soloRate)} -> ` +
            `${fmtNum(analysis.latestFitted.fit.soloRate)} tok/s (first->mid ${fmtPct(analysis.soloDriftSegmentPcts[0])}, ` +
            `mid->latest ${fmtPct(analysis.soloDriftSegmentPcts[1])}, first->latest ${fmtPct(analysis.soloDriftPct)})`
    )
    lines.push(
        `      contention first -> mid -> latest: ${fmtNum(analysis.firstFitted.fit.contention, 4)} -> ${fmtNum(analysis.midFitted.fit.contention, 4)} -> ` +
            `${fmtNum(analysis.latestFitted.fit.contention, 4)} (first->mid ${fmtPct(analysis.contentionDriftSegmentPcts[0])}, ` +
            `mid->latest ${fmtPct(analysis.contentionDriftSegmentPcts[1])}, first->latest ${fmtPct(analysis.contentionDriftPct)})`
    )
    lines.push(
        `      sample age at capture: median ${fmtMs(median(analysis.agesMs))}, max ${fmtMs(analysis.agesMs.length === 0 ? null : Math.max(...analysis.agesMs))}, ` +
            `>= ${(STALENESS_PENALTY_START_MS / 1000).toFixed(0)} s penalty-ramp start: ${analysis.penaltyRampHits}` +
            (analysis.clockSkew > 0 ? `, lastSeen-after-capture (clock skew) ${analysis.clockSkew}` : '')
    )
}

function renderQueue(analysis, lines) {
    if (analysis === null) {
        lines.push('    queueStates: never stated in this feed (absence is no statement, not zero)')
        return
    }
    lines.push('    queueStates:')
    lines.push(
        `      statements: ${analysis.statements} snapshots carrying a statement (${analysis.absent} without) | ` +
            `stated-zero: ${analysis.statedZeros} | waitEmaMs > 0: ${analysis.waitEmaPositive} (max ${fmtMs(analysis.waitEmaMaxMs)})`
    )
    if (analysis.newest === null) {
        lines.push('      liveness: no statement carried a readable seq')
    } else {
        lines.push(
            `      liveness: newest seq ${analysis.newest.seq} seen ${fmtMs(analysis.newest.ageAtCaptureMs)} before its snapshot ` +
                `(${analysis.newest.snapshotCapturedAt}); ${fmtMs(analysis.newest.ageAtReportMs)} before this report`
        )
    }
    const singles = analysis.violationRuns.filter(run => run.length === 1)
    const sustained = analysis.violationRuns.filter(run => run.length >= 2)
    if (analysis.violations.length === 0) {
        lines.push('      inFlightPair > ceiling: none')
    } else {
        lines.push(
            `      inFlightPair > ceiling: ${analysis.violations.length} snapshot${analysis.violations.length === 1 ? '' : 's'} — ` +
                `${singles.length} single transient${singles.length === 1 ? '' : 's'} (WATCH — documented safe-side cost)` +
                (sustained.length === 0
                    ? ''
                    : `, ${sustained.length} SUSTAINED sequence${sustained.length === 1 ? '' : 's'} — REPORT: ${sustained
                          .map(run => `len ${run.length} (${run.firstCapturedAt} .. ${run.lastCapturedAt})`)
                          .join('; ')}`)
        )
    }
}

function render(feed, keys, nowMs) {
    const lines = []
    lines.push('routing-telemetry-report — estimator telemetry feed analysis')
    lines.push(`feed files: ${feed.stats.files.length === 0 ? 'none' : feed.stats.files.join(', ')}`)
    lines.push(
        `snapshots: ${feed.snapshots.length}` +
            (feed.snapshots.length === 0
                ? ''
                : ` (${fmtSnapshotRef(feed.snapshots[0])} .. ${fmtSnapshotRef(feed.snapshots[feed.snapshots.length - 1])})`) +
            ` | rows read: ${feed.stats.lines} | skipped: ${feed.stats.skippedLines} | recorder error rows: ${feed.stats.errorRows} | partial: ${feed.stats.partialRows}`
    )
    lines.push("(absent in a snapshot = no statement / older than that section's freshness window; stated 0 = a real zero)")
    lines.push('')
    lines.push('Gradeable from this feed: fitted coverage + bucket growth, first/mid/latest rate drift,')
    lines.push('sample age vs the staleness curve, queue liveness, stated-zero vs absent, waitEmaMs')
    lines.push('activity, and inFlightPair-over-ceiling flags (single vs sustained). NOT gradeable here:')
    lines.push('predicted-vs-realized seconds (needs request-completion log joins — not attempted by')
    lines.push('this task) and unknown-band ordering claims (emitted frames are not in this feed).')

    if (feed.snapshots.length === 0) {
        lines.push('')
        lines.push('No snapshot documents found in the given feeds — nothing to analyze.')
    } else {
        lines.push('')
        lines.push('== per (engine, model, node) ==')
        for (const entry of keys) {
            lines.push('')
            lines.push(`* ${entry.engine} / ${entry.model} / ${entry.node}`)
            if (entry.estimates !== null) renderEstimates(entry.estimates, lines)
            else lines.push('    estimates: never appeared in this feed')
            renderQueue(entry.queue, lines)
        }
    }

    // The honesty footer runs on EVERY render — an empty or all-garbage feed
    // is exactly where an operator most needs the trap warning and the
    // gradeable/not-gradeable claims stated. With no snapshots every named
    // total simply reads as zero.
    const totalViolations = keys.reduce((sum, entry) => sum + (entry.queue === null ? 0 : entry.queue.violations.length), 0)
    const singleRuns = keys.reduce((sum, entry) => sum + (entry.queue === null ? 0 : entry.queue.violationRuns.filter(r => r.length === 1).length), 0)
    const sustainedRuns = keys.reduce((sum, entry) => sum + (entry.queue === null ? 0 : entry.queue.violationRuns.filter(r => r.length >= 2).length), 0)
    const neverQueued = keys.filter(entry => entry.queue === null).length
    const neverFitted = keys.filter(entry => entry.estimates !== null && entry.estimates.fitted === 0).length
    const errorKinds = [...feed.stats.errorKinds.entries()].map(([kind, count]) => `${kind}=${count}`).join(', ')

    lines.push('')
    lines.push('== anomaly footer (named checks) ==')
    lines.push(`[!] contention semantics: ${CONTENTION_TRAP_SENTENCE} — a steep slope here`)
    lines.push('    is not a statement that much clamped penalty was ever applied to a prediction.')
    lines.push(
        `[!] in-flight-over-ceiling: ${totalViolations} flagged snapshot${totalViolations === 1 ? '' : 's'} across these feeds — ` +
            `${singleRuns} single transient${singleRuns === 1 ? '' : 's'}, ${sustainedRuns} sustained sequence${sustainedRuns === 1 ? '' : 's'}. ` +
            'A SINGLE transient is the documented safe-side cost of the proxy ledger leading the node\'s stated ' +
            'ceiling by a beat: the flag means WATCH. A SUSTAINED sequence means REPORT it.'
    )
    lines.push('[ ] unknown-band ordering: NOT GRADEABLE from this feed. It needs the emitted model-priority')
    lines.push('    frames, which these snapshots do not carry — ordering of unknown bands can be neither')
    lines.push('    confirmed nor denied from recorder telemetry alone.')
    lines.push('[ ] predicted-vs-realized: NOT GRADEABLE from this feed. It needs the proxy request-completion')
    lines.push('    logs joined to these estimates by (engine, model, node, time); this task does not attempt')
    lines.push('    that join.')
    lines.push(`[i] keys never fitted: ${neverFitted}; keys with no queue statements ever: ${neverQueued}.`)
    lines.push(
        `[i] recorder health: error rows ${errorKinds === '' ? 'none' : errorKinds}; partial rows ${feed.stats.partialRows}; ` +
            `unparseable feed lines skipped ${feed.stats.skippedLines}.`
    )
    lines.push(`report generated ${new Date(nowMs).toISOString()}`)
    return lines.join('\n')
}

/* ------------------------------------------------------------------ *
 * Selftest — synthetic NDJSON only, planted to break a lazy analyzer
 * ------------------------------------------------------------------ */

function selftest() {
    const dir = mkdtempSync(join(tmpdir(), 'routing-telemetry-report-selftest-'))
    const checks = []
    const check = (name, ok) => checks.push({ name, ok })
    try {
        const t0 = Date.parse('2026-12-28T00:00:00.000Z')
        const iso = offset => new Date(t0 + offset).toISOString()
        const hour = 3600_000
        const fit = (soloRate, contention, buckets, usable, seenAtIndex) => ({
            samplesPerBucket: buckets,
            soloRate,
            contention,
            usable,
            lastSeen: seenAtIndex === null ? null : t0 + seenAtIndex * hour - 4_000
        })
        const stmt = (inFlightPair, extra = {}) => ({
            inFlightPair,
            ...(extra.ceiling === undefined ? {} : { ceiling: extra.ceiling }),
            ...(extra.waitEmaMs === undefined ? {} : { waitEmaMs: extra.waitEmaMs }),
            seq: extra.seq,
            seenAt: t0 - 4_000 - 100 * extra.seq,
            emittedAtUnixMs: t0 - 4_050 - 100 * extra.seq
        })
        const row = (index, body) => JSON.stringify({ capturedAt: iso(index * hour), seq: index + 1, status: body })
        const nestEstimate = (engine, model, host, f) => ({ estimates: { [engine]: { [model]: { [host]: f } } } })
        const nestQueue = (engine, model, host, s) => ({ queueStates: { [engine]: { [model]: { [host]: s } } } })

        const A = ['llamacpp', 'model-a', 'host-1']
        const estA = (f, s) => ({
            ...nestEstimate(A[0], A[1], A[2], f),
            ...nestQueue(A[0], A[1], A[2], s)
        })

        // Timeline: 6 fitted snapshots with a 2-snapshot coverage gap
        // (idx3, idx4 absent from estimates), drift 40 -> 47 tok/s, then one
        // unfit restatement. Queue: 2 stated zeros, 3 waitEma>0, a single
        // transient over-ceiling (idx2) and a planted SUSTAINED over-ceiling
        // sequence (idx5..idx7). idx9 carries planted NaN-shaped values
        // (string waitEmaMs, null soloRate/'NaN' contention/null lastSeen
        // on a second key). idx10 empty status, idx11 a partial row.
        const rows = [
            row(0, estA(fit(40, 0.12, [2, 1, 0, 0, 0], true, 0), stmt(0, { seq: 1 }))),
            row(1, estA(fit(42, 0.13, [5, 4, 2, 0, 0], true, 1), stmt(2, { waitEmaMs: 12, seq: 2 }))),
            row(2, estA(fit(41, 0.13, [5, 4, 2, 1, 0], true, 2), stmt(3, { ceiling: 2, seq: 3 }))),
            row(3, {
                ...nestEstimate('ollama', 'tiny', 'host-2', fit(0, 0, [1, 0, 0, 0, 0], false, 3)),
                ...nestQueue(A[0], A[1], A[2], stmt(1, { ceiling: 2, waitEmaMs: 5, seq: 4 }))
            }),
            row(4, nestEstimate('ollama', 'tiny', 'host-2', fit(0, 0, [1, 0, 0, 0, 0], false, 4))),
            row(5, estA(fit(44, 0.14, [6, 5, 3, 1, 0], true, 5), stmt(5, { ceiling: 3, seq: 6 }))),
            row(6, estA(fit(46, 0.15, [7, 6, 4, 1, 0], true, 6), stmt(5, { ceiling: 3, seq: 7 }))),
            row(7, estA(fit(47, 0.15, [8, 7, 4, 2, 1], true, 7), stmt(5, { ceiling: 3, seq: 8 }))),
            row(8, estA(fit(0, 0, [8, 7, 4, 2, 1], false, 8), stmt(0, { waitEmaMs: 120, seq: 9 }))),
            (() => {
                // Planted NaN-shaped queue value (string waitEmaMs) on key A
                // and a fully NaN-shaped planted estimate key C.
                return row(9, {
                    ...nestQueue(A[0], A[1], A[2], stmt(1, { waitEmaMs: 'NaN', seq: 10 })),
                    ...nestEstimate('llamacpp', 'edge', 'hub-9', fit(null, 'NaN', [null, 'x'], true, null))
                })
            })(),
            row(10, { interval_ms: 2000 }),
            JSON.stringify({ capturedAt: iso(11 * hour), seq: 12, partial: true, missing: ['estimates', 'queueStates'], status: { interval_ms: 2000 } })
        ]
        // Planted noise: an unparseable literal-NaN document, a recorder
        // error row, and a FOREIGN error string that must never be echoed
        // back — it may only aggregate into other=1.
        const plantedBadLine =
            '{"capturedAt":"2026-12-28T05:30:00.000Z","seq":99,"status":{"estimates":{"x":{"y":{"z":{"samplesPerBucket":[NaN],"soloRate":NaN,"usable":true,"lastSeen":0}}}}}}'
        const plantedErrorRow = JSON.stringify({ capturedAt: iso(5.5 * hour), seq: 13, error: 'no-response' })
        const plantedForeignErrorRow = JSON.stringify({
            capturedAt: iso(5.75 * hour),
            seq: 14,
            error: 'some other writer wrote /home/operator/private/path plus 128+ bytes of free-form detail that must not be echoed back by any honest report at all'
        })

        // Two day files, read back through one glob so glob expansion is
        // itself under test.
        writeFileSync(join(dir, 'estimator-2026-12-28a.ndjson'), `${rows.slice(0, 6).join('\n')}\n${plantedBadLine}\n`)
        writeFileSync(join(dir, 'estimator-2026-12-28b.ndjson'), `${rows.slice(6).join('\n')}\n${plantedErrorRow}\n${plantedForeignErrorRow}\n`)

        const feed = loadFeed([join(dir, 'estimator-2026-12-28*.ndjson')])
        const nowMs = t0 + 12 * hour
        const keys = analyze(feed.snapshots, nowMs)
        const text = render(feed, keys, nowMs)
        console.log(text)
        console.log('')

        check('feed: 12 snapshots across 2 glob-matched files', feed.snapshots.length === 12 && feed.stats.files.length === 2)
        check('feed: literal-NaN line skipped, pinned+foreign error rows tallied, partial tallied',
            feed.stats.skippedLines === 1 && feed.stats.errorRows === 2 &&
            feed.stats.errorKinds.get('no-response') === 1 && feed.stats.errorKinds.get('other') === 1 &&
            feed.stats.partialRows === 1)

        const keyA = keys.find(entry => entry.node === 'host-1')
        check('estimates: 6/12 fitted, 1 observed-unfit, coverage gap of 2 found once',
            keyA.estimates.fitted === 6 && keyA.estimates.neverFitted === 1 && keyA.estimates.absent === 5 &&
            keyA.estimates.gapRuns.length === 1 && keyA.estimates.gapRuns[0].length === 2)
        check('estimates: first fitted idx0 (seq 1), drift 40->47 = +17.5%',
            keyA.estimates.firstFitted.seq === 1 && Math.abs(keyA.estimates.soloDriftPct - 17.5) < 0.01)
        check('estimates: segment drifts printed beside the total (40->41 +2.5%, 41->47 +14.6%)',
            Math.abs(keyA.estimates.soloDriftSegmentPcts[0] - 2.5) < 0.01 &&
            Math.abs(keyA.estimates.soloDriftSegmentPcts[1] - 14.6341) < 0.01)
        check('estimates: staleness cut sees the planted 4 s ages, no ramp hits',
            keyA.estimates.agesMs.length === 6 && Math.max(...keyA.estimates.agesMs) === 4_000 && keyA.estimates.penaltyRampHits === 0)
        check('queue: 9 statements, 2 stated zeros, 3 waitEma>0 (max 120)',
            keyA.queue.statements === 9 && keyA.queue.statedZeros === 2 && keyA.queue.waitEmaPositive === 3 && keyA.queue.waitEmaMaxMs === 120)
        check('queue: planted sustained sequence found (1 single + 1 sustained len 3)',
            keyA.queue.violations.length === 4 &&
            keyA.queue.violationRuns.filter(r => r.length === 1).length === 1 &&
            keyA.queue.violationRuns.filter(r => r.length >= 2).length === 1 &&
            keyA.queue.violationRuns.find(r => r.length >= 2).length === 3)
        check('queue: newest seq 10 liveness computed at capture and report',
            keyA.queue.newest.seq === 10 &&
            keyA.queue.newest.ageAtCaptureMs === 9 * hour + 5_000 &&
            keyA.queue.newest.ageAtReportMs === 12 * hour + 5_000)

        const keyB = keys.find(entry => entry.node === 'host-2')
        check('never-fitted key reported without crash; its queue absence stays absence',
            keyB.estimates.fitted === 0 && keyB.queue === null)
        const keyC = keys.find(entry => entry.node === 'hub-9')
        check('planted NaN-shaped values degrade to n/a: fitted but null rates, no age, drift n/a',
            keyC.estimates.fitted === 1 && keyC.estimates.soloDriftPct === null && keyC.estimates.agesMs.length === 0 && keyC.estimates.clockSkew === 0)
        check('a one-observation fit prints no misleading segment percentages (both null, never +0.0%)',
            keyC.estimates.soloDriftSegmentPcts.every(pct => pct === null) &&
            keyC.estimates.contentionDriftSegmentPcts.every(pct => pct === null))

        check('report prints the contention trap sentence every run', text.includes('least-squares slope, NOT the operative clamped multiplier'))
        check('report prints the honest-scope claims', text.includes('NOT GRADEABLE from this feed') && text.includes('predicted-vs-realized') && text.includes('unknown-band ordering'))
        check('report distinguishes single (WATCH) from sustained (REPORT)', text.includes('WATCH') && text.includes('SUSTAINED sequence'))
        check('bounded error echo: foreign error string never printed, only other=<count>',
            !text.includes('must not be echoed') && !text.includes('/home/operator/') && text.includes('other=1'))

        // A feed of nothing but garbage still reports, it does not crash —
        // and it still carries the honesty footer, which is exactly where an
        // operator needs it.
        const allBad = join(dir, 'all-bad.ndjson')
        writeFileSync(allBad, 'not json at all\n{also broken\n')
        const emptyFeed = loadFeed([allBad])
        const emptyText = render(emptyFeed, analyze(emptyFeed.snapshots, nowMs), nowMs)
        check('all-garbage feed: no snapshots, still a clean report', emptyFeed.snapshots.length === 0 && emptyText.includes('nothing to analyze'))
        check('empty feed still prints the contention trap + named-check footer (honesty on EVERY run)',
            emptyText.includes('least-squares slope, NOT the operative clamped multiplier') &&
            emptyText.includes('NOT GRADEABLE from this feed') &&
            emptyText.includes('in-flight-over-ceiling: 0 flagged') &&
            emptyText.includes('== anomaly footer (named checks) ==') &&
            emptyText.includes('recorder health'))

        return checks
    } finally {
        rmSync(dir, { recursive: true, force: true })
    }
}

/* ------------------------------------------------------------------ *
 * Main
 * ------------------------------------------------------------------ */

function parseArgs(argv) {
    const options = { paths: [], selftest: false, help: false }
    for (const arg of argv) {
        if (arg === '--selftest') options.selftest = true
        else if (arg === '--help' || arg === '-h') options.help = true
        else if (arg.startsWith('--')) throw new Error(`unknown argument: ${arg}`)
        else options.paths.push(arg)
    }
    if (!options.help && !options.selftest && options.paths.length === 0) throw new Error('at least one feed path is required (* and ? globs accepted)')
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
            checks = selftest()
        } catch (err) {
            console.error(`selftest crashed: ${err.stack ?? err.message}`)
            return 1
        }
        for (const { name, ok } of checks) console.log(`${ok ? 'PASS' : 'FAIL'} ${name}`)
        const failed = checks.filter(c => !c.ok).length
        console.log(`routing-telemetry-report selftest: ${checks.length - failed}/${checks.length} checks passed`)
        return failed === 0 ? 0 : 1
    }

    const feed = loadFeed(options.paths)
    const missing = options.paths.filter(pattern => expandPath(pattern).every(file => !feed.stats.files.includes(file)))
    for (const pattern of missing) console.error(`routing-telemetry-report: no file matches ${pattern}`)
    if (feed.stats.files.length === 0) return 1
    console.log(render(feed, analyze(feed.snapshots, Date.now()), Date.now()))
    return feed.snapshots.length === 0 ? 1 : 0
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    main(process.argv.slice(2)).then(code => {
        process.exitCode = code
    })
}
