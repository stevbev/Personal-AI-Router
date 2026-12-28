// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// Drive-5/6 replay fixture (task 20, checkpoint 2 re-grade; rulings R2A-26 and
// R2A-27). This is the committed follow-up the task-18 reviewer made
// mandatory-before-ship: the drives-5/6 surfaces, folded through the FULL
// estimator at per-request state, gating execution-window mean error per
// engine per level — the re-grade's numbers, committed as a fixture.
//
// WHAT IT PROVES. Under R2A-26 the estimator prices EXECUTION cost; the
// admission policy owns QUEUE cost. R2A-27 grades that execution against the
// measured EXECUTION WINDOW — the NDJSON field pair (ttfbMs, wallMs):
// window = wallMs − ttfbMs, the client-side counterpart of the proxy
// observation's [committedAt, completion) decode window — the span the fit's
// decode rate is learned on ("decode time is wall minus time-to-first-token —
// the window the intake already folds, spanning generation exactly"). This
// fixture replays both drives' stored intake through the production fold and
// gates, per engine per level at c ≥ 4: mean relative error of predicted
// seconds vs execution-window actual within ±25%, zero unknowns. p50 is
// recorded, never gates. The combined c ≥ 4 mean is logged beside the
// per-level means for the gate-scope ratification line (per-level vs
// combined, execution truth in hand).
//
// SURFACE-IMPORT METHOD (the drive-4 honesty standard: production fold, not
// a hand-built store state). The raw drive NDJSON is throwaway and not in the
// repository. The tables below embed the re-grade's FOLDABLE intake — the
// actual stored samples that survived the proxy's exclusions: seq, pass,
// level, the surface-forced bucket label, start, wall, ttfb, prompt and
// completion tokens. The fold runs through applyObservationAt in completion
// order (the same production fold the scheduler runs; per-request state at
// each dispatch arises naturally — no row is ever folded into its own price,
// the cutoff is completion < startMs).
//
// Bucket labels are the RE-GRADE's surface-forced labels: the reconstruction
// recomputes each row's label from the concurrency overlap integral and,
// where the recorded status surfaces forced it, moves it (drive-5: 6
// resolutions — llamacpp c8 wave-1 rows seq 30-32 of the filler and graded
// passes, bucket 5 → 4; drive-6: 2 — llamacpp c8 seq 31-32 of the filler
// pass). The forced labels reproduce EVERY recorded status surface exactly
// (drive-5: 42/42; drive-6: 48/48 gates; rates within clock tolerance). The
// production fold trusts the incoming label exactly as it trusts the proxy's:
// applyObservationAt folds into observed.Bucket and never re-derives it.
//
// EXCLUSIONS AND THE 429 CENSUS. Rows excluded by the re-grade's
// reconstruction are NOT embedded in the intake tables: broker drops
// (engine/PAIR in-flight disagreement — drive-5: 15 llamacpp + 28 vLLM;
// drive-6: 14 llamacpp + 29 vLLM) and errored rows (drive-5: 8 llamacpp;
// drive-6: 20 llamacpp). The 429'd rows carry NO execution window by
// definition (ttfbMs null) — they are excluded with the disclosed counts
// below, never imputed. All rejections rode llamacpp's single-owner admission
// path; the graded pass of drive-6 lost 4 of 8 c4 rows and all 8 c8 rows,
// which is why drive-6's llamacpp c8 is UNGRADEABLE (zero gradeable rows)
// rather than passing.
//
// A broker drop excludes the row from the SURFACE; it does not erase the
// client's request. The re-grade therefore still GRADED dropped rows against
// their own execution windows — 27 of 84 (drive-5: 5 llamacpp + 9 vLLM;
// drive-6: 2 llamacpp + 11 vLLM; ollama saw no drops) — exactly as the
// original drive-5/6 gradings did; the re-grade's identity cross-checks
// covered every one of them. The grade tables below carry those rows' own
// intake data so the fixture folds the surface without them and prices them
// from their own records.
//
// STATE THAT NO LONGER FEEDS PRICING (R2A-26). The queue-state store
// (queuestate.go — inFlightPair, ceiling, wait EMA) and the capacity
// freeSlots are NOT read here, and nothing in this file reads them: the wait
// term they fed was retired at 3bc47aaa. They ship as documented diagnostics;
// their presence is engagement evidence for the admission side, not an
// estimator input. Admission mechanics (ledger, 429 behavior) are
// PROVEN-ENGAGED by the census, never graded as estimator error.
//
// PIN TOLERANCES. Every grade row's price is pinned to the re-grade's stored
// 3-decimal price within 5.01e-4, its multiplier to the stored 4-decimal
// value within 5.01e-5, and per-level mean/p50 to the recorded 2-decimal
// values within 0.0051 — the recorded values' own decimal rounding. The pins
// are expected to hold BIT-exactly: the mirror validated against the
// estimator's own fixture arms at 3bc47aaa (76/76 arms, fixture-check7) and
// the operation order of every priced term was audited identical between the
// mirror and predictedSecondsLocked (pooled rate, contention fit, clamped
// multiplier interpolation, prefill quotient, staleness composition). The
// tolerances absorb decimal rounding only; any real divergence — a wrong
// label, a wrong state, a mispriced term — moves prices by orders of
// magnitude more.
//
// DISCLOSURES.
//   - Staleness: no row's dispatch age exceeds 4.8 s (drive-5) / 4.0 s
//     (drive-6); the >5-min degradation and the 10-min unknown boundary are
//     unit-pinned (observations_test.go), not drive-exercised here.
//   - Cold load: no cold-load-labeled row survives these drives — the 60-s
//     ttfb cap excluded no graded row, and the warmup rows carry the
//     cold-start TTFB into bucket 1. The prefill path folds real bucket-1
//     prompt/TTFB sums on every row (prediction includes prefill; the
//     execution window excludes it — the residual is the row's own prefill
//     share, ~1-5% on these drives, disclosed per the re-grade record).
//   - Grading convention (carried verbatim from drives 4-6):
//     expectedConcurrency I = c−1; promptEst = engine-stated promptTokens;
//     cacheEst = 0; outputEst = 256; error = (predicted−actual)/actual;
//     p50 = sorted[floor(0.5n)], 0-indexed.
//   - What this fixture does NOT prove: the retired wait term's behavior
//     (gone at 3bc47aaa), admission/ledger correctness (proven, not graded),
//     or any claim beyond these two drives' stored data.
//
// The tables below are generated from the re-grade's own outputs
// (grade7-d5/d6-fixture-input.json, grade7-d5/d6-rows.json) — the same
// numbers the plan doc's re-grade record carries.
const drive56OutputEst = 256

// drive56Models and drive56Hosts key the embedded intake into the store. The
// host UUIDs are fixture-local (drive-4's convention): the store is
// per-(engine, host, model), and the drives' three engines never share a key.
var drive56Models = map[string]string{
	"llamacpp": "mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M",
	"ollama":   "qwen2.5-coder:0.5b",
	"vllm":     "kjarni-ai/Qwen2.5-0.5B-Instruct",
}

var drive56Hosts = map[string]string{
	"llamacpp": "uuid-llamacpp",
	"ollama":   "uuid-ollama",
	"vllm":     "uuid-vllm",
}

// drive56Row is one stored intake sample the re-grade folded: the actual
// request's timing and token counts, with its surface-forced bucket label.
// Level 0 marks a warmup row (the drives' c1/c2 warmups).
type drive56Row struct {
	engine       string
	pass         string // "filler" | "fill2" | "graded"
	seq          int
	level        int
	bucket       int // surface-forced label, 1..5
	startMs      int64
	wallMs       int64
	ttfbMs       int64
	promptTokens int
	outputTokens int
}

// drive56Grade is one gradeable row of the graded pass (c4/c8, HTTP 200,
// execution window derivable) with the re-grade's stored verdict for it:
// price (3 dp), contention multiplier (4 dp), dispatch age, and the
// per-request bucket state the fold had reached at dispatch. The row's own
// intake data (start, wall, ttfb, prompt tokens) rides along: a broker-dropped
// row is excluded from the SURFACE but still grades against its own
// client-observed execution window — the drop never reached the client's
// request, and the original drive-5/6 gradings priced it the same way (the
// re-grade's identity cross-checks covered every such row).
type drive56Grade struct {
	engine            string
	seq               int
	level             int
	startMs           int64
	wallMs            int64
	ttfbMs            int64
	promptTokens      int
	predS             float64
	mult              float64
	ageMs             int64
	bucketsAtDispatch [5]int
}

// drive56Verdict is the re-grade's recorded per-level verdict (R2A-27).
// gradable=false with n=0 marks a level the stored data cannot grade: every
// row was rejected pre-dispatch (429) and carries no execution window. Its
// mean/p50 are NaN — an ungradable level is never presented as a pass.
type drive56Verdict struct {
	engine   string
	level    int
	mean     float64
	p50      float64
	n        int
	unknown  int
	rejected int
	gradable bool
}

// drive56Combined is the re-grade's recorded combined c≥4 mean/p50 per
// engine — the shipped-oracle convention, logged beside the per-level means
// for the gate-scope ratification line.
type drive56Combined struct {
	engine string
	mean   float64
	p50    float64
	n      int
}

// drive56FoldableCounts pins the embedded intake's size per drive and
// engine — the embedding is exactly the re-grade's foldable set, nothing
// dropped or added in transcription.
var drive5FoldableCounts = map[string]int{"llamacpp": 67, "ollama": 90, "vllm": 62}
var drive6FoldableCounts = map[string]int{"llamacpp": 56, "ollama": 90, "vllm": 61}

// drive56RejectedElsewhere counts the 429 rejections that landed OUTSIDE the
// graded pass (the fill2 c8 waves, both drives): pre-dispatch, no execution
// window, excluded from every fold, disclosed here so the census is complete
// without embedding the rejected rows.
var drive56RejectedElsewhere = map[string]int{
	"5/llamacpp": 8,
	"6/llamacpp": 8,
}

// The embedded intake: every foldable stored sample of each drive, in the
// re-grade's own fold-order basis (the fold sorts by completion; the tables
// keep the driver's seq order for review).

var drive5Intake = []drive56Row{
	// llamacpp — 67 foldable samples (15 broker drops + 8 errored rows excluded; 8 fill2-c8 429s carry no window)
	{engine: "llamacpp", pass: "filler", seq: 6, level: 0, bucket: 1, startMs: 1798410793846, wallMs: 1984, ttfbMs: 1119, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 7, level: 0, bucket: 1, startMs: 1798410795831, wallMs: 877, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 8, level: 1, bucket: 1, startMs: 1798410796708, wallMs: 851, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 9, level: 1, bucket: 1, startMs: 1798410797559, wallMs: 862, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 10, level: 1, bucket: 1, startMs: 1798410798421, wallMs: 885, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 11, level: 1, bucket: 1, startMs: 1798410799306, wallMs: 903, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 12, level: 1, bucket: 1, startMs: 1798410800209, wallMs: 1352, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 13, level: 1, bucket: 1, startMs: 1798410801561, wallMs: 977, ttfbMs: 31, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 14, level: 2, bucket: 2, startMs: 1798410802538, wallMs: 1034, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 15, level: 2, bucket: 2, startMs: 1798410802538, wallMs: 1038, ttfbMs: 45, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 16, level: 2, bucket: 2, startMs: 1798410803572, wallMs: 1037, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 17, level: 2, bucket: 2, startMs: 1798410803576, wallMs: 1037, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 18, level: 2, bucket: 2, startMs: 1798410804609, wallMs: 1018, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 19, level: 2, bucket: 2, startMs: 1798410804613, wallMs: 1019, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 23, level: 4, bucket: 4, startMs: 1798410805887, wallMs: 1510, ttfbMs: 117, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 24, level: 4, bucket: 4, startMs: 1798410805887, wallMs: 1510, ttfbMs: 116, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 26, level: 4, bucket: 4, startMs: 1798410807397, wallMs: 1361, ttfbMs: 44, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 27, level: 4, bucket: 4, startMs: 1798410807397, wallMs: 1361, ttfbMs: 44, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 30, level: 8, bucket: 4, startMs: 1798410809123, wallMs: 1486, ttfbMs: 80, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 31, level: 8, bucket: 4, startMs: 1798410809124, wallMs: 1485, ttfbMs: 80, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 32, level: 8, bucket: 4, startMs: 1798410809124, wallMs: 1485, ttfbMs: 80, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 34, level: 8, bucket: 4, startMs: 1798410809124, wallMs: 2954, ttfbMs: 1583, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 35, level: 8, bucket: 4, startMs: 1798410809124, wallMs: 2953, ttfbMs: 1583, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 36, level: 8, bucket: 4, startMs: 1798410809124, wallMs: 2954, ttfbMs: 1583, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 6, level: 0, bucket: 1, startMs: 1798412555589, wallMs: 926, ttfbMs: 66, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 7, level: 0, bucket: 1, startMs: 1798412556516, wallMs: 864, ttfbMs: 7, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 8, level: 1, bucket: 1, startMs: 1798412557380, wallMs: 1379, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 9, level: 1, bucket: 1, startMs: 1798412558760, wallMs: 878, ttfbMs: 18, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 10, level: 1, bucket: 1, startMs: 1798412559638, wallMs: 875, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 11, level: 1, bucket: 1, startMs: 1798412560513, wallMs: 842, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 12, level: 1, bucket: 1, startMs: 1798412561355, wallMs: 914, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 13, level: 1, bucket: 1, startMs: 1798412562269, wallMs: 844, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 14, level: 2, bucket: 2, startMs: 1798412563113, wallMs: 1050, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 15, level: 2, bucket: 2, startMs: 1798412563113, wallMs: 1050, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 16, level: 2, bucket: 2, startMs: 1798412564163, wallMs: 1102, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 17, level: 2, bucket: 2, startMs: 1798412564163, wallMs: 1103, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 18, level: 2, bucket: 2, startMs: 1798412565265, wallMs: 1192, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 19, level: 2, bucket: 2, startMs: 1798412565266, wallMs: 1697, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 23, level: 4, bucket: 4, startMs: 1798412567738, wallMs: 1602, ttfbMs: 99, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 24, level: 4, bucket: 4, startMs: 1798412567738, wallMs: 1602, ttfbMs: 99, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 27, level: 4, bucket: 4, startMs: 1798412569340, wallMs: 1552, ttfbMs: 79, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 28, level: 4, bucket: 4, startMs: 1798412569340, wallMs: 1552, ttfbMs: 79, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 6, level: 0, bucket: 1, startMs: 1798412637956, wallMs: 967, ttfbMs: 36, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 7, level: 0, bucket: 1, startMs: 1798412638923, wallMs: 934, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 8, level: 1, bucket: 1, startMs: 1798412639858, wallMs: 884, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 9, level: 1, bucket: 1, startMs: 1798412640742, wallMs: 908, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 10, level: 1, bucket: 1, startMs: 1798412641650, wallMs: 922, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 11, level: 1, bucket: 1, startMs: 1798412642572, wallMs: 1432, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 12, level: 1, bucket: 1, startMs: 1798412644004, wallMs: 949, ttfbMs: 17, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 13, level: 1, bucket: 1, startMs: 1798412644953, wallMs: 897, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 14, level: 2, bucket: 2, startMs: 1798412645851, wallMs: 1064, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 15, level: 2, bucket: 2, startMs: 1798412645851, wallMs: 1065, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 16, level: 2, bucket: 2, startMs: 1798412646915, wallMs: 1571, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 17, level: 2, bucket: 2, startMs: 1798412646916, wallMs: 1069, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 18, level: 2, bucket: 2, startMs: 1798412647985, wallMs: 1481, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 19, level: 2, bucket: 2, startMs: 1798412648486, wallMs: 975, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 22, level: 4, bucket: 4, startMs: 1798412649987, wallMs: 1520, ttfbMs: 94, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 23, level: 4, bucket: 4, startMs: 1798412649987, wallMs: 1521, ttfbMs: 95, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 24, level: 4, bucket: 4, startMs: 1798412649988, wallMs: 1519, ttfbMs: 93, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 26, level: 4, bucket: 4, startMs: 1798412651507, wallMs: 1493, ttfbMs: 84, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 27, level: 4, bucket: 4, startMs: 1798412651507, wallMs: 1493, ttfbMs: 84, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 28, level: 4, bucket: 3, startMs: 1798412651508, wallMs: 1996, ttfbMs: 83, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 30, level: 8, bucket: 4, startMs: 1798412653506, wallMs: 1471, ttfbMs: 94, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 31, level: 8, bucket: 4, startMs: 1798412653507, wallMs: 1974, ttfbMs: 93, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 32, level: 8, bucket: 4, startMs: 1798412653507, wallMs: 1471, ttfbMs: 93, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 34, level: 8, bucket: 4, startMs: 1798412653507, wallMs: 2898, ttfbMs: 1557, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 35, level: 8, bucket: 4, startMs: 1798412653508, wallMs: 2897, ttfbMs: 1556, promptTokens: 285, outputTokens: 256},
	// ollama — 90 foldable samples (no exclusions)
	{engine: "ollama", pass: "filler", seq: 38, level: 0, bucket: 1, startMs: 1798410812835, wallMs: 1842, ttfbMs: 849, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 39, level: 0, bucket: 1, startMs: 1798410814677, wallMs: 819, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 40, level: 1, bucket: 1, startMs: 1798410815496, wallMs: 816, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 41, level: 1, bucket: 1, startMs: 1798410816313, wallMs: 817, ttfbMs: 7, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 42, level: 1, bucket: 1, startMs: 1798410817130, wallMs: 829, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 43, level: 1, bucket: 1, startMs: 1798410817959, wallMs: 846, ttfbMs: 13, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 44, level: 1, bucket: 1, startMs: 1798410818805, wallMs: 816, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 45, level: 1, bucket: 1, startMs: 1798410819621, wallMs: 819, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 46, level: 2, bucket: 2, startMs: 1798410820440, wallMs: 1020, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 47, level: 2, bucket: 2, startMs: 1798410820441, wallMs: 1024, ttfbMs: 47, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 48, level: 2, bucket: 2, startMs: 1798410821460, wallMs: 987, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 49, level: 2, bucket: 2, startMs: 1798410821465, wallMs: 987, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 50, level: 2, bucket: 2, startMs: 1798410822447, wallMs: 984, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 51, level: 2, bucket: 2, startMs: 1798410822452, wallMs: 983, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 53, level: 4, bucket: 4, startMs: 1798410823940, wallMs: 1881, ttfbMs: 43, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 54, level: 4, bucket: 4, startMs: 1798410823941, wallMs: 1875, ttfbMs: 33, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 55, level: 4, bucket: 4, startMs: 1798410823941, wallMs: 3231, ttfbMs: 1885, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 56, level: 4, bucket: 4, startMs: 1798410823942, wallMs: 3234, ttfbMs: 1890, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 57, level: 4, bucket: 4, startMs: 1798410825816, wallMs: 2358, ttfbMs: 1365, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 58, level: 4, bucket: 4, startMs: 1798410825821, wallMs: 2358, ttfbMs: 1365, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 59, level: 4, bucket: 2, startMs: 1798410827172, wallMs: 1984, ttfbMs: 1011, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 60, level: 4, bucket: 2, startMs: 1798410827176, wallMs: 1985, ttfbMs: 1012, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 61, level: 8, bucket: 5, startMs: 1798410829161, wallMs: 988, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 62, level: 8, bucket: 5, startMs: 1798410829161, wallMs: 992, ttfbMs: 14, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 63, level: 8, bucket: 5, startMs: 1798410829161, wallMs: 1987, ttfbMs: 997, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 64, level: 8, bucket: 5, startMs: 1798410829161, wallMs: 1991, ttfbMs: 1002, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 65, level: 8, bucket: 4, startMs: 1798410829161, wallMs: 2985, ttfbMs: 1996, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 66, level: 8, bucket: 4, startMs: 1798410829161, wallMs: 2989, ttfbMs: 2001, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 67, level: 8, bucket: 2, startMs: 1798410829161, wallMs: 4068, ttfbMs: 2994, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 68, level: 8, bucket: 2, startMs: 1798410829161, wallMs: 4074, ttfbMs: 2999, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 38, level: 0, bucket: 1, startMs: 1798412571670, wallMs: 1461, ttfbMs: 587, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 39, level: 0, bucket: 1, startMs: 1798412573131, wallMs: 826, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 40, level: 1, bucket: 1, startMs: 1798412573957, wallMs: 818, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 41, level: 1, bucket: 1, startMs: 1798412574775, wallMs: 821, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 42, level: 1, bucket: 1, startMs: 1798412575596, wallMs: 816, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 43, level: 1, bucket: 1, startMs: 1798412576412, wallMs: 817, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 44, level: 1, bucket: 1, startMs: 1798412577229, wallMs: 821, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 45, level: 1, bucket: 1, startMs: 1798412578050, wallMs: 817, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 46, level: 2, bucket: 2, startMs: 1798412578867, wallMs: 1014, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 47, level: 2, bucket: 2, startMs: 1798412578867, wallMs: 1019, ttfbMs: 48, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 48, level: 2, bucket: 2, startMs: 1798412579881, wallMs: 980, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 49, level: 2, bucket: 2, startMs: 1798412579886, wallMs: 980, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 50, level: 2, bucket: 2, startMs: 1798412580861, wallMs: 981, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 51, level: 2, bucket: 2, startMs: 1798412580866, wallMs: 980, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 53, level: 4, bucket: 4, startMs: 1798412582872, wallMs: 1024, ttfbMs: 22, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 54, level: 4, bucket: 4, startMs: 1798412582873, wallMs: 1019, ttfbMs: 15, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 55, level: 4, bucket: 4, startMs: 1798412582873, wallMs: 1997, ttfbMs: 1028, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 56, level: 4, bucket: 4, startMs: 1798412582873, wallMs: 2001, ttfbMs: 1033, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 57, level: 4, bucket: 4, startMs: 1798412583892, wallMs: 1957, ttfbMs: 986, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 58, level: 4, bucket: 4, startMs: 1798412583896, wallMs: 1957, ttfbMs: 987, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 59, level: 4, bucket: 2, startMs: 1798412584870, wallMs: 1955, ttfbMs: 987, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 60, level: 4, bucket: 2, startMs: 1798412584874, wallMs: 1955, ttfbMs: 988, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 61, level: 8, bucket: 5, startMs: 1798412586829, wallMs: 980, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 62, level: 8, bucket: 5, startMs: 1798412586829, wallMs: 984, ttfbMs: 15, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 63, level: 8, bucket: 5, startMs: 1798412586829, wallMs: 2031, ttfbMs: 989, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 64, level: 8, bucket: 5, startMs: 1798412586829, wallMs: 2035, ttfbMs: 995, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 65, level: 8, bucket: 4, startMs: 1798412586830, wallMs: 3039, ttfbMs: 2039, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 66, level: 8, bucket: 4, startMs: 1798412586830, wallMs: 3044, ttfbMs: 2044, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 67, level: 8, bucket: 2, startMs: 1798412586830, wallMs: 4027, ttfbMs: 3053, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 68, level: 8, bucket: 2, startMs: 1798412586830, wallMs: 4023, ttfbMs: 3048, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 38, level: 0, bucket: 1, startMs: 1798412657012, wallMs: 973, ttfbMs: 37, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 39, level: 0, bucket: 1, startMs: 1798412657985, wallMs: 898, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 40, level: 1, bucket: 1, startMs: 1798412658883, wallMs: 894, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 41, level: 1, bucket: 1, startMs: 1798412659777, wallMs: 901, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 42, level: 1, bucket: 1, startMs: 1798412660678, wallMs: 886, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 43, level: 1, bucket: 1, startMs: 1798412661564, wallMs: 876, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 44, level: 1, bucket: 1, startMs: 1798412662440, wallMs: 898, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 45, level: 1, bucket: 1, startMs: 1798412663338, wallMs: 891, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 46, level: 2, bucket: 2, startMs: 1798412664229, wallMs: 1056, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 47, level: 2, bucket: 2, startMs: 1798412664229, wallMs: 1056, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 48, level: 2, bucket: 2, startMs: 1798412665285, wallMs: 1045, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 49, level: 2, bucket: 2, startMs: 1798412665285, wallMs: 1049, ttfbMs: 13, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 50, level: 2, bucket: 2, startMs: 1798412666330, wallMs: 1074, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 51, level: 2, bucket: 2, startMs: 1798412666334, wallMs: 1075, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 53, level: 4, bucket: 4, startMs: 1798412667923, wallMs: 1053, ttfbMs: 22, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 54, level: 4, bucket: 4, startMs: 1798412667924, wallMs: 2172, ttfbMs: 1057, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 55, level: 4, bucket: 4, startMs: 1798412667924, wallMs: 1048, ttfbMs: 14, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 56, level: 4, bucket: 4, startMs: 1798412667924, wallMs: 2177, ttfbMs: 1063, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 57, level: 4, bucket: 4, startMs: 1798412668972, wallMs: 2240, ttfbMs: 1136, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 58, level: 4, bucket: 4, startMs: 1798412668976, wallMs: 2240, ttfbMs: 1138, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 59, level: 4, bucket: 2, startMs: 1798412670096, wallMs: 2178, ttfbMs: 1125, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 60, level: 4, bucket: 2, startMs: 1798412670101, wallMs: 2177, ttfbMs: 1125, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 61, level: 8, bucket: 5, startMs: 1798412672279, wallMs: 1049, ttfbMs: 11, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 62, level: 8, bucket: 5, startMs: 1798412672279, wallMs: 1053, ttfbMs: 16, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 63, level: 8, bucket: 5, startMs: 1798412672279, wallMs: 2089, ttfbMs: 1058, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 64, level: 8, bucket: 5, startMs: 1798412672279, wallMs: 2093, ttfbMs: 1063, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 65, level: 8, bucket: 4, startMs: 1798412672280, wallMs: 3126, ttfbMs: 2103, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 66, level: 8, bucket: 4, startMs: 1798412672280, wallMs: 3122, ttfbMs: 2097, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 67, level: 8, bucket: 2, startMs: 1798412672280, wallMs: 4153, ttfbMs: 3131, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 68, level: 8, bucket: 2, startMs: 1798412672280, wallMs: 4157, ttfbMs: 3136, promptTokens: 295, outputTokens: 256},
	// vllm — 62 foldable samples (28 broker drops excluded)
	{engine: "vllm", pass: "filler", seq: 70, level: 0, bucket: 1, startMs: 1798410833994, wallMs: 2271, ttfbMs: 186, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 71, level: 0, bucket: 1, startMs: 1798410836265, wallMs: 2137, ttfbMs: 31, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 72, level: 1, bucket: 1, startMs: 1798410838403, wallMs: 2140, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 73, level: 1, bucket: 1, startMs: 1798410840543, wallMs: 2139, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 74, level: 1, bucket: 1, startMs: 1798410842682, wallMs: 2153, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 75, level: 1, bucket: 1, startMs: 1798410844835, wallMs: 2134, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 76, level: 1, bucket: 1, startMs: 1798410846969, wallMs: 2145, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 77, level: 1, bucket: 1, startMs: 1798410849114, wallMs: 2120, ttfbMs: 26, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 78, level: 2, bucket: 2, startMs: 1798410851234, wallMs: 3584, ttfbMs: 40, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 79, level: 2, bucket: 2, startMs: 1798410851235, wallMs: 3583, ttfbMs: 52, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 80, level: 2, bucket: 2, startMs: 1798410854818, wallMs: 3584, ttfbMs: 36, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 81, level: 2, bucket: 2, startMs: 1798410854818, wallMs: 3585, ttfbMs: 50, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 82, level: 2, bucket: 2, startMs: 1798410858402, wallMs: 3582, ttfbMs: 37, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 83, level: 2, bucket: 2, startMs: 1798410858403, wallMs: 3581, ttfbMs: 50, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 88, level: 4, bucket: 4, startMs: 1798410862994, wallMs: 3799, ttfbMs: 69, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 91, level: 4, bucket: 4, startMs: 1798410866793, wallMs: 3663, ttfbMs: 53, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 92, level: 4, bucket: 4, startMs: 1798410866793, wallMs: 3663, ttfbMs: 53, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 99, level: 8, bucket: 5, startMs: 1798410870457, wallMs: 3903, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 100, level: 8, bucket: 5, startMs: 1798410870457, wallMs: 3903, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 70, level: 0, bucket: 1, startMs: 1798412591886, wallMs: 2235, ttfbMs: 147, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 71, level: 0, bucket: 1, startMs: 1798412594121, wallMs: 2074, ttfbMs: 26, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 72, level: 1, bucket: 1, startMs: 1798412596195, wallMs: 2079, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 73, level: 1, bucket: 1, startMs: 1798412598274, wallMs: 2084, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 74, level: 1, bucket: 1, startMs: 1798412600358, wallMs: 2103, ttfbMs: 26, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 75, level: 1, bucket: 1, startMs: 1798412602461, wallMs: 2158, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 76, level: 1, bucket: 1, startMs: 1798412604619, wallMs: 2228, ttfbMs: 31, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 77, level: 1, bucket: 1, startMs: 1798412606847, wallMs: 2183, ttfbMs: 33, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 78, level: 2, bucket: 2, startMs: 1798412609030, wallMs: 3725, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 79, level: 2, bucket: 2, startMs: 1798412609030, wallMs: 3725, ttfbMs: 69, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 80, level: 2, bucket: 2, startMs: 1798412612755, wallMs: 3699, ttfbMs: 42, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 81, level: 2, bucket: 2, startMs: 1798412612755, wallMs: 3699, ttfbMs: 59, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 82, level: 2, bucket: 2, startMs: 1798412616454, wallMs: 3599, ttfbMs: 39, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 83, level: 2, bucket: 2, startMs: 1798412616454, wallMs: 3599, ttfbMs: 52, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 85, level: 4, bucket: 4, startMs: 1798412620828, wallMs: 3724, ttfbMs: 67, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 87, level: 4, bucket: 4, startMs: 1798412620829, wallMs: 3723, ttfbMs: 66, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 88, level: 4, bucket: 4, startMs: 1798412620829, wallMs: 3723, ttfbMs: 66, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 91, level: 4, bucket: 4, startMs: 1798412624552, wallMs: 3684, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 92, level: 4, bucket: 4, startMs: 1798412624552, wallMs: 3684, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 98, level: 8, bucket: 5, startMs: 1798412628237, wallMs: 3912, ttfbMs: 60, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 99, level: 8, bucket: 5, startMs: 1798412628237, wallMs: 3912, ttfbMs: 60, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 100, level: 8, bucket: 5, startMs: 1798412628237, wallMs: 3912, ttfbMs: 60, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 70, level: 0, bucket: 1, startMs: 1798412676959, wallMs: 2219, ttfbMs: 146, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 71, level: 0, bucket: 1, startMs: 1798412679178, wallMs: 2123, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 72, level: 1, bucket: 1, startMs: 1798412681301, wallMs: 2138, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 73, level: 1, bucket: 1, startMs: 1798412683439, wallMs: 2128, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 74, level: 1, bucket: 1, startMs: 1798412685567, wallMs: 2119, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 75, level: 1, bucket: 1, startMs: 1798412687686, wallMs: 2139, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 76, level: 1, bucket: 1, startMs: 1798412689825, wallMs: 2133, ttfbMs: 26, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 77, level: 1, bucket: 1, startMs: 1798412691958, wallMs: 2140, ttfbMs: 29, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 78, level: 2, bucket: 2, startMs: 1798412694098, wallMs: 3601, ttfbMs: 48, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 79, level: 2, bucket: 2, startMs: 1798412694098, wallMs: 3601, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 80, level: 2, bucket: 2, startMs: 1798412697699, wallMs: 3601, ttfbMs: 38, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 81, level: 2, bucket: 2, startMs: 1798412697699, wallMs: 3602, ttfbMs: 53, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 82, level: 2, bucket: 2, startMs: 1798412701300, wallMs: 3769, ttfbMs: 64, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 83, level: 2, bucket: 2, startMs: 1798412701301, wallMs: 3768, ttfbMs: 80, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 87, level: 4, bucket: 4, startMs: 1798412706086, wallMs: 3801, ttfbMs: 68, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 88, level: 4, bucket: 4, startMs: 1798412706086, wallMs: 3802, ttfbMs: 68, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 91, level: 4, bucket: 4, startMs: 1798412709887, wallMs: 3843, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 92, level: 4, bucket: 4, startMs: 1798412709888, wallMs: 3842, ttfbMs: 53, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 98, level: 8, bucket: 5, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 99, level: 8, bucket: 5, startMs: 1798412713730, wallMs: 4156, ttfbMs: 63, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 100, level: 8, bucket: 5, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, outputTokens: 256},
}

var drive6Intake = []drive56Row{
	// llamacpp — 56 foldable samples (14 broker drops + 20 errored rows excluded; 8 fill2-c8 + 4 graded-c4 + 8 graded-c8 429s carry no window)
	{engine: "llamacpp", pass: "filler", seq: 6, level: 0, bucket: 1, startMs: 1798437484799, wallMs: 970, ttfbMs: 109, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 7, level: 0, bucket: 1, startMs: 1798437485770, wallMs: 871, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 8, level: 1, bucket: 1, startMs: 1798437486641, wallMs: 1386, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 9, level: 1, bucket: 1, startMs: 1798437488027, wallMs: 901, ttfbMs: 20, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 10, level: 1, bucket: 1, startMs: 1798437488928, wallMs: 1381, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 11, level: 1, bucket: 1, startMs: 1798437490309, wallMs: 876, ttfbMs: 16, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 12, level: 1, bucket: 1, startMs: 1798437491185, wallMs: 856, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 13, level: 1, bucket: 1, startMs: 1798437492041, wallMs: 870, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 14, level: 2, bucket: 2, startMs: 1798437492911, wallMs: 1088, ttfbMs: 41, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 15, level: 2, bucket: 2, startMs: 1798437492912, wallMs: 1088, ttfbMs: 40, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 16, level: 2, bucket: 2, startMs: 1798437493999, wallMs: 1023, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 17, level: 2, bucket: 2, startMs: 1798437494000, wallMs: 1022, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 18, level: 2, bucket: 2, startMs: 1798437495022, wallMs: 1023, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 19, level: 2, bucket: 2, startMs: 1798437495022, wallMs: 1023, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 22, level: 4, bucket: 4, startMs: 1798437496812, wallMs: 1741, ttfbMs: 302, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 23, level: 4, bucket: 4, startMs: 1798437496812, wallMs: 1741, ttfbMs: 302, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 24, level: 4, bucket: 4, startMs: 1798437496813, wallMs: 1741, ttfbMs: 301, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 26, level: 4, bucket: 4, startMs: 1798437498553, wallMs: 1461, ttfbMs: 79, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 27, level: 4, bucket: 4, startMs: 1798437498553, wallMs: 1461, ttfbMs: 79, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 28, level: 4, bucket: 4, startMs: 1798437498554, wallMs: 1460, ttfbMs: 79, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 31, level: 8, bucket: 4, startMs: 1798437500015, wallMs: 1464, ttfbMs: 77, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 32, level: 8, bucket: 4, startMs: 1798437500015, wallMs: 1464, ttfbMs: 77, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 34, level: 8, bucket: 4, startMs: 1798437500015, wallMs: 2952, ttfbMs: 1582, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "filler", seq: 35, level: 8, bucket: 4, startMs: 1798437500015, wallMs: 3457, ttfbMs: 1581, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 6, level: 0, bucket: 1, startMs: 1798437831024, wallMs: 1447, ttfbMs: 80, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 7, level: 0, bucket: 1, startMs: 1798437832472, wallMs: 874, ttfbMs: 20, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 8, level: 1, bucket: 1, startMs: 1798437833346, wallMs: 851, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 9, level: 1, bucket: 1, startMs: 1798437834197, wallMs: 869, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 10, level: 1, bucket: 1, startMs: 1798437835066, wallMs: 858, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 11, level: 1, bucket: 1, startMs: 1798437835924, wallMs: 873, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 12, level: 1, bucket: 1, startMs: 1798437836797, wallMs: 870, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 13, level: 1, bucket: 1, startMs: 1798437837667, wallMs: 899, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 14, level: 2, bucket: 2, startMs: 1798437838566, wallMs: 1033, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 15, level: 2, bucket: 2, startMs: 1798437838566, wallMs: 1033, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 16, level: 2, bucket: 2, startMs: 1798437839599, wallMs: 1040, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 17, level: 2, bucket: 2, startMs: 1798437839599, wallMs: 1040, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 18, level: 2, bucket: 2, startMs: 1798437840639, wallMs: 1564, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 19, level: 2, bucket: 2, startMs: 1798437840639, wallMs: 1053, ttfbMs: 12, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 21, level: 4, bucket: 4, startMs: 1798437842981, wallMs: 1504, ttfbMs: 103, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 23, level: 4, bucket: 4, startMs: 1798437842982, wallMs: 1503, ttfbMs: 102, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 24, level: 4, bucket: 4, startMs: 1798437842982, wallMs: 1503, ttfbMs: 102, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 27, level: 4, bucket: 4, startMs: 1798437844485, wallMs: 1451, ttfbMs: 76, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "fill2", seq: 28, level: 4, bucket: 4, startMs: 1798437844485, wallMs: 1452, ttfbMs: 77, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 6, level: 0, bucket: 1, startMs: 1798437912326, wallMs: 916, ttfbMs: 44, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 7, level: 0, bucket: 1, startMs: 1798437913243, wallMs: 868, ttfbMs: 8, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 8, level: 1, bucket: 1, startMs: 1798437914111, wallMs: 857, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 9, level: 1, bucket: 1, startMs: 1798437914968, wallMs: 884, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 10, level: 1, bucket: 1, startMs: 1798437915852, wallMs: 892, ttfbMs: 10, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 11, level: 1, bucket: 1, startMs: 1798437916744, wallMs: 893, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 12, level: 1, bucket: 1, startMs: 1798437917637, wallMs: 906, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 13, level: 1, bucket: 1, startMs: 1798437918543, wallMs: 1362, ttfbMs: 9, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 15, level: 2, bucket: 2, startMs: 1798437919908, wallMs: 1068, ttfbMs: 27, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 17, level: 2, bucket: 2, startMs: 1798437920976, wallMs: 1020, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 19, level: 2, bucket: 2, startMs: 1798437921996, wallMs: 1028, ttfbMs: 11, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 21, level: 4, bucket: 4, startMs: 1798437923539, wallMs: 1488, ttfbMs: 88, promptTokens: 285, outputTokens: 256},
	{engine: "llamacpp", pass: "graded", seq: 24, level: 4, bucket: 4, startMs: 1798437923539, wallMs: 1489, ttfbMs: 88, promptTokens: 285, outputTokens: 256},
	// ollama — 90 foldable samples (no exclusions)
	{engine: "ollama", pass: "filler", seq: 38, level: 0, bucket: 1, startMs: 1798437503732, wallMs: 1428, ttfbMs: 593, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 39, level: 0, bucket: 1, startMs: 1798437505160, wallMs: 814, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 40, level: 1, bucket: 1, startMs: 1798437505974, wallMs: 830, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 41, level: 1, bucket: 1, startMs: 1798437506804, wallMs: 817, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 42, level: 1, bucket: 1, startMs: 1798437507621, wallMs: 814, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 43, level: 1, bucket: 1, startMs: 1798437508435, wallMs: 833, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 44, level: 1, bucket: 1, startMs: 1798437509268, wallMs: 829, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 45, level: 1, bucket: 1, startMs: 1798437510097, wallMs: 827, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 46, level: 2, bucket: 2, startMs: 1798437510924, wallMs: 1017, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 47, level: 2, bucket: 2, startMs: 1798437510924, wallMs: 1022, ttfbMs: 49, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 48, level: 2, bucket: 2, startMs: 1798437511942, wallMs: 980, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 49, level: 2, bucket: 2, startMs: 1798437511946, wallMs: 980, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 50, level: 2, bucket: 2, startMs: 1798437512922, wallMs: 980, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 51, level: 2, bucket: 2, startMs: 1798437512926, wallMs: 980, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 53, level: 4, bucket: 4, startMs: 1798437514928, wallMs: 1041, ttfbMs: 30, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 54, level: 4, bucket: 4, startMs: 1798437514929, wallMs: 1036, ttfbMs: 22, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 55, level: 4, bucket: 4, startMs: 1798437514930, wallMs: 2029, ttfbMs: 1043, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 56, level: 4, bucket: 4, startMs: 1798437514930, wallMs: 2033, ttfbMs: 1048, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 57, level: 4, bucket: 4, startMs: 1798437515965, wallMs: 1984, ttfbMs: 1002, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 58, level: 4, bucket: 4, startMs: 1798437515969, wallMs: 1985, ttfbMs: 1003, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 59, level: 4, bucket: 2, startMs: 1798437516959, wallMs: 2002, ttfbMs: 1000, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 60, level: 4, bucket: 2, startMs: 1798437516963, wallMs: 2003, ttfbMs: 1001, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 61, level: 8, bucket: 5, startMs: 1798437518966, wallMs: 1017, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 62, level: 8, bucket: 5, startMs: 1798437518966, wallMs: 1021, ttfbMs: 15, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 63, level: 8, bucket: 5, startMs: 1798437518966, wallMs: 2041, ttfbMs: 1026, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 64, level: 8, bucket: 5, startMs: 1798437518966, wallMs: 2046, ttfbMs: 1032, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 65, level: 8, bucket: 4, startMs: 1798437518966, wallMs: 3069, ttfbMs: 2050, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 66, level: 8, bucket: 4, startMs: 1798437518966, wallMs: 3073, ttfbMs: 2055, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 67, level: 8, bucket: 2, startMs: 1798437518966, wallMs: 4095, ttfbMs: 3078, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "filler", seq: 68, level: 8, bucket: 2, startMs: 1798437518966, wallMs: 4099, ttfbMs: 3083, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 38, level: 0, bucket: 1, startMs: 1798437847220, wallMs: 1532, ttfbMs: 595, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 39, level: 0, bucket: 1, startMs: 1798437848752, wallMs: 830, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 40, level: 1, bucket: 1, startMs: 1798437849583, wallMs: 834, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 41, level: 1, bucket: 1, startMs: 1798437850417, wallMs: 826, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 42, level: 1, bucket: 1, startMs: 1798437851243, wallMs: 829, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 43, level: 1, bucket: 1, startMs: 1798437852072, wallMs: 826, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 44, level: 1, bucket: 1, startMs: 1798437852898, wallMs: 828, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 45, level: 1, bucket: 1, startMs: 1798437853726, wallMs: 832, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 46, level: 2, bucket: 2, startMs: 1798437854558, wallMs: 1060, ttfbMs: 11, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 47, level: 2, bucket: 2, startMs: 1798437854559, wallMs: 1063, ttfbMs: 50, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 48, level: 2, bucket: 2, startMs: 1798437855618, wallMs: 1028, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 49, level: 2, bucket: 2, startMs: 1798437855622, wallMs: 1028, ttfbMs: 11, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 50, level: 2, bucket: 2, startMs: 1798437856646, wallMs: 1040, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 51, level: 2, bucket: 2, startMs: 1798437856650, wallMs: 1040, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 53, level: 4, bucket: 4, startMs: 1798437858206, wallMs: 1190, ttfbMs: 22, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 54, level: 4, bucket: 4, startMs: 1798437858207, wallMs: 1194, ttfbMs: 34, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 55, level: 4, bucket: 4, startMs: 1798437858207, wallMs: 2220, ttfbMs: 1198, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 56, level: 4, bucket: 4, startMs: 1798437858207, wallMs: 2225, ttfbMs: 1203, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 57, level: 4, bucket: 4, startMs: 1798437859396, wallMs: 2056, ttfbMs: 1040, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 58, level: 4, bucket: 4, startMs: 1798437859401, wallMs: 2055, ttfbMs: 1041, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 59, level: 4, bucket: 2, startMs: 1798437860427, wallMs: 2054, ttfbMs: 1034, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 60, level: 4, bucket: 2, startMs: 1798437860432, wallMs: 2053, ttfbMs: 1034, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 61, level: 8, bucket: 5, startMs: 1798437862485, wallMs: 1030, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 62, level: 8, bucket: 5, startMs: 1798437862485, wallMs: 1034, ttfbMs: 15, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 63, level: 8, bucket: 5, startMs: 1798437862485, wallMs: 2066, ttfbMs: 1044, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 64, level: 8, bucket: 4, startMs: 1798437862485, wallMs: 3090, ttfbMs: 2071, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 65, level: 8, bucket: 5, startMs: 1798437862486, wallMs: 2060, ttfbMs: 1038, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 66, level: 8, bucket: 2, startMs: 1798437862486, wallMs: 4122, ttfbMs: 3104, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 67, level: 8, bucket: 2, startMs: 1798437862486, wallMs: 4118, ttfbMs: 3098, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "fill2", seq: 68, level: 8, bucket: 4, startMs: 1798437862486, wallMs: 3094, ttfbMs: 2075, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 38, level: 0, bucket: 1, startMs: 1798437926572, wallMs: 923, ttfbMs: 26, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 39, level: 0, bucket: 1, startMs: 1798437927495, wallMs: 870, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 40, level: 1, bucket: 1, startMs: 1798437928365, wallMs: 867, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 41, level: 1, bucket: 1, startMs: 1798437929232, wallMs: 860, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 42, level: 1, bucket: 1, startMs: 1798437930092, wallMs: 863, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 43, level: 1, bucket: 1, startMs: 1798437930955, wallMs: 872, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 44, level: 1, bucket: 1, startMs: 1798437931827, wallMs: 865, ttfbMs: 8, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 45, level: 1, bucket: 1, startMs: 1798437932692, wallMs: 866, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 46, level: 2, bucket: 2, startMs: 1798437933558, wallMs: 1029, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 47, level: 2, bucket: 2, startMs: 1798437933559, wallMs: 1033, ttfbMs: 13, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 48, level: 2, bucket: 2, startMs: 1798437934587, wallMs: 1030, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 49, level: 2, bucket: 2, startMs: 1798437934592, wallMs: 1029, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 50, level: 2, bucket: 2, startMs: 1798437935617, wallMs: 1026, ttfbMs: 9, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 51, level: 2, bucket: 2, startMs: 1798437935621, wallMs: 1026, ttfbMs: 10, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 53, level: 4, bucket: 4, startMs: 1798437937665, wallMs: 1056, ttfbMs: 25, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 54, level: 4, bucket: 4, startMs: 1798437937665, wallMs: 1051, ttfbMs: 15, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 55, level: 4, bucket: 4, startMs: 1798437937665, wallMs: 2049, ttfbMs: 1065, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 56, level: 4, bucket: 4, startMs: 1798437937665, wallMs: 2046, ttfbMs: 1060, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 57, level: 4, bucket: 4, startMs: 1798437938716, wallMs: 2022, ttfbMs: 1003, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 58, level: 4, bucket: 4, startMs: 1798437938721, wallMs: 2022, ttfbMs: 1003, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 59, level: 4, bucket: 2, startMs: 1798437939711, wallMs: 2060, ttfbMs: 1036, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 60, level: 4, bucket: 2, startMs: 1798437939714, wallMs: 2062, ttfbMs: 1039, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 61, level: 8, bucket: 5, startMs: 1798437941776, wallMs: 1028, ttfbMs: 11, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 62, level: 8, bucket: 5, startMs: 1798437941776, wallMs: 1028, ttfbMs: 11, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 63, level: 8, bucket: 5, startMs: 1798437941776, wallMs: 2056, ttfbMs: 1034, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 64, level: 8, bucket: 5, startMs: 1798437941776, wallMs: 2056, ttfbMs: 1034, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 65, level: 8, bucket: 2, startMs: 1798437941776, wallMs: 4102, ttfbMs: 3086, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 66, level: 8, bucket: 4, startMs: 1798437941776, wallMs: 3079, ttfbMs: 2062, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 67, level: 8, bucket: 4, startMs: 1798437941777, wallMs: 3078, ttfbMs: 2061, promptTokens: 295, outputTokens: 256},
	{engine: "ollama", pass: "graded", seq: 68, level: 8, bucket: 2, startMs: 1798437941777, wallMs: 4101, ttfbMs: 3085, promptTokens: 295, outputTokens: 256},
	// vllm — 61 foldable samples (29 broker drops excluded)
	{engine: "vllm", pass: "filler", seq: 70, level: 0, bucket: 1, startMs: 1798437523834, wallMs: 2402, ttfbMs: 267, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 71, level: 0, bucket: 1, startMs: 1798437526236, wallMs: 2191, ttfbMs: 31, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 72, level: 1, bucket: 1, startMs: 1798437528427, wallMs: 2195, ttfbMs: 31, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 73, level: 1, bucket: 1, startMs: 1798437530622, wallMs: 2220, ttfbMs: 30, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 74, level: 1, bucket: 1, startMs: 1798437532842, wallMs: 2185, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 75, level: 1, bucket: 1, startMs: 1798437535027, wallMs: 2131, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 76, level: 1, bucket: 1, startMs: 1798437537158, wallMs: 2395, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 77, level: 1, bucket: 1, startMs: 1798437539553, wallMs: 2173, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 78, level: 2, bucket: 2, startMs: 1798437541726, wallMs: 3593, ttfbMs: 37, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 79, level: 2, bucket: 2, startMs: 1798437541726, wallMs: 3594, ttfbMs: 52, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 80, level: 2, bucket: 2, startMs: 1798437545319, wallMs: 3576, ttfbMs: 37, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 81, level: 2, bucket: 2, startMs: 1798437545320, wallMs: 3575, ttfbMs: 49, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 82, level: 2, bucket: 2, startMs: 1798437548895, wallMs: 3581, ttfbMs: 36, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 83, level: 2, bucket: 2, startMs: 1798437548895, wallMs: 3581, ttfbMs: 50, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 87, level: 4, bucket: 4, startMs: 1798437552987, wallMs: 3735, ttfbMs: 71, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 88, level: 4, bucket: 4, startMs: 1798437552987, wallMs: 3735, ttfbMs: 71, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 91, level: 4, bucket: 4, startMs: 1798437556722, wallMs: 3735, ttfbMs: 53, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 92, level: 4, bucket: 4, startMs: 1798437556722, wallMs: 3735, ttfbMs: 53, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 98, level: 8, bucket: 5, startMs: 1798437560457, wallMs: 3900, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 99, level: 8, bucket: 5, startMs: 1798437560457, wallMs: 3900, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "filler", seq: 100, level: 8, bucket: 5, startMs: 1798437560457, wallMs: 3899, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 70, level: 0, bucket: 1, startMs: 1798437867127, wallMs: 2303, ttfbMs: 176, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 71, level: 0, bucket: 1, startMs: 1798437869430, wallMs: 2162, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 72, level: 1, bucket: 1, startMs: 1798437871592, wallMs: 2124, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 73, level: 1, bucket: 1, startMs: 1798437873716, wallMs: 2126, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 74, level: 1, bucket: 1, startMs: 1798437875842, wallMs: 2175, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 75, level: 1, bucket: 1, startMs: 1798437878017, wallMs: 2151, ttfbMs: 30, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 76, level: 1, bucket: 1, startMs: 1798437880168, wallMs: 2119, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 77, level: 1, bucket: 1, startMs: 1798437882287, wallMs: 2122, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 78, level: 2, bucket: 2, startMs: 1798437884409, wallMs: 3535, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 79, level: 2, bucket: 2, startMs: 1798437884409, wallMs: 3536, ttfbMs: 67, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 80, level: 2, bucket: 2, startMs: 1798437887944, wallMs: 3509, ttfbMs: 36, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 81, level: 2, bucket: 2, startMs: 1798437887945, wallMs: 3509, ttfbMs: 48, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 82, level: 2, bucket: 2, startMs: 1798437891453, wallMs: 3536, ttfbMs: 36, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 83, level: 2, bucket: 2, startMs: 1798437891454, wallMs: 3535, ttfbMs: 49, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 86, level: 4, bucket: 4, startMs: 1798437895249, wallMs: 3680, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 87, level: 4, bucket: 4, startMs: 1798437895249, wallMs: 3680, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 88, level: 4, bucket: 4, startMs: 1798437895249, wallMs: 3680, ttfbMs: 62, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 89, level: 4, bucket: 4, startMs: 1798437898928, wallMs: 3673, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 92, level: 4, bucket: 4, startMs: 1798437898929, wallMs: 3672, ttfbMs: 53, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 99, level: 8, bucket: 5, startMs: 1798437902601, wallMs: 3921, ttfbMs: 60, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "fill2", seq: 100, level: 8, bucket: 5, startMs: 1798437902601, wallMs: 3921, ttfbMs: 60, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 70, level: 0, bucket: 1, startMs: 1798437946661, wallMs: 2283, ttfbMs: 167, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 71, level: 0, bucket: 1, startMs: 1798437948945, wallMs: 2137, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 72, level: 1, bucket: 1, startMs: 1798437951082, wallMs: 2120, ttfbMs: 28, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 73, level: 1, bucket: 1, startMs: 1798437953202, wallMs: 2132, ttfbMs: 32, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 74, level: 1, bucket: 1, startMs: 1798437955334, wallMs: 2133, ttfbMs: 29, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 75, level: 1, bucket: 1, startMs: 1798437957467, wallMs: 2128, ttfbMs: 30, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 76, level: 1, bucket: 1, startMs: 1798437959595, wallMs: 2138, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 77, level: 1, bucket: 1, startMs: 1798437961733, wallMs: 2144, ttfbMs: 27, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 78, level: 2, bucket: 2, startMs: 1798437963877, wallMs: 3553, ttfbMs: 44, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 79, level: 2, bucket: 2, startMs: 1798437963877, wallMs: 3553, ttfbMs: 58, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 80, level: 2, bucket: 2, startMs: 1798437967430, wallMs: 3535, ttfbMs: 37, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 81, level: 2, bucket: 2, startMs: 1798437967430, wallMs: 3536, ttfbMs: 50, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 82, level: 2, bucket: 2, startMs: 1798437970965, wallMs: 3535, ttfbMs: 36, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 83, level: 2, bucket: 2, startMs: 1798437970966, wallMs: 3535, ttfbMs: 49, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 88, level: 4, bucket: 4, startMs: 1798437974761, wallMs: 3710, ttfbMs: 63, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 91, level: 4, bucket: 4, startMs: 1798437978471, wallMs: 3696, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 92, level: 4, bucket: 4, startMs: 1798437978471, wallMs: 3696, ttfbMs: 54, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 93, level: 8, bucket: 5, startMs: 1798437982167, wallMs: 3908, ttfbMs: 44, promptTokens: 295, outputTokens: 256},
	{engine: "vllm", pass: "graded", seq: 100, level: 8, bucket: 5, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, outputTokens: 256},
}

// The gradeable rows of each drive's graded pass, with the re-grade's stored
// per-row verdict (price 3 dp, multiplier 4 dp, dispatch age, per-request state).

var drive5Grades = []drive56Grade{
	// llamacpp — 16 grade rows — 5 of them broker-dropped (seq 21/25/29/33/36): excluded from the surface, graded from their own windows
	{engine: "llamacpp", seq: 21, level: 4, startMs: 1798412649986, wallMs: 1521, ttfbMs: 95, promptTokens: 285, predS: 1.467, mult: 1.4903, ageMs: 520, bucketsAtDispatch: [5]int{24, 18, 0, 14, 0}},
	{engine: "llamacpp", seq: 22, level: 4, startMs: 1798412649987, wallMs: 1520, ttfbMs: 94, promptTokens: 285, predS: 1.467, mult: 1.4903, ageMs: 521, bucketsAtDispatch: [5]int{24, 18, 0, 14, 0}},
	{engine: "llamacpp", seq: 23, level: 4, startMs: 1798412649987, wallMs: 1521, ttfbMs: 95, promptTokens: 285, predS: 1.467, mult: 1.4903, ageMs: 521, bucketsAtDispatch: [5]int{24, 18, 0, 14, 0}},
	{engine: "llamacpp", seq: 24, level: 4, startMs: 1798412649988, wallMs: 1519, ttfbMs: 93, promptTokens: 285, predS: 1.467, mult: 1.4903, ageMs: 522, bucketsAtDispatch: [5]int{24, 18, 0, 14, 0}},
	{engine: "llamacpp", seq: 25, level: 4, startMs: 1798412651507, wallMs: 1493, ttfbMs: 84, promptTokens: 285, predS: 1.467, mult: 1.4903, ageMs: 2041, bucketsAtDispatch: [5]int{24, 18, 0, 14, 0}},
	{engine: "llamacpp", seq: 26, level: 4, startMs: 1798412651507, wallMs: 1493, ttfbMs: 84, promptTokens: 285, predS: 1.467, mult: 1.4903, ageMs: 2041, bucketsAtDispatch: [5]int{24, 18, 0, 14, 0}},
	{engine: "llamacpp", seq: 27, level: 4, startMs: 1798412651507, wallMs: 1493, ttfbMs: 84, promptTokens: 285, predS: 1.467, mult: 1.4903, ageMs: 2041, bucketsAtDispatch: [5]int{24, 18, 0, 14, 0}},
	{engine: "llamacpp", seq: 28, level: 4, startMs: 1798412651508, wallMs: 1996, ttfbMs: 83, promptTokens: 285, predS: 1.470, mult: 1.4928, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 16, 0}},
	{engine: "llamacpp", seq: 29, level: 8, startMs: 1798412653505, wallMs: 1473, ttfbMs: 95, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	{engine: "llamacpp", seq: 30, level: 8, startMs: 1798412653506, wallMs: 1471, ttfbMs: 94, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 2, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	{engine: "llamacpp", seq: 31, level: 8, startMs: 1798412653507, wallMs: 1974, ttfbMs: 93, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 3, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	{engine: "llamacpp", seq: 32, level: 8, startMs: 1798412653507, wallMs: 1471, ttfbMs: 93, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 3, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	{engine: "llamacpp", seq: 33, level: 8, startMs: 1798412653507, wallMs: 2898, ttfbMs: 1557, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 3, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	{engine: "llamacpp", seq: 34, level: 8, startMs: 1798412653507, wallMs: 2898, ttfbMs: 1557, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 3, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	{engine: "llamacpp", seq: 35, level: 8, startMs: 1798412653508, wallMs: 2897, ttfbMs: 1556, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 4, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	{engine: "llamacpp", seq: 36, level: 8, startMs: 1798412653508, wallMs: 3241, ttfbMs: 2049, promptTokens: 285, predS: 1.471, mult: 1.4936, ageMs: 4, bucketsAtDispatch: [5]int{24, 18, 1, 19, 0}},
	// ollama — 16 grade rows — no drops
	{engine: "ollama", seq: 53, level: 4, startMs: 1798412667923, wallMs: 1053, ttfbMs: 22, promptTokens: 295, predS: 1.207, mult: 1.3418, ageMs: 514, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 54, level: 4, startMs: 1798412667924, wallMs: 2172, ttfbMs: 1057, promptTokens: 295, predS: 1.207, mult: 1.3418, ageMs: 515, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 55, level: 4, startMs: 1798412667924, wallMs: 1048, ttfbMs: 14, promptTokens: 295, predS: 1.207, mult: 1.3418, ageMs: 515, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 56, level: 4, startMs: 1798412667924, wallMs: 2177, ttfbMs: 1063, promptTokens: 295, predS: 1.207, mult: 1.3418, ageMs: 515, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 57, level: 4, startMs: 1798412668972, wallMs: 2240, ttfbMs: 1136, promptTokens: 295, predS: 1.207, mult: 1.3418, ageMs: 1563, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 58, level: 4, startMs: 1798412668976, wallMs: 2240, ttfbMs: 1138, promptTokens: 295, predS: 1.201, mult: 1.3345, ageMs: 4, bucketsAtDispatch: [5]int{24, 26, 0, 17, 8}},
	{engine: "ollama", seq: 59, level: 4, startMs: 1798412670096, wallMs: 2178, ttfbMs: 1125, promptTokens: 295, predS: 1.196, mult: 1.3279, ageMs: 1120, bucketsAtDispatch: [5]int{24, 26, 0, 18, 8}},
	{engine: "ollama", seq: 60, level: 4, startMs: 1798412670101, wallMs: 2177, ttfbMs: 1125, promptTokens: 295, predS: 1.195, mult: 1.3272, ageMs: 5, bucketsAtDispatch: [5]int{24, 26, 0, 19, 8}},
	{engine: "ollama", seq: 61, level: 8, startMs: 1798412672279, wallMs: 1049, ttfbMs: 11, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 1, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 62, level: 8, startMs: 1798412672279, wallMs: 1053, ttfbMs: 16, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 1, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 63, level: 8, startMs: 1798412672279, wallMs: 2089, ttfbMs: 1058, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 1, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 64, level: 8, startMs: 1798412672279, wallMs: 2093, ttfbMs: 1063, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 1, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 65, level: 8, startMs: 1798412672280, wallMs: 3126, ttfbMs: 2103, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 2, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 66, level: 8, startMs: 1798412672280, wallMs: 3122, ttfbMs: 2097, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 2, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 67, level: 8, startMs: 1798412672280, wallMs: 4153, ttfbMs: 3131, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 2, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 68, level: 8, startMs: 1798412672280, wallMs: 4157, ttfbMs: 3136, promptTokens: 295, predS: 1.192, mult: 1.3240, ageMs: 2, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	// vllm — 16 grade rows — 9 broker-dropped (seq 85/86/89/90/93-97): excluded from the surface, graded from their own windows
	{engine: "vllm", seq: 85, level: 4, startMs: 1798412706085, wallMs: 3802, ttfbMs: 55, promptTokens: 295, predS: 3.692, mult: 1.7349, ageMs: 1016, bucketsAtDispatch: [5]int{24, 18, 0, 8, 5}},
	{engine: "vllm", seq: 86, level: 4, startMs: 1798412706086, wallMs: 3801, ttfbMs: 68, promptTokens: 295, predS: 3.692, mult: 1.7349, ageMs: 1017, bucketsAtDispatch: [5]int{24, 18, 0, 8, 5}},
	{engine: "vllm", seq: 87, level: 4, startMs: 1798412706086, wallMs: 3801, ttfbMs: 68, promptTokens: 295, predS: 3.692, mult: 1.7349, ageMs: 1017, bucketsAtDispatch: [5]int{24, 18, 0, 8, 5}},
	{engine: "vllm", seq: 88, level: 4, startMs: 1798412706086, wallMs: 3802, ttfbMs: 68, promptTokens: 295, predS: 3.692, mult: 1.7349, ageMs: 1017, bucketsAtDispatch: [5]int{24, 18, 0, 8, 5}},
	{engine: "vllm", seq: 89, level: 4, startMs: 1798412709887, wallMs: 3843, ttfbMs: 40, promptTokens: 295, predS: 3.692, mult: 1.7349, ageMs: 4818, bucketsAtDispatch: [5]int{24, 18, 0, 8, 5}},
	{engine: "vllm", seq: 90, level: 4, startMs: 1798412709887, wallMs: 3843, ttfbMs: 54, promptTokens: 295, predS: 3.692, mult: 1.7349, ageMs: 4818, bucketsAtDispatch: [5]int{24, 18, 0, 8, 5}},
	{engine: "vllm", seq: 91, level: 4, startMs: 1798412709887, wallMs: 3843, ttfbMs: 54, promptTokens: 295, predS: 3.692, mult: 1.7349, ageMs: 4818, bucketsAtDispatch: [5]int{24, 18, 0, 8, 5}},
	{engine: "vllm", seq: 92, level: 4, startMs: 1798412709888, wallMs: 3842, ttfbMs: 53, promptTokens: 295, predS: 3.701, mult: 1.7394, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 93, level: 8, startMs: 1798412713730, wallMs: 4155, ttfbMs: 47, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 94, level: 8, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 95, level: 8, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 96, level: 8, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 97, level: 8, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 98, level: 8, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 99, level: 8, startMs: 1798412713730, wallMs: 4156, ttfbMs: 63, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 100, level: 8, startMs: 1798412713730, wallMs: 4155, ttfbMs: 63, promptTokens: 295, predS: 3.892, mult: 1.8300, ageMs: 3842, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
}

var drive6Grades = []drive56Grade{
	// llamacpp — 4 grade rows — 2 broker-dropped (seq 22/23); the level's other 12 rows were 429-rejected and carry no window
	{engine: "llamacpp", seq: 21, level: 4, startMs: 1798437923539, wallMs: 1488, ttfbMs: 88, promptTokens: 285, predS: 1.448, mult: 1.5055, ageMs: 515, bucketsAtDispatch: [5]int{24, 15, 0, 15, 0}},
	{engine: "llamacpp", seq: 22, level: 4, startMs: 1798437923539, wallMs: 1998, ttfbMs: 88, promptTokens: 285, predS: 1.448, mult: 1.5055, ageMs: 515, bucketsAtDispatch: [5]int{24, 15, 0, 15, 0}},
	{engine: "llamacpp", seq: 23, level: 4, startMs: 1798437923539, wallMs: 1998, ttfbMs: 88, promptTokens: 285, predS: 1.448, mult: 1.5055, ageMs: 515, bucketsAtDispatch: [5]int{24, 15, 0, 15, 0}},
	{engine: "llamacpp", seq: 24, level: 4, startMs: 1798437923539, wallMs: 1489, ttfbMs: 88, promptTokens: 285, predS: 1.448, mult: 1.5055, ageMs: 515, bucketsAtDispatch: [5]int{24, 15, 0, 15, 0}},
	// ollama — 16 grade rows — no drops
	{engine: "ollama", seq: 53, level: 4, startMs: 1798437937665, wallMs: 1056, ttfbMs: 25, promptTokens: 295, predS: 1.085, mult: 1.2252, ageMs: 1018, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 54, level: 4, startMs: 1798437937665, wallMs: 1051, ttfbMs: 15, promptTokens: 295, predS: 1.085, mult: 1.2252, ageMs: 1018, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 55, level: 4, startMs: 1798437937665, wallMs: 2049, ttfbMs: 1065, promptTokens: 295, predS: 1.085, mult: 1.2252, ageMs: 1018, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 56, level: 4, startMs: 1798437937665, wallMs: 2046, ttfbMs: 1060, promptTokens: 295, predS: 1.085, mult: 1.2252, ageMs: 1018, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 57, level: 4, startMs: 1798437938716, wallMs: 2022, ttfbMs: 1003, promptTokens: 295, predS: 1.085, mult: 1.2252, ageMs: 2069, bucketsAtDispatch: [5]int{24, 26, 0, 16, 8}},
	{engine: "ollama", seq: 58, level: 4, startMs: 1798437938721, wallMs: 2022, ttfbMs: 1003, promptTokens: 295, predS: 1.086, mult: 1.2258, ageMs: 5, bucketsAtDispatch: [5]int{24, 26, 0, 17, 8}},
	{engine: "ollama", seq: 59, level: 4, startMs: 1798437939711, wallMs: 2060, ttfbMs: 1036, promptTokens: 295, predS: 1.086, mult: 1.2261, ageMs: 990, bucketsAtDispatch: [5]int{24, 26, 0, 18, 8}},
	{engine: "ollama", seq: 60, level: 4, startMs: 1798437939714, wallMs: 2062, ttfbMs: 1039, promptTokens: 295, predS: 1.084, mult: 1.2234, ageMs: 3, bucketsAtDispatch: [5]int{24, 26, 0, 19, 8}},
	{engine: "ollama", seq: 61, level: 8, startMs: 1798437941776, wallMs: 1028, ttfbMs: 11, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 5, bucketsAtDispatch: [5]int{24, 27, 0, 22, 8}},
	{engine: "ollama", seq: 62, level: 8, startMs: 1798437941776, wallMs: 1028, ttfbMs: 11, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 5, bucketsAtDispatch: [5]int{24, 27, 0, 22, 8}},
	{engine: "ollama", seq: 63, level: 8, startMs: 1798437941776, wallMs: 2056, ttfbMs: 1034, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 5, bucketsAtDispatch: [5]int{24, 27, 0, 22, 8}},
	{engine: "ollama", seq: 64, level: 8, startMs: 1798437941776, wallMs: 2056, ttfbMs: 1034, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 5, bucketsAtDispatch: [5]int{24, 27, 0, 22, 8}},
	{engine: "ollama", seq: 65, level: 8, startMs: 1798437941776, wallMs: 4102, ttfbMs: 3086, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 5, bucketsAtDispatch: [5]int{24, 27, 0, 22, 8}},
	{engine: "ollama", seq: 66, level: 8, startMs: 1798437941776, wallMs: 3079, ttfbMs: 2062, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 5, bucketsAtDispatch: [5]int{24, 27, 0, 22, 8}},
	{engine: "ollama", seq: 67, level: 8, startMs: 1798437941777, wallMs: 3078, ttfbMs: 2061, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 1, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	{engine: "ollama", seq: 68, level: 8, startMs: 1798437941777, wallMs: 4101, ttfbMs: 3085, promptTokens: 295, predS: 1.081, mult: 1.2204, ageMs: 1, bucketsAtDispatch: [5]int{24, 28, 0, 22, 8}},
	// vllm — 16 grade rows — 11 broker-dropped (seq 85-87/89/90/94-99): excluded from the surface, graded from their own windows
	{engine: "vllm", seq: 85, level: 4, startMs: 1798437974761, wallMs: 3709, ttfbMs: 48, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 260, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 86, level: 4, startMs: 1798437974761, wallMs: 3710, ttfbMs: 63, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 260, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 87, level: 4, startMs: 1798437974761, wallMs: 3710, ttfbMs: 63, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 260, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 88, level: 4, startMs: 1798437974761, wallMs: 3710, ttfbMs: 63, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 260, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 89, level: 4, startMs: 1798437978470, wallMs: 3697, ttfbMs: 40, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 3969, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 90, level: 4, startMs: 1798437978471, wallMs: 3696, ttfbMs: 54, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 3970, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 91, level: 4, startMs: 1798437978471, wallMs: 3696, ttfbMs: 54, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 3970, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 92, level: 4, startMs: 1798437978471, wallMs: 3696, ttfbMs: 54, promptTokens: 295, predS: 3.693, mult: 1.7082, ageMs: 3970, bucketsAtDispatch: [5]int{24, 18, 0, 9, 5}},
	{engine: "vllm", seq: 93, level: 8, startMs: 1798437982167, wallMs: 3908, ttfbMs: 44, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 3696, bucketsAtDispatch: [5]int{24, 18, 0, 10, 5}},
	{engine: "vllm", seq: 94, level: 8, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 12, 5}},
	{engine: "vllm", seq: 95, level: 8, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 12, 5}},
	{engine: "vllm", seq: 96, level: 8, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 12, 5}},
	{engine: "vllm", seq: 97, level: 8, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 12, 5}},
	{engine: "vllm", seq: 98, level: 8, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 12, 5}},
	{engine: "vllm", seq: 99, level: 8, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 12, 5}},
	{engine: "vllm", seq: 100, level: 8, startMs: 1798437982168, wallMs: 3908, ttfbMs: 58, promptTokens: 295, predS: 3.897, mult: 1.8040, ageMs: 1, bucketsAtDispatch: [5]int{24, 18, 0, 12, 5}},
}

// The re-grade's recorded per-level verdicts (R2A-27). Drive-6 llamacpp c8 is
// ungradable: all 8 rows were rejected pre-dispatch and carry no execution window.

var drive5Verdicts = []drive56Verdict{
	{engine: "llamacpp", level: 4, mean: 0.11, p50: 2.90, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "llamacpp", level: 8, mean: 6.35, p50: 9.66, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "ollama", level: 4, mean: 12.01, p50: 13.55, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "ollama", level: 8, mean: 15.95, p50: 16.33, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "vllm", level: 4, mean: -1.89, p50: -1.47, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "vllm", level: 8, mean: -4.94, p50: -4.89, n: 8, unknown: 0, rejected: 0, gradable: true},
}

var drive6Verdicts = []drive56Verdict{
	{engine: "llamacpp", level: 4, mean: -10.41, p50: 3.34, n: 4, unknown: 0, rejected: 4, gradable: true},
	{engine: "llamacpp", level: 8, mean: math.NaN(), p50: math.NaN(), n: 0, unknown: 0, rejected: 8, gradable: false},
	{engine: "ollama", level: 4, mean: 6.93, p50: 6.51, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "ollama", level: 8, mean: 6.22, p50: 6.32, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "vllm", level: 4, mean: 1.23, p50: 1.26, n: 8, unknown: 0, rejected: 0, gradable: true},
	{engine: "vllm", level: 8, mean: 1.18, p50: 1.23, n: 8, unknown: 0, rejected: 0, gradable: true},
}

// The re-grade's recorded combined c>=4 figures — the ratification line's
// shipped-oracle convention, logged beside the per-level gates.

var drive5Combined = []drive56Combined{
	{engine: "llamacpp", mean: 3.23, p50: 4.14, n: 16},
	{engine: "ollama", mean: 13.98, p50: 15.65, n: 16},
	{engine: "vllm", mean: -3.42, p50: -2.92, n: 16},
}

var drive6Combined = []drive56Combined{
	{engine: "llamacpp", mean: -10.41, p50: 3.34, n: 4},
	{engine: "ollama", mean: 6.57, p50: 6.32, n: 16},
	{engine: "vllm", mean: 1.21, p50: 1.23, n: 16},
}

// drive56PricedRow is what the production estimator produced for one grade
// row at its dispatch state.
type drive56PricedRow struct {
	engine     string
	seq        int
	level      int
	secs       float64
	ok         bool
	ageMs      int64
	buckets    [5]int
	multiplier float64
	clampRef   float64 // the curve's clamped bound: the populated buckets' running-max multiplier
	actualS    float64 // execution-window actual, (wallMs − ttfbMs)/1000
}

// drive56Engines is the deterministic engine order every loop below keeps.
var drive56Engines = []string{"llamacpp", "ollama", "vllm"}

// priceDrive56 folds one drive's intake in completion order and prices every
// grade row at its dispatch state through the production estimator — the
// full path: fitted gate, R2A-17 clamped multiplier, prefill, staleness.
// Rows are folded with seenAt = their completion, exactly the re-grade's
// lastSeen basis, so the dispatch age the estimator reads is the re-grade's.
func priceDrive56(t *testing.T, intake []drive56Row, grades []drive56Grade) []drive56PricedRow {
	t.Helper()
	priced := make([]drive56PricedRow, 0, len(grades))
	for _, engine := range drive56Engines {
		model := drive56Models[engine]
		host := drive56Hosts[engine]

		rows := make([]drive56Row, 0, len(intake))
		for _, r := range intake {
			if r.engine == engine {
				rows = append(rows, r)
			}
		}
		slices.SortStableFunc(rows, func(a, b drive56Row) int {
			return cmp.Compare(a.startMs+a.wallMs, b.startMs+b.wallMs)
		})

		engineGrades := make([]drive56Grade, 0, len(grades))
		for _, g := range grades {
			if g.engine == engine {
				engineGrades = append(engineGrades, g)
			}
		}
		slices.SortStableFunc(engineGrades, func(a, b drive56Grade) int {
			return cmp.Compare(a.startMs, b.startMs)
		})

		m := NewManager(NewCodec(nopRW{}), time.Second)
		folded := 0
		for _, g := range engineGrades {
			for folded < len(rows) && rows[folded].startMs+rows[folded].wallMs < g.startMs {
				r := rows[folded]
				require.Truef(t, m.applyObservationAt(schedulerwire.Observation{
					Engine:       engine,
					Model:        model,
					HostUUID:     host,
					Bucket:       r.bucket,
					WallMs:       r.wallMs,
					TTFBMs:       r.ttfbMs,
					PromptTokens: r.promptTokens,
					OutputTokens: r.outputTokens,
				}, time.UnixMilli(r.startMs+r.wallMs)), "%s seq=%d: the production fold must accept the re-grade's sample", engine, r.seq)
				folded++
			}
			require.Equalf(t, folded, countFoldableBefore(rows, g.startMs),
				"%s seq=%d: the incremental fold must hold exactly the rows that completed before dispatch", engine, g.seq)

			decodeConcurrency := max(g.level-1, 0) + 1
			secs, ok := m.predictedSecondsAt(engine, model, host, g.level-1,
				g.promptTokens, 0, drive56OutputEst, time.UnixMilli(g.startMs))

			// The store state at dispatch, for the identity and engagement
			// pins. Single-threaded test; the lock keeps the read honest
			// against the same mutex predictedSecondsAt takes.
			m.mu.Lock()
			stored := m.observations[obsKey{engine: engine, host: host, model: model}]
			m.mu.Unlock()
			estimate := fitObservationEstimate(stored)
			multiplier := contentionMultiplier(stored.buckets, estimate.soloRate, estimate.fitted, decodeConcurrency)

			priced = append(priced, drive56PricedRow{
				engine:     engine,
				seq:        g.seq,
				level:      g.level,
				secs:       secs,
				ok:         ok,
				ageMs:      g.startMs - stored.lastSeen.UnixMilli(),
				buckets:    estimate.bucketCounts,
				multiplier: multiplier,
				clampRef:   drive56ClampReference(stored.buckets, estimate.soloRate),
				actualS:    float64(g.wallMs-g.ttfbMs) / 1000,
			})
		}
	}
	return priced
}

// countFoldableBefore is the fold bookkeeping's independent oracle: how many
// of the engine's rows completed strictly before cutoffMs.
func countFoldableBefore(rows []drive56Row, cutoffMs int64) int {
	n := 0
	for _, r := range rows {
		if r.startMs+r.wallMs < cutoffMs {
			n++
		}
	}
	return n
}

// drive56ClampReference is the multiplier contentionMultiplier returns for
// any query past the deepest populated bucket: the running max of the
// populated buckets' measured multipliers, floored at the bucket-1 anchor.
// Recomputed here exactly as the production loop walks it, so the clamp
// pin compares against the curve's own bound rather than a re-derivation.
func drive56ClampReference(buckets [observationBucketCount]obsBucket, soloRate float64) float64 {
	running := 1.0
	for i, b := range buckets {
		if i == 0 {
			continue
		}
		rate, ok := b.pooledDecodeRate()
		if !ok || b.samples < estimateBucketMinSamples {
			continue
		}
		if m := soloRate / rate; m > running {
			running = m
		}
	}
	return running
}

// TestPredictedSeconds_Drive56ReplayReproducesTheRegradeRowForRow pins the
// replay's identity with the re-grade: every grade row prices to the stored
// price, from the stored per-request bucket state, at the stored multiplier,
// after the stored dispatch age. A transcription slip, a fold-order drift,
// or a pricing-term change breaks this before the gate test can mislead.
func TestPredictedSeconds_Drive56ReplayReproducesTheRegradeRowForRow(t *testing.T) {
	drives := []struct {
		name       string
		intake     []drive56Row
		grades     []drive56Grade
		foldCounts map[string]int
	}{
		{"drive-5", drive5Intake, drive5Grades, drive5FoldableCounts},
		{"drive-6", drive6Intake, drive6Grades, drive6FoldableCounts},
	}
	for _, drive := range drives {
		t.Run(drive.name, func(t *testing.T) {
			for _, engine := range drive56Engines {
				count := 0
				for _, r := range drive.intake {
					if r.engine == engine {
						count++
					}
				}
				assert.Equalf(t, drive.foldCounts[engine], count,
					"%s: the embedded intake must be exactly the re-grade's foldable set", engine)
			}

			priced := priceDrive56(t, drive.intake, drive.grades)
			bySeq := make(map[string]drive56PricedRow, len(priced))
			for _, p := range priced {
				bySeq[fmt.Sprintf("%s/%d", p.engine, p.seq)] = p
			}
			for _, g := range drive.grades {
				g := g
				t.Run(fmt.Sprintf("%s-c%d-seq%d", g.engine, g.level, g.seq), func(t *testing.T) {
					p, found := bySeq[fmt.Sprintf("%s/%d", g.engine, g.seq)]
					require.Truef(t, found, "the re-grade priced %s c%d seq=%d; the replay must too", g.engine, g.level, g.seq)
					assert.Truef(t, p.ok, "%s c%d seq=%d: the regrade left no unknown among the gradeable rows", g.engine, g.level, g.seq)
					assert.InDeltaf(t, g.predS, p.secs, 5.01e-4,
						"%s c%d seq=%d: the price must match the re-grade's stored 3-decimal price", g.engine, g.level, g.seq)
					assert.Equalf(t, g.bucketsAtDispatch, p.buckets,
						"%s c%d seq=%d: the fold must have reached the re-grade's per-request state at dispatch", g.engine, g.level, g.seq)
					assert.InDeltaf(t, g.mult, p.multiplier, 5.01e-5,
						"%s c%d seq=%d: the contention multiplier must match the re-grade's stored 4-decimal value", g.engine, g.level, g.seq)
					assert.Equalf(t, g.ageMs, p.ageMs,
						"%s c%d seq=%d: the dispatch age against the fold's lastSeen must match the re-grade", g.engine, g.level, g.seq)
				})
			}
		})
	}
}

// roundPercent2 mirrors the re-grade's per-row rounding: each row's relative
// error is rounded to two decimals BEFORE the mean and p50 are taken, so the
// fixture pins the same pipeline, not a float-close variant of it. (No row's
// raw error sits near a rounding tie — the nearest is 0.007 of a percent
// away — so the rounding is exact, not approximate.)
func roundPercent2(x float64) float64 { return math.Round(x*100) / 100 }

// meanPercent and p50Percent carry the re-grade's statistics verbatim:
// p50 = sorted[floor(0.5n)], 0-indexed — the middle of the lower half for
// even n, as drives 4-6 and the re-grade all computed it.
func meanPercent(errs []float64) float64 {
	sum := 0.0
	for _, e := range errs {
		sum += e
	}
	return sum / float64(len(errs))
}

func p50Percent(errs []float64) float64 {
	sorted := slices.Clone(errs)
	slices.Sort(sorted)
	return sorted[int(math.Floor(0.5*float64(len(sorted))))]
}

// TestPredictedSeconds_Drive56ReplayGatesExecutionWindowMeanErrorPerLevel
// is the R2A-27 gate itself: per loaded engine, per level at c ≥ 4, the mean
// relative error of predicted seconds vs execution-window actual within
// ±25%, zero unknowns. An ungradable level (drive-6 llamacpp c8: all rows
// rejected pre-dispatch, no execution window) is asserted ungradable with
// its census — never presented as a pass. The escalation line is stated
// either way, and the combined c≥4 mean is logged beside the per-level
// means for the gate-scope ratification line.
func TestPredictedSeconds_Drive56ReplayGatesExecutionWindowMeanErrorPerLevel(t *testing.T) {
	drives := []struct {
		name     string
		intake   []drive56Row
		grades   []drive56Grade
		verdicts []drive56Verdict
		combined []drive56Combined
	}{
		{"drive-5", drive5Intake, drive5Grades, drive5Verdicts, drive5Combined},
		{"drive-6", drive6Intake, drive6Grades, drive6Verdicts, drive6Combined},
	}
	for _, drive := range drives {
		t.Run(drive.name, func(t *testing.T) {
			priced := priceDrive56(t, drive.intake, drive.grades)
			for _, v := range drive.verdicts {
				v := v
				t.Run(fmt.Sprintf("%s-c%d", v.engine, v.level), func(t *testing.T) {
					levelRows := make([]drive56PricedRow, 0, len(priced))
					for _, p := range priced {
						if p.engine == v.engine && p.level == v.level {
							levelRows = append(levelRows, p)
						}
					}
					if !v.gradable {
						require.Emptyf(t, levelRows, "%s c%d: the stored data left no gradeable row", v.engine, v.level)
						assert.Positivef(t, v.rejected, "%s c%d: an ungradable level must carry its pre-dispatch rejection census", v.engine, v.level)
						t.Logf("ESCALATION-free statement: %s c%d is UNGRADEABLE — %d pre-dispatch rejection(s) carry no execution window (never imputed); not presented as a pass",
							v.engine, v.level, v.rejected)
						return
					}
					require.Lenf(t, levelRows, v.n, "%s c%d: the replay must grade exactly the re-grade's rows", v.engine, v.level)
					errs := make([]float64, 0, len(levelRows))
					for _, p := range levelRows {
						require.Truef(t, p.ok, "%s c%d seq=%d: zero unknowns is part of the gate", v.engine, v.level, p.seq)
						errs = append(errs, roundPercent2((p.secs-p.actualS)/p.actualS*100))
					}
					mean := meanPercent(errs)
					p50 := p50Percent(errs)
					gateOK := math.Abs(mean) <= 25.0
					assert.InDeltaf(t, v.mean, mean, 0.0051, "%s c%d: the mean must match the re-grade's recorded value", v.engine, v.level)
					assert.InDeltaf(t, v.p50, p50, 0.0051, "%s c%d: the p50 must match the re-grade's recorded value", v.engine, v.level)
					assert.Equalf(t, v.gateOK(), gateOK, "%s c%d: the gate verdict must match the re-grade", v.engine, v.level)
					if gateOK {
						t.Logf("%s c%d: R2A-27 gate PASS — per-level execution-truth mean %+.2f%% within ±25%% (n=%d, p50=%+.2f%%, unknown=0)",
							v.engine, v.level, mean, len(errs), p50)
					} else {
						t.Errorf("ESCALATION: %s c%d per-level execution-truth mean %+.2f%% outside ±25%% — recorded, not a pass, not a hide",
							v.engine, v.level, mean)
					}
				})
			}
			// The ratification line: combined c≥4 means, logged beside the
			// per-level gates so the record can print both conventions side
			// by side with execution truth in hand.
			for _, c := range drive.combined {
				c := c
				t.Run(fmt.Sprintf("%s-combined-ratification", c.engine), func(t *testing.T) {
					errs := make([]float64, 0, len(priced))
					for _, p := range priced {
						if p.engine == c.engine && p.level >= 4 {
							require.True(t, p.ok)
							errs = append(errs, roundPercent2((p.secs-p.actualS)/p.actualS*100))
						}
					}
					require.Lenf(t, errs, c.n, "%s: the combined figure spans the re-grade's c≥4 rows", c.engine)
					mean := meanPercent(errs)
					p50 := p50Percent(errs)
					assert.InDeltaf(t, c.mean, mean, 0.0051, "%s: the combined mean must match the re-grade's recorded value", c.engine)
					assert.InDeltaf(t, c.p50, p50, 0.0051, "%s: the combined p50 must match the re-grade's recorded value", c.engine)
					t.Logf("RATIFICATION: %s combined c≥4 mean %+.2f%% (p50 %+.2f%%, n=%d) beside the per-level means above — per-level is the R2A-27 letter; this is the shipped-oracle convention",
						c.engine, mean, p50, len(errs))
				})
			}
		})
	}
}

// gateOK restates the R2A-27 bar for the verdict table: a gradeable level
// passes at |mean| ≤ 25%.
func (v drive56Verdict) gateOK() bool { return math.Abs(v.mean) <= 25.0 }

// TestPredictedSeconds_Drive56ReplayContentionCurveEngagesAndClamps proves
// the engagement R2A-27 grades as proven-not-error: the fitted contention
// curve is live on every priced row (multiplier above the solo anchor), and
// the R2A-17 clamp binds wherever the query sits past the deepest populated
// bucket — every c8 row's x=7 does (the deepest populated bucket on these
// surfaces sits at x ≤ 4), and on the drive-end surface the price is flat
// from x=7 to x=47 while still pricing above the solo anchor.
func TestPredictedSeconds_Drive56ReplayContentionCurveEngagesAndClamps(t *testing.T) {
	drives := []struct {
		name   string
		intake []drive56Row
		grades []drive56Grade
	}{
		{"drive-5", drive5Intake, drive5Grades},
		{"drive-6", drive6Intake, drive6Grades},
	}
	for _, drive := range drives {
		t.Run(drive.name, func(t *testing.T) {
			priced := priceDrive56(t, drive.intake, drive.grades)
			for _, engine := range drive56Engines {
				engine := engine
				t.Run(engine, func(t *testing.T) {
					rows := make([]drive56PricedRow, 0, len(priced))
					for _, p := range priced {
						if p.engine == engine {
							rows = append(rows, p)
						}
					}
					require.NotEmpty(t, rows)
					lo, hi := math.Inf(1), math.Inf(-1)
					clamped := 0
					for _, p := range rows {
						assert.Greaterf(t, p.multiplier, 1.0,
							"%s c%d seq=%d: the fitted curve must price above the solo anchor on every row", engine, p.level, p.seq)
						lo = math.Min(lo, p.multiplier)
						hi = math.Max(hi, p.multiplier)
						if p.level == 8 {
							// x = 7 sits past the deepest populated bucket on
							// every surface these drives produced (x ≤ 4): the
							// clamp must be what prices the row.
							assert.InDeltaf(t, p.clampRef, p.multiplier, 1e-12,
								"%s c%d seq=%d: the clamp must bind — the row prices at the populated curve's bound", engine, p.level, p.seq)
							clamped++
						}
					}
					t.Logf("%s: multiplier > 1 on %d/%d priced rows (range %.4f-%.4f); clamp bound asserted on %d c%d row(s)",
						engine, len(rows), len(rows), lo, hi, clamped, 8)

					// Flatness past the populated range, on the drive-end
					// surface: fold the whole intake, then price the same
					// request at x=7 and x=47 — the clamp holds it flat — and
					// at the solo anchor, which the engaged curve must exceed.
					m := NewManager(NewCodec(nopRW{}), time.Second)
					endMs := int64(0)
					for _, r := range drive.intake {
						if r.engine != engine {
							continue
						}
						endMs = max(endMs, r.startMs+r.wallMs)
						require.True(t, m.applyObservationAt(schedulerwire.Observation{
							Engine:       engine,
							Model:        drive56Models[engine],
							HostUUID:     drive56Hosts[engine],
							Bucket:       r.bucket,
							WallMs:       r.wallMs,
							TTFBMs:       r.ttfbMs,
							PromptTokens: r.promptTokens,
							OutputTokens: r.outputTokens,
						}, time.UnixMilli(r.startMs+r.wallMs)))
					}
					probeAt := func(decodeConcurrency int) float64 {
						secs, ok := m.predictedSecondsAt(engine, drive56Models[engine], drive56Hosts[engine],
							decodeConcurrency, 256, 0, drive56OutputEst, time.UnixMilli(endMs))
						require.True(t, ok, "the drive-end surface must price a probe request")
						return secs
					}
					at7, at47, at0 := probeAt(7), probeAt(47), probeAt(0)
					assert.InDeltaf(t, at7, at47, 1e-12,
						"%s: the clamp must hold the price flat from x=7 to x=47 past the populated range", engine)
					assert.Greaterf(t, at7, at0,
						"%s: the engaged curve must price a contended request above the solo anchor", engine)
				})
			}
		})
	}
}
