// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"nvpair-shared/schedulerwire"
)

// Drive-4 replay fixture (task 15, ruling R2A-19; re-specced for R2A-20;
// re-sourced onto proxy queue truth for R2A-23, task 18; the admission-wait
// term retired under R2A-26, task 19).
//
// Checkpoint 2 drive 4 graded the R2A-16 admission wait and localized its
// failure to one term at one load state: every overflow row was priced at
// k = I − F quanta, while the engine released the ladder's simultaneous
// burst in waves — wave 1 waited ZERO quanta and was charged k·τ (ollama
// c8 +205.92%, llama c8 +298.68%, task-10-report §12.5/§12.7). This file
// replays drive 4's measured record: synthetic intake reproducing each
// engine's drive-4 fitted surface, priced against the recorded request
// rows' walls under the drive-4 grading convention.
//
// R2A-26 retires the wait term: the estimator prices EXECUTION cost, the
// admission policy owns QUEUE cost (the drive-6 record — "Checkpoint 2
// re-run record (drive 6)" in
// docs/superpowers/plans/2026-12-27-pair-routing-stage3-block2a-estimator.md
// — proved the factor structurally cannot fire under admission control:
// 0 of 36 priced rows). What that retires here and why:
//
//   - The R2A-20 mean-error-vs-client-wall GATES retire with the term: they
//     graded the wait term's fit to client walls (the combined c≥4 means
//     pinned at ollama +1.978% / llamacpp −7.594% / vllm +0.227%, task-18
//     report) — a retired statistic. The gates' numbers live in the task-18
//     report; the structural finding that retired them is the drive-6
//     record above.
//   - The wait-dependent structural arms (zero-depth byte-identity, ceiling-
//     32 non-firing) retire with the term: they pinned the factor's trigger
//     boundaries, and no factor exists anymore.
//   - The EXECUTION-FIDELITY pins STAY (TestPredictedSeconds_
//     Drive4ReplayExecutionsReproduceDispatchTimePrices): they anchor the
//     surfaces to measured execution spans — the quantity the estimator now
//     owns outright — and are what makes the surface read-back mean anything.
//   - The IMPOSSIBILITY/CONTRADICTION evidence tests STAY as the permanent
//     record (TestPredictedSeconds_ExpectedJoinerShapeMissesTheTwoC8Arms,
//     TestPredictedSeconds_NoFifoWaveShapeCoversAllFiveReplayArms), on
//     test-local helper copies of the deleted production function — see the
//     helper docs below for the exact provenance.
//
// Reconstruction disclosures — the drive's raw NDJSON is a throwaway and is
// not in the repository, so the fixture is rebuilt from the report's stated
// numbers (task-10-report §12):
//
//   - Bucket counts are drive-4's own, verbatim from the 20:07 UTC estimates
//     tick (§12.8): llama [26,16,0,18,0], ollama [24,30,0,24,12],
//     vLLM [24,18,0,14,8].
//   - Per-bucket decode times are reconstructed so the surface prices each
//     level at drive-4's dispatch-time price (the report states prices and
//     walls, not raw samples). The fit gates, bucket counts, and contention
//     slopes reproduce drive-4. Ollama's solo rate lands at 307.3 t/s
//     against the graded 295.9 — inside drive-4's observed ollama solo
//     drift (295.9–317.2 across passes) — because the priced execution is
//     independent of the anchor once the per-bucket multipliers are fixed.
//   - Walls are drive-4's recorded walls where the report states them
//     exactly (ollama c8: 1.038/2.080/3.11/4.149 ×2; llama c8 wave 2:
//     2.958/3.468×2/3.469) and reconstructed inside the reported ranges
//     elsewhere, pinning each arm's p50 row to the reported p50 error.
//   - Ollama's c8 price is 6.360 s against the reported 6.363 s: the
//     execution is a whole number of integer milliseconds (prefill TTFB +
//     deepest decode), and 1.0605 s is not reachable.
//
// Grading convention (§12.2, verbatim where the evidence arms keep it
// standing): expectedConcurrency I = c−1 (the execution's contention input);
// promptEst = engine-stated prompt tokens; cacheEst = 0; outputEst = 256;
// error = (predicted−actual)/actual; p50 = sorted[floor(0.5n)], 0-indexed.
// The wait's queue truth (dispatch ledger InFlightPair = c against the
// engine's stated Ceiling {llamacpp 4, ollama 2, vllm 32}) fed the retired
// factor; the evidence arms below price exec × the test-local factor and
// keep the same wave-membership reading.

const (
	drive4PromptEst = 100 // engine-stated prompt tokens, per sample and per graded row
	drive4OutputEst = 256 // every drive-4 actual generated 256 tokens (§12.9)
	// drive4ArmBar is the ±25% arm bar (R2A-20's acceptance band, as a
	// fraction). The mean-error gates that consumed it retired under R2A-26;
	// the restored evidence tests use it to grade their arms' PASS/MISS
	// claims — the same band, grading the same recorded arms.
	drive4ArmBar = 0.25
	// drive4LlamaC4P50 is drive-4's reported llama c4 p50 grade (§12.5):
	// −0.74% at k=0 — the k=0 arm's grade is wait-independent, which is why
	// the restored evidence test can pin it unchanged.
	drive4LlamaC4P50 = -0.74
)

// drive4Surface is one engine's reconstructed drive-4 fitted surface: the
// bucket counts folded at intake, the per-sample decode time that sets each
// bucket's pooled rate, the bucket-1 time-to-first-token that anchors the
// prefill rate, and the engine-stated prompt size.
type drive4Surface struct {
	engine, model, host string
	bucketCounts        [5]int
	decodeMsPerBucket   [5]int64
	ttfbMs              int64
}

// The three graded engines' surfaces. Decode times per sample are chosen so
// the fitted price reproduces drive-4's dispatch-time execution exactly:
//
//	ollama  exec(c4) = 0.050 + 1.000 = 1.050 s → ×2 = 2.100 (k=1)
//	        exec(c8) = 0.050 + 1.010 = 1.060 s → ×6 = 6.360 (k=5; reported 6.363)
//	llamacpp exec     = 0.088 + 1.355 = 1.443 s → ×4 = 5.772 (k=3; reported 5.771)
//	vllm    exec     = 0.068 + 3.812 = 3.880 s (k=0 — 32 slots never wait)
var (
	drive4Ollama = drive4Surface{
		engine: "ollama", model: "qwen2.5-coder:0.5b", host: "uuid-ollama",
		bucketCounts:      [5]int{24, 30, 0, 24, 12},
		decodeMsPerBucket: [5]int64{833, 1000, 0, 1000, 1010},
		ttfbMs:            50,
	}
	drive4Llama = drive4Surface{
		engine: "llamacpp", model: "mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M", host: "uuid-llamacpp",
		bucketCounts:      [5]int{26, 16, 0, 18, 0},
		decodeMsPerBucket: [5]int64{960, 1322, 0, 1355, 0},
		ttfbMs:            88,
	}
	drive4VLLM = drive4Surface{
		engine: "vllm", model: "kjarni-ai/Qwen2.5-0.5B-Instruct", host: "uuid-vllm",
		bucketCounts:      [5]int{24, 18, 0, 14, 8},
		decodeMsPerBucket: [5]int64{2068, 2920, 0, 3812, 3812},
		ttfbMs:            68,
	}
)

// storeDrive4Surface folds the surface's samples through the real intake at
// seenAt, so the fit under test is the production fold, not a hand-built
// store state.
func storeDrive4Surface(t *testing.T, m *Manager, spec drive4Surface, seenAt time.Time) {
	t.Helper()
	for bucket := 1; bucket <= 5; bucket++ {
		for range spec.bucketCounts[bucket-1] {
			sample := schedulerwire.Observation{
				Engine: spec.engine, Model: spec.model, HostUUID: spec.host,
				Bucket:       bucket,
				WallMs:       spec.ttfbMs + spec.decodeMsPerBucket[bucket-1],
				TTFBMs:       spec.ttfbMs,
				PromptTokens: drive4PromptEst,
				OutputTokens: drive4OutputEst,
			}
			require.Truef(t, m.applyObservationAt(sample, seenAt), "store the bucket-%d sample", bucket)
		}
	}
}

// priceRows prices every replayed row of one level through the production
// estimator at expectedConcurrency I. Drive-4 graded a flat price per level:
// all rows of a level share one dispatch state. Under R2A-26 the price is
// the execution alone — the estimator reads no queue state — which is exactly
// the no-wait price the retired term used to multiply.
func priceRows(t *testing.T, m *Manager, spec drive4Surface, expectedConcurrency int, now time.Time) []float64 {
	t.Helper()
	prices := make([]float64, 8)
	for i := range prices {
		secs, ok := m.predictedSecondsAt(spec.engine, spec.model, spec.host, expectedConcurrency, drive4PromptEst, 0, drive4OutputEst, now)
		require.True(t, ok, "the replay surface prices every row")
		prices[i] = secs
	}
	return prices
}

// execOnlySeconds is the execution-alone price the estimator now ships
// outright: the term the retired wait multiplied, read straight from the
// production estimator.
func execOnlySeconds(t *testing.T, m *Manager, spec drive4Surface, expectedConcurrency int, now time.Time) float64 {
	t.Helper()
	secs, ok := m.predictedSecondsAt(spec.engine, spec.model, spec.host, expectedConcurrency, drive4PromptEst, 0, drive4OutputEst, now)
	require.True(t, ok)
	return secs
}

// rowErrors is the drive-4 grading convention verbatim: the per-row relative
// error (predicted−actual)/actual (task-10-report §12.2).
func rowErrors(prices, walls []float64) []float64 {
	errs := make([]float64, len(walls))
	for i := range walls {
		errs[i] = (prices[i] - walls[i]) / walls[i]
	}
	return errs
}

// meanError is the mean relative error — R2A-20's PRIMARY grading statistic,
// kept live for the drive-5 attribution replay's columns (the retired
// drive-4 mean gates no longer consume it).
func meanError(errs []float64) float64 {
	sum := 0.0
	for _, e := range errs {
		sum += e
	}
	return sum / float64(len(errs))
}

// p50Error is the driver's grading convention verbatim: per-row error
// (predicted−actual)/actual, sorted, indexed at floor(0.5n) 0-based.
func p50Error(prices, walls []float64) float64 {
	errs := make([]float64, len(walls))
	for i := range walls {
		errs[i] = (prices[i] - walls[i]) / walls[i]
	}
	slices.Sort(errs)
	return errs[len(errs)/2]
}

// The recorded walls, in seconds. Drive-4 states ollama c8 and llama c8
// wave 2 exactly; the other rows are reconstructed inside the reported
// ranges with each arm's p50 row pinned to the reported p50 error. (The
// vLLM walls rode the retired mean gates and left with them; the vLLM
// surface's fidelity is pinned by the execution-fidelity test and the
// reported +0.86%/−0.38% p50 grades live in task-10-report §12.5.)
var (
	// ollama c4 (I=3, F=2, rolling level): 2 immediate-slot rows at the
	// reported 1.10 s (+90.89% at the 2.100 price) and 6 rows that waited
	// ~1τ, reported as −1.78% to +3.2% with signs 6+/2−; the p50 row is
	// the +3.18% row at 2.035278 s.
	drive4OllamaC4Walls = []float64{
		1.10011, 1.10011,
		2.138057, 2.110553, 2.079208, 2.058824, 2.035278, 2.035081,
	}
	// ollama c8 (I=7, F=2): the 4-wave structure, verbatim (§12.5): waits
	// 0/1/2/3τ against one flat price. The p50 row is a 2.080 s wave-2 row.
	drive4OllamaC8Walls = []float64{
		1.038, 1.038, 2.080, 2.080, 3.11, 3.11, 4.149, 4.149,
	}
	// llama c4 (I=3, F=4, k=0): reported −1.96% to −0.74%, tight; the p50
	// row is the −0.74% row.
	drive4LlamaC4Walls = []float64{
		1.471848, 1.466165, 1.460231, 1.455077,
		1.453758, 1.453758, 1.453758, 1.453758,
	}
	// llama c8 (I=7, F=4): wave 1 (4 rows, waited 0, reported ~1.446 s) and
	// wave 2 (2.958/3.468/3.468/3.469, verbatim — wave 2's early row is the
	// disclosed seq-36 outlier). The p50 row is the longest wave-1 wall.
	drive4LlamaC8Walls = []float64{
		1.447778, 1.447000, 1.446600, 1.446363,
		2.958, 3.468, 3.468, 3.4691,
	}
)

// Drive-4's reported grades under the OLD model (task-10-report §12.5):
// ollama c4 +3.18% and c8 +205.92%, llamacpp c4 −0.74% and c8 +298.68%,
// vLLM c4 +0.86%, c8 −0.38%, combined +0.58% — all per-row p50s. The two
// c8 grades were the impossible bar: task 15 proved no expected-value shape
// reproduces the wave arms' p50 errors (the STOP-AND-REPORT record), and
// task 19 restores those evidence tests below as the permanent record, on
// test-local helper copies — the production term they graded shipped at
// 5b02c132..6800bace, was re-specced onto queue truth at ca0776ab, and was
// retired under R2A-26.

// expectedJoinerWaitFactor is a TEST-LOCAL COPY of the production
// expected-joiner admission wait, kept green as the permanent record of
// task 15's STOP-AND-REPORT evidence. Provenance, exactly: the production
// term was introduced at 2438f59e (task 16, single-sourcing this shape),
// hardened with the non-positive guard at 5b02c132, and shipped in that
// (inFlight, freeSlots int) form through 6800bace — the form below is
// BYTE-IDENTICAL to that shipped body. ca0776ab (task 18) re-specced the
// term onto proxy queue truth as (inFlightPair int, ceiling *int), and
// R2A-26 (task 19) deleted it outright: the estimator prices execution cost
// alone (the drive-6 record). This copy is NOT a pricing path and never
// becomes one — it exists so the impossibility evidence below keeps grading
// the exact arithmetic the evidence claims pin.
func expectedJoinerWaitFactor(inFlight, freeSlots int) float64 {
	if freeSlots < 1 || inFlight <= freeSlots {
		return 1
	}
	competitors := inFlight + 1
	waitQuanta := 0
	for position := 1; position <= competitors; position++ {
		waitQuanta += (position+freeSlots-1)/freeSlots - 1 // ⌈p/F⌉ − 1, integer ceil division
	}
	return 1 + float64(waitQuanta)/float64(competitors)
}

// queuedJoinerWaitFactor is the queue-relative alternative: the joiner
// arrives after the I peers and queues behind the q = I−F already queued,
// its queue position unknown and uniform over {1..q+1}. Task-15 evidence:
// it prices arm 1 at factor 1 and misses it.
func queuedJoinerWaitFactor(inFlight, freeSlots int) float64 {
	if inFlight <= freeSlots {
		return 1
	}
	queued := inFlight - freeSlots
	waitQuanta := 0
	for p := 1; p <= queued+1; p++ {
		waitQuanta += (p+freeSlots-1)/freeSlots - 1
	}
	return 1 + float64(waitQuanta)/float64(queued+1)
}

// lastPositionWaitFactor is strict FIFO: the joiner is last of the N
// competitors — the deepest position the wire state allows. Task-15
// evidence: it prices arms 2 and 4 at the k·τ worst case and misses both.
func lastPositionWaitFactor(inFlight, freeSlots int) float64 {
	if inFlight <= freeSlots {
		return 1
	}
	return float64((inFlight + 1 + freeSlots - 1) / freeSlots) // ⌈(I+1)/F⌉ = 1 + (waves−1)
}

// upperMedianWaitFactor prices the UPPER-median joiner of the N-uniform wait
// distribution (the "median joiner" reading, upper convention). Task-15
// evidence: it prices arm 2 at factor 3 and misses it.
func upperMedianWaitFactor(inFlight, freeSlots int) float64 {
	if inFlight <= freeSlots {
		return 1
	}
	competitors := inFlight + 1
	waits := make([]int, competitors)
	for p := 1; p <= competitors; p++ {
		waits[p-1] = (p+freeSlots-1)/freeSlots - 1
	}
	slices.Sort(waits)
	return 1 + float64(waits[competitors/2])
}

// absF is |x| for the fraction assertions below.
func absF(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

// TestPredictedSeconds_Drive4ReplaySurfaceReadsBackTheGradedFit pins the
// fixture's fidelity to drive-4's fitted surfaces: the bucket counts fold to
// the recorded shape, the fit clears its gates, and the contention slopes
// reproduce the reported values. The load-bearing check is the priced
// execution (asserted per arm below); the slopes are the surface's public
// diagnostic and must not drift from what drive-4 recorded.
func TestPredictedSeconds_Drive4ReplaySurfaceReadsBackTheGradedFit(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	for _, test := range []struct {
		spec       drive4Surface
		counts     [5]int
		contention float64
		soloTPS    float64
	}{
		{drive4Llama, [5]int{26, 16, 0, 18, 0}, 0.1611, 266.8},
		{drive4Ollama, [5]int{24, 30, 0, 24, 12}, 0.0634, 295.9},
		{drive4VLLM, [5]int{24, 18, 0, 14, 8}, 0.2429, 123.8},
	} {
		t.Run(test.spec.engine, func(t *testing.T) {
			m := NewManager(NewCodec(nopRW{}), time.Second)
			storeDrive4Surface(t, m, test.spec, base)

			estimate, ok := m.observationEstimates(test.spec.engine, test.spec.model, base)[test.spec.host]
			require.True(t, ok, "the replay surface reads back")
			require.True(t, estimate.usable, "drive-4's sample counts clear the P-B1 anchor")
			assert.True(t, estimate.fitted, "drive-4's surfaces clear the P-B2 gates — the execution the estimator owns is the fitted curve")
			assert.Equal(t, test.counts, estimate.bucketCounts, "the bucket counts fold to drive-4's recorded shape")
			assert.InDelta(t, test.contention, estimate.contention, 5e-4, "the fit slope reproduces drive-4's diagnostic")

			// The solo anchor: llama and vLLM reproduce drive-4's graded solo
			// within rounding. Ollama's lands at 307.3 against the graded
			// 295.9 — disclosed: the priced execution is anchor-independent
			// once the multipliers are fixed, and 307.3 sits inside drive-4's
			// observed ollama solo drift (295.9–317.2 across passes).
			if test.spec.engine != "ollama" {
				assert.InDelta(t, test.soloTPS, estimate.soloRate, 0.5, "the solo anchor reproduces drive-4")
			} else {
				assert.InDelta(t, 307.32, estimate.soloRate, 0.5, "ollama's anchor lands inside the disclosed drift band")
			}
		})
	}
}

// TestPredictedSeconds_Drive4ReplayExecutionsReproduceDispatchTimePrices is
// the replay fixture's execution-fidelity pin, kept under R2A-26: the
// no-wait price is drive-4's dispatch-time execution (the anchor-independent
// identity exec = (ttfb + deepest decode) / 1000). This is what ties the
// replay surface to the drive's record — and under R2A-26 it is the pin that
// matters most: the execution is the quantity the estimator now owns
// outright. The mean-error-vs-client-wall gates that shared this fixture
// retired with the wait term (they graded a retired statistic — the header's
// justification and the drive-6 record pointer).
func TestPredictedSeconds_Drive4ReplayExecutionsReproduceDispatchTimePrices(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	for _, test := range []struct {
		spec     drive4Surface
		inFlight int
		wantExec float64
	}{
		{drive4Ollama, 3, 1.050},
		{drive4Ollama, 7, 1.060}, // 6.360 replayed vs the reported 6.363 flat price
		{drive4Llama, 7, 1.443},  // 5.772 replayed vs the reported 5.771 wave-1 price
		{drive4VLLM, 7, 3.880},
	} {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		storeDrive4Surface(t, m, test.spec, base)
		exec := execOnlySeconds(t, m, test.spec, test.inFlight, base)
		assert.InDelta(t, test.wantExec, exec, 1e-9, "%s c%d execution is drive-4's", test.spec.engine, test.inFlight+1)
	}
}

// TestPredictedSeconds_ExpectedJoinerShapeMissesTheTwoC8Arms is the
// STOP-AND-REPORT evidence of task 15, restored under R2A-26 as the
// permanent record: the honestly derived expected-joiner shape (the
// test-local expectedJoinerWaitFactor above — uniform position over the
// N = I+1 competitors, argued against the drive-4 wave evidence in the
// task-15 report) prices the expected joiner, and still misses arms 2 and 4
// of the acceptance fixture. The misses are structural, not arithmetic: the
// ±25% p50 bar grades whichever row lands fifth-largest, and that row's
// wave position is state the wire never carries.
//
// Arm results under the honest shape:
//
//	ollama c4  −22.61%  PASS (the p50 row waited ~1τ; the expected joiner waits 0.5τ)
//	ollama c8  +27.40%  MISS (the p50 row waited 1τ; the expected joiner waits 1.5τ)
//	llama  c4  −0.74%   PASS (k=0 — byte-identical to the old price)
//	llama  c8  +49.51%  MISS (the p50 row waited 0; the expected joiner waits 0.5τ)
//	vLLM           never fires (32 slots)
func TestPredictedSeconds_ExpectedJoinerShapeMissesTheTwoC8Arms(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)

	assert.InDelta(t, 1.5, expectedJoinerWaitFactor(3, 2), 1e-12, "N=4, F=2: waits {0,0,1,1}τ, mean 0.5τ")
	assert.InDelta(t, 2.5, expectedJoinerWaitFactor(7, 2), 1e-12, "N=8, F=2: waits {0,0,1,1,2,2,3,3}τ, mean 1.5τ")
	assert.InDelta(t, 1.5, expectedJoinerWaitFactor(7, 4), 1e-12, "N=8, F=4: waits {0,0,0,0,1,1,1,1}τ, mean 0.5τ")

	t.Run("ollama c4 passes at −22.61%", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		storeDrive4Surface(t, m, drive4Ollama, base)
		exec := execOnlySeconds(t, m, drive4Ollama, 3, base)
		prices := make([]float64, len(drive4OllamaC4Walls))
		for i := range prices {
			prices[i] = exec * expectedJoinerWaitFactor(3, 2)
		}
		p50 := p50Error(prices, drive4OllamaC4Walls)
		assert.InDelta(t, -0.2261, p50, 5e-4, "the honest price undershoots the waited p50 row")
		assert.LessOrEqual(t, absF(p50), drive4ArmBar, "arm 1 stays inside the bar")
	})

	t.Run("ollama c8 misses at +27.40%", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		storeDrive4Surface(t, m, drive4Ollama, base)
		exec := execOnlySeconds(t, m, drive4Ollama, 7, base)
		prices := make([]float64, len(drive4OllamaC8Walls))
		for i := range prices {
			prices[i] = exec * expectedJoinerWaitFactor(7, 2)
		}
		p50 := p50Error(prices, drive4OllamaC8Walls)
		assert.InDelta(t, 0.2740, p50, 5e-4, "the honest price overshoots the 1τ-waited p50 row")
		assert.Greater(t, absF(p50), drive4ArmBar, "arm 2 misses — this miss is the STOP evidence, pinned")
	})

	t.Run("llama c4 stays byte-identical", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		storeDrive4Surface(t, m, drive4Llama, base)
		exec := execOnlySeconds(t, m, drive4Llama, 3, base)
		oldPrices := priceRows(t, m, drive4Llama, 3, base)
		for i := range oldPrices {
			// I=3 within F=4: the honest factor is exactly 1, so every k=0
			// row's price is bit-identical to the old model's — the arm the
			// evidence requires to stay byte-identical. Under R2A-26 the
			// production price IS the execution alone, which the k=0 arm
			// never moved away from.
			assert.Equal(t, oldPrices[i], exec*expectedJoinerWaitFactor(3, 4), "row %d: the honest price equals the old price exactly", i)
		}
		honest := make([]float64, len(drive4LlamaC4Walls))
		for i := range honest {
			honest[i] = exec * expectedJoinerWaitFactor(3, 4)
		}
		assert.InDelta(t, drive4LlamaC4P50/100, p50Error(honest, drive4LlamaC4Walls), 5e-4, "the k=0 arm's grade is unchanged")
	})

	t.Run("llama c8 misses at +49.51%", func(t *testing.T) {
		m := NewManager(NewCodec(nopRW{}), time.Second)
		storeDrive4Surface(t, m, drive4Llama, base)
		exec := execOnlySeconds(t, m, drive4Llama, 7, base)
		prices := make([]float64, len(drive4LlamaC8Walls))
		for i := range prices {
			prices[i] = exec * expectedJoinerWaitFactor(7, 4)
		}
		p50 := p50Error(prices, drive4LlamaC8Walls)
		assert.InDelta(t, 0.4951, p50, 5e-4, "the honest price overshoots the zero-waited p50 row")
		assert.Greater(t, absF(p50), drive4ArmBar, "arm 4 misses — this miss is the STOP evidence, pinned")
	})

	t.Run("vllm never fires", func(t *testing.T) {
		assert.Equal(t, 1.0, expectedJoinerWaitFactor(3, 32), "I=3 within 32 slots: no wait")
		assert.Equal(t, 1.0, expectedJoinerWaitFactor(7, 32), "I=7 within 32 slots: no wait")
	})
}

// TestPredictedSeconds_NoFifoWaveShapeCoversAllFiveReplayArms is the
// infeasibility geometry behind the STOP, restored under R2A-26 as the
// permanent record: the three arms' factor windows derived from drive-4's
// own oracle, and the wave-count contradiction that no honest FIFO-derived
// shape can escape.
//
// Arm 1 (ollama c4, I=3 F=2) and arm 4 (llama c8, I=7 F=4) sit at the SAME
// wave count W = ⌈(I+1)/F⌉ = 2, with half the competitors waiting 1τ —
// drive 4 measured both. Yet arm 1's oracle demands a factor ≥ 1.4538 (its
// p50 row waited ~1τ) while arm 4's oracle demands ≤ 1.2542 (its p50 row
// waited ZERO). Any wait model that is a function of the wave count alone
// prices both states identically and cannot satisfy both arms. The
// alternatives are no escape: the queue-relative median fails arm 1, the
// last-position and upper-median readings fail arms 2 and 4 worse than the
// honest mean.
func TestPredictedSeconds_NoFifoWaveShapeCoversAllFiveReplayArms(t *testing.T) {
	base := time.Unix(1_700_000_000, 0)
	m := NewManager(NewCodec(nopRW{}), time.Second)
	storeDrive4Surface(t, m, drive4Ollama, base)
	storeDrive4Surface(t, m, drive4Llama, base)

	execOllamaC4 := execOnlySeconds(t, m, drive4Ollama, 3, base)
	execOllamaC8 := execOnlySeconds(t, m, drive4Ollama, 7, base)
	execLlamaC8 := execOnlySeconds(t, m, drive4Llama, 7, base)

	// The arms' factor windows: |exec·f/wall − 1| ≤ 25% on each arm's p50
	// row, intersected with the ruled envelope [1, 1+k].
	ollamaC4P50Wall := 2.035278 // the +3.18% row at the 2.100 price
	llamaC8P50Wall := 1.447778  // the longest wave-1 wall (the +298.68% row)
	arm1Lo := 0.75 * ollamaC4P50Wall / execOllamaC4
	arm1HiRaw := 1.25 * ollamaC4P50Wall / execOllamaC4
	arm1Hi := min(arm1HiRaw, 2.0) // the 1+k=2 ceiling pin binds (raw 2.4230)
	arm2Lo := 0.75 * 2.080 / execOllamaC8
	arm2Hi := min(1.25*2.080/execOllamaC8, 6.0)
	arm4LoRaw := 0.75 * llamaC8P50Wall / execLlamaC8
	arm4Lo := max(arm4LoRaw, 1.0) // the floor pin binds (raw 0.7517)
	arm4Hi := min(1.25*llamaC8P50Wall/execLlamaC8, 4.0)

	assert.InDelta(t, 1.4538, arm1Lo, 5e-4, "arm 1 demands a factor at least this large")
	assert.InDelta(t, 2.0, arm1Hi, 1e-12, "arm 1's window tops out at the 1+k=2 ceiling pin")
	assert.InDelta(t, 1.4717, arm2Lo, 5e-4, "arm 2's window floor")
	assert.InDelta(t, 2.4528, arm2Hi, 5e-4, "arm 2's window ceiling")
	assert.InDelta(t, 1.0, arm4Lo, 1e-12, "arm 4's window bottoms out at the floor pin")
	assert.InDelta(t, 1.2542, arm4Hi, 5e-4, "arm 4 demands a factor at most this large")
	assert.Greater(t, arm1Lo, arm4Hi, "the windows contradict at equal wave count — no g(W) exists")

	// Both overflow arms sit at W = 2 waves.
	wavesArm1 := (3 + 1 + 2 - 1) / 2 // ⌈(I+1)/F⌉
	wavesArm4 := (7 + 1 + 4 - 1) / 4
	assert.Equal(t, 2, wavesArm1, "ollama c4: N=4 through F=2 — two waves")
	assert.Equal(t, wavesArm1, wavesArm4, "llama c8: N=8 through F=4 — the same two waves")

	// Every honest FIFO-derived reading fails at least one arm.
	assert.Less(t, queuedJoinerWaitFactor(3, 2), arm1Lo, "queue-relative median prices arm 1 at factor 1 — misses it")
	assert.Greater(t, lastPositionWaitFactor(7, 2), arm2Hi, "last-position prices arm 2 at factor 4 — misses it")
	assert.Greater(t, lastPositionWaitFactor(7, 4), arm4Hi, "last-position prices arm 4 at factor 2 — misses it")
	assert.Greater(t, upperMedianWaitFactor(7, 2), arm2Hi, "upper-median prices arm 2 at factor 3 — misses it")
	assert.Greater(t, expectedJoinerWaitFactor(7, 2), arm2Hi, "the honest mean prices arm 2 at 2.5 vs the 2.4528 ceiling")
	assert.Greater(t, expectedJoinerWaitFactor(7, 4), arm4Hi, "the honest mean prices arm 4 at 1.5 vs the 1.2542 ceiling")

	// The envelope and the arms agree that no shape exists inside the ruled
	// bounds: arm 1's floor exceeds arm 4's ceiling by the full gap.
	assert.InDelta(t, arm1Lo-arm4Hi, 0.1996, 5e-4, "the contradiction gap, in factor units")
}
