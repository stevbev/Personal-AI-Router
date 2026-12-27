#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * SPIKE — THROWAWAY. Not product tooling; run once for the stage-3
 * block-2A Task 1 record, then leave it as provenance for the verdicts.
 *
 * spike-connection-close — does an engine keep generating after the
 * client hangs up mid-generation?
 *
 *   node scripts/spike-connection-close.mjs [engine ...]   (default: all four)
 *
 * For each engine facade (llamacpp 8080, lmstudio 1234, ollama 11436,
 * vllm 8000 on the hub Mac):
 *
 *   1. Preflight GET /v1/models (plus the engine's own state surface).
 *      Only engines whose rows report a LOADED model are fired at; waking
 *      a cold model to satisfy the spike is forbidden, so unloaded rows
 *      are recorded UNKNOWN without any generation request.
 *   2. Fire one non-streaming long generation (count-to-2000 prompt,
 *      max_tokens 1024) through the facade, using the engine's native
 *      dialect where it has one (ollama /api/chat).
 *   3. Abort the client connection at ~40% elapsed: on the token counters
 *      (vLLM, llama.cpp) that is the moment the decode counter passes 40%
 *      of 1024; wall-timed engines (ollama — no counters exposed through
 *      the facade) abort at 40% of a duration calibrated from a small
 *      preceding generation.
 *   4. Watch the engine's own progress surface for 120 s: vLLM and
 *      llama.cpp token counters / running-request gauges; ollama has
 *      none through the facade, so record /api/ps plus the wall time of
 *      tiny 1-token probe requests (serialization behind a still-running
 *      generation is positive evidence the engine kept going; a fast
 *      probe is not proof of a stop when engine parallelism is unknown).
 *
 * Output: one NDJSON event per line on stdout (preflight, fire, abort,
 * observation series, per-engine verdict) plus a final SUMMARY line.
 * Everything printed is operational metadata: counts, timings, verdicts
 * — no prompt, no response content. Redirect stdout to capture evidence.
 */

const OBSERVE_MS = 120_000;
const MAX_TOKENS = 1024;
const ABORT_FRACTION = 0.4;
const COUNT_PROMPT =
  "Count from 1 to 2000, writing exactly one number per line. " +
  "Do not stop early, do not summarize, do not write code. Continue the sequence:\n" +
  Array.from({ length: 80 }, (_, i) => i + 1).join("\n") +
  "\n";

const log = (obj) => console.log(JSON.stringify({ ts: new Date().toISOString(), ...obj }));
const note = (msg, obj) => console.error(`[spike] ${msg} ${obj ? JSON.stringify(obj) : ""}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchJson(url, { method = "GET", body, timeoutMs = 8_000 } = {}) {
  const t0 = Date.now();
  const res = await fetch(url, {
    method,
    headers: body ? { "content-type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(timeoutMs),
  });
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {
    /* non-JSON surfaces (errors, text) are recorded raw below */
  }
  return { status: res.status, json, text: text.slice(0, 400), ms: Date.now() - t0 };
}

async function scrapeMetrics(url, timeoutMs = 5_000) {
  const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
  return res.text();
}

// First Prometheus line whose name+labels start with `prefix`, as a number.
function counterValue(text, prefix) {
  for (const line of text.split("\n")) {
    if (line.startsWith("#") || !line.startsWith(prefix)) continue;
    const v = Number(line.slice(line.lastIndexOf(" ") + 1));
    if (Number.isFinite(v)) return v;
  }
  return null;
}

function median(values) {
  const xs = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (xs.length === 0) return null;
  const mid = Math.floor(xs.length / 2);
  return xs.length % 2 ? xs[mid] : (xs[mid - 1] + xs[mid]) / 2;
}

// One abortable generation. Returns {outcome: HTTP status | "aborted" |
// "error", wallMs, ...}. `planAbort(controller, wall)` schedules the close.
async function fireGeneration(url, body, planAbort, timeoutMs = 300_000) {
  const ac = new AbortController();
  let abortedAtMs = null;
  const t0 = Date.now();
  const wall = () => Date.now() - t0;
  const realAbort = ac.abort.bind(ac);
  ac.abort = (reason) => {
    abortedAtMs = wall();
    realAbort(reason);
  };
  planAbort(ac, wall);
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      // Our abort, or a hard watchdog so a wedged engine surfaces as an
      // error row instead of hanging the spike.
      signal: AbortSignal.any([ac.signal, AbortSignal.timeout(timeoutMs)]),
    });
    const text = await res.text(); // non-streaming: consume the whole body
    // Only counts derived from the body are reported; the body itself is
    // never emitted (no response content in the evidence, by construction).
    const m = /"eval_count"\s*:\s*(\d+)/.exec(text);
    return {
      outcome: res.status,
      wallMs: wall(),
      responseBytes: text.length,
      responseEvalCount: m ? Number(m[1]) : null,
      abortedAtMs,
    };
  } catch (err) {
    if (abortedAtMs !== null) return { outcome: "aborted", wallMs: wall(), abortedAtMs };
    return { outcome: "error", wallMs: wall(), error: String(err && err.message ? err.message : err) };
  }
}

// ------------- counter-metric engines (vLLM, llama.cpp) -------------------

const COUNTER_ENGINES = {
  vllm: {
    base: "http://127.0.0.1:8000",
    model: "kjarni-ai/Qwen2.5-0.5B-Instruct",
    metricsUrl: "/metrics",
    genPrefix: 'vllm:generation_tokens_total{engine="0",model_name="kjarni-ai/Qwen2.5-0.5B-Instruct"}',
    runPrefix: 'vllm:num_requests_running{engine="0",model_name="kjarni-ai/Qwen2.5-0.5B-Instruct"}',
    runningName: "num_requests_running",
  },
  llamacpp: {
    base: "http://127.0.0.1:8080",
    model: "mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M",
    metricsUrl: "/metrics?model=" + encodeURIComponent("mradermacher/Qwen2.5-0.5B-GGUF:Q4_K_M"),
    genPrefix: "llamacpp:tokens_predicted_total",
    runPrefix: "llamacpp:requests_processing",
    runningName: "requests_processing",
  },
};

async function runCounterEngine(name) {
  const cfg = COUNTER_ENGINES[name];
  const { base, model } = cfg;
  const scrape = async () => {
    try {
      const text = await scrapeMetrics(base + cfg.metricsUrl);
      return { gen: counterValue(text, cfg.genPrefix), running: counterValue(text, cfg.runPrefix) };
    } catch (err) {
      return { gen: null, running: null, error: String(err && err.message) };
    }
  };

  const models = await fetchJson(base + "/v1/models");
  const row = (models.json?.data ?? []).find((m) => m.id === model) ?? null;
  // vLLM lists only served models; llama.cpp states load state per row.
  const status = name === "llamacpp" ? row?.status?.value ?? "absent" : row ? "loaded" : "absent";
  log({ engine: name, kind: "preflight", modelStatus: status, models: models.text });
  if (status !== "loaded") {
    return { engine: name, model, verdict: "UNKNOWN", reasons: [`/v1/models row status="${status}" at preflight; hub safety rules allow firing only at loaded rows — a cold load must not be provoked`], series: [] };
  }

  const series = [];
  let attempt = await counterAttempt(name, base, model, scrape, null);
  if (attempt.outcome === 200) {
    log({ engine: name, kind: "retry", reason: "completed before the abort point", wallMs: attempt.wallMs });
    attempt = await counterAttempt(name, base, model, scrape, 0.4 * attempt.wallMs);
  }

  if (attempt.outcome !== "aborted") {
    return { engine: name, model, verdict: "UNKNOWN", reasons: [`generation ${attempt.outcome}, not aborted (error: ${attempt.error ?? "none"}; response ${attempt.responseBytes ?? "?"} bytes)`], series };
  }

  // Post-abort observation on the engine's own counters.
  const tAbort = attempt.abortedAtMs;
  const atAbort = await scrape();
  await sleep(600);
  const justAfter = await scrape();
  log({ engine: name, kind: "abort", abortedAtMs: tAbort, genAtAbort: atAbort.gen, runningAtAbort: atAbort.running, genJustAfterAbort: justAfter.gen, runningJustAfterAbort: justAfter.running });
  const observed0 = atAbort.gen;
  const expectedRemaining = MAX_TOKENS - (atAbort.gen - attempt.genBaseline);
  const t0 = Date.now();
  while (Date.now() - t0 < OBSERVE_MS) {
    await sleep(2_000);
    const m = await scrape();
    const row2 = { tSinceAbortMs: Date.now() - t0, genTotal: m.gen, running: m.running };
    series.push(row2);
    log({ engine: name, kind: "observe", ...row2 });
  }
  const finalGen = series.at(-1).genTotal;
  const growthPostAbort = finalGen === null || observed0 === null ? null : finalGen - observed0;
  const runningAt = (ms) => series.find((r) => r.tSinceAbortMs >= ms)?.running ?? null;
  const running4s = runningAt(4_000);
  const clearedBy4s = running4s === null || running4s === 0;

  let verdict, reasons;
  if (growthPostAbort === null) {
    verdict = "UNKNOWN";
    reasons = ["metrics scrape failed after abort"];
  } else if (growthPostAbort >= Math.max(100, 0.25 * expectedRemaining)) {
    verdict = "keeps-generating";
    reasons = [`decode counter grew ${growthPostAbort} tokens after close (expected remaining ≈${Math.round(expectedRemaining)})`];
  } else if (growthPostAbort <= 50 && clearedBy4s) {
    verdict = "stops-on-close";
    reasons = [`post-close growth ${growthPostAbort} tokens (≈in-flight rounding only); ${cfg.runningName} back to 0 within 4 s${running4s === null ? " (gauge unavailable — threshold rests on the token counter alone)" : ""}`];
  } else {
    verdict = "UNKNOWN";
    reasons = [`post-close growth ${growthPostAbort} tokens, running=${running4s} at +4 s — between the stops and keeps thresholds`];
  }
  return { engine: name, model, verdict, reasons, expectedRemainingTokens: Math.round(expectedRemaining), growthPostAbort, series };
}

async function counterAttempt(name, base, model, scrape, fixedAbortMs) {
  const before = await scrape();
  const targetTokens = fixedAbortMs === null ? MAX_TOKENS * ABORT_FRACTION : null;
  let decided = null;
  const attempt = await fireGeneration(
    base + "/v1/chat/completions",
    { model, messages: [{ role: "user", content: COUNT_PROMPT }], max_tokens: MAX_TOKENS, temperature: 0, stream: false },
    (ac, wall) => {
      if (fixedAbortMs !== null) {
        const timer = setTimeout(() => {
          decided = { how: "wall-timed retry", abortMs: fixedAbortMs };
          ac.abort();
        }, fixedAbortMs);
        timer.unref?.();
        return;
      }
      const poll = setInterval(async () => {
        const m = await scrape();
        if (m.gen === null || before.gen === null) return;
        const decoded = m.gen - before.gen;
        if (decoded >= targetTokens) {
          clearInterval(poll);
          decided = { how: "counter threshold", decodeTokensSeen: decoded, runningAtDecision: m.running, abortMs: wall() };
          ac.abort();
        }
      }, 300);
      poll.unref?.();
      setTimeout(() => clearInterval(poll), 120_000).unref?.();
    },
  );
  log({ engine: name, kind: "attempt", outcome: attempt.outcome, wallMs: attempt.wallMs, abortedAtMs: attempt.abortedAtMs, decision: decided, error: attempt.error, responseBytes: attempt.responseBytes });
  attempt.genBaseline = before.gen;
  return attempt;
}

// --------------------------------------------------------------- ollama ----

async function ollamaProbe(base, model) {
  const t0 = Date.now();
  try {
    const r = await fetchJson(
      base + "/api/chat",
      { method: "POST", body: { model, messages: [{ role: "user", content: "Say OK." }], stream: false, options: { num_predict: 1 } }, timeoutMs: 30_000 },
    );
    return { ms: Date.now() - t0, status: r.status };
  } catch (err) {
    // A probe that timed out while queued behind a running generation is
    // censored-positive evidence, not a missing sample: keep the elapsed.
    const timedOut = String(err?.name) === "TimeoutError";
    return { ms: Date.now() - t0, error: String(err && err.message ? err.message : err), timedOut };
  }
}

async function runOllama() {
  const name = "ollama";
  const base = "http://127.0.0.1:11436";
  const model = "qwen2.5-coder:0.5b";

  const models = await fetchJson(base + "/v1/models");
  const listed = (models.json?.data ?? []).some((m) => m.id === model);
  const ps0 = await fetchJson(base + "/api/ps").catch((e) => ({ text: String(e) }));
  log({ engine: name, kind: "preflight", models: models.text, listed, apiPs: ps0.text });
  if (!listed) return { engine: name, verdict: "UNKNOWN", reasons: ["model absent from /v1/models"], series: [] };

  // Calibrate decode rate with a small real generation (also loads the model).
  let calib;
  try {
    calib = await fetchJson(
      base + "/api/chat",
      { method: "POST", body: { model, messages: [{ role: "user", content: COUNT_PROMPT }], stream: false, options: { num_predict: 64, temperature: 0 } }, timeoutMs: 120_000 },
    );
  } catch (err) {
    return { engine: name, verdict: "UNKNOWN", reasons: [`calibration request failed: ${err && err.message}`], series: [] };
  }
  const evalCount = calib.json?.eval_count ?? null;
  const evalRate = calib.json?.eval_count && calib.json?.eval_duration ? calib.json.eval_count / (calib.json.eval_duration / 1e9) : null;
  log({ engine: name, kind: "calibration", status: calib.status, wallMs: calib.ms, evalCount, rateTps: evalRate === null ? null : Number(evalRate.toFixed(1)) });
  if (!calib.json || evalRate === null) {
    return { engine: name, verdict: "UNKNOWN", reasons: [`calibration failed (status ${calib.status} after ${calib.ms} ms; body not recorded)`], series: [] };
  }

  const baseProbe1 = await ollamaProbe(base, model);
  const baseProbe2 = await ollamaProbe(base, model);
  const pBase = median([baseProbe1.ms, baseProbe2.ms]);
  log({ engine: name, kind: "probeBaseline", ms: [baseProbe1.ms, baseProbe2.ms], medianMs: pBase });

  const estTotalMs = calib.ms + ((MAX_TOKENS - evalCount) * 1000) / evalRate;
  let attempt = await ollamaAttempt(name, base, model, estTotalMs * ABORT_FRACTION, null);
  if (attempt.outcome === 200 && (attempt.responseEvalCount ?? 0) >= 900) {
    // eval_count near the cap proves the natural generation was long, so
    // 0.4 × the observed wall time is mid-generation for the retry.
    log({ engine: name, kind: "retry", reason: "completed before the abort point", wallMs: attempt.wallMs, responseEvalCount: attempt.responseEvalCount });
    attempt = await ollamaAttempt(name, base, model, null, 0.4 * attempt.wallMs);
  }
  if (attempt.outcome !== "aborted") {
    return { engine: name, verdict: "UNKNOWN", reasons: [`generation ${attempt.outcome}, not aborted (${attempt.error ?? ""})`], series: [] };
  }

  const estRemainingMs = Math.max(0, estTotalMs - attempt.abortedAtMs);
  const windowMs = Math.min(OBSERVE_MS, estRemainingMs + 15_000);
  const series = [];
  const t0 = Date.now();
  let elapsed = 0;
  for (;;) {
    const ps = await fetchJson(base + "/api/ps").catch((e) => ({ text: String(e) }));
    const probe = await ollamaProbe(base, model);
    elapsed = Date.now() - t0;
    const row = {
      tSinceAbortMs: elapsed,
      probeMs: probe.ms,
      probeTimedOut: probe.timedOut ?? false,
      probeError: probe.timedOut ? null : probe.error ?? null,
      psLoadedModels: ps.json?.models?.length ?? null,
    };
    series.push(row);
    log({ engine: name, kind: "observe", ...row, apiPs: ps.text });
    if (elapsed >= OBSERVE_MS) break;
    await sleep(2_000);
  }

  const usable = series.filter((r) => !r.probeError); // timed-out probes stay in as censored positives
  const inWindow = usable.filter((r) => r.tSinceAbortMs <= windowMs);
  const afterWindow = usable.filter((r) => r.tSinceAbortMs > windowMs);
  const medIn = median(inWindow.map((r) => r.probeMs));
  const medAfter = median(afterWindow.map((r) => r.probeMs));
  const timedOutIn = inWindow.filter((r) => r.probeTimedOut).length;
  log({ engine: name, kind: "probeSummary", estRemainingMs: Math.round(estRemainingMs), windowMs, medInMs: medIn, medAfterMs: medAfter, timedOutInWindow: timedOutIn, droppedErrors: series.length - usable.length });

  let verdict, reasons;
  if (medIn !== null && medIn > Math.max(1_000, 3 * pBase) && (medAfter === null || medAfter < 1.5 * pBase)) {
    verdict = "keeps-generating";
    reasons = [
      `1-token probes serialized behind the aborted job for ≈${Math.round(windowMs / 1000)} s (median ${Math.round(medIn)} ms vs ${Math.round(pBase)} ms baseline, ${timedOutIn} timed out)${medAfter === null ? " — still serialized at end of observation" : ", then returned to baseline"} — inference only: no token counter is exposed through the facade`,
    ];
  } else if (medIn !== null && medIn <= 1.5 * pBase) {
    verdict = "UNKNOWN";
    reasons = [`post-close probes stayed fast (median ${Math.round(medIn)} ms vs ${Math.round(pBase)} ms baseline) but ollama exposes no token counter and engine parallelism is unknown — a fast probe cannot distinguish stop from overlap`];
  } else {
    verdict = "UNKNOWN";
    reasons = [`probe medians in/after window ${medIn}/${medAfter} ms vs baseline ${Math.round(pBase)} ms — pattern matches neither rule`];
  }
  return { engine: name, model, verdict, reasons, estTotalMs: Math.round(estTotalMs), estRemainingMs: Math.round(estRemainingMs), rateTps: Number(evalRate.toFixed(1)), series };
}

async function ollamaAttempt(name, base, model, estAbortMs, fixedAbortMs) {
  const abortMs = fixedAbortMs ?? estAbortMs;
  const attempt = await fireGeneration(
    base + "/api/chat",
    { model, messages: [{ role: "user", content: COUNT_PROMPT }], stream: false, options: { num_predict: MAX_TOKENS, temperature: 0 } },
    (ac) => setTimeout(() => ac.abort(), abortMs).unref?.(),
  );
  log({ engine: name, kind: "attempt", outcome: attempt.outcome, wallMs: attempt.wallMs, abortedAtMs: attempt.abortedAtMs, abortTargetMs: abortMs, responseEvalCount: attempt.responseEvalCount, responseBytes: attempt.responseBytes, error: attempt.error });
  return attempt;
}

// ------------------------------------------------- preflight-only engines ----

async function runLmStudio() {
  const name = "lmstudio";
  const model = "qwen2.5-coder-0.5b-instruct-mlx";
  const openai = await fetchJson("http://127.0.0.1:1234/v1/models");
  const native = await fetchJson("http://127.0.0.1:1234/api/v0/models").catch((e) => ({ text: String(e) }));
  const row = (native.json?.data ?? []).find((m) => m.id === model) ?? null;
  const state = row?.state ?? "absent";
  log({ engine: name, kind: "preflight", nativeState: state, models: openai.text, native: native.text?.slice(0, 400) });
  if (state !== "loaded") {
    return { engine: name, model, verdict: "UNKNOWN", reasons: [`native /api/v0/models reports state="${state}" at preflight; hub safety rules allow firing only at loaded rows, and LM Studio exposes no /metrics or progress surface through the facade even when loaded`], series: [] };
  }
  return { engine: name, model, verdict: "UNKNOWN", reasons: ["row loaded at preflight but no abort/observation path implemented for this engine in the throwaway run"], series: [] };
}

// ------------------------------------------------------------------ main ----

const RUNNERS = {
  llamacpp: () => runCounterEngine("llamacpp"),
  lmstudio: runLmStudio,
  ollama: runOllama,
  vllm: () => runCounterEngine("vllm"),
};

const wanted = process.argv.slice(2).filter((a) => RUNNERS[a]);
if (process.argv.slice(2).some((a) => !RUNNERS[a])) {
  console.error("usage: spike-connection-close.mjs [" + Object.keys(RUNNERS).join("|") + "] ...");
  process.exit(2);
}
const engines = wanted.length ? wanted : Object.keys(RUNNERS);

log({ kind: "start", node: process.version, engines, observeMs: OBSERVE_MS, maxTokens: MAX_TOKENS, abortFraction: ABORT_FRACTION });
const summaries = [];
for (const engine of engines) {
  note(`=== ${engine} ===`);
  try {
    summaries.push(await RUNNERS[engine]());
  } catch (err) {
    summaries.push({ engine, verdict: "UNKNOWN", reasons: [`runner crashed: ${err && err.stack ? String(err.stack).split("\n")[0] : err}`], series: [] });
  }
}
log({ kind: "SUMMARY", verdicts: Object.fromEntries(summaries.map((s) => [s.engine, s.verdict])), summaries });
