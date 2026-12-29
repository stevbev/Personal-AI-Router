<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Strata Instance Key for Manifest HTTP Actions — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When a Strata manifest HTTP action answers 401, resolve the instance key once and retry once with it, so the primary engine surface (e.g. `loaded_models` → `GET /v1/models`) states truth on GUI-keyed instances instead of falling back to the engine's state files.

**Architecture:** One engine-gated branch inside `dispatchAction` — the single build→Do→read stretch that already holds `engine`, `action`, and `port`. The keyless first attempt stays today's exact code path; the authenticated retry reuses the existing resolver (`strataKeyForPort`) and its test seam, and additionally refuses redirects so the bearer never travels. Everything else — every other engine, every other status, the state-file fallback — is untouched.

**Tech Stack:** Go (`services/nvpair-engine-manager`), stdlib `net/http`, testify.

**Spec:** `docs/superpowers/specs/2026-12-29-strata-action-key-design.md`

## Global Constraints

- The key is a credential: never logged, never embedded in an error string, sent only as a loopback `Authorization: Bearer` header, only to the engine whose config it came from.
- Existing action failure text `action %q: engine returned HTTP %d: %s` (which embeds the engine's own response body) stays byte-identical; the state-file fallback (fired by `models.go` on any `loaded_models` failure) must keep receiving exactly the error consumers see today.
- No behavior change for non-Strata engines or for keyless Strata instances: zero disk lookups, zero `Authorization` headers.
- The resolver is never cached across reads: at most one resolution per action call, triggered only by a 401 (same per-call semantics as the capacity reader).
- Every Go file changed gets `gofmt`; every file keeps its two-line SPDX header; commits use `git commit -s`.
- Test style per `.agents/skills/pair-test-style`: `Test<Subject>_<ExpectedBehavior>`, explicit expectations, comments explain intent.

## Review Focus

- **Body replay:** a params-in-body action retried after 401 must send the identical body again — the first attempt consumes the single-use `bytes.Reader`, and an empty second body is the kind of wrong that only bites in production. Expected: retry carries the same JSON. Pinned by `TestAction_StrataRetryCarriesTheRequestBodyAgain` (Task 1).
- **Bearer containment:** the action path follows redirects with the shared client today (unlike `fetchEngine`); an authenticated attempt that received a redirect must not follow it. Expected: the redirect surfaces as the action's own error and the redirect target is never requested. Pinned by `TestAction_StrataAuthenticatedReadNeverFollowsARedirect` (Task 1).
- **Zero-cost purity:** keyless Strata and every non-Strata engine that answers 401 must trigger zero resolver lookups and never receive an `Authorization` header. Pinned by `TestAction_PaysNothingForKeylessStrataAndOtherEngines` (Task 1).
- **Fallback contract:** a Strata 401 with no resolvable key, or with a key that still gets 401, must produce the exact today-error text so the state-file fallback keeps working untouched. Pinned by `TestAction_StrataRefusalWithNoKeyKeepsTheFallbackErrorText` and the still-401 case inside `TestAction_StrataAuthenticatesFromTheInstanceConfigAfterARefusal`'s sibling `TestAction_StrataRetryStillRefusedKeepsTheErrorShape` (Task 1).
- **No key traces:** the key appears in no action error string and no Debug record. Pinned by `TestAction_KeepsTheKeyOutOfActionErrorsAndLogs` (Task 1).

---

### Task 1: Authenticated retry in `dispatchAction` (`actions.go`)

**Files:**
- Modify: `services/nvpair-engine-manager/actions.go` (`dispatchAction` ~:97-180)
- Create: `services/nvpair-engine-manager/actions_strata_test.go`

**Interfaces:**
- Consumes: `func (e *Executor) strataKeyForPort(ctx context.Context, port int) (string, bool)` and seam field `strataKeyLookup func(port int) (string, bool)` (`enginestate_strata_key.go`, `executor.go`); test helpers `capacityTransportGuarded(t, keyFor func(path string) string, bodies map[string]string, hits map[string]int, auth map[string][]string) *http.Client` and `captureDebug` (both `enginestate_test.go`); `capturingExecutor(t, m *Manifest) (*Executor, *captured)` (`remediation_test.go:49`); `Action{HTTP: &ActionHTTP{Method: "GET", Path: "/v1/models"}}` (registry.go) with the running-engine idiom `st := ...; st.mu.Lock(); st.running = true; st.port = N; st.mu.Unlock()` (see `enginestate_test.go:214-216`).
- Produces: observable change only — Strata HTTP actions that 401 retry once with the resolved key. No new exported names; Task 2 needs no code from here beyond behavior.

- [ ] **Step 1: Write the failing tests** in `actions_strata_test.go` (SPDX header; a shared fixture that registers a `strata`-keyed manifest with one HTTP action `GET /v1/models` returning `{"data":[{"id":"qwen3.8-flash-next-unsloth-ud-iq4_xs-v31"}]}`, sets the state running with a fixed port, and returns the executor plus `hits`/`auth` maps):
  - `TestAction_StrataAuthenticatesFromTheInstanceConfigAfterARefusal`: `capacityTransportGuarded` gating `/v1/models`; seam returns the key; assert the action returns the body, `auth["/v1/models"] == ["", "Bearer <key>"]`, `hits["/v1/models"] == 2`, and the Debug line `strata action read with instance-config key` (via `captureDebug`).
  - `TestAction_StrataRefusalWithNoKeyKeepsTheFallbackErrorText`: seam returns `("", false)`; assert `err.Error() == fmt.Sprintf("action %q: engine returned HTTP 401: %s", action, strata401Body)` (exact today-string; `strata401Body` = the trimmed guarded-transport body) and `hits == 1`.
  - `TestAction_StrataRetryStillRefusedKeepsTheErrorShape`: gate on a key the seam doesn't know; assert one resolve, two attempts, and the error's status/body are the **retry's** answer, not the first attempt's.
  - `TestAction_StrataRetryCarriesTheRequestBodyAgain`: an action with params-in-body (`ParamsIn: ""` + non-nil params) on a small inline `healthProbeTransport` recording each attempt's body bytes; gate answers 401 keyless / 200 keyed; assert both recorded bodies equal the params JSON.
  - `TestAction_StrataAuthenticatedReadNeverFollowsARedirect`: inline transport answering keyless 401, keyed 302 with `Location: /elsewhere` (which would answer 200 if requested); assert the action fails with an `engine returned HTTP 302` error, `hits["/elsewhere"] == 0`, and `/v1/models` hit count 2.
  - `TestAction_PaysNothingForKeylessStrataAndOtherEngines`: guard with `keyFor` always `""` (open gate); seam counter; a second executor on an `ollama`-keyed manifest whose action answers 401; assert zero lookups for both and every recorded `Authorization` header empty.
  - `TestAction_KeepsTheKeyOutOfActionErrorsAndLogs`: correct key on success and stale key on failure paths; capture Debug + both errors; assert no record and no error string contains either key.
- [ ] **Step 2: Run to verify failure** — `go test -count=1 -run "TestAction_" ./` in the module dir; expect the authenticated-retry, body-replay, redirect, and no-key-error tests to FAIL against today's plain-401 behavior (the purity test may already pass; the others must fail).
- [ ] **Step 3: Implement.** In `dispatchAction`, after URL/body/`client` selection, extract the stretch (request build with `http.NewRequestWithContext`, identity-probe header, `client.Do`, `defer Close`, `io.ReadAll(io.LimitReader(..., 8*1024*1024))`) into a closure `attempt(bearer string) (status int, data []byte, err error)` that rebuilds the request **including a fresh `bytes.NewReader(params)` for the body on every call**. The keyless call stays the first thing that runs. If `err == nil && status == http.StatusUnauthorized && engine == "strata"`: resolve via `e.strataKeyForPort(ctx, port)`; on `!ok` or on retry failure return the existing `fmt.Errorf("action %q: engine returned HTTP %d: %s", ...)` from the attempt the spec says answers (first for no-key, retry for retry-refused); on retry success `slog.Debug("strata action read with instance-config key", "engine", engine, "action", action)` and continue with the retry's `data`. The retry request sets `Authorization: Bearer <key>` and uses `client := *client` with `CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }`; the keyless attempt keeps the shared client and its redirect behavior exactly as today. Both attempts share the existing `ctx` and its one `actionTimeout`.
- [ ] **Step 4: Run to verify green** — `gofmt -l .` empty, `go vet ./` clean, `go test -count=1 -run "TestAction_" ./` all pass.
- [ ] **Step 5: Full module suite** — `go test -count=1 ./...` (≈5 min) green.
- [ ] **Step 6: Commit** — `git add services/nvpair-engine-manager/actions.go services/nvpair-engine-manager/actions_strata_test.go && git commit -s -m "feat(engine-manager): authenticate Strata manifest HTTP actions after a refusal using the instance key"`

### Task 2: Spec paragraph + live acceptance on the GUI-keyed engine

**Files:**
- Modify: `services/nvpair-engine-manager/spec.md` (Strata key-policy paragraph added by the capacity-key work)

**Interfaces:**
- Consumes: Task 1 behavior; the live hub at `:9999` and its `stack/broker-err` (`2026-12-27-stevbev-omnibus-merges/stack`); live Strata instance on port 18500, currently **GUI-keyed**.
- Produces: final acceptance evidence for the whole change.

- [ ] **Step 1: Confirm the live precondition** — `curl -s 127.0.0.1:18500/health | grep api_key` shows `true`; `curl -s -o /dev/null -w "%{http_code}" 127.0.0.1:18500/v1/models` (keyless) shows 401. If the engine is keyless instead, stop and report — the acceptance scenario (a live GUI key) is not present.
- [ ] **Step 2: Widen the spec paragraph** — in spec.md's key-policy sentence, extend from capacity reads to "capacity reads and manifest HTTP actions", stating: 401-triggered, once per call, authenticated retries refuse redirects, the state-file fallback stays as the safety net, key never logged.
- [ ] **Step 3: Rebuild + restart the hub** — `cd desktop && npm run build:modular-binaries`, then `git checkout -- THIRD_PARTY_NOTICES.md desktop/src/ui/lib/kaizen-ui-foundations/` (known truncation bug), then `stop.sh`/`start.sh` from the stack dir.
- [ ] **Step 4: Verify the primary path now answers** — after two sweeps, `stack/broker-err` contains **zero** lines matching `engine:models action failed engine=strata action=loaded_models` (previously every sweep), the hub's `/v1/models` still lists the Strata model, and `grep`ing the run's broker-err/soak.log for the live `api_key` value yields 0 occurrences.
- [ ] **Step 5: Commit** — `git add services/nvpair-engine-manager/spec.md && git commit -s -m "docs(engine-manager): extend the Strata key policy to manifest HTTP actions"`

---

## Self-review notes

- Spec coverage: intent (Task 1), goals 1–3 (Task 1 tests), constraints (Global Constraints + Step 3), spec.md (Task 2), anti-goals (Review Focus 3/4/5). Non-goals: nothing in the plan touches other engines or the fallback code.
- Type consistency: `attempt(bearer string) (status int, data []byte, err error)`, `strataKeyForPort(ctx, port)`, seam `strataKeyLookup`, `capacityTransportGuarded` — all match shipped signatures.
- Review Focus: all five pinned in Task 1.
