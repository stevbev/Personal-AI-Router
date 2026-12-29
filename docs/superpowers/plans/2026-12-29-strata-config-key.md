<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Strata GUI-instance API key for capacity reads — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When an adopted Strata instance refuses a capacity read with 401, read its API key from the instance config file the Strata GUI itself maintains and authenticate the rest of that sweep's reads with it.

**Architecture:** All changes live in `services/nvpair-engine-manager`. A typed HTTP-status error makes 401 detectable; auth-carrying fetch/read helpers deliver the key; a focused key locator (serving process argv `--config` first, `~/.strata/data/native-instances` port-scan fallback) resolves it inside the sweep; `readStrataCapacity` retries once with it. Nothing persists across sweeps.

**Tech Stack:** Go 1.25+, testify, `gopsutil/v3/process` (already a module dependency), stdlib `os`/`encoding/json`.

**Spec:** `docs/superpowers/specs/2026-12-29-strata-config-key-design.md` (read it first; the plan argues from it)

## Global Constraints

- Never log, format, wrap, or return the key; logs carry metadata only (`engine`, `port`, key-source facts). Existing rule: no prompts, messages, bodies, PINs, or key material in logs.
- Loopback only: the key is sent only to `127.0.0.1:<the refusing engine's own port>`; `fetchEngine`'s redirect-refusal stays intact and applies to authenticated reads.
- No wire-type changes: `engineCapacitySample`, `modelCapacity`, `noderec.EngineCapacity`/`ModelEntry`, and both `/v1/capacity` documents keep their shapes. Provenance classes unchanged.
- Honest absence unchanged: unresolvable key, `"none"` sentinel, port-mismatched config, unreadable file, or a still-refused retry all land exactly today's error → all-unknown sample.
- Tests follow PAIR test style: `Test<Subject>_<ExpectedBehavior>` names, explicit fixtures, comments that explain intent.
- Every new/changed Go file: gofmt, two-line SPDX header. Commits: `git commit -s`. No new module dependencies.

## Review Focus

- **Key rotation while PAIR runs** (GUI "Load" writes a new config file with a new key): the very next sweep reads the current file — nothing may be cached across sweeps. Pinned by `TestReadStrataCapacity_ReReadsTheConfigKeyEverySweepAfterRotation` (Task 3).
- **The key leaks into nothing**: not the Debug logs, not error strings, not the published record. Pinned by `TestReadStrataCapacity_KeepsTheKeyOutOfLogsAndErrors` (Task 3).
- **401 with no resolvable key** (config deleted, `"none"`, unreadable, malformed) behaves exactly like today's refusal → honest unknown, not a hang or a second retry storm. Pinned by `TestReadStrataCapacity_KeepsHonestUnknownWhenNoKeyIsResolvable`.
- **Port reuse / wrong file**: a config whose `"port"` disagrees with the engine being read is never used — credentials never cross engines. Pinned by `TestStrataKeyFromConfigFile_RefusesAConfigThatDisagreesOnPort` and the argv `--port` guard test.
- **Keyless engines pay nothing**: a console/`"none"` instance that answers keyless never triggers a disk lookup and never receives an `Authorization` header. Pinned by `TestReadStrataCapacity_NeverLooksUpAKeyAnEngineDidNotRefuse`.

## File Structure

- Modify `services/nvpair-engine-manager/enginestate.go` — typed status error; `fetchEngineAuth`/`readEngineStateAuth`; `fetchEngine`/`readEngineState` become the no-key delegates.
- Modify `services/nvpair-engine-manager/enginestate_test.go` — extended transport helper capturing request headers.
- Create `services/nvpair-engine-manager/enginestate_strata_key.go` — key resolution (pure config-file reader, argv parser, port-scan fallback, `Executor` method + seam).
- Create `services/nvpair-engine-manager/enginestate_strata_key_test.go`.
- Modify `services/nvpair-engine-manager/enginestate_strata.go` — refusal-triggered retry in `readStrataCapacity`.
- Modify `services/nvpair-engine-manager/enginestate_strata_test.go` — the refusal-path tests.

---

### Task 1: Typed 401 and auth-carrying fetch (`enginestate.go`)

**Files:**
- Modify: `services/nvpair-engine-manager/enginestate.go` (`fetchEngine` ~:109-127, `readEngineState` ~:130-136)
- Modify: `services/nvpair-engine-manager/enginestate_test.go` (transport helpers ~:147-180)

**Interfaces:**
- Consumes: existing `capacityTransport(t, routes map[string]capacityRoute, hits map[string]int) *http.Client` and `refused(status, body) capacityRoute`.
- Produces: `type engineHTTPStatusError struct{ path string; code int }` with `func (e *engineHTTPStatusError) Error() string` returning exactly the current `GET %s: HTTP %d` text, so existing error strings do not change; `func (e *Executor) fetchEngineAuth(ctx context.Context, port int, path string, bearer string) ([]byte, error)`; `func (e *Executor) readEngineStateAuth(ctx context.Context, port int, path string, bearer string, out any) error`; test helpers `capacityTransportAuth(t *testing.T, routes map[string]capacityRoute, hits map[string]int, auth map[string][]string) *http.Client` recording `req.Header.Get("Authorization")` per path in `auth` (empty string recorded when absent), and `capacityTransportGuarded(t *testing.T, keyFor func(path string) string, bodies map[string]string, hits map[string]int, auth map[string][]string) *http.Client` simulating a key-gated engine: for a path whose `keyFor(path)` is non-empty, answer 401 (the observed Strata body) unless the request carries `Authorization: Bearer <keyFor(path)>`, then 200 with `bodies[path]`; empty `keyFor` means the path is open. Paths serve the same way on every request — tests never depend on ordering.

- [ ] **Step 1: Write the failing tests** in `enginestate_test.go`:
  - `TestFetchEngine_ReportsUnauthorizedAsADetectableStatus`: route `"/slots": refused(http.StatusUnauthorized, ...)`; `_, err := e.fetchEngine(ctx, 8123, "/slots")`; `var st *engineHTTPStatusError; require.ErrorAs(t, err, &st)`; `assert.Equal(t, http.StatusUnauthorized, st.code)`; `assert.Equal(t, "GET /slots: HTTP 401", err.Error())` (byte-identical text).
  - `TestFetchEngineAuth_SendsTheBearerOnlyWhenGivenOne`: one route, three reads via `fetchEngineAuth` with `""`, `"k1"`, `"k2"`; `auth["/slots"]` == `["", "Bearer k1", "Bearer k2"]`; the identity-probe header still set on every request (existing header name constant).
  - `TestFetchEngineAuth_KeepsRefusingRedirectsForAuthenticatedReads`: a 302 route; error present — the redirect-refusal applies to `fetchEngineAuth` too.

- [ ] **Step 2: Run to verify they fail**: `go test -count=1 -run "TestFetchEngine" ./` → compile error on `engineHTTPStatusError`/`fetchEngineAuth`.

- [ ] **Step 3: Implement** in `enginestate.go`: the error type (unexported fields fine in-module); `fetchEngineAuth` = today's `fetchEngine` body plus `if bearer != "" { req.Header.Set("Authorization", "Bearer "+bearer) }` and non-200 → `&engineHTTPStatusError{path: path, code: resp.StatusCode}`; `fetchEngine` becomes `return e.fetchEngineAuth(ctx, port, path, "")`; `readEngineState` becomes `readEngineStateAuth(ctx, port, path, "", out)`; `readEngineStateAuth` mirrors `readEngineState` calling `fetchEngineAuth`. Doc comments state the key rule: the bearer is a credential — never logged, never embedded in errors.

- [ ] **Step 4: Verify**: the three new tests PASS plus `go test -count=1 -run "TestReadEngineCapacity|TestReadStrataCapacity|TestReadOllamaCapacity|TestReadLlamaCppCapacity|TestReadVLLMCapacity|TestReadLMStudioCapacity" ./` → ok (existing error strings unchanged).

- [ ] **Step 5: Commit** `git add ... && git commit -s -m "feat(engine-manager): typed engine HTTP-status errors and bearer-carrying capacity fetch"`

---

### Task 2: Resolve the config key for a port (`enginestate_strata_key.go`)

**Files:**
- Create: `services/nvpair-engine-manager/enginestate_strata_key.go`
- Create: `services/nvpair-engine-manager/enginestate_strata_key_test.go`

**Interfaces:**
- Consumes: `pidOnPort(port int) (pid int, image string, ok bool)` (`proc_unix.go:49`, `proc_windows.go:106`); gopsutil argv per `runnerprocs.go:153` (`process.NewProcessWithContext(ctx, int32(pid)).CmdlineSliceWithContext(ctx)`); `os.UserHomeDir()`.
- Produces: `func strataKeyFromConfigFile(path string, wantPort int) (string, bool)`; `func strataConfigPathFromArgs(argv []string, wantPort int) (string, bool)`; `func strataNativeInstancesScan(wantPort int) (string, bool)`; `func (e *Executor) strataKeyForPort(ctx context.Context, port int) (string, bool)`; Executor seam field `strataKeyLookup func(port int) (string, bool)` (nil in production; add next to the other Executor function-field seams).

- [ ] **Step 1: Write the failing tests** in `enginestate_strata_key_test.go` (fixtures: `t.TempDir()` files, `t.Setenv("HOME", dir)` for the scan):
  - `TestStrataKeyFromConfigFile_StatesTheKeyWhenThePortAgrees`: config `{"port":18500,"api_key":"secret"}` → `("secret", true)`.
  - `TestStrataKeyFromConfigFile_RefusesAConfigThatDisagreesOnPort`: `{"port":9999,"api_key":"secret"}`, wantPort 18500 → `("", false)`.
  - `TestStrataKeyFromConfigFile_TakesSentinelAndGarbageAsNoKey`: three sub-readings — `"api_key":"none"`, `"api_key":"  "`, malformed JSON / missing field / unreadable path — each `(false)`.
  - `TestStrataConfigPathFromArgs_ReadsTheServingProcessCommandLine`: argv fixture in the real serve.server shape (`["python3.12","-m","serve.server","--engine","strata","--config","/tmp/instance.json","--host","127.0.0.1","--port","18500","--ready-file","x"]`) → `("/tmp/instance.json", true)`; missing `--config` → false; `"--port","18499"` disagreeing → false (PID-reuse guard).
  - `TestStrataNativeInstancesScan_PicksNewestMatchForThePort`: temp HOME with `~/.strata/data/native-instances/` holding three configs (one matching port ×2 with distinct mtimes, one other port) → newest matching path; no match → false.
  - `TestStrataKeyForPort_PrefersTheProcessCommandLineOverTheScan`: seam absent, `HOME` temp with a matching config, but… (the live `pidOnPort` cannot be forced in unit tests — pin instead the seam contract): `TestStrataKeyForPort_UsesTheSeamWhenPresent` (seam returns `("from-seam", true)` → returned without touching disk: `HOME` points at an empty temp dir) and `TestStrataKeyForPort_FallsBackToTheScanWhenNoProcessReads` (port nothing listens on → scan result). Composition of argv-first is covered by the two pure functions each having their own test.

- [ ] **Step 2: Run to verify they fail**: `go test -count=1 -run "TestStrata" ./` → compile error on the new names.

- [ ] **Step 3: Implement** `enginestate_strata_key.go`: file reader (port must equal `wantPort` exactly; trim key; `"none"` case-insensitive or empty → no key); argv parser (flag-pair scan for `--config` value, plus `--port` equality guard); scan (`os.UserHomeDir()/".strata/data/native-instances"`, `*.json`, per-file port match via `strataKeyFromConfigFile`-style config peek — implement a tiny shared `strataPeekConfig(path string, wantPort int) (apiPort int, apiPortOK, apiKey string, keyOK bool)` or equivalent so port and key are read once); `strataKeyForPort` = seam → `strataServingConfigPath(port)` (`pidOnPort` + gopsutil argv + `strataConfigPathFromArgs`) → else `strataNativeInstancesScan` → `strataKeyFromConfigFile`. One Debug line on success: `"strata capacity key resolved"`, fields `engine`-less: only `"port"` and `"key-source"` with values `"argv"`/`"scan"`. File header comment carries the design summary (GUI auto-provisions; path rotates; lifetime is one sweep).

- [ ] **Step 4: Verify**: `go test -count=1 -run "TestStrata" ./` → ok.

- [ ] **Step 5: Commit** `git commit -s -m "feat(engine-manager): resolve a Strata instance key from its config file"`

---

### Task 3: Refusal-triggered retry inside `readStrataCapacity`

**Files:**
- Modify: `services/nvpair-engine-manager/enginestate_strata.go` (`/slots` and `/metrics` reads)
- Modify: `services/nvpair-engine-manager/enginestate_strata_test.go`

**Interfaces:**
- Consumes: Task 1 `readEngineStateAuth(ctx, port, path, bearer, out)` and `engineHTTPStatusError`; Task 2 `e.strataKeyForPort(ctx, port)` + seam `e.strataKeyLookup`.
- Produces: unchanged public behavior of `readStrataCapacity` — the retry is invisible to callers except that refused-but-resolvable engines now state capacity.

- [ ] **Step 1: Write the failing tests** in `enginestate_strata_test.go` (reuse `strataHealth`/`strataSlots`/`capacityTransportAuth`):
  - `TestReadStrataCapacity_AuthenticatesFromTheInstanceConfigAfterARefusal`: `capacityTransportGuarded` with `keyFor` gating `/slots` and `/metrics` on `"<key>"` and leaving `/health` open; seam returns the key; result: stated pool, `auth["/slots"] == ["", "Bearer <key>"]` (keyless attempt, then retry), `auth["/metrics"] == ["Bearer <key>"]`.
  - `TestReadStrataCapacity_KeepsHonestUnknownWhenNoKeyIsResolvable`: seam returns `("", false)`; `/slots` 401 → read returns error (authority pair failed), `sample.Models` nil, and `hits` shows `/metrics` was never attempted.
  - `TestReadStrataCapacity_NeverLooksUpAKeyAnEngineDidNotRefuse`: all surfaces answer keyless 200; seam counts calls → 0; `auth` maps empty.
  - `TestReadStrataCapacity_ReReadsTheConfigKeyEverySweepAfterRotation`: seam closure rotating `k1 → k2`; two `readStrataCapacity` calls; `auth` shows sweep 1 used `Bearer k1` and sweep 2 `Bearer k2` (no cross-sweep caching).
  - `TestReadStrataCapacity_KeepsTheKeyOutOfLogsAndErrors`: `captureDebug` (existing helper) around the guarded successful read; assert no collected record contains the key; assert the returned sample contains no key substring — and on a second guarded run whose seam key is wrong (retry still 401s), that `err.Error()` carries no key either.
  - `/health` stays keyless even when a key is in play: assert `auth` has no `"/health"` entry (or only `""`) in the authenticated test.

- [ ] **Step 2: Run to verify they fail**: `go test -count=1 -run "TestReadStrataCapacity" ./` → the new tests fail (no retry logic yet).

- [ ] **Step 3: Implement** in `readStrataCapacity`: replace the `/slots` `readEngineState` with `readEngineStateAuth(..., bearer, ...)` where `bearer` starts `""`; on error, `var st *engineHTTPStatusError; errors.As(err, &st) && st.code == http.StatusUnauthorized` → `key, ok := e.strataKeyForPort(ctx, port)`; if `ok` retry `/slots` once with `key` and set `bearer = key` for the `/metrics` read; if `!ok` return the original error unchanged. Debug on authenticated success: `"strata capacity read with instance-config key"` with `engine`, `port` only. Update the file-header comment: the surfaces' key policy (`/health` keyless by design; the other two gate behind the GUI-provisioned key unless it is the `"none"` sentinel).

- [ ] **Step 4: Verify**: `go test -count=1 -run "TestReadStrataCapacity" -v ./` all pass, then the module battery: `go test -count=1 ./...` → ok (~5 min).

- [ ] **Step 5: Commit** `git commit -s -m "feat(engine-manager): authenticate Strata capacity reads after a refusal using the instance-config key"`

---

### Task 4: Fleet battery and live GUI acceptance

**Files:**
- No product-code changes expected; ledger at `.superpowers/sdd/2026-12-29-strata-config-key/progress.md`.

**Interfaces:**
- Consumes: everything above.
- Produces: the operator-facing proof — a GUI-adopted instance reporting `engine-stated` capacity with a live key, no operator ceremony.

- [ ] **Step 1: Fresh SDD workspace** (`sdd-workspace` script) and run the engine-manager full suite + `go vet` (already green at Task 3 Step 4 — re-run for the record).

- [ ] **Step 2: Rebuild + restart the hub**: `cd desktop && npm run build:modular-binaries`, then `git checkout -- THIRD_PARTY_NOTICES.md desktop/src/ui/lib/kaizen-ui-foundations/` (known build truncation bug — never commit), restart the stack (`stop.sh`/`start.sh`).

- [ ] **Step 3: Put the Mac instance back under a GUI-provisioned key**: ask the operator to click **Load** in Strata.app (this is the real acceptance scenario — a GUI-created key PAIR has never seen). Confirm with `curl -s localhost:18500/health` → `"api_key": true` and `curl -s -o /dev/null -w "%{http_code}" localhost:18500/slots` → `401`.

- [ ] **Step 4: Watch the hub authenticate**: within two sweeps, `GET :9999/v1/capacity` node `2b6564aa` must show `slotsProvenance: engine-stated` with `slotsFree`/`slotsTotal` present; the engine-manager Debug log must show the key-source line with no key text; the hub must never log the key. Record both in the ledger.

- [ ] **Step 5: Ledger + docs**: record acceptance, rulings, and any deferred minors; commit `-s`.

---
