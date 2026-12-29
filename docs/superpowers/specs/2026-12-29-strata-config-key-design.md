<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Strata GUI-instance API key for capacity reads — design

**Date:** 2026-12-29 · **Status:** approved approach, awaiting doc approval
**Predecessor:** docs/superpowers/specs/2026-12-28-adopted-strata-capacity-design.md

## Intent and why

The Strata GUI (macOS/Windows) always serves its private engine port behind a
key it auto-generates and never displays — the Serving page's "no API key"
describes only the app-gateway port. Operators cannot be expected to edit
`~/.strata/data/native-instances/<uuid>.json` and restart per instance every
time the GUI starts. PAIR should read the key from the file the GUI itself
writes and authenticate the Strata capacity reads with it, so GUI-adopted
engines report real capacity like console-started ones.

This retires, **scoped to Strata**, the earlier ruling that PAIR never uses
credentials found in engine state files (operator ruling 2026-12-29): the
file is the same-user-owned file the GUI itself uses, the key gates a
loopback port PAIR is already expected to read, and the key never leaves
memory or the loopback.

## Goals

- GUI-adopted Strata instances (auto-key or user-set Serving key) report
  stated capacity with no operator ceremony.
- Survive Strata restarts and key/config rotation (GUI "Load" creates a new
  instance config with a new key) with at most one sweep's delay, no flip-
  flop, and no cross-sweep state to invalidate.
- Console/keyless and `"api_key": "none"` instances keep today's behavior
  with zero added file reads.
- Cross-platform: the module already reads process argv on unix and Windows.

## Non-goals

- No general credential store, no key caching across sweeps, no file watcher.
- No other engine's keys (llama.cpp `--api-key`, Ollama, vLLM).
- No wire-shape, provenance-class, or cluster-document changes.
- No use of the key for anything but the Strata capacity GETs.

## Anti-goals

- Never log, display, serialize, or ship the key; log only metadata such as
  `key-source=config`. No prompts/bodies/PINs as ever.
- Never send the key off-loopback; `fetchEngine`'s no-redirect rule stays,
  so the key cannot ride a redirect.
- Honest absence unchanged: no config, `"none"`, unreadable file, or a
  still-refused answer all keep the all-unknown sample — a key never
  fabricates capacity.

## Constraints

- Sweeps are single-flight and event-driven; key resolution must add at most
  one bounded file read per Strata engine per sweep.
- The config path rotates (new UUID file per GUI Load): nothing may hold a
  path or key across sweeps.

## Approaches

- **A. Read the key before every check.** Simple, always fresh; taxes the
  majority (keyless) case with reads it never needs.
- **B. Cache the key, refetch on 401.** Skips A's reads but holds cross-
  sweep state whose natural key (the file path) itself rotates, and serves
  one stale-unknown sweep after rotation.
- **C. Read only on refusal, within the sweep, hold nothing. — chosen.**
  Keyless engines pay zero disk; refused engines pay one small read per
  sweep; rotation is noticed by the very next sweep because there is nothing
  to invalidate. Answers the operator's A/B question by dissolving it.

## How it works

In `readStrataCapacity`: `/health` stays keyless (Strata serves it keyless by
design; its `api_key` field is a diagnostic). When `/slots` answers 401:

1. **Locate the config exactly:** find the serving process for this port and
   read `--config <path>` from its argv (`serve.server` always carries
   `--port` and `--config`); the module already reads process argv
   cross-platform (`runnerprocs.go`, `proc_unix.go`, `proc_windows.go`).
   Fallback: scan the data dir's `native-instances/*.json` for a matching
   `"port"` (newest mtime wins) — honors a default `~/.strata/data` root.
2. **Read the key:** parse only the `api_key` field; `"none"`, empty, or an
   unreadable file ends the attempt (the sweep lands honest unknown).
3. **Retry with it:** `Authorization: Bearer <key>` on the `/slots` retry,
   reused for `/metrics`. Same key for the rest of this sweep only.

If any step fails, behavior is exactly today's refusal path.

## Left to the builder

Helper names and signatures; where the port→process lookup reuses existing
adoption machinery (`externalinfo.go`) versus a focused lookup; the exact
debug-log metadata fields; test harness shapes (config fixtures in temp
dirs; a 401-then-200 transport); Windows argv read already proven by the
existing module code — no new platform work expected.
