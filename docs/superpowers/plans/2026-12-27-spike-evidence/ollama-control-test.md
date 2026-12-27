<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ollama control test — probe timing is blind to in-flight generation

**Run:** ~2026-12-27T05:12Z on the hub Mac ("arcturus"), between spike run 2
and this artifact. **Purpose:** the spike's ollama observation method probes a
1-token request and times it, reasoning that a probe queued behind a still
running generation would take seconds. That reasoning is only sound if probes
cannot execute *alongside* a busy engine. This control test fires a
1-token probe while a long generation is verifiably in flight: a fast probe
then proves the method cannot observe in-flight work, which is why the ollama
verdict in the Spike record is UNKNOWN rather than stops-on-close.

**Provenance note (honesty):** the test ran as an ad-hoc `python3 - <<'EOF'`
heredoc and was not logged to a file at run time. The command and the stdout
below are reproduced verbatim from the same-session run record immediately
after the run; nothing here was re-measured or reconstructed from memory
beyond that. No artifact existed before this file.

## Command (as run)

```console
$ python3 - <<'EOF'
import json, threading, time, urllib.request
base = "http://127.0.0.1:11436"
seed = "\n".join(str(i) for i in range(1, 81))
prompt = ("Count from 1 to 2000, writing exactly one number per line. "
          "Do not stop early, do not summarize, do not write code. Continue the sequence:\n" + seed + "\n")
def chat(payload, box, key, timeout=120):
    t0 = time.time()
    req = urllib.request.Request(base + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"content-type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    box[key] = (round((time.time()-t0)*1000), r.get("eval_count"))
box = {}
long_body = {"model": "qwen2.5-coder:0.5b", "messages": [{"role":"user","content":prompt}],
             "stream": False, "options": {"num_predict": 1024, "temperature": 0}}
probe_body = {"model": "qwen2.5-coder:0.5b", "messages": [{"role":"user","content":"Say OK."}],
              "stream": False, "options": {"num_predict": 1}}
t = threading.Thread(target=chat, args=(long_body, box, "long"))
t.start()
time.sleep(0.4)
chat(probe_body, box, "probe", timeout=60)
t.join()
print("generation:", box["long"], "ms / eval_count")
print("probe during known-running generation:", box["probe"], "ms")
EOF
```

## Output (as captured)

```text
generation: (2251, 692) ms / eval_count
probe during known-running generation: (13, 1) ms
```

## Reading

- The long request (`num_predict=1024`, seeded/greedy) was dispatched on one
  thread and ran 2251 ms wall (the model reached a natural stop at
  `eval_count: 692`, under the 1024 cap).
- The 1-token probe was dispatched 400 ms after the long request started and
  completed in **13 ms** — i.e. it was served to completion ~1.8 s *before*
  the long generation finished. The engine was verifiably still generating the
  long request while the probe finished, so this hub's ollama serves
  concurrent requests into a resident model.
- The model was resident for the whole test by construction (same model, same
  session: the long generation itself loaded/kept it; the spike's run-2
  `/api/ps` polling through the observation window consistently reported
  `models: [1 loaded]`, and this test ran minutes later on the same resident
  keep-alive).

## Consequence

A fast post-close probe at ollama distinguishes nothing: it would return in
~10 ms whether or not the aborted generation kept burning. With no token
counter exposed through the facade and no authorized GPU telemetry
(powermetrics requires sudo — not used; no nvidia-smi on macOS), the ollama
row of the Spike record is **UNKNOWN — no observable progress signal**.
