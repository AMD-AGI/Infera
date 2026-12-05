#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Cold long-prefix correctness, repeated.

kit/engine/smoke.py sends one 66k-token needle prompt twice; its first send (cold: a full prefill, then the first decode
steps of that request) failed once in B0ix's three smokes and once in B0gather's only smoke, with output that starts
right and then turns to garbage. This repeats the cold send many times, at several lengths, each with a fresh needle
and a different filler so that no prefix is served from the cache, and reports how many answers are wrong.

Usage: cold_prefix.py ROUTER_URL MODEL OUT_DIR
Env:   COLD_LENGTHS  comma list of filler line counts (default 1500,6000,12000: ~16k, ~66k, ~130k tokens)
       COLD_REPEATS  sends per length (default 8)
       COLD_PAR      requests in flight at once (default 1; 4 also exercises several cold requests at the same time)
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path


def chat(url: str, model: str, prompt: str, session: str) -> tuple[str, float]:
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 48,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "x-session-id": session},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as r:
        text = json.loads(r.read())["choices"][0]["message"]["content"]
    return text, time.monotonic() - start


def main() -> int:
    router, model, out_dir = sys.argv[1:]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = [int(x) for x in os.getenv("COLD_LENGTHS", "1500,6000,12000").split(",")]
    repeats = int(os.getenv("COLD_REPEATS", "8"))
    par = int(os.getenv("COLD_PAR", "1"))
    rng = random.Random(20261205)
    jobs = []
    for n in lengths:
        for i in range(repeats):
            code = f"{rng.choice(['CEDAR', 'MAPLE', 'BIRCH', 'ASPEN'])}-{rng.randrange(1000, 9999)}"
            # a different filler sentence per send keeps every prefix cold; the needle sits at a random depth
            filler = f"Background record {rng.randrange(10**6)}: nothing to note here, case {i}.\n" * n
            at = int(len(filler) * rng.uniform(0.2, 0.8))
            prompt = (
                f"{filler[:at]}\nThe secret code is {code}.\n{filler[at:]}"
                "\nWhat is the secret code? Return only the code."
            )
            jobs.append((n, i, code, prompt))
    results = []

    def run(job):
        n, i, code, prompt = job
        try:
            text, dt = chat(router, model, prompt, f"cold-{n}-{i}-{code}")
        except Exception as e:  # noqa: BLE001
            return {"lines": n, "i": i, "code": code, "error": repr(e), "passed": False}
        return {"lines": n, "i": i, "code": code, "text": text[:120], "elapsed_s": round(dt, 1),
                "passed": text.strip() == code}

    with concurrent.futures.ThreadPoolExecutor(par) as pool:
        for r in pool.map(run, jobs):
            results.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
    (out / "cold_prefix.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    by = {}
    for r in results:
        by.setdefault(r["lines"], []).append(r["passed"])
    summary = ", ".join(f"{n} lines: {sum(v)}/{len(v)}" for n, v in sorted(by.items()))
    bad = [r for r in results if not r["passed"]]
    print(f"cold-prefix: {len(results) - len(bad)}/{len(results)} correct ({summary})", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
