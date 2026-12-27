#!/usr/bin/env python3
"""Send long random-word prompts (needle-like) to a vllm server: argv port n_concurrent approx_tokens."""
import concurrent.futures as cf
import json
import random
import sys
import time
import urllib.request

port, n, toks = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa".split()


def one(i):
    r = random.Random(i * 1000 + toks)
    body = " ".join(r.choice(words) for _ in range(toks)) + f"\nThe secret number is {i * 7}. What is the secret number?"
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"model": "dsv41", "prompt": body, "max_tokens": 8,
                                                  "temperature": 0}).encode())
    t = time.time()
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=900).read())
        return f"ok {time.time() - t:.1f}s prompt_tokens {out['usage']['prompt_tokens']}"
    except Exception as e:  # noqa: BLE001
        return f"ERR {time.time() - t:.1f}s {e!r}"[:200]


with cf.ThreadPoolExecutor(n) as ex:
    for r in ex.map(one, range(n)):
        print(f"RESULT {toks} tokens: {r}", flush=True)
