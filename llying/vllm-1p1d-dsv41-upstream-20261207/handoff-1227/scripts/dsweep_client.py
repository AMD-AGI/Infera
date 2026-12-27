#!/usr/bin/env python3
"""Decode-only load for scripts/dsweep.sh: one wave per cell, N requests on each DP rank at once (X-data-parallel-rank),
each with a prompt of L random token ids whose KV the server's DecodeBenchConnector fills, and a fixed output length.

  dsweep_client.py --url http://127.0.0.1:31500 --model NAME --out cells.csv --cells 50x90k,330x150k,330xmix150k

Cells: NxL (L in thousands with a k), NxS+1xL (one request of L among N - 1 of S) or Nxmix<L>: lengths drawn from a lognormal with mean L, clipped to 2k..850k (the
AgentX decode's mix: mean ~170k, longest ~850k), the same lengths for every server and phase (fixed seed).
cells.csv: cell,t_start,t_end,ok,failed. The step times come from the server's step log (dsweep_analyze.py).
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cells", required=True)
ap.add_argument("--output-len", type=int, default=720)
ap.add_argument("--ranks", type=int, default=2)
args = ap.parse_args()

rnd = random.Random(7)
BASE = [rnd.randrange(1000, 100000) for _ in range(850_000)]


def k(s):
    return int(float(s[:-1]) * 1000) if s.endswith("k") else int(s)


def lengths(spec, n):
    if "+1x" in spec:  # e.g. 90k+1x850k: one long request among n - 1 equal ones
        short, long = spec.split("+1x")
        return [k(long)] + [k(short)] * (n - 1)
    if not spec.startswith("mix"):
        return [k(spec)] * n
    mean, r = k(spec[3:]), random.Random(11)
    raw = [r.lognormvariate(0.0, 1.0) for _ in range(n)]
    scale = mean / (sum(raw) / n)
    for _ in range(20):  # rescale until the clipped mean is right
        ls = [min(850_000, max(2_000, int(x * scale))) for x in raw]
        scale *= mean / (sum(ls) / n)
    return ls


async def one(sess, rank, i, length):
    tail = random.Random(i * 1009 + rank).sample(range(1000, 100000), 16)
    ids = BASE[: length - 16] + tail
    body = json.dumps({"model": args.model, "prompt": ids, "max_tokens": args.output_len, "temperature": 0,
                       "ignore_eos": True}).encode()
    try:
        async with sess.post(args.url + "/v1/completions", data=body, headers={
                "Content-Type": "application/json", "X-data-parallel-rank": str(rank)}) as r:
            d = await r.json(content_type=None)
            if r.status == 200 and d["usage"]["completion_tokens"] == args.output_len:
                return None
            return f"HTTP {r.status} {str(d)[:200]}"
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc)[:200]}"


async def main():
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=1500)) as sess:
        with open(args.out, "a") as f:
            for cell in args.cells.split(","):
                n, spec = cell.split("x", 1)
                ls = lengths(spec, int(n))
                t0 = time.time()
                res = await asyncio.gather(*(one(sess, rk, i, ls[i]) for i in range(int(n)) for rk in range(args.ranks)))
                t1 = time.time()
                bad = [r for r in res if r]
                f.write(f"{cell},{t0:.3f},{t1:.3f},{len(res) - len(bad)},{len(bad)}\n")
                f.flush()
                print(f"{cell}: {t1 - t0:.0f} s, ok {len(res) - len(bad)}, failed {len(bad)}" +
                      (f", first: {bad[0]}" if bad else ""), flush=True)
                await asyncio.sleep(5)


asyncio.run(main())
