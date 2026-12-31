#!/usr/bin/env python3
"""Split a GPU-only SGLang profile into forward steps by gaps between kernels, and report each step's kernel count,
GPU-busy time and wall span (a CUDA/HIP graph replay is one dense burst; steps are separated by host gaps).

    split_steps.py TRACE.json.gz [GAP_US=300]
"""
import gzip, json, sys, collections

path = sys.argv[1]; gap = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
ev = json.load(gzip.open(path, "rt"))["traceEvents"]
ks = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
steps, cur, end = [], [], None
for e in ks:
    if cur and e["ts"] - end > gap:
        steps.append(cur); cur = []
    cur.append(e); end = max(end or 0, e["ts"] + e.get("dur", 0))
if cur: steps.append(cur)
rows = []
for s in steps:
    busy = sum(e.get("dur", 0) for e in s) / 1000
    span = (max(e["ts"] + e.get("dur", 0) for e in s) - s[0]["ts"]) / 1000
    rows.append((len(s), busy, span))
big = [r for r in rows if r[0] >= 500]  # forward passes, not stray kernels
print(f"{path.split('/')[-1]}: {len(rows)} bursts, {len(big)} with >=500 kernels")
hist = collections.Counter((r[0] // 500) * 500 for r in big)
for k in sorted(hist): print(f"  {k:5d}-{k+499:5d} kernels: {hist[k]} bursts")
for n, busy, span in big[:40]:
    print(f"  kernels {n:5d}  busy {busy:6.2f} ms  span {span:6.2f} ms")
