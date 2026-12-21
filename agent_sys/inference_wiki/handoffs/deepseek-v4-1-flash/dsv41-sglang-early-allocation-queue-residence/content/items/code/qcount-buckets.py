#!/usr/bin/env python3
"""Per time window, the bucket distribution of each SGLang PD queue's LENGTH (number of requests in the queue), from 5 s /metrics scrapes
('<epoch> <port> sglang:num_*_reqs{...dp_rank=...} value' in gauges.txt / stages.txt). Every (scrape, DP rank) sample is one observation;
a cell = share of the window's samples whose per-rank queue length falls in that bucket. Also the per-rank mean and max.
Usage: qcount_buckets.py <scrape file> --ports 6100,6200 [--bin 300] [--prof profile_export.jsonl]"""
import sys, json, collections, re
a = sys.argv; f = a[1]
PORTS = a[a.index("--ports") + 1].split(","); BIN = int(a[a.index("--bin") + 1]) if "--bin" in a else 300
B = [(0, 0), (1, 4), (5, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 10**9)]
BN = ["0", "1-4", "5-16", "17-32", "33-64", "65-128", "129-256", ">256"]
S = collections.defaultdict(list)  # (port, queue) -> [(t, value)]
for line in open(f, errors="replace"):
    p = line.split(" ", 2)
    if len(p) < 3 or p[1] not in PORTS or not p[2].startswith("sglang:num_") or "_reqs{" not in p[2]: continue
    name = p[2].split("{")[0].replace("sglang:num_", "").replace("_reqs", "")
    S[(p[1], name)].append((int(p[0]), float(p[2].rsplit("}", 1)[1])))
ph = {}
if "--prof" in a:
    for l in open(a[a.index("--prof") + 1]):
        md = json.loads(l)["metadata"]; s, e = md.get("request_start_ns"), md.get("request_end_ns")
        if s and e:
            k = md.get("benchmark_phase"); lo, hi = ph.get(k, (1e30, 0)); ph[k] = (min(lo, s / 1e9), max(hi, e / 1e9))
t0 = min(t for v in S.values() for t, _ in v)
for key in sorted(S):
    v = S[key]
    if max(x for _, x in v) == 0: print(f"\n### port {key[0]} {key[1]}: 0 in every sample"); continue
    print(f"\n### port {key[0]}  {key[1]}  (per-DP-rank queue length; share of samples per bucket)")
    print("| window (min) | phase | samples | mean | max | " + " | ".join(BN) + " |"); print("|" + "---|" * (5 + len(BN)))
    w = collections.defaultdict(list)
    for t, x in v: w[(t - t0) // BIN].append((t, x))
    for b in sorted(w):
        xs = [x for _, x in w[b]]; n = len(xs); mid = t0 + b * BIN + BIN / 2
        pn = next((k for k, (lo, hi) in ph.items() if lo <= mid <= hi), "-")
        cells = [sum(1 for x in xs if lo <= x <= hi) / n for lo, hi in B]
        print(f"| {b*BIN//60}-{(b+1)*BIN//60} | {pn} | {n} | {sum(xs)/n:.1f} | {max(xs):.0f} | " + " | ".join(f"{c:.0%}" if c else "" for c in cells) + " |")
