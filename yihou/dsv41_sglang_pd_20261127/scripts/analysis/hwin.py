#!/usr/bin/env python3
"""Per-request means of SGLang cumulative histograms inside a time window, from a gauges.txt (lines: <epoch> <port> <metric{labels}> <value>).
mean = (sum(t1) - sum(t0)) / (count(t1) - count(t0)), summed over label sets (DP ranks). Usage: hwin.py <gauges.txt> <t0_epoch> <t1_epoch>"""
import sys, collections, re
path, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
first, last = {}, {}
for line in open(path):
    p = line.split(" ", 3)
    if len(p) < 4: continue
    ts = float(p[0])
    if ts < t0 or ts > t1: continue
    m = re.match(r"(sglang:\w+_(sum|count))(\{.*\})?\s+(\S+)", p[2] + " " + p[3])
    if not m: continue
    key = (p[1], m.group(1), m.group(3) or "")
    v = float(m.group(4))
    first.setdefault(key, v); last[key] = v
agg = collections.defaultdict(float)
for k in last:
    agg[(k[0], k[1])] += last[k] - first[k]
names = sorted({(port, n.rsplit("_", 1)[0]) for port, n in agg})
for port, base in names:
    s, c = agg.get((port, base + "_sum"), 0.0), agg.get((port, base + "_count"), 0.0)
    if c > 0: print(f"{port} {base:40s} n={c:8.0f} mean={s/c:10.3f}")
