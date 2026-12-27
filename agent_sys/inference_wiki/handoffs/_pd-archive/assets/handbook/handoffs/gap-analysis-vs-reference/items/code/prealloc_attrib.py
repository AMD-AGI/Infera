#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""prealloc_attrib: attribute decode pre-allocation queueing to its cause, from periodic /metrics samples.

Usage: python3 -I prealloc_attrib.py <samples.tsv> <t0_epoch> <t1_epoch> [running_cap_per_rank]
samples.tsv rows: epoch<TAB>role<TAB>dp_rank<TAB>metric<TAB>value  (role 'decode'; metrics
num_running_reqs, num_decode_prealloc_queue_reqs, token_usage, num_decode_transfer_queue_reqs),
sampled every ~5 s over the scoring window [t0, t1].
For every (sample, rank) with a non-empty prealloc queue it counts: own rank KV-full, own rank at the
running cap, and another rank with room (token_usage < 0.8 and empty queue). A high 'other rank has room'
share with equal per-rank request counts points at the router's DP-rank choice, not at pool size.
"""

import collections
import sys

f, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
cap = float(sys.argv[4]) if len(sys.argv) > 4 else 24
D = collections.defaultdict(lambda: collections.defaultdict(dict))
for line in open(f):
    p = line.rstrip("\n").split("\t")
    if len(p) < 5 or p[1] != "decode":
        continue
    try:
        e, v = round(float(p[0])), float(p[4])
    except ValueError:
        continue
    if t0 <= e <= t1:
        D[e][p[3]][p[2]] = v
c, n = collections.Counter(), 0
for e, m in D.items():
    r, pq = m.get("num_running_reqs", {}), m.get("num_decode_prealloc_queue_reqs", {})
    tu, tq = m.get("token_usage", {}), m.get("num_decode_transfer_queue_reqs", {})
    if len(r) < 2 or len(pq) != len(r) or len(tu) != len(r):
        continue
    for k in pq:
        if pq[k] > 0:
            n += 1
            c["own_tu>=0.9"] += tu[k] >= 0.9
            c["own_tu>=0.95"] += tu[k] >= 0.95
            c["own_run+transfer>=cap"] += r[k] + tq.get(k, 0) >= cap
            c["own_run>=cap"] += r[k] >= cap
            c["other_rank_tu<0.8_and_pq0"] += any(tu[j] < 0.8 and pq[j] == 0 for j in tu if j != k)
            c["neither_own_full_nor_cap"] += tu[k] < 0.9 and r[k] + tq.get(k, 0) < cap
print("rank-samples with prealloc>0:", n)
for k, v in c.items():
    print(k, v, round(v / n, 3) if n else "nan")
