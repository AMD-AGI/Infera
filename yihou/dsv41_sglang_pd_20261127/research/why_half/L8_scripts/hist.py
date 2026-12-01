#!/usr/bin/env python3
"""Aggregate histogram bucket deltas over engines/ranks; print per-bucket counts, cumulative %, and time share.
usage: hist.py <bench_dir> <metric> <stage-or-''> <engine idx list e.g. 0,1,2,4>
"""
import re, sys, collections
LINE = re.compile(r'^(\S+?)\{(.*)\}\s+(\S+)$')
bd, metric, stage, idx = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(',')]

def load(p):
    b = collections.Counter(); s = 0.0; c = 0.0
    for ln in open(p):
        m = LINE.match(ln.strip())
        if not m:
            continue
        n, labs, v = m.groups()
        if stage and f'stage="{stage}"' not in labs:
            continue
        if n == metric + '_bucket':
            le = re.search(r'le="([^"]+)"', labs).group(1)
            b[le] += float(v)
        elif n == metric + '_sum':
            s += float(v)
        elif n == metric + '_count':
            c += float(v)
    return b, s, c

B = collections.Counter(); S = 0.0; C = 0.0
for i in idx:
    b1, s1, c1 = load(f"{bd}/metrics_before_{i}.txt"); b2, s2, c2 = load(f"{bd}/metrics_after_{i}.txt")
    for k in b2:
        B[k] += b2[k] - b1.get(k, 0)
    S += s2 - s1; C += c2 - c1
les = sorted(B, key=lambda x: float('inf') if x == '+Inf' else float(x))
print(f"{metric}[{stage}] engines={idx} count={C:.0f} sum={S:.0f} mean={S/max(C,1):.3f}")
prev_c, prev_le = 0.0, 0.0
for le in les:
    cum = B[le]; n = cum - prev_c
    hi = float('inf') if le == '+Inf' else float(le)
    mid = (prev_le + hi) / 2 if hi != float('inf') else prev_le
    print(f"  ({prev_le:g},{le}] n={n:.0f} cum%={100*cum/max(C,1):.2f} approx_time_share%={100*n*mid/max(S,1):.1f}")
    prev_c, prev_le = cum, (hi if hi != float('inf') else prev_le)
