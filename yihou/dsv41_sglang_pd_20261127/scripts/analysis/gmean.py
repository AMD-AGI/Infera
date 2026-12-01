#!/usr/bin/env python3
"""Window mean of plain gauges (per port, averaged over label sets) from gauges.txt. Usage: gmean.py <gauges.txt> <t0> <t1> <metric>..."""
import sys, collections
path, t0, t1, names = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), set(sys.argv[4:])
v = collections.defaultdict(list)
for line in open(path):
    p = line.split(" ", 3)
    if len(p) < 4: continue
    ts = float(p[0])
    if ts < t0 or ts > t1: continue
    n = p[2].split("{")[0]
    if n in names:
        try: v[(p[1], n)].append(float(p[3].split()[-1]))
        except ValueError: pass
for k in sorted(v): x = v[k]; print(f"{k[0]} {k[1]:30s} mean={sum(x)/len(x):10.4f} n={len(x)}")
