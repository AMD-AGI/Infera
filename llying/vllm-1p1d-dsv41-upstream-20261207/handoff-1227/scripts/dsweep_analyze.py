#!/usr/bin/env python3
"""Decode step time per cell of a scripts/dsweep.sh run, configuration B against A.

  dsweep_analyze.py RUN_DIR A B [--phases 1,2]

RUN_DIR/<phase>/<config>/{cells.csv,steplog/steps-r*.csv}. Counted: real FULL-graph steps with no new request and exactly
the cell's N requests on the rank, inside the cell's time window. Per cell: median step ms of both DP ranks per phase, the
ratio B / A per phase and over all counted phases (median of all steps), and the share of non-FULL steps.
"""
import argparse
import csv
import glob
import os
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--phases", default="1,2")
args = ap.parse_args()


def load(d):
    if not os.path.exists(os.path.join(d, "cells.csv")):  # the server died or never started
        return {}
    cells = [(r[0], float(r[1]), float(r[2]), int(r[4])) for r in csv.reader(open(os.path.join(d, "cells.csv")))]
    out = {c[0]: {"dt": [], "none": 0, "n": 0, "ctx": [], "failed": c[3]} for c in cells}
    for f in glob.glob(os.path.join(d, "steplog", "steps-r*.csv")):
        hdr = None
        for line in open(f):
            if line.startswith("#S"):
                hdr = line.strip().split(",")
            elif line.startswith("S,") and hdr:
                r = dict(zip(hdr, line.strip().split(",")))
                t = float(r["wall"])
                for name, t0, t1, _ in cells:
                    if t0 <= t <= t1:
                        break
                else:
                    continue
                if r["dummy"] != "0" or int(r["reqs"]) != int(name.split("x")[0]) or r["n_new"] != "0":
                    continue
                c = out[name]
                c["n"] += 1
                if r["mode"] != "FULL":
                    c["none"] += 1
                elif 0 < float(r["dt_ms"]) < 2000:
                    c["dt"].append(float(r["dt_ms"]))
                    c["ctx"].append(int(r["ctx_sum"]) / int(r["reqs"]))
    return out


phases = args.phases.split(",")
data = {(p, c): load(os.path.join(args.run, p, c)) for p in phases for c in (args.a, args.b)}
names = list(dict.fromkeys(n for d in data.values() for n in d))
print(f"{'cell':>12} {'ctx':>6} | " + " | ".join(f"phase {p}: {args.a} / {args.b} ms  ratio" for p in phases) + " | all: ratio  steps  non-FULL")
ratios = []
for n in names:
    cols, da, db = [], [], []
    for p in phases:
        a, b = data[p, args.a].get(n), data[p, args.b].get(n)
        if not a or not b or not a["dt"] or not b["dt"]:
            cols.append("      -      ")
            continue
        ma, mb = st.median(a["dt"]), st.median(b["dt"])
        cols.append(f"{ma:6.1f} / {mb:6.1f}  x{mb / ma:.3f}")
        da += a["dt"]
        db += b["dt"]
    if not da or not db:
        one = [(c, x[n]["dt"]) for (p, c), x in data.items() if n in x and x[n]["dt"]]
        print(f"{n:>12}  not comparable; " + ", ".join(f"{c} {st.median(v):.1f} ms" for c, v in one))
        continue
    r = st.median(db) / st.median(da)
    ratios.append(r)
    ctx = st.median(next((x[n]["ctx"] for x in data.values() if n in x and x[n]["ctx"]), [0])) / 1000
    got = {c: [data[p, c][n] for p in phases if n in data[p, c]] for c in (args.a, args.b)}  # a server may be missing in a phase
    nf = [sum(x["none"] for x in got[c]) / max(1, sum(x["n"] for x in got[c])) for c in (args.a, args.b)]
    fl = sum(x["failed"] for c in got for x in got[c])
    print(f"{n:>12} {ctx:5.0f}k | " + " | ".join(cols) + f" | x{r:.3f}  {len(da)}/{len(db)}  {nf[0]:.0%}/{nf[1]:.0%}" + (f"  FAILED {fl}" if fl else ""))
if ratios:
    print(f"median ratio {args.b} / {args.a} over {len(ratios)} cells: x{st.median(ratios):.3f} (min x{min(ratios):.3f}, max x{max(ratios):.3f})")
