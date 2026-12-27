"""psweep_starts.py [RUN_DIR...]: per start of every prefill sweep, the median full 32k step (this step and the one before full)
in the 16k and 100k+4k cells; slow = 16k median over 440 ms. Counts per configuration."""
import csv, glob, os, statistics as st, sys
from collections import defaultdict
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "psweep")
runs = sys.argv[1:] or sorted(glob.glob(root + "/cr-*")); tot = defaultdict(list)
for run in runs:
    for d in sorted(glob.glob(run + "/[0-9]*/*/")):
        if not os.path.exists(d + "cells.csv"): continue
        cells = [(r[0], float(r[1]), float(r[2])) for r in csv.reader(open(d + "cells.csv"))]; got = defaultdict(list)
        for f in glob.glob(d + "steplog/steps-r*.csv"):
            ix, prev = None, 0
            for l in open(f):
                if l.startswith("#S"): ix = {c: i for i, c in enumerate(l[1:].strip().split(","))}
                elif l.startswith("S,") and ix:
                    v = l.strip().split(","); t, n = float(v[ix["wall"]]), int(float(v[ix["toks"]])); dt = float(v[ix["dt_ms"]])
                    if n == prev == 32768 and dt < 3000:
                        for c in cells:
                            if c[1] <= t <= c[2]: got[c[0]].append(dt)
                    prev = n
        m = {c: st.median(x) for c, x in got.items() if x}; ph, conf = d.rstrip("/").split("/")[-2:]
        if "16k" in m: tot[conf].append((m["16k"], m.get("100k+4k", 0), os.path.basename(run)[:9] + "/" + ph))
for conf, s in sorted(tot.items()):
    slow = [x for x in s if x[0] > 440]
    print(f"{conf:14s} starts {len(s):2d}  slow {len(slow):2d}  16k ms: " + " ".join(f"{x[0]:.0f}{'*' if x[0] > 440 else ''}" for x in s) + ("" if len(slow) in (0, len(s)) else "  slow at " + " ".join(x[2] for x in slow)))
