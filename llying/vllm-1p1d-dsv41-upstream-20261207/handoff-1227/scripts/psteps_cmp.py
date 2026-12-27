"""psteps_cmp.py NAME=RUNDIR[@] ... (12-25): prefill steps of P/D rounds: median cadence and CPU time of full 32,768-token steps
(this and the previous step full), by number of requests in the step, and the share of full steps. Window as in steps_cmp.py
(60 min ending 5 min before the last step; @ = the last LAST_S seconds of a running round)."""
import glob, os, sys
from collections import defaultdict
from statistics import median
LAST = float(os.environ.get("LAST_S", "900")); FULL = 32768
for a in sys.argv[1:]:
    n, d = a.split("=", 1); live = d.endswith("@"); d = d.rstrip("@"); by = defaultdict(list); cnt = full = 0; big = []
    files = defaultdict(list)
    for f in glob.glob(d + "/steplog-p/steps-r*.csv"): files[os.path.basename(f).split("-")[1]].append(f)
    for r, fs in files.items():
        f = max(fs, key=os.path.getsize); cols = None; rows = []
        for l in open(f, errors="replace"):
            if l.startswith("#S"): cols = l[1:].strip().split(","); ix = {c: i for i, c in enumerate(cols)}
            elif l.startswith("S,"):
                v = l.rstrip("\n").split(",")
                if len(v) == len(cols): rows.append(v)
        end = float(rows[-1][ix["wall"]]); lo, hi = (end - LAST, end) if live else (end - 3900, end - 300); prev = 0
        for v in rows:
            t = int(float(v[ix["toks"]]))
            if lo <= float(v[ix["wall"]]) <= hi and v[ix["dummy"]] == "0":
                cnt += 1
                if t == FULL:
                    full += 1; dt = float(v[ix["dt_ms"]])
                    if prev == FULL and dt < 3000: by[min(int(float(v[ix["reqs"]])) // 4 * 4, 24)].append((dt, float(v[ix["cpu_ms"]]))); big.append(dt)
            prev = t
    if not big: print(f"{n:>14}: no full steps"); continue
    big.sort(); q = lambda p: big[int(p * (len(big) - 1))]
    print(f"{n:>14}: full steps {full / max(cnt, 1):4.0%} of {cnt:>6}, dt p10/p50/p90 {q(.1):5.0f}/{q(.5):5.0f}/{q(.9):5.0f} ms | by requests: " + "  ".join(f"{k}+:{median(x[0] for x in v):4.0f}({median(x[1] for x in v):3.0f})" for k, v in sorted(by.items()) if len(v) > 50))
