"""steps_cmp.py NAME=RUNDIR NAME=RUNDIR [...] (12-25): decode steps of full P/D rounds side by side, from steplog-d.
Window: the 60 min that end 5 min before the last step (LAST_S=<s>: the last s seconds, for a running round, NAME=DIR@). Per FULL graph size (desc_toks): median step cadence dt and CPU time
inside execute_model, for clean steps (this step and the previous one FULL, no request entering, same request count) and for
steps in which requests enter (n_new > 0). Then the share of time by step kind."""
import csv, glob, os, sys
from collections import defaultdict
from statistics import median
LAST = float(os.environ.get("LAST_S", "480"))
def load(d):
    live = d.endswith("@"); d = d.rstrip("@")
    files = defaultdict(list)
    for f in glob.glob(d + "/steplog-d/steps-r*.csv"): files[os.path.basename(f).split("-")[1]].append(f)
    out = {}
    for r, fs in files.items():
        f = max(fs, key=os.path.getsize); cols = None; rows = []
        for l in open(f, errors="replace"):
            if l.startswith("#S"): cols = l[1:].strip().split(","); continue
            if not l.startswith("S,"): continue
            v = l.rstrip("\n").split(",")
            if len(v) == len(cols): rows.append(v)
        ix = {c: i for i, c in enumerate(cols)}; end = float(rows[-1][ix["wall"]])
        lo, hi = (end - LAST, end) if live else (end - 3900, end - 300)
        out[r] = (ix, [v for v in rows if lo <= float(v[ix["wall"]]) <= hi])
    return out
runs = [a.split("=", 1) for a in sys.argv[1:]]; res = {}
for n, d in runs:
    clean, enter, kinds = defaultdict(list), defaultdict(list), defaultdict(float); tot = 0
    for r, (ix, rows) in load(d).items():
        g = lambda v, c: v[ix[c]]; prev = None
        for v in rows:
            dt, cpu = float(g(v, "dt_ms")), float(g(v, "cpu_ms")); full = "FULL" in g(v, "mode")
            nn = int(float(g(v, "n_new"))); q = int(float(g(v, "reqs"))); size = int(float(g(v, "desc_toks") or 0))
            kinds["FULL, clean" if full and not nn else "FULL, requests entering" if full else "not FULL"] += dt; tot += dt
            if full and prev is not None and prev[0] and dt < 1000:
                if not nn and not prev[1] and prev[2] == q: clean[size // 128 * 128].append((dt, cpu, float(g(v, "ctx_sum")) / max(q, 1), q))
                elif prev[1]: enter[size // 128 * 128].append((dt, cpu))
            prev = (full, nn, q)
    res[n] = clean, enter, {k: x / tot for k, x in kinds.items()}
names = [n for n, _ in runs]
for title, k in (("clean FULL steps", 0), ("FULL steps right after requests entered", 1)):
    print(f"== {title}: median dt ms (cpu ms) n"); keys = sorted(set.union(*[set(res[n][k]) for n in names]))
    for s in keys:
        if any(len(res[n][k].get(s, ())) < int(os.environ.get("MIN_N", "100")) for n in names): continue
        cells = [res[n][k][s] for n in names]; m = [median(x[0] for x in c) for c in cells]
        ctx = " ctx " + "/".join(f"{median(x[2] for x in c) / 1000:.0f}k" for c in cells) if k == 0 else ""
        print(f"  {s:>5} toks  " + "  ".join(f"{a:6.1f} ({median(x[1] for x in c):5.1f}) {len(c):>6}" for a, c in zip(m, cells)) + "  ratio " + " ".join(f"{x / m[0]:.3f}" for x in m[1:]) + ctx)
print("== share of decode time"); [print(f"  {k:<26}" + "  ".join(f"{res[n][2].get(k, 0):6.1%}" for n in names)) for k in ("FULL, clean", "FULL, requests entering", "not FULL")]
