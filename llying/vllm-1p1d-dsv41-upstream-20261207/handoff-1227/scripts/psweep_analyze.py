"""psweep_analyze.py RUN_DIR A B [--phases 1,2]: median cadence of full 32,768-token prefill steps (this step and the one
before full) per cell, both ranks, and B / A."""
import argparse, csv, glob, os, statistics as st
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("run", "a", "b")]; ap.add_argument("--phases", default="1,2"); args = ap.parse_args()
def load(d):
    if not os.path.exists(d + "/cells.csv"): return {}
    cells = [(r[0], float(r[1]), float(r[2]), int(r[3]), int(r[4])) for r in csv.reader(open(d + "/cells.csv"))]
    out = {c[0]: {"dt": [], "reqs": [], "s": c[2] - c[1], "failed": c[4]} for c in cells}
    for f in glob.glob(d + "/steplog/steps-r*.csv"):
        ix, prev = None, 0
        for l in open(f):
            if l.startswith("#S"): ix = {c: i for i, c in enumerate(l[1:].strip().split(","))}
            elif l.startswith("S,") and ix:
                v = l.strip().split(","); t, n = float(v[ix["wall"]]), int(float(v[ix["toks"]]))
                if n == prev == 32768 and float(v[ix["dt_ms"]]) < 3000:
                    for c in cells:
                        if c[1] <= t <= c[2]: out[c[0]]["dt"].append(float(v[ix["dt_ms"]])); out[c[0]]["reqs"].append(int(float(v[ix["reqs"]])))
                prev = n
    return out
P = args.phases.split(","); D = {(p, c): load(f"{args.run}/{p}/{c}") for p in P for c in (args.a, args.b)}
for cell in dict.fromkeys(n for d in D.values() for n in d):
    parts, all_ = [], {args.a: [], args.b: []}
    for p in P:
        x = {c: D[p, c].get(cell) for c in (args.a, args.b)}
        for c in x: all_[c] += x[c]["dt"] if x[c] else []
        parts.append(f"phase {p}: " + " / ".join(f"{st.median(x[c]['dt']):.0f} ms ({x[c]['s']:.0f} s)" if x[c] and x[c]["dt"] else "-" for c in x))
    r = f"x{st.median(all_[args.b]) / st.median(all_[args.a]):.3f}" if all_[args.a] and all_[args.b] else "not comparable"
    rq = [st.mean(D[p, c][cell]["reqs"]) for p in P for c in (args.a, args.b) if cell in D[p, c] and D[p, c][cell]["reqs"]]
    print(f"{cell:>9}: {args.a} / {args.b} | " + " | ".join(parts) + f" | {r}, n {len(all_[args.a])}/{len(all_[args.b])}, {st.mean(rq) if rq else 0:.1f} requests a step, failed {sum(d[cell]['failed'] for d in D.values() if cell in d)}")
