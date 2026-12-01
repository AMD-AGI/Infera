import sys, datetime as dt, statistics as st
from collections import defaultdict
f = sys.argv[1]
wins = {"c1536": ("2026-11-28 21:40:18", "2026-11-28 22:40:18"),
        "c2048": ("2026-11-28 23:22:21", "2026-11-29 00:22:21")}
P = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()
rows = []
for ln in open(f):
    a = ln.split()
    if len(a) < 18: continue
    rows.append(dict(e=a[0], t=P(a[1]+" "+a[2]), dp=int(a[3]), run=int(a[4]), full=int(a[5]), fu=float(a[6]),
        win=int(a[7]), wu=float(a[8]), al=float(a[9]), ar=float(a[10]), pu=float(a[11]), pre=int(a[12]),
        tr=int(a[13]), retr=int(a[14]), g=a[15]=="True", gen=float(a[16]), q=int(a[17])))
def pct(v, p):
    v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]
for w, (s, e) in wins.items():
    ts, te = P(s), P(e)
    print("=====", w, s, e)
    allsum = defaultdict(float)
    for eng in ("d0", "d1"):
        R = [r for r in rows if r["e"] == eng and ts <= r["t"] < te]
        tot_gen_eng = 0
        for dp in range(4):
            Q = sorted([r for r in R if r["dp"] == dp], key=lambda r: r["t"])
            if len(Q) < 3: continue
            span = Q[-1]["t"] - Q[0]["t"]; nint = len(Q) - 1
            step_mean = span / (nint * 40)
            est = [r["run"]*r["al"]/r["gen"]*1000 for r in Q if r["gen"] > 0 and r["run"] > 0]
            # time-weighted-ish: mean over lines (lines are evenly spaced in forwards, not time)
            run = [r["run"] for r in Q]; gen = [r["gen"] for r in Q]
            # tokens generated = sum(gen * gap); gap ~ 40*step
            # approximate time-weighted gen: total tokens / span = sum over intervals gen_i*gap_i / span
            toks = sum(Q[i]["gen"]*(Q[i]["t"]-Q[i-1]["t"]) for i in range(1, len(Q)))
            tot_gen_eng += toks/span
            print(f"{eng} DP{dp}: lines {len(Q)} span {span:.0f}s mean step (span/40/n) {step_mean*1000:.1f} ms; "
                  f"est step p50 {pct(est,.5):.1f} p10 {pct(est,.1):.1f} p90 {pct(est,.9):.1f} ms; "
                  f"running mean {st.mean(run):.1f} p50 {pct(run,.5)} p90 {pct(run,.9)} max {max(run)}; "
                  f"gen tok/s mean(line) {st.mean(gen):.0f} tokwtd {toks/span:.0f}; AL mean {st.mean(r['al'] for r in Q):.3f}; "
                  f"full usage mean {st.mean(r['fu'] for r in Q):.3f} p90 {pct([r['fu'] for r in Q],.9):.2f} max {max(r['fu'] for r in Q):.2f}; "
                  f"win usage mean {st.mean(r['wu'] for r in Q):.3f}; prealloc-usage mean {st.mean(r['pu'] for r in Q):.3f}; "
                  f"#prealloc mean {st.mean(r['pre'] for r in Q):.1f} max {max(r['pre'] for r in Q)}; "
                  f"#transfer mean {st.mean(r['tr'] for r in Q):.1f} p90 {pct([r['tr'] for r in Q],.9)}; "
                  f"retracted max {max(r['retr'] for r in Q)}; #queue mean {st.mean(r['q'] for r in Q):.2f}; "
                  f"graph False {sum(1 for r in Q if not r['g'])}; run+tr mean {st.mean(r['run']+r['tr'] for r in Q):.1f} max {max(r['run']+r['tr'] for r in Q)}")
        print(f"{eng} engine gen tok/s (time-weighted, sum 4 DP) {tot_gen_eng:.0f}; per GPU {tot_gen_eng/4:.0f}")
        allsum[w] += tot_gen_eng
    print(f"both D engines gen tok/s {allsum[w]:.0f}")
    # regression of est step vs running (pooled)
    R = [r for r in rows if ts <= r["t"] < te and r["gen"] > 0 and r["run"] > 0]
    xs = [r["run"] for r in R]; ys = [r["run"]*r["al"]/r["gen"]*1000 for r in R]
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs); a = my - b*mx
    print(f"pooled fit est_step_ms = {a:.2f} + {b:.4f} x running  (n={len(R)}, running {min(xs)}-{max(xs)})")
    # binned
    bins = defaultdict(list)
    for x, y in zip(xs, ys): bins[(x//16)*16].append(y)
    print("bin(running) n step_p50_ms:", " ".join(f"{k}:{len(v)}:{st.median(v):.1f}" for k, v in sorted(bins.items()) if len(v) >= 20))
