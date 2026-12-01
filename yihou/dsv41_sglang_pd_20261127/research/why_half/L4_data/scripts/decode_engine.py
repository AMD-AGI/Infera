import sys, datetime as dt, statistics as st
from collections import defaultdict
P = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()
wins = {"c1536": ("2026-11-28 21:40:18", "2026-11-28 22:40:18"), "c2048": ("2026-11-28 23:22:21", "2026-11-29 00:22:21")}
rows = [l.split() for l in open(sys.argv[1]) if len(l.split()) >= 18]
for w, (s, e) in wins.items():
    ts, te = P(s), P(e)
    print("=====", w)
    for eng in ("d0", "d1"):
        R = [(P(a[1]+" "+a[2]), int(a[3]), int(a[4]), float(a[9]), float(a[16]), int(a[13]), float(a[6]), int(a[12])) for a in rows if a[0] == eng]
        R = [r for r in R if ts <= r[0] < te]
        # group by "report index": k-th line of each DP
        per = defaultdict(list)
        for r in sorted(R): per[r[1]].append(r)
        n = min(len(v) for v in per.values())
        pts = []
        for k in range(1, n):
            grp = [per[d][k] for d in range(4)]
            prev = [per[d][k-1] for d in range(4)]
            tot = sum(g[2] for g in grp); mx = max(g[2] for g in grp)
            gen = sum(g[4] for g in grp)
            # engine step: tokens generated per step = sum(running*AL); step = that / sum gen
            tok = sum(g[2]*g[3] for g in grp)
            if gen > 0: pts.append((tot, mx, tok/gen*1000, grp[0][0], gen, sum(g[5] for g in grp), sum(g[7] for g in grp)))
        bins = defaultdict(list)
        for p in pts: bins[(p[0]//32)*32].append(p[2])
        print(eng, "engine total running bin:n:step_p50_ms ", " ".join(f"{k}:{len(v)}:{st.median(v):.1f}" for k, v in sorted(bins.items()) if len(v) >= 10))
        xs=[p[0] for p in pts if p[0]>=256]; ys=[p[2] for p in pts if p[0]>=256]
        mx_, my_ = st.mean(xs), st.mean(ys); b = sum((x-mx_)*(y-my_) for x,y in zip(xs,ys))/sum((x-mx_)**2 for x in xs)
        print(f"  fit (engine total running >=256): step = {my_-b*mx_:.1f} + {b:.4f} x total_running ms ; per-rank-equiv slope {4*b:.3f} ms/req")
        # per 5-min series
        ser = defaultdict(list)
        for p in pts: ser[int((p[3]-ts)//300)].append(p)
        print("  5-min: idx total_run_mean step_med gen_sum transfer_sum prealloc_sum")
        for k in sorted(ser):
            v = ser[k]
            print(f"   {k:2d} {st.mean(x[0] for x in v):6.1f} {st.median(x[2] for x in v):5.1f} {st.mean(x[4] for x in v):7.0f} {st.mean(x[5] for x in v):6.1f} {st.mean(x[6] for x in v):5.1f}")
