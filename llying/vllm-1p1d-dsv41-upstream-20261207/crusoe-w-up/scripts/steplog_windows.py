import sys, statistics, glob
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/steplog-p/steps-r*.csv")):
        rows = []
        for line in open(f):
            p = line.rstrip("\n").split(",")
            if p[0] != "S": continue
            wall, dt, dummy, toks = float(p[1]), float(p[2]), p[5], int(p[7])
            rows.append((wall, dt, dummy, toks))
        real = [r for r in rows if r[2] in ("0", "False") and r[3] > 0]
        t0 = real[0][0]
        full = [r for r in real if r[3] == 32768]
        out = []
        for w in range(9):
            v = [r[1] for r in full if w * 900 <= r[0] - t0 < (w + 1) * 900]
            out.append("%d(%d)" % (statistics.median(v), len(v)) if v else "-")
        print(d.split("/")[-1][:28], f.split("/")[-1][:8], "full steps", len(full), "median", int(statistics.median(r[1] for r in full)), "|", " ".join(out))
