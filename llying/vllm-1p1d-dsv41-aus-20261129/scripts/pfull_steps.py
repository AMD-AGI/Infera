#!/usr/bin/env python3
"""Prefill full-step (16,384-token) duration per DP rank inside a time window: the main metric of a same-node A/B.

  pfull_steps.py STEPLOG_DIR T0 T1 [FULL_TOKS]     (T0 / T1: unix seconds; FULL_TOKS default 16384)

dt_ms is the step cadence; with prefill saturated it is the step's duration. Steps longer than 2 s (profile capture,
evictions) are dropped from mean / fit and counted. Attention cost grows with context, so besides p50 / mean the
script fits dt = a + b * ctx_sum (Mtok) and reports dt at a common reference ctx (REF_CTX env, Mtok, default 0.5),
which makes A and B comparable when their context mix differs.
"""
import csv
import glob
import os
import statistics
import sys


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))] if s else float("nan")


def main():
    d, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    full = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
    ref = float(os.environ.get("REF_CTX", "0.5"))
    rows = {}
    for path in sorted(glob.glob(os.path.join(d, "steps-r*-*.csv"))):
        with open(path) as f:
            for r in csv.reader(f):
                if not r or r[0] != "S" or len(r) < 23:
                    continue
                try:
                    wall = float(r[1])
                except ValueError:
                    continue
                if t0 <= wall <= t1:
                    rows.setdefault(int(r[4]), []).append(r)
    print(f"window {t1 - t0:.0f} s, full step = {full} tokens, ref ctx {ref} Mtok")
    for rank in sorted(rows):
        rs = [r for r in rows[rank] if r[5] == "0"]
        tok_all = sum(int(r[7]) for r in rs)
        busy = sum(float(r[2]) for r in rs if 0 < float(r[2]) <= 2000) / 1000
        fs = [(float(r[2]), int(r[21]) / 1e6) for r in rs if int(r[7]) == full and float(r[2]) > 0]
        ok = [p for p in fs if p[0] <= 2000]
        dts = [p[0] for p in ok]
        line = (f"  rank {rank}: full steps {len(fs)} (>2 s dropped {len(fs) - len(ok)}) of {len(rs)} real; "
                f"dt p50 {pct(dts, .5):.1f} mean {statistics.mean(dts) if dts else float('nan'):.1f} "
                f"p90 {pct(dts, .9):.1f} ms; ctx_sum mean {statistics.mean([p[1] for p in ok]) if ok else 0:.2f} Mtok")
        print(line)
        if len(ok) > 50:
            xs, ys = [p[1] for p in ok], dts
            mx, my = statistics.mean(xs), statistics.mean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
            a = my - b * mx
            print(f"    fit dt = {a:.1f} ms + {b:.2f} ms/Mtok ctx -> {a + b * ref:.1f} ms at {ref} Mtok; "
                  f"{full / (a + b * ref):.1f} tok/ms")
        print(f"    all real steps: {tok_all} tok over {busy:.0f} s busy (steps <= 2 s) -> {tok_all / busy:.0f} tok/s busy")


if __name__ == "__main__":
    main()
