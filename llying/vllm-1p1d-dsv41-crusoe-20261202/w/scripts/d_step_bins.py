#!/usr/bin/env python3
"""Decode step time binned by running requests per rank, for a same-node A/B of two decode stacks (k60 DEP2 vs k45).

  d_step_bins.py [--bin 25] [--al 2.43] [--skip 1200] [--span 1200] LABEL=RUN_LOG_DIR ...

RUN_LOG_DIR is a pipeline run (logs/cr-...): steplog-d/steps-r*.csv (vpd_steplog) and, for the window, the AgentX log
agentx-c*/result/conc_*/aiperf_artifacts/logs/aiperf.log ("Phase profiling (profiling) started"). The window is
[start + skip, start + skip + span] (default 1200-2400 s of the scored hour, as window_metrics.py); without the AgentX
log every step is used. Only real decode-only steps (dummy 0, n_new 0, dt > 0) count.
Per bin of reqs/rank: steps, mean / p50 step ms, rows (scheduled tokens) per step, and the output tok/s per decode GPU at
that load = reqs x AL / dt (golden acceptance: AL output tokens per request per step). The last block gives, for every
bin both runs populate, x = dt(first label) / dt(other label) (> 1: the other label's decode is faster at equal load),
and the step-count-weighted mean x over the shared bins. Also prints each run's decode KV capacity
("GPU KV cache size" in decode.log) and the steps' reqs distribution (p10 / p50 / p90).
"""
import argparse
import csv
import datetime
import glob
import os
import re
import statistics
from collections import defaultdict


def window(run, skip, span):
    for log in glob.glob(os.path.join(run, "agentx-c*", "result", "conc_*", "aiperf_artifacts", "logs", "aiperf.log")):
        for line in open(log, errors="replace"):
            if "Phase profiling (profiling) started" in line:
                m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)", line)
                t = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").replace(
                    tzinfo=datetime.timezone.utc).timestamp()
                return t + skip, t + skip + span
    return None, None


def steps(run, t0, t1):
    out = []
    for path in glob.glob(os.path.join(run, "steplog-d", "steps-r*-*.csv")):
        with open(path) as f:
            for r in csv.reader(f):
                if not r or r[0] != "S" or len(r) < 23:
                    continue
                try:
                    wall, dt, dummy, reqs, toks, n_new = float(r[1]), float(r[2]), r[5], int(r[6]), int(r[7]), int(r[13])
                except ValueError:
                    continue
                if t0 is not None and not (t0 <= wall <= t1):
                    continue
                if dummy == "0" and n_new == 0 and dt > 0:
                    out.append((reqs, dt, toks))
    return out


def kv(run):
    sizes = set()
    for log in glob.glob(os.path.join(run, "decode*.log")):
        sizes.update(re.findall(r"GPU KV cache size: ([0-9,]+)", open(log, errors="replace").read()))
    return "/".join(sorted(sizes)) or "?"


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))] if s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=int, default=25)
    ap.add_argument("--al", type=float, default=2.43)
    ap.add_argument("--skip", type=float, default=1200)
    ap.add_argument("--span", type=float, default=1200)
    ap.add_argument("--min-steps", type=int, default=50)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    tables = {}
    for spec in a.runs:
        label, run = spec.split("=", 1)
        t0, t1 = window(run, a.skip, a.span)
        st = steps(run, t0, t1)
        bins = defaultdict(list)
        for reqs, dt, toks in st:
            bins[reqs // a.bin * a.bin].append((reqs, dt, toks))
        tables[label] = bins
        rq = [s[0] for s in st]
        print(f"== {label}: {run}")
        print(f"   window {'all steps' if t0 is None else f'{a.skip:.0f}-{a.skip + a.span:.0f} s of the scored hour'}, "
              f"decode-only steps {len(st)}, reqs/rank p10/p50/p90 {pct(rq, .1)}/{pct(rq, .5)}/{pct(rq, .9)}, "
              f"decode KV tokens/rank {kv(run)}")
        if st:
            print(f"   mean output tok/s per D GPU over these steps: "
                  f"{sum(r * a.al for r, _, _ in st) / (sum(d for _, d, _ in st) / 1000):.0f} (reqs x AL / dt)")
        print(f"   {'reqs':>9} {'steps':>6} {'dt mean':>8} {'dt p50':>7} {'rows':>6} {'out tok/s/GPU':>13}")
        for b in sorted(bins):
            v = bins[b]
            if len(v) < a.min_steps:
                continue
            dts = [x[1] for x in v]
            mr = statistics.mean(x[0] for x in v)
            print(f"   {b:>4}-{b + a.bin - 1:<4} {len(v):>6} {statistics.mean(dts):>8.1f} {pct(dts, .5):>7.1f} "
                  f"{statistics.mean(x[2] for x in v):>6.0f} {mr * a.al / (statistics.mean(dts) / 1000):>13.0f}")
    labels = list(tables)
    base = labels[0]
    for other in labels[1:]:
        print(f"== x = dt({base}) / dt({other}) per shared bin (>1: {other} faster at equal reqs/rank)")
        num = den = 0.0
        for b in sorted(set(tables[base]) & set(tables[other])):
            vb, vo = tables[base][b], tables[other][b]
            if len(vb) < a.min_steps or len(vo) < a.min_steps:
                continue
            x = statistics.mean(d for _, d, _ in vb) / statistics.mean(d for _, d, _ in vo)
            w = min(len(vb), len(vo))
            num += x * w
            den += w
            print(f"   {b:>4}-{b + a.bin - 1:<4} x {x:.3f}  (steps {len(vb)} / {len(vo)})")
        print(f"   weighted mean x over shared bins: {num / den:.3f}" if den else "   no shared bins")


if __name__ == "__main__":
    main()
