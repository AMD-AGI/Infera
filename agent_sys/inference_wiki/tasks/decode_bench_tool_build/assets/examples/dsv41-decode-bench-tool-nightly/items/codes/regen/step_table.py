#!/usr/bin/env python3
"""Step-time table for tool3 points (reconstructed 2026-12-04; the original generator of
results/t3_grid_steptime.md was not saved).

Metric: step ms = per-iteration `seconds` from steps_maintainer.jsonl, excluding iterations
1..--skip-first and the profiled window --prof-lo..--prof-hi (inclusive, 1-based), then
p50 (statistics.median) and mean; accept = result_maintainer.json realized_accept_length;
TPOT ms = step p50 / accept.

Usage: python3 -I step_table.py <point_dir> [<point_dir> ...]
       (point_dir holds steps_maintainer.jsonl and result_maintainer.json)
"""
import argparse
import json
import os
import statistics


def row(d, skip_first, lo, hi):
    secs = []
    with open(os.path.join(d, "steps_maintainer.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            it = int(r["iteration"])
            if it <= skip_first or lo <= it <= hi:
                continue
            secs.append(float(r["seconds"]) * 1e3)
    res = json.load(open(os.path.join(d, "result_maintainer.json")))
    acc = float(res["realized_accept_length"])
    p50 = statistics.median(secs)
    mean = statistics.fmean(secs)
    return p50, mean, acc, len(secs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("points", nargs="+")
    ap.add_argument("--skip-first", type=int, default=3)
    ap.add_argument("--prof-lo", type=int, default=38)
    ap.add_argument("--prof-hi", type=int, default=46)
    a = ap.parse_args()
    print("| point | step ms p50 | step ms mean | accept | TPOT ms | n |")
    print("|---|---|---|---|---|---|")
    for d in a.points:
        p50, mean, acc, n = row(d, a.skip_first, a.prof_lo, a.prof_hi)
        name = os.path.basename(os.path.normpath(d))
        print(f"| {name} | {p50:.2f} | {mean:.2f} | {acc:.3f} | {p50 / acc:.2f} | {n} |")


if __name__ == "__main__":
    main()
