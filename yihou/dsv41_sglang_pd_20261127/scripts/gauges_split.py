#!/usr/bin/env python3
"""Queue time-split from a PD run's gauges.txt (5 s scrape of P :6100 and D :6200 /metrics).

Line format (written by the run launchers): "<unix_ts> <port> <prometheus sample line>".
Prints, per role and per gauge name (summed over dp_rank labels per scrape), the mean / p50 / p90 / max over a time window.
Usage: gauges_split.py gauges.txt [--from UNIX_TS] [--to UNIX_TS]
"""
import argparse
import collections
import re
import statistics

LINE = re.compile(r"^(\d+) (\d+) (sglang:[a-zA-Z0-9_]+)(\{[^}]*\})? ([-+0-9.eE]+|NaN|nan)$")
ROLE = {"6100": "P", "6200": "D"}


def pct(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gauges")
    ap.add_argument("--from", dest="t0", type=int, default=0)
    ap.add_argument("--to", dest="t1", type=int, default=1 << 62)
    a = ap.parse_args()
    # (role, name, ts) -> summed value over labels; skip histogram/counter suffixes
    acc = collections.defaultdict(float)
    for line in open(a.gauges, errors="replace"):
        m = LINE.match(line.strip())
        if not m:
            continue
        ts, port, name, _labels, val = m.groups()
        ts = int(ts)
        if not (a.t0 <= ts <= a.t1) or name.endswith(("_bucket", "_sum", "_count", "_total", "_created")):
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        acc[(ROLE.get(port, port), name, ts)] += v
    series = collections.defaultdict(list)
    for (role, name, _ts), v in acc.items():
        series[(role, name)].append(v)
    print(f"{'role':4} {'gauge':60} {'n':>5} {'mean':>12} {'p50':>12} {'p90':>12} {'max':>12}")
    for (role, name), vals in sorted(series.items()):
        print(f"{role:4} {name:60} {len(vals):5d} {statistics.fmean(vals):12.3f} {pct(vals, .5):12.3f} "
              f"{pct(vals, .9):12.3f} {max(vals):12.3f}")


if __name__ == "__main__":
    main()
