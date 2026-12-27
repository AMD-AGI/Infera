#!/usr/bin/env python3
"""Decode step time from an SGLang D server log ("Decode batch" lines), per DP rank.

step_ms = running * accept_len / gen_throughput * 1000 (gen throughput is the logged per-rank tok/s over the log interval;
running and accept are the values at the log line, so this is an approximation over the interval).
Filters: --running LO HI (inclusive), --since/--until (log timestamps 'YYYY-MM-DD HH:MM:SS', UTC as logged).
Also reports mean context per running request = '#full token' / running (includes pages held by the request).
Usage: dlog_steptime.py server.log --running 28 36 [--since ...] [--until ...]
"""
import argparse
import re
import statistics as st

PAT = re.compile(r"^\[(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(?P<dp>\d+).*Decode batch, #running-req: (?P<run>\d+), "
                 r"#full token: (?P<full>\d+).*?accept len: (?P<acc>[\d.]+).*?gen throughput \(token/s\): (?P<gt>[\d.]+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--running", nargs=2, type=int, default=[1, 10 ** 9])
    ap.add_argument("--since")
    ap.add_argument("--until")
    a = ap.parse_args()
    rows = []
    with open(a.log, errors="replace") as f:
        for line in f:
            m = PAT.search(line)
            if not m:
                continue
            ts = m["ts"]
            if (a.since and ts < a.since) or (a.until and ts > a.until):
                continue
            run, acc, gt = int(m["run"]), float(m["acc"]), float(m["gt"])
            if not (a.running[0] <= run <= a.running[1]) or gt <= 0:
                continue
            rows.append((int(m["dp"]), run, acc, gt, int(m["full"]) / run, run * acc / gt * 1000.0))
    if not rows:
        print("no matching lines")
        return
    def summ(sel, label):
        step = [r[5] for r in sel]
        print(f"{label:8s} n={len(sel):5d} step_ms p50={st.median(step):7.2f} mean={st.mean(step):7.2f} "
              f"running mean={st.mean(r[1] for r in sel):5.1f} accept mean={st.mean(r[2] for r in sel):4.2f} "
              f"ctx/req mean={st.mean(r[4] for r in sel) / 1000:7.1f}k p50={st.median(r[4] for r in sel) / 1000:7.1f}k")
    summ(rows, "all")
    for dp in sorted({r[0] for r in rows}):
        summ([r for r in rows if r[0] == dp], f"DP{dp}")


if __name__ == "__main__":
    main()
