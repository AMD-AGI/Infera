#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# bneckw - bneck.py with an explicit time window and an optional excluded sub-window.
# Purpose : same per-rank decode / rank-${PREFILL_RANK} prefill statistics as bneck.py, but over a window you choose (e.g. a matched
#           load window shared by two runs) minus an optional sub-window (e.g. a profiling perturbation)
#           (handoff:analysis-toolkit; handoff:bottleneck-localization node matched-load-step-time).
# Inputs  : argv[1] = ${RUN_DIR} with logs/; argv[2], argv[3] = window start / end 'YYYY-mm-dd HH:MM:SS';
#           optional argv[4], argv[5] = excluded start / end. Log files as in bneck.py (${CTR}, DECODE_LOG, PREFILL_LOG).
# Outputs : stdout table.
# Origin  : pack-up llrepro-atomdyn-tune (2026-10-25), analysis/llr7r/logs/bneckw (llr7r = replicate of run llr7,
#           the 10-24 best stack). Desensitized: log-file prefix -> ${CTR}/env overrides; logic unchanged except the
#           accept-len fallback and PREFILL_RANK below (ported from bneck.py).
# Assumes : prefill rank tag ${PREFILL_RANK:-PP0} (PP0 for a PP prefill; TP0 for a TP prefill); decode rank tags as
#           in bneck.py. 'accept len' is printed only with speculative decoding; when absent, accept = 1 is used.
"""usage: python3 -I bneckw.py <run dir with logs/> <start 'YYYY-mm-dd HH:MM:SS'> <end ...> [exclude_start exclude_end]"""

import os
import re
import statistics as st
import sys
from datetime import datetime

run = sys.argv[1]
CTR = os.environ.get("CTR", "pd-llr")
P = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
t0, t1 = P(sys.argv[2]), P(sys.argv[3])
ex = (P(sys.argv[4]), P(sys.argv[5])) if len(sys.argv) > 5 else None
TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (\w+)(?: (TP\d+))?\]")
KV = re.compile(r"([#\w\- ()/]+?): ([\d.]+|True|False)(?:,|$)")


def inwin(t):
    return t0 <= t <= t1 and not (ex and ex[0] <= t <= ex[1])


def parse(path, key):
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            if key not in line:
                continue
            m = TS.match(line)
            if not m:
                continue
            t = P(m.group(1))
            if not inwin(t):
                continue
            d = {k.strip(): v for k, v in KV.findall(line.split(key, 1)[1])}
            out.append((t, m.group(2), d))
    return out


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def f(d, k):
    try:
        return float(d[k])
    except (KeyError, ValueError):
        return float("nan")


def acc(d):
    # SGLang prints 'accept len' only with speculative decoding; without it each step emits 1 token per request.
    a = f(d, "accept len")
    return 1.0 if a != a else a


PR = os.environ.get("PREFILL_RANK", "PP0")
dec = parse(os.environ.get("DECODE_LOG", f"{run}/logs/{CTR}-decode.log"), "Decode batch,")
pre = parse(os.environ.get("PREFILL_LOG", f"{run}/logs/{CTR}-prefill0.log"), "Prefill batch,")
span_min = ((t1 - t0).total_seconds() - ((ex[1] - ex[0]).total_seconds() if ex else 0)) / 60
print(f"window {t0} .. {t1} excl {ex} ({span_min:.1f} min)")
print(
    "\nDECODE per rank: n | running mean/p50/p90 | tokusage mean/max | prealloc-req mean/frac>0 |"
    " transfer-req mean | queue-req mean/frac>0 | gen tok/s mean | step ms p50/p90"
)
for r in sorted({r for _, r, _ in dec}):
    rows = [d for t, rr, d in dec if rr == r]
    run_ = [f(d, "#running-req") for d in rows]
    tu = [f(d, "token usage") for d in rows]
    pa = [f(d, "#prealloc-req") for d in rows]
    tr = [f(d, "#transfer-req") for d in rows]
    qu = [f(d, "#queue-req") for d in rows]
    gt = [f(d, "gen throughput (token/s)") for d in rows]
    step = [
        1000 * f(d, "#running-req") * acc(d) / f(d, "gen throughput (token/s)")
        for d in rows
        if f(d, "gen throughput (token/s)") > 1
    ]
    print(
        f"{r:4} {len(rows):5} | {st.mean(run_):5.1f} {q(run_, 0.5):4.0f} {q(run_, 0.9):4.0f} |"
        f" {st.mean(tu):.2f} {max(tu):.2f} | {st.mean(pa):5.1f} {sum(x > 0 for x in pa) / len(pa):.2f} |"
        f" {st.mean(tr):5.1f} | {st.mean(qu):5.1f} {sum(x > 0 for x in qu) / len(qu):.2f} |"
        f" {st.mean(gt):7.0f} | {q(step, 0.5):5.1f} {q(step, 0.9):5.1f}"
    )
rows = [d for t, rr, d in pre if rr == PR]
if not rows:
    print(
        f"\nWARNING: PREFILL section has 0 rows for rank tag {PR!r} in the window; tags seen:"
        f" {sorted({rr for _, rr, _ in pre})} (set PREFILL_RANK, e.g. TP0 for a TP prefill)"
    )
if rows:
    nt = [f(d, "#new-token") for d in rows]
    ct = [f(d, "#cached-token") for d in rows]
    span = span_min * 60
    print(
        f"\nPREFILL {PR}: batches {len(rows)} ({len(rows) / span:.2f}/s) | new tok/s {sum(nt) / span:.0f}"
        f" | cached tok/s {sum(ct) / span:.0f} | hit {sum(ct) / max(1, sum(ct) + sum(nt)):.3f}"
    )
    for k in (
        "#new-seq",
        "#new-token",
        "#queue-req",
        "#pending-token",
        "#bootstrap-req",
        "#inflight-req",
        "#running-req",
        "token usage",
        "input throughput (token/s)",
    ):
        v = [x for x in (f(d, k) for d in rows) if x == x]
        if v:
            print(
                f"  {k:28} mean {st.mean(v):10.2f} p50 {q(v, 0.5):10.2f} p90 {q(v, 0.9):10.2f}"
                f" max {max(v):10.2f} frac>0 {sum(x > 0 for x in v) / len(v):.2f}"
            )
