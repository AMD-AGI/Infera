#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# bneck - steady-state PD bottleneck readout from the SGLang scheduler status lines of one run.
# Purpose : per decode DP rank: running mean/p50/p90, KV token usage mean/max, #prealloc-req mean and fraction of
#           lines > 0, #transfer-req, #queue-req, gen tok/s and the implied step ms (= running * accept_len / gen tok/s);
#           prefill PP0: batches/s, new / cached tok/s, hit, and queue / bootstrap / inflight / pending-token stats.
#           Log-line statistics only; no mechanism is inferred (handoff:analysis-toolkit,
#           handoff:bottleneck-localization).
# Inputs  : argv[1] = ${RUN_DIR} with logs/; argv[2] skip_min (default 10); argv[3] tail_min (default 3).
#           Steady window = first decode line with #running-req >= 8, + skip_min, .. last such line - tail_min.
#           Log files: ${DECODE_LOG:-${RUN_DIR}/logs/${CTR}-decode.log}, ${PREFILL_LOG:-${RUN_DIR}/logs/${CTR}-prefill0.log}
#           with CTR = container-name prefix (default pd-llr; run_llr.sh saves logs as logs/<container>.log).
# Outputs : stdout table.
# Origin  : pack-up llrepro-c104-tail (2026-10-28), scripts/bneck (identical since 10-24). Desensitized: the user-named
#           log-file prefix became ${CTR}/env overrides; logic unchanged.
# Assumes : prefill rank tag ${PREFILL_RANK:-PP0} (PP0 for a PP prefill; TP0 for a TP prefill); decode rank tags DP<r>
#           (a "[ts TP<t> EP<t>]" tag, e.g. DCP decode, is not matched by TS); --decode-log-interval default.
#           'accept len' is printed only with speculative decoding; when absent, accept = 1 is used for the step.
#           A section with 0 rows prints a WARNING line.
"""usage: python3 -I bneck.py <run dir with logs/> [skip_min=10] [tail_min=3]"""

import os
import re
import statistics as st
import sys
from datetime import datetime, timedelta

run = sys.argv[1]
skip = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
tail = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
CTR = os.environ.get("CTR", "pd-llr")
TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (\w+)(?: (TP\d+))?\]")
KV = re.compile(r"([#\w\- ()/]+?): ([\d.]+|True|False)(?:,|$)")


def parse(path, key):
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            if key not in line:
                continue
            m = TS.match(line)
            if not m:
                continue
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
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
busy = [t for t, _, d in dec if f(d, "#running-req") >= 8]
if not busy:
    sys.exit(
        "WARNING: no decode status line with #running-req >= 8 (check DECODE_LOG / rank tag format)"
    )
t0, t1 = busy[0] + timedelta(minutes=skip), busy[-1] - timedelta(minutes=tail)
print(f"window {t0} .. {t1} ({(t1 - t0).total_seconds() / 60:.1f} min)")

print(
    "\nDECODE per rank: n | running mean/p50/p90 | tokusage mean/max | prealloc-req mean/frac>0 |"
    " transfer-req mean | queue-req mean/frac>0 | gen tok/s mean | step ms p50/p90"
)
ndec = 0
for r in sorted({r for _, r, _ in dec}):
    rows = [d for t, rr, d in dec if rr == r and t0 <= t <= t1]
    if not rows:
        continue
    ndec += 1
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

if not ndec:
    print("WARNING: DECODE section has 0 rows in the window")

rows = [d for t, rr, d in pre if rr == PR and t0 <= t <= t1]
if not rows:
    print(
        f"\nWARNING: PREFILL section has 0 rows for rank tag {PR!r} in the window; tags seen:"
        f" {sorted({rr for _, rr, _ in pre})} (set PREFILL_RANK, e.g. TP0 for a TP prefill)"
    )
if rows:
    tpre = [t for t, rr, d in pre if rr == PR and t0 <= t <= t1]
    span = (tpre[-1] - tpre[0]).total_seconds() or 1
    nt = [f(d, "#new-token") for d in rows]
    ct = [f(d, "#cached-token") for d in rows]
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
        v = [f(d, k) for d in rows]
        v = [x for x in v if x == x]
        if v:
            print(
                f"  {k:28} mean {st.mean(v):10.2f} p50 {q(v, 0.5):10.2f} p90 {q(v, 0.9):10.2f}"
                f" max {max(v):10.2f} frac>0 {sum(x > 0 for x in v) / len(v):.2f}"
            )
