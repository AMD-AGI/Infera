#!/usr/bin/env python3
"""Bottleneck view of a scored run from the engine logs (no extra instrumentation).

Decode ("Decode batch" lines, one per DP rank per log interval): running requests, KV usage, requests waiting for
KV (prealloc queue), requests whose KV is still in transfer, retractions, per-rank generation throughput.
Prefill ("Prefill batch" lines, one per PP stage per batch): new and cached tokens per batch, waiting requests and
tokens, bootstrap / in-flight (sent, waiting for the decode side) requests, and how much of the wall time the first
stage spends issuing batches.

Statistics cover the steady window only: from SKIP_HEAD s after the first decode batch to SKIP_TAIL s before the
last one (AgentX ramps up, and its contexts grow through the run, so the whole window is used, not a short slice).

    bottleneck.py RUN_DIR [RUN_DIR ...]      # results/<item>, with the engines' docker (or plain) logs
"""

import gzip
import re
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

SKIP_HEAD, SKIP_TAIL = 600, 120
TS = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?: (DP\d+|PP\d+))?")


def kv(line, key, cast=float):
    m = re.search(re.escape(key) + r": ([\d.]+)", line)
    return cast(m.group(1)) if m else None


def lines(run, role):
    for name in (f"glm52_agentx-{role}.docker.log.gz", f"glm52_agentx-{role}.log.gz"):
        p = Path(run) / name
        if p.exists():
            with gzip.open(p, "rt", errors="ignore") as f:
                yield from f
            return


def parse(run, role, marker):
    out = []
    for ln in lines(run, role):
        if marker not in ln:
            continue
        m = TS.search(ln)
        if not m:
            continue
        out.append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp(), m.group(2) or "", ln))
    return out


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def summary(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    return f"mean {st.mean(vals):8.2f}  p50 {pct(vals, .5):8.2f}  p90 {pct(vals, .9):8.2f}  max {max(vals):8.2f}"


def report(run):
    dec = parse(run, "decode", "Decode batch")
    pre = parse(run, "prefill0", "Prefill batch")
    if not dec:
        print(f"== {run}: no decode batch lines")
        return
    t0, t1 = dec[0][0] + SKIP_HEAD, dec[-1][0] - SKIP_TAIL
    dec = [d for d in dec if t0 <= d[0] <= t1]
    pre = [p for p in pre if t0 <= p[0] <= t1]
    print(f"== {run}  steady window {int(t1 - t0)} s, {len(dec)} decode lines, {len(pre)} prefill lines")
    print("  decode (per DP rank line):")
    for key in ("#running-req", "token usage", "#prealloc-req", "#transfer-req", "#retracted-req", "#queue-req",
                "gen throughput (token/s)", "accept len"):
        print(f"    {key:26s} {summary([kv(l, key) for _, _, l in dec])}")
    # balance across DP ranks: mean running requests per rank
    by_rank = {}
    for _, r, l in dec:
        by_rank.setdefault(r, []).append(kv(l, "#running-req") or 0)
    print("    running-req mean by rank:  " + "  ".join(f"{r}={st.mean(v):.1f}" for r, v in sorted(by_rank.items())))
    pp0 = [p for p in pre if p[1] in ("PP0", "")]
    print(f"  prefill (first stage, {len(pp0)} batches):")
    for key in ("#new-token", "#cached-token", "#new-seq", "#queue-req", "#pending-token", "#bootstrap-req",
                "#inflight-req", "token usage"):
        print(f"    {key:26s} {summary([kv(l, key) for _, _, l in pp0])}")
    if pp0:
        new = sum(kv(l, "#new-token") or 0 for _, _, l in pp0)
        cached = sum(kv(l, "#cached-token") or 0 for _, _, l in pp0)
        span = max(t1 - t0, 1)
        print(f"    new tokens / s (prefill compute) {new / span:10.0f}   cached share {100 * cached / max(new + cached, 1):5.1f}%"
              f"   batches / s {len(pp0) / span:6.2f}")


for r in sys.argv[1:]:
    report(r)
