#!/usr/bin/env python3
"""Captured MoE routing (sitecustomize.py route.*.pt) -> the MoE workset's data/routing.pt + a stats table.

usage: route_convert.py CAP_DIR OUT_ROUTING_PT [--rank 0]
A call with R real rows (eager: no graph padding) maps to graph bucket b = the smallest decode bucket with 24*b >= R
(the served graph pads 4 DP ranks x 6 verify tokens x bucket); calls with R > 960 (prefill) are dropped, and so is every
call within --window calls of one (prefill chunk tails of 512 / 384 rows leaked into buckets 16 and 22 otherwise). Per bucket all
calls (layers x steps x processes) are pooled; the case uses the call whose count of touched LOCAL experts (rank r owns
global experts r*96 .. r*96+95) is the median of the pool, padded to 24*b rows by repeating its own rows cyclically
[I: in the served graph the padding rows carry dummy tokens, whose routing is not this].
Prints per bucket: calls, touched local experts min / median / max, and the uniform-routing (tool2) expectation.
"""
import argparse
import bisect
import collections
import json
import math
import pathlib
import sys

import torch

E_ALL, E_LOC, TOPK = 384, 96, 6
BUCKETS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 40]


def touched(ids, rank):
    lo = rank * E_LOC
    loc = ids[(ids >= lo) & (ids < lo + E_LOC)]
    return int(torch.unique(loc).numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cap")
    ap.add_argument("out")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--window", type=int, default=120, help="calls around any prefill-size call (> 960 rows) to drop")
    a = ap.parse_args()
    pool = collections.defaultdict(list)
    seqs = collections.defaultdict(list)      # per process, in call order (file seq numbers)
    for p in sorted(pathlib.Path(a.cap).glob("route.pid*.pt")):
        d = torch.load(p, weights_only=True)
        pid = p.name.split(".")[1]
        seqs[pid] += list(zip((int(r) for r in d["rows"]), d["topk_ids"], d["topk_weight"]))
    dropped = collections.Counter()
    for pid, calls in seqs.items():
        big = [i for i, (r, _, _) in enumerate(calls) if r > 960]
        for i, (r, ids, wts) in enumerate(calls):
            b = next((x for x in BUCKETS if 24 * x >= r), None)
            if b is None or r == 0:
                continue
            # prefill neighbourhood: chunk tails (e.g. 512 / 384 rows) sit between full chunks (06:58Z v3-121 run 3)
            if any(abs(i - j) <= a.window for j in big[max(0, bisect.bisect_left(big, i - a.window)):][:1]):
                dropped[b] += 1
                continue
            pool[b].append((r, ids.to(torch.int32), wts.float()))
    print("dropped as prefill-adjacent (bucket: calls):", dict(sorted(dropped.items())), file=sys.stderr)
    if not pool:
        print("no decode-row routing records found", file=sys.stderr)
        return 2
    out = {"buckets": {}, "meta": {"source": str(a.cap), "rank": a.rank, "rule": "median touched-local call"}}
    stats = {}
    print("| B | rows | calls | touched local min/median/max (picked) | uniform expectation | real rows min/med/max |")
    print("|---|---|---|---|---|---|")
    for b in sorted(pool):
        calls = pool[b]
        t = [touched(ids, a.rank) for _, ids, _ in calls]
        order = sorted(range(len(calls)), key=lambda i: t[i])
        pick = order[len(order) // 2]
        r, ids, wts = calls[pick]
        rows = 24 * b
        rep = (torch.arange(rows) % r)
        out["buckets"][b] = {"topk_ids": ids[rep].contiguous(), "topk_weight": wts[rep].contiguous(),
                             "touched": t[pick], "real_rows": r}
        exp_uni = E_LOC * (1 - (1 - TOPK / E_ALL) ** rows)
        rr = sorted(c[0] for c in calls)
        stats[b] = {"calls": len(calls), "min": min(t), "median": t[pick], "max": max(t), "uniform": round(exp_uni, 1),
                    "real_rows_min_med_max": [rr[0], rr[len(rr) // 2], rr[-1]], "picked_real_rows": r}
        print(f"| {b} | {rows} | {len(calls)} | {min(t)} / {t[pick]} / {max(t)} | {exp_uni:.1f} | {rr[0]}/{rr[len(rr)//2]}/{rr[-1]} |")
    missing = [b for b in BUCKETS if b not in pool]
    if missing:
        print(f"missing buckets (no MoE case for them): {missing}", file=sys.stderr)
    out["meta"]["stats"] = stats
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    pathlib.Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
