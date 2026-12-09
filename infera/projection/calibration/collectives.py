"""A rank's trace with each collective at the fastest rank's duration for the same call.

A collective kernel runs until every rank has arrived, so on one rank most of its time can be waiting for the slowest
one; with CUDA graphs off (an eager capture) the ranks' launches drift apart and that wait dominates. The transfer
itself is about the duration on the rank that arrived last, the shortest of the ranks' durations for that call.
Calls are matched by their order on each rank (one /start_profile starts every rank at the same step).

Usage: python3 collectives.py <rank-0 trace.json.gz> <out.json.gz> [--census STEP]
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
from pathlib import Path

COLLECTIVE = re.compile(
    r"cross_device_reduce|allgather|all_gather|allreduce|all_reduce|reduce_scatter|nccl|rccl|"
    r"custom_ar|quick_ar|alltoall|all_to_all",
    re.I,
)


def siblings(trace: str) -> list[Path]:
    """The other ranks' traces of the same capture: TP-<n> in place of TP-0 in the file name (SGLang), or vLLM's
    per-rank ``dp0_pp0_tp<n>_..._rank<n>.<id>.pt.trace.json.gz`` beside it."""
    p = Path(trace)
    m = re.search(r"TP-0(\D)", p.name)
    if m:
        stem = p.name[: m.start()]
        return sorted(q for q in p.parent.glob(stem + "TP-*") if q != p)
    if re.match(r"dp\d+_pp\d+_tp\d+_.*_rank\d+\.", p.name):
        return sorted(q for q in p.parent.glob("dp*_pp*_tp*_rank*.pt.trace.json.gz") if q != p)
    return []


def _collectives(ev: list) -> list[dict]:
    return sorted(
        (e for e in ev if e.get("cat") == "kernel" and COLLECTIVE.search(e.get("name", ""))),
        key=lambda e: e["ts"],
    )


def fastest_rank_trace(trace: str, out: str) -> dict:
    """Write ``out``: ``trace`` with each collective's duration the shortest over the ranks for that call. Returns
    what changed (ranks, calls matched, the collective time before and after, in ms)."""
    doc = json.load(gzip.open(trace))
    mine = _collectives(doc["traceEvents"])
    others = []
    for q in siblings(trace):
        others.append([e["dur"] for e in _collectives(json.load(gzip.open(q))["traceEvents"])])
    n = min([len(mine)] + [len(o) for o in others]) if others else 0
    before = sum(e["dur"] for e in mine)
    for i in range(n):
        mine[i]["dur"] = min([mine[i]["dur"]] + [o[i] for o in others])
    with gzip.open(out, "wt") as f:
        json.dump(doc, f)
    return {
        "ranks": 1 + len(others),
        "calls": len(mine),
        "matched": n,
        "collective_ms_before": round(before / 1000, 3),
        "collective_ms_after": round(sum(e["dur"] for e in mine) / 1000, 3),
    }


def census(trace: str, step: str, top: int = 40) -> list[tuple[str, int, float]]:
    """Kernels inside the ``step`` steps' GPU ranges: (name, calls, total ms), largest first."""
    ev = json.load(gzip.open(trace))["traceEvents"]
    rng = sorted(
        (e["ts"], e["ts"] + e["dur"])
        for e in ev
        if e.get("cat") == "gpu_user_annotation" and e.get("name", "").startswith(f"step[{step} ")
    )
    import bisect

    starts = [r[0] for r in rng]
    tot = collections.defaultdict(lambda: [0, 0.0])
    for e in ev:
        if e.get("cat") != "kernel":
            continue
        i = bisect.bisect_right(starts, e["ts"]) - 1
        if i >= 0 and e["ts"] < rng[i][1]:
            tot[e["name"]][0] += 1
            tot[e["name"]][1] += e["dur"] / 1000
    return sorted(((k, c, round(t, 3)) for k, (c, t) in tot.items()), key=lambda x: -x[2])[:top]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument(
        "--census", help="print the kernels inside this step's ranges after the rewrite"
    )
    a = ap.parse_args(argv)
    print(json.dumps(fastest_rank_trace(a.trace, a.out)))
    if a.census:
        for name, calls, ms in census(a.out, a.census):
            print(f"{ms:10.3f} ms {calls:6d}  {name[:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
