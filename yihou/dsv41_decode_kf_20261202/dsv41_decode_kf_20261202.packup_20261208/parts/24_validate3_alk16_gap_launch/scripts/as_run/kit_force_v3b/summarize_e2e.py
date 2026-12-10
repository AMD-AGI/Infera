#!/usr/bin/env python3
"""Summarize one e2e_ab.sh run dir: per concurrency, arm off vs on, AKLR e2e_perf's two axes
(total tok/s/GPU = total_token_throughput / 4; P90 interactivity = 1000 / P90 TPOT) plus TPOT/ITL p50, and the gain.
A point counts only when every request completed (e2e_perf/utils.py rule). Usage: summarize_e2e.py <run dir>"""

import json
import sys
from pathlib import Path

GPUS = 4


def load(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def axes(r):
    if r is None:
        return None
    n, done = r.get("num_prompts") or r.get("num_requests"), r.get("completed")
    p90 = r.get("p90_tpot_ms")
    return {
        "complete": n is not None and done == n,
        "done": done,
        "n": n,
        "tok_s_gpu": (r.get("total_token_throughput") or 0) / GPUS,
        "inter_p90": 1000.0 / p90 if p90 else None,
        "tpot_p50": r.get("median_tpot_ms"),
        "itl_p50": r.get("median_itl_ms"),
    }


def gain(a, b):
    return f"{(b / a - 1) * 100:+.2f}%" if a and b else "n/a"


def main(run: Path):
    concs = sorted({int(p.stem[1:]) for arm in ("off", "on") for p in (run / arm).glob("c*.json")})
    print(f"# e2e {run.name}  (disable ids: {(run / 'disable_ids.txt').read_text().strip() if (run / 'disable_ids.txt').exists() else '?'})\n")
    print("| conc | off tok/s/GPU | on tok/s/GPU | gain | off P90 inter | on P90 inter | gain | off TPOT p50 | on TPOT p50 | complete off/on |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in concs:
        off, on = (axes(load(run / arm / f"c{c}.json")) for arm in ("off", "on"))
        if off is None or on is None:
            print(f"| {c} | missing result: off={off is not None} on={on is not None} |")
            continue
        print(
            f"| {c} | {off['tok_s_gpu']:.1f} | {on['tok_s_gpu']:.1f} | {gain(off['tok_s_gpu'], on['tok_s_gpu'])} "
            f"| {off['inter_p90'] or 0:.2f} | {on['inter_p90'] or 0:.2f} | {gain(off['inter_p90'], on['inter_p90'])} "
            f"| {off['tpot_p50'] or 0:.2f} | {on['tpot_p50'] or 0:.2f} "
            f"| {off['done']}/{off['n']} {on['done']}/{on['n']} |"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
