#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Per-rank decode batch histogram from a live SGLang decode-server log -> workset batch model.

NEW helper written for this handoff (NOT run on GLM-5.2). The GLM-5.2 live numbers in the README
(mean per-rank bs 5.38 / 4.60, bs <= 8 in 88.3 % / 92.9 %) came from a 1 h window of the decode log;
the script that produced them was not recorded. This helper does the same job generically.

It reads SGLang scheduler lines such as
  [2026-10-23 06:45:01 DP2 TP2] Decode batch, #running-req: 7, #token: 1234567, ...
(the "DPn" tag is present under attention-DP; without it every line is counted as rank 0), keeps the
lines inside an optional time window, and prints:
  * the per-rank running-request histogram, mean, share at or below a threshold;
  * an empirical bs_graph distribution: snap_up(max over DP ranks) on the captured graph bs list,
    sampling ranks independently from the empirical histogram (same assumption as gen_workset.py);
  * a JSON block that can replace gen_workset.py's Normal batch model.

Check first that your engine version logs #running-req per DP rank (read the scheduler's decode
log-stats function); if it logs once per TP group, adapt PATTERN.

Usage: live_batch_hist.py DECODE_LOG [--since HH:MM:SS] [--until HH:MM:SS] [--dp 4]
                          [--captured 1,2,3,4,5,6,7,8,10,12,14,16] [--le 8] [--json OUT.json]
"""

import argparse
import json
import random
import re
from collections import Counter

PATTERN = re.compile(
    r"\[(?P<date>\d{4}-\d\d-\d\d) (?P<time>\d\d:\d\d:\d\d)(?P<tags>[^\]]*)\]\s*Decode batch"
    r".*?#running-req:\s*(?P<n>\d+)"
)
DP_TAG = re.compile(r"\bDP(\d+)\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--since", default="00:00:00")
    ap.add_argument("--until", default="99:99:99")
    ap.add_argument("--dp", type=int, default=4)
    ap.add_argument(
        "--captured",
        default="1,2,3,4,5,6,7,8,10,12,14,16,18,20,22,24,26,28,30,32,40,44,48,52,56,60,64",
    )
    ap.add_argument("--le", type=int, default=8, help="report the share of samples with bs <= this")
    ap.add_argument("--iters", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=20261015)
    ap.add_argument("--json")
    a = ap.parse_args()

    per_rank = Counter()
    ranks = Counter()
    with open(a.log, errors="replace") as f:
        for line in f:
            m = PATTERN.search(line)
            if not m or not (a.since <= m["time"] <= a.until):
                continue
            n = int(m["n"])
            if n == 0:
                continue
            per_rank[n] += 1
            d = DP_TAG.search(m["tags"])
            ranks[int(d.group(1)) if d else 0] += 1
    total = sum(per_rank.values())
    if not total:
        raise SystemExit("no 'Decode batch ... #running-req' lines matched")
    mean = sum(k * v for k, v in per_rank.items()) / total
    le = sum(v for k, v in per_rank.items() if k <= a.le) / total
    print(f"{total} samples over ranks {dict(sorted(ranks.items()))}, mean per-rank bs {mean:.2f}")
    print(f"  bs<={a.le}: {100 * le:.1f}%")
    print("  hist: " + " ".join(f"{k}:{v}" for k, v in sorted(per_rank.items())))

    captured = [int(x) for x in a.captured.split(",")]
    rng = random.Random(a.seed)
    values, weights = zip(*sorted(per_rank.items()))
    graph = Counter()
    for _ in range(a.iters):
        b = max(rng.choices(values, weights, k=a.dp))
        graph[next((c for c in captured if c >= b), b)] += 1
    graph_p = {k: v / a.iters for k, v in sorted(graph.items())}
    print(
        "  bs_graph (independent ranks, snap_up(max)): "
        + " ".join(f"{k}:{100 * p:.1f}%" for k, p in graph_p.items())
    )
    out = {
        "per_rank_B_probability": {k: v / total for k, v in sorted(per_rank.items())},
        "bs_graph_probability": graph_p,
        "samples": total,
        "mean": mean,
        "window": [a.since, a.until],
        "dp_ranks": a.dp,
        "captured_bs": captured,
    }
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
