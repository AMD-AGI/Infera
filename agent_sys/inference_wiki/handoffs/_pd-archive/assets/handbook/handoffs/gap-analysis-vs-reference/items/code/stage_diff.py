#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""stage_diff: compare per-stage request latency histograms of two runs, per role and DP rank.

Usage: python3 -I stage_diff.py <ours.prom> <ref.prom> [role]
Inputs are Prometheus text snapshots of an engine's /metrics (one per role, e.g. the decode server),
taken at the end of each run. Histograms are cumulative (include warm-up): compare means and counts,
not totals. Prints count and mean (sum/count) for each (metric, stage, dp_rank, pp_rank) on both sides.
Adapted from the gap-analysis script (which read our side from a key=value dump); same arithmetic.
"""

import collections
import re
import sys

NAMES = [
    "per_stage_req_latency_seconds",
    "queue_time_seconds",
    "kv_transfer_bootstrap_ms",
    "kv_transfer_alloc_ms",
    "kv_transfer_latency_ms",
    "kv_transfer_speed_gb_s",
    "time_to_first_token_seconds",
    "e2e_request_latency_seconds",
    "inter_token_latency_seconds",
    "request_time_per_output_token_seconds",
    "dp_attention_sync_wait_seconds",
    "dp_attention_token_imbalance_ratio",
]


def load(path):
    out = collections.defaultdict(float)
    for line in open(path, errors="replace"):
        if line.startswith("#"):
            continue
        m = re.match(r"([^{ ]+)(\{[^}]*\})?\s+(\S+)", line)
        if not m:
            continue
        name, lab = m.group(1), m.group(2) or ""
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        labs = dict(re.findall(r'(\w+)="([^"]*)"', lab))
        key = (name, labs.get("stage", ""), labs.get("dp_rank", ""), labs.get("pp_rank", ""))
        out[key] += v
    return out


ours, ref = load(sys.argv[1]), load(sys.argv[2])
role = sys.argv[3] if len(sys.argv) > 3 else ""
keys = sorted(
    {
        (n[: -len("_count")], s, d, p)
        for (n, s, d, p) in set(ours) | set(ref)
        if n.endswith("_count")
    }
)
for base, stage, dp, pp in keys:
    if base.replace("sglang:", "") not in NAMES:
        continue
    row = []
    for side in (ours, ref):
        c = side.get((base + "_count", stage, dp, pp), 0.0)
        s = side.get((base + "_sum", stage, dp, pp), 0.0)
        row.append((c, s / c if c else float("nan")))
    print(
        f"{role:7s} {base.replace('sglang:', ''):40s} stage={stage:26s} dp={dp:2s} pp={pp:2s} "
        f"OURS n={row[0][0]:9.0f} avg={row[0][1]:10.4f} | REF n={row[1][0]:9.0f} avg={row[1][1]:10.4f}"
    )
