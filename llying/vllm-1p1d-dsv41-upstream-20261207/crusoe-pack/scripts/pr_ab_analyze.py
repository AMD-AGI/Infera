#!/usr/bin/env python3
"""pr_ab_analyze.py RUN_DIR: one line per workload for logs/prab/RUN (pr_ab.sh): main vs pr, from the `vllm bench
serve` JSON files and the GSM8K probe logs."""
import json
import os
import sys

d = sys.argv[1]


def load(arm, name):
    p = os.path.join(d, arm, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def chg(a, b):
    return f"{(b / a - 1) * 100:+.1f}%" if a else "n/a"


for name in ("prefill", "decode", "decode512", "mixed"):
    m, p = load("main", name), load("pr", name)
    if not m or not p:
        if m or p:
            print(f"{name}: missing result (main {m is not None}, pr {p is not None})")
        continue
    keys = [("total_token_throughput", "total tok/s"), ("output_throughput", "output tok/s"),
            ("median_ttft_ms", "TTFT p50 ms"), ("p90_ttft_ms", "TTFT p90 ms"),
            ("median_tpot_ms", "TPOT p50 ms"), ("median_itl_ms", "ITL p50 ms")]
    parts = []
    for k, label in keys:
        if k in m and k in p:
            parts.append(f"{label} {m[k]:.1f} -> {p[k]:.1f} ({chg(m[k], p[k])})")
    fails = f"failed {m.get('failed', '?')}/{p.get('failed', '?')}"
    print(f"{name} (main -> pr): " + "; ".join(parts) + f"; {fails}")

def spec_counters(path):
    """Summed spec-decode counters (drafts, accepted tokens) of a /metrics dump, or None."""
    if not os.path.exists(path):
        return None
    tot = {"drafts": 0.0, "accepted": 0.0}
    for line in open(path):
        if line.startswith("#"):
            continue
        name = line.split("{")[0].split(" ")[0]
        for key, metric in (("drafts", "vllm:spec_decode_num_drafts_total"),
                            ("accepted", "vllm:spec_decode_num_accepted_tokens_total")):
            if name == metric:
                tot[key] += float(line.rsplit(" ", 1)[1])
    return tot


workloads = sys.argv[2].split() if len(sys.argv) > 2 else []
for arm in ("main", "pr"):
    prev, parts = {"drafts": 0.0, "accepted": 0.0}, []
    for wl in workloads:
        cur = spec_counters(os.path.join(d, arm, f"metrics-{wl}.txt"))
        if cur is None:
            continue
        dd, da = cur["drafts"] - prev["drafts"], cur["accepted"] - prev["accepted"]
        if dd > 0:
            parts.append(f"{wl} {1 + da / dd:.3f}")
        prev = cur
    if parts:
        print(f"acceptance length {arm}: " + ", ".join(parts))

for arm in ("main", "pr"):
    p = os.path.join(d, arm, "gsm8k.log")
    last = open(p).read().strip().splitlines()[-1] if os.path.exists(p) and os.path.getsize(p) else "missing"
    print(f"gsm8k {arm}: {last[:200]}")
