#!/usr/bin/env python3
"""pr_aba_analyze.py PAIR_DIR "WORKLOADS": one pair of a pr_aba.sh run (logs/prab/RUN/p1 or p2, phases a1 / b / a2).
Per workload and metric: a1, b, a2, then b against the mean of a1 and a2 (the PR's effect) and a2 against a1 (drift
within the run). Also the MTP acceptance length per phase (from the /metrics dumps) and the GSM8K result per phase."""
import json
import os
import sys

d = sys.argv[1]
workloads = sys.argv[2].split() if len(sys.argv) > 2 else []
PHASES = ("a1", "b", "a2")


def load(ph, name):
    p = os.path.join(d, ph, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def pct(a, b):
    return f"{(b / a - 1) * 100:+.1f}%" if a else "n/a"


KEYS = [("total_token_throughput", "total tok/s"), ("output_throughput", "output tok/s"),
        ("median_ttft_ms", "TTFT p50 ms"), ("p90_ttft_ms", "TTFT p90 ms"),
        ("median_tpot_ms", "TPOT p50 ms"), ("median_itl_ms", "ITL p50 ms"), ("mean_itl_ms", "ITL mean ms"),
        ("p90_itl_ms", "ITL p90 ms")]
for name in workloads:
    if name == "gsm8k":
        continue
    r = {ph: load(ph, name) for ph in PHASES}
    if not all(r.values()):
        print(f"{name}: missing result ({', '.join(ph for ph in PHASES if not r[ph])})")
        continue
    parts = []
    for k, label in KEYS:
        if all(k in r[ph] for ph in PHASES):
            a1, b, a2 = (r[ph][k] for ph in PHASES)
            parts.append(f"{label} {a1:.1f} / {b:.1f} / {a2:.1f} (B vs mean A {pct((a1 + a2) / 2, b)}, "
                         f"A2 vs A1 {pct(a1, a2)})")
    fails = "failed " + "/".join(str(r[ph].get("failed", "?")) for ph in PHASES)
    done = "completed " + "/".join(str(r[ph].get("completed", "?")) for ph in PHASES)
    print(f"{name} (a1 / b / a2): " + "; ".join(parts) + f"; {done}; {fails}")


def spec_counters(path):
    """Summed spec-decode counters (drafts, accepted tokens) of a /metrics dump, or None."""
    if not os.path.exists(path):
        return None
    tot = {"drafts": 0.0, "accepted": 0.0}
    for line in open(path):
        if line.startswith("#"):
            continue
        metric = line.split("{")[0].split(" ")[0]
        for key, want in (("drafts", "vllm:spec_decode_num_drafts_total"),
                          ("accepted", "vllm:spec_decode_num_accepted_tokens_total")):
            if metric == want:
                tot[key] += float(line.rsplit(" ", 1)[1])
    return tot


for ph in PHASES:
    prev, parts = {"drafts": 0.0, "accepted": 0.0}, []
    for wl in workloads:
        cur = spec_counters(os.path.join(d, ph, f"metrics-{wl}.txt"))
        if cur is None:
            continue
        dd, da = cur["drafts"] - prev["drafts"], cur["accepted"] - prev["accepted"]
        if dd > 0:
            parts.append(f"{wl} {1 + da / dd:.3f}")
        prev = cur
    if parts:
        print(f"acceptance length {ph}: " + ", ".join(parts))

if "gsm8k" in workloads:
    for ph in PHASES:
        p = os.path.join(d, ph, "gsm8k.log")
        last = open(p).read().strip().splitlines()[-1] if os.path.exists(p) and os.path.getsize(p) else "missing"
        print(f"gsm8k {ph}: {last[:200]}")
