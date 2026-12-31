"""Rank InferaSim results into a shortlist to confirm on GPUs.

Usage:
  python scripts/shortlist.py <dir> [--top N] [--ttft-ms X] [--tpot-ms Y]

<dir> is an `inferasim-tune --inference` out-dir (inference_trials.jsonl) or an
`inferasim pareto` out-dir (pareto_points.csv). The latency budgets filter Pareto
points; tuning trials were already filtered by the run's own SLO.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

MINIMIZE = {
    "ttft_ms",
    "itl_ms",
    "request_latency_ms",
    "decode_step_ms_pure",
    "decode_step_ms_mixed",
    "memory_per_gpu_gb",
    "kv_cache_gb",
    "weights_gb",
    "activation_gb",
    "mixed_step_fraction_pct",
    "tpot_pollution_pct",
    "prefill_comm_ms",
    "decode_comm_ms",
    "replica_gpus",
}
CONFIG_KEYS = (
    "tp",
    "ep",
    "pp",
    "attention_dp",
    "batch_size",
    "max_concurrency",
    "weight_dtype",
    "kv_cache_dtype",
    "disaggregate",
    "decode_replicas",
)


def fmt(value, digits=1):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def print_table(header, rows):
    widths = [max(len(str(c)) for c in col) for col in zip(header, *rows)]
    for row in [header, ["-" * w for w in widths], *rows]:
        print("  ".join(str(c).ljust(w) for c, w in zip(row, widths)))


def tuning(path, top):
    summary = path / "inference_summary.json"
    objective = "decode_throughput_tps_per_gpu"
    if summary.exists():
        objective = json.loads(summary.read_text()).get("objective") or objective
    lines = (path / "inference_trials.jsonl").read_text().splitlines()
    trials = [json.loads(line) for line in lines if line.strip()]
    legal = [t for t in trials if t["result"].get("legal")]
    rejected = Counter(
        re.split(r"[:\d]", str(t["result"].get("reason") or "unknown"))[0].strip()
        for t in trials
        if not t["result"].get("legal")
    )
    sign = 1 if objective in MINIMIZE else -1
    legal.sort(key=lambda t: sign * float(t["result"].get(objective) or 0))

    print(f"{len(trials)} trials, {len(legal)} legal. Objective: {objective}")
    for reason, count in rejected.most_common():
        print(f"  rejected {count}: {reason}")
    if not legal:
        print("No legal configuration: relax a latency budget or widen the search.")
        return
    header = ["rank", objective, "ttft_ms", "itl_ms", "tok/s/gpu", "mem_gb", "config"]
    rows = []
    for rank, t in enumerate(legal[:top], 1):
        r, cfg = t["result"], t.get("config") or {}
        shape = " ".join(f"{k}={cfg[k]}" for k in CONFIG_KEYS if cfg.get(k) not in (None, ""))
        rows.append(
            [
                rank,
                fmt(r.get(objective), 2),
                fmt(r.get("ttft_ms")),
                fmt(r.get("itl_ms")),
                fmt(r.get("decode_throughput_tps_per_gpu")),
                fmt(r.get("memory_per_gpu_gb")),
                shape,
            ]
        )
    print_table(header, rows)


def pareto(path, top, ttft_ms, tpot_ms):
    with open(path / "pareto_points.csv", newline="") as f:
        points = [p for p in csv.DictReader(f) if p.get("feasible") == "True"]

    def within(p):
        ttft, tpot = float(p.get("ttft_ms") or "inf"), float(p.get("tpot_ms") or "inf")
        return (ttft_ms is None or ttft <= ttft_ms) and (tpot_ms is None or tpot <= tpot_ms)

    kept = [p for p in points if within(p)]
    budget = (
        ", ".join(
            f"{name} <= {value} ms"
            for name, value in (("TTFT", ttft_ms), ("TPOT", tpot_ms))
            if value
        )
        or "no latency budget"
    )
    print(f"{len(points)} feasible points, {len(kept)} within {budget}.")
    by_scenario = {}
    for p in kept:
        by_scenario.setdefault(p["scenario"], []).append(p)
    header = [
        "rank",
        "layout",
        "conc",
        "spec",
        "ttft_ms",
        "tpot_ms",
        "tok/s/user",
        "tok/s/gpu",
        "mode",
    ]
    for scenario, group in sorted(by_scenario.items()):
        group.sort(key=lambda p: -float(p.get("total_tput_per_gpu") or 0))
        print(f"\nScenario {scenario}:")
        rows = []
        for rank, p in enumerate(group[:top], 1):
            layout = p.get("parallelism", "") + (
                f" disagg={p['disagg']}" if p.get("disagg") else ""
            )
            rows.append(
                [
                    rank,
                    layout,
                    p.get("concurrency"),
                    p.get("spec") or "none",
                    fmt(p.get("ttft_ms")),
                    fmt(p.get("tpot_ms")),
                    fmt(p.get("interactivity")),
                    fmt(p.get("total_tput_per_gpu")),
                    p.get("mode"),
                ]
            )
        print_table(header, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dir", type=Path)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--ttft-ms", type=float)
    parser.add_argument("--tpot-ms", type=float)
    args = parser.parse_args()
    if (args.dir / "inference_trials.jsonl").exists():
        tuning(args.dir, args.top)
    elif (args.dir / "pareto_points.csv").exists():
        pareto(args.dir, args.top, args.ttft_ms, args.tpot_ms)
    else:
        sys.exit(f"{args.dir}: no inference_trials.jsonl or pareto_points.csv")


if __name__ == "__main__":
    main()
