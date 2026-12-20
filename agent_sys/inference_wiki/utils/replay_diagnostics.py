#!/usr/bin/env python3
"""Replay calculations available from retained diagnostic summaries."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def closure(path):
    rows = []
    in_table = False
    for line in path.read_text().splitlines():
        if line.startswith("| window |") and "#run / lambda" in line and "e2e - TTFT" in line:
            in_table = True
            continue
        if not in_table:
            continue
        if not line.startswith("|"):
            break
        fields = [field.strip() for field in line.strip("|").split("|")]
        if fields[0].startswith("---"):
            continue
        window, _, crossing, ttft, end_to_end, residence, stated_decode, transfer = fields
        qps = float(crossing)
        decode = float(end_to_end) - float(ttft)
        observed = float(residence)
        # Recover the implied occupancy; the published table contains
        # residence and lambda, and the underlying scrapes are external.
        rows.append(
            {
                "signal": "client.decode_duration_vs_running_residence",
                "window": window,
                "crossing_rate_requests_per_second": qps,
                "client_e2e_minus_ttft_seconds": round(decode, 2),
                "stated_client_decode_seconds": float(stated_decode),
                "reported_running_residence_seconds": observed,
                "closure_residual_seconds": round(observed - decode, 2),
                "implied_running_occupancy_requests": round(qps * observed, 2),
                "reported_transfer_residence_seconds": float(transfer),
            }
        )
    if not rows:
        raise ValueError("missing residence closure table")
    return rows, [
        "Replays rounded published table arithmetic. Raw sampler and request records are required for independent measurement."
    ]


def load_shapes(path):
    data = json.loads(path.read_text())
    running = data["steady_running_per_rank"]
    context = data["context_l_time_weighted"]
    share = running["share"]
    if any(not 0 <= fraction <= 1 for fraction in share.values()) or not math.isclose(
        sum(share.values()), 1, abs_tol=0.01
    ):
        raise ValueError("inconsistent running bin proportions")
    buckets = data["graph_buckets"]
    if (
        any(type(bucket) is not int or bucket <= 0 for bucket in buckets)
        or sorted(set(buckets)) != buckets
    ):
        raise ValueError("graph buckets must be positive, unique and sorted")
    rows = [
        {
            "signal": "decode.running_per_rank",
            "population": "retained steady-window log-line summary",
            "unit": "requests",
            **running,
        },
        {
            "signal": "decode.context_length",
            "population": "retained decode request-time-weighted summary",
            "unit": "tokens",
            **context,
        },
        {
            "signal": "decode.verify_rows",
            "population": "rank-local captured graph buckets; multiply by verify tokens per request",
            "unit": "rows",
            "values": {str(bucket): bucket * data["verify_tokens"] for bucket in buckets},
            "attention_dp_ranks": data["attention_dp_ranks"],
        },
    ]
    return rows, [
        "Derives graph rows and checks published shares using the retained shape projection. The source trace and log lines are external."
    ]


def joined_residence(path):
    """Recompute occupancy demand from joined request summaries and rank means."""
    data = json.loads(path.read_text())
    rows = []
    for point in data["points"]:
        seconds = point["measured_window_seconds"]
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid measured window")
        for mapping in point["closure"]:
            stage = point["stages"][mapping["stage"]]
            gauge = point["gauges"][mapping["gauge"]]
            ranks = gauge["rank_means"]
            if (
                not ranks
                or len({rank["rank"] for rank in ranks}) != len(ranks)
                or any(
                    rank["samples"] <= 0 or not math.isfinite(rank["mean"]) or rank["mean"] < 0
                    for rank in ranks
                )
            ):
                raise ValueError("invalid or duplicate rank sample summary")
            if stage["n"] < 0 or not math.isfinite(stage["mean_s"]) or stage["mean_s"] < 0:
                raise ValueError("invalid request cohort summary")
            rate = stage["n"] / seconds
            demand = rate * stage["mean_s"]
            occupancy = sum(rank["mean"] for rank in ranks)
            rows.append(
                {
                    "signal": "joined_stage.residence_closure",
                    "concurrency": point["concurrency"],
                    "stage": mapping["stage"],
                    "gauge": gauge["metric"],
                    "unit": "requests",
                    "request_count": stage["n"],
                    "crossing_rate_per_second": rate,
                    "mean_stage_seconds": stage["mean_s"],
                    "expected_occupancy": demand,
                    "sampled_occupancy": occupancy,
                    "residual_requests": occupancy - demand,
                    "estimated_residence_seconds": occupancy / rate if rate else None,
                    "rank_samples": ranks,
                    "coverage": point["coverage"],
                }
            )
    return rows, [
        "Replays actual retained joined-cohort summaries and rank sample means. The original per-request trace and raw scrape population are necessary for an independent new join.",
        "Each stage and gauge pair retains its own boundary; overlapping PD states cannot be added as disjoint residence intervals.",
    ]


def rank_skew(path, hot, spare):
    """Recompute time-sampled rank imbalance with explicit occupancy thresholds."""
    if not (0 <= spare < hot <= 1):
        raise ValueError("require 0 <= spare < hot <= 1")
    groups = defaultdict(list)
    incomplete = defaultdict(int)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        ranks = [name for name in reader.fieldnames or [] if re.fullmatch(r"rank\d+", name)]
        if not ranks or len(ranks) != len(set(ranks)) or "run" not in (reader.fieldnames or []):
            raise ValueError("expected run and unique rank columns")
        for row in reader:
            identifier = row["run"]
            try:
                values = [float(row[rank]) for rank in ranks]
                if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
                    raise ValueError("invalid occupancy")
            except (ValueError, TypeError):
                incomplete[identifier] += 1
                continue
            groups[identifier].append(values)
    observations = []
    for identifier in sorted(groups.keys() | incomplete.keys()):
        complete = groups[identifier]
        observations.append(
            {
                "signal": "rank.kv_occupancy_skew",
                "run": identifier,
                "unit": "ratio",
                "expected_ranks": ranks,
                "complete_samples": len(complete),
                "incomplete_samples": incomplete[identifier],
                "mean_occupancy_fraction": mean(mean(values) for values in complete)
                if complete
                else None,
                "mean_snapshot_rank_cv": mean(
                    pstdev(values) / mean(values) if sum(values) else 0.0 for values in complete
                )
                if complete
                else None,
                "hot_spare_samples": sum(
                    max(values) > hot and min(values) < spare for values in complete
                ),
                "maximum_rank_occupancy": max(map(max, complete)) if complete else None,
                "hot_threshold": hot,
                "spare_threshold": spare,
            }
        )
    return observations, [
        "Each complete sampled rank snapshot contributes once; all-zero snapshots retain zero coefficient of variation. Missing or invalid ranks are excluded with an explicit count.",
        "The declared occupancy thresholds describe a diagnostic observation and should be matched to the workload and actual rank-local capacity before causal interpretation.",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["closure", "load-shapes", "joined-residence", "rank-skew"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--hot", type=float, default=0.90)
    parser.add_argument("--spare", type=float, default=0.50)
    args = parser.parse_args()
    if args.mode == "rank-skew":
        rows, limitations = rank_skew(args.source, args.hot, args.spare)
    else:
        procedure = {
            "closure": closure,
            "load-shapes": load_shapes,
            "joined-residence": joined_residence,
        }[args.mode]
        rows, limitations = procedure(args.source)
    print(
        json.dumps(
            {
                "schema_version": 1,
                "task": "trace-analysis" if args.mode == "load-shapes" else "queue-residence",
                "boundary": {"mode": "retained-summary-replay"},
                "sources": [str(args.source)],
                "observations": rows,
                "limitations": limitations,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
