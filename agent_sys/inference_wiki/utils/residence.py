#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Estimate queue residence from regular scrapes (adapted from the archived PD handbook)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

GAUGES = {
    ("prefill", "num_queue_reqs"): "P queue (wait for prefill)",
    ("prefill", "num_prefill_bootstrap_queue_reqs"): "P bootstrap",
    ("prefill", "num_running_reqs"): "P forward/chunking",
    ("prefill", "num_prefill_inflight_queue_reqs"): "P KV send (inflight)",
    ("decode", "num_decode_prealloc_queue_reqs"): "D prealloc (admission wait)",
    ("decode", "num_decode_transfer_queue_reqs"): "D transfer queue",
    ("decode", "num_queue_reqs"): "D waiting (arrived, not batched)",
    ("decode", "num_running_reqs"): "D running (decode)",
}
USAGE = [("prefill", "token_usage"), ("prefill", "cache_hit_rate"), ("decode", "token_usage")]


def read_window(path: Path, start: float, end: float):
    snapshots = defaultdict(lambda: defaultdict(dict))
    scrapes = defaultdict(set)
    missing_identity = Counter()
    with path.open() as file:
        for number, line in enumerate(file, 1):
            timestamp, role, rank, metric, text = line.rstrip("\n").split("\t")
            timestamp = float(timestamp)
            role_scrapes = scrapes[role]
            if not start <= timestamp <= end:
                continue
            role_scrapes.add(timestamp)
            if metric == "_error":
                continue
            if rank == "-":
                missing_identity[role] += 1
                continue
            value = float(text)
            row = snapshots[(role, metric)][timestamp]
            previous = row.get(rank, math.nan)
            if math.isfinite(previous) and math.isfinite(value) and previous != value:
                raise ValueError(
                    f"line {number}: conflicting {role} {metric} entries for rank {rank}"
                )
            row[rank] = value if math.isfinite(value) else previous
    return snapshots, scrapes, missing_identity


def print_estimates(
    snapshots: dict,
    scrapes: dict,
    visits_per_second: float,
    expected: dict[str, set[str]] | None = None,
    rates: dict[tuple[str, str], float] | None = None,
    observations: list[dict] | None = None,
) -> set[str]:
    observed = defaultdict(set)
    for key in GAUGES:
        for row in snapshots.get(key, {}).values():
            observed[key[0]].update(row)
    populations = {**observed, **(expected or {})}
    roles_with_estimates = set()
    for (role, metric), name in GAUGES.items():
        if role not in scrapes:
            continue
        grouped = snapshots.get((role, metric), {})
        ranks = populations.get(role, set())
        complete = [
            row
            for row in grouped.values()
            if row.keys() == ranks
            and all(math.isfinite(value) and value >= 0 for value in row.values())
        ]
        totals = [sum(row.values()) for row in complete]
        total_scrapes = len(scrapes[role])
        rate = (rates or {}).get((role, metric), visits_per_second)
        if observations is not None:
            # The report retains missing and partial samples. Queue values on
            # different roles may refer to the same waiting requests.
            observations.append(
                {
                    "signal": f"{role}.{metric}",
                    "role": role,
                    "ranks": sorted(ranks),
                    "complete_scrapes": len(totals),
                    "total_scrapes": total_scrapes,
                    "mean_occupancy_requests": mean(totals) if totals else None,
                    "max_occupancy_requests": max(totals) if totals else None,
                    "fraction_nonempty": sum(value > 0 for value in totals) / len(totals)
                    if totals
                    else None,
                    "residence_seconds": mean(totals) / rate if totals else None,
                    "crossing_rate_per_second": rate,
                    "rank_mean_occupancy_requests": {
                        rank: mean(row[rank] for row in complete) for rank in sorted(ranks)
                    }
                    if complete
                    else {},
                    "rank_fraction_nonempty": {
                        rank: sum(row[rank] > 0 for row in complete) / len(complete)
                        for rank in sorted(ranks)
                    }
                    if complete
                    else {},
                }
            )
        coverage = (
            f"complete={len(totals)}/{total_scrapes}  expected_ranks={','.join(sorted(ranks))}"
        )
        if not totals:
            print(f"{name:34s} unavailable (no complete rank samples)  {coverage}")
            continue
        roles_with_estimates.add(role)
        occupancy = mean(totals)
        print(
            f"{name:34s} mean_sum={occupancy:6.2f}  residence={occupancy / rate:6.2f} s  "
            f"max_sum={max(totals):.0f}  {coverage}"
        )
    return roles_with_estimates


def print_usage(snapshots: dict, start: float, observations: list[dict] | None = None) -> None:
    for role, metric in USAGE:
        vals = defaultdict(list)
        for row in snapshots.get((role, metric), {}).values():
            for rank, value in row.items():
                if math.isfinite(value):
                    vals[rank].append(value)
        if vals:
            if observations is not None:
                observations.append(
                    {
                        "signal": f"{role}.{metric}",
                        "role": role,
                        "rank_values": {
                            rank: {"mean": mean(values), "max": max(values), "samples": len(values)}
                            for rank, values in sorted(vals.items())
                        },
                        "unit": "ratio",
                    }
                )
            print(
                f"{role} {metric:15s} mean "
                + " ".join(f"{rank}:{mean(values):.2f}" for rank, values in sorted(vals.items()))
                + " | max "
                + " ".join(f"{rank}:{max(values):.2f}" for rank, values in sorted(vals.items()))
            )
    used = snapshots.get(("prefill", "hicache_host_used_tokens"), {})
    capacity = snapshots.get(("prefill", "hicache_host_total_tokens"), {})
    full = {}
    for timestamp, usage_row in sorted(used.items()):
        for rank, value in usage_row.items():
            total = capacity.get(timestamp, {}).get(rank, 0)
            if total > 0 and value / total >= 0.999:
                full.setdefault(rank, (timestamp - start) / 60)
    if used and capacity:
        print(
            "prefill host pool >=99.9% full first at (from window start):",
            {rank: f"{minutes:.0f}min" for rank, minutes in full.items()} or "never observed",
        )
        if observations is not None:
            observations.append(
                {
                    "signal": "prefill.hicache_host_pool_first_near_full",
                    "role": "prefill",
                    "threshold_ratio": 0.999,
                    "first_minutes_by_rank": full,
                    "unit": "min",
                }
            )


def sample_cadence(scrapes):
    cadence = {}
    for role, values in scrapes.items():
        times = sorted(values)
        intervals = [b - a for a, b in zip(times, times[1:])]
        cadence[role] = {
            "count": len(times),
            "interval_seconds_min": min(intervals) if intervals else None,
            "interval_seconds_max": max(intervals) if intervals else None,
        }
    return cadence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tsv", type=Path)
    parser.add_argument("date")
    parser.add_argument("start_utc")
    parser.add_argument("end_utc")
    parser.add_argument("visits_per_second", type=float)
    parser.add_argument(
        "--expect-ranks", metavar="ROLE=RANK[,RANK...]", action="append", default=[]
    )
    parser.add_argument(
        "--rate",
        metavar="ROLE.METRIC=VISITS_PER_SECOND",
        action="append",
        default=[],
        help="declare a crossing rate for a particular queue boundary",
    )
    parser.add_argument(
        "--json", type=Path, help="write structured observations, including coverage"
    )
    args = parser.parse_args()
    if not math.isfinite(args.visits_per_second) or args.visits_per_second <= 0:
        parser.error("visits_per_second must be positive and finite")
    try:
        start, end = (
            dt.datetime.fromisoformat(f"{args.date}T{value}+00:00").timestamp()
            for value in (args.start_utc, args.end_utc)
        )
        if end <= start:
            parser.error("end_utc must be after start_utc on the same date")
        snapshots, scrapes, missing_identity = read_window(args.tsv, start, end)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    expected = {}
    for entry in args.expect_ranks:
        role, _, names = entry.partition("=")
        ranks = names.split(",")
        if (
            role not in {"prefill", "decode"}
            or role in expected
            or not all(rank.isascii() and rank.isdecimal() for rank in ranks)
        ):
            parser.error("--expect-ranks needs unique prefill/decode roles and numeric rank IDs")
        expected[role] = set(ranks)
        scrapes.setdefault(role, set())

    rates = {}
    for entry in args.rate:
        key, _, rate_string = entry.partition("=")
        role, _, metric = key.partition(".")
        try:
            rate = float(rate_string)
        except ValueError:
            parser.error("--rate needs ROLE.METRIC=VISITS_PER_SECOND")
        if (
            (role, metric) not in GAUGES
            or (role, metric) in rates
            or not math.isfinite(rate)
            or rate <= 0
        ):
            parser.error(
                "--rate needs a unique supported queue boundary and a positive finite rate"
            )
        rates[(role, metric)] = rate

    for role, count in sorted(missing_identity.items()):
        print(f"{role}: discarded {count} rows with unknown rank identity", file=sys.stderr)
    observations = []
    estimated = print_estimates(
        snapshots, scrapes, args.visits_per_second, expected, rates, observations
    )
    print_usage(snapshots, start, observations)
    missing = (scrapes.keys() & {"prefill", "decode"}) - estimated
    if args.json:
        report = {
            "schema_version": 1,
            "task": "queue-residence",
            "boundary": {"start_epoch_s": start, "end_epoch_s": end, "clock": "UTC"},
            "sources": [str(args.tsv)],
            "observations": observations,
            "coverage": {
                "unknown_rank_rows": dict(missing_identity),
                "missing_roles": sorted(missing),
                "scrapes": sample_cadence(scrapes),
            },
            "limitations": [
                "Residence assumes the declared stable crossing rate and matching queue population.",
                "Means use complete regular scrapes; examine sample cadence and missing-rank coverage.",
                "Queue states may overlap across roles; corroborate with resource measurements.",
            ],
        }
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not estimated:
        print("no usable prefill or decode queue samples in the requested window", file=sys.stderr)
        return 2
    if missing:
        print(f"no usable queue samples for: {', '.join(sorted(missing))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
