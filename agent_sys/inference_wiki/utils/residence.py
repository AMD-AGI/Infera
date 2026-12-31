#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Estimate queue residence from regular scrapes (adapted from the archived PD handbook)."""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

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
VLLM_GAUGES = {
    ("prefill", "num_requests_waiting"): "P waiting (vLLM)",
    ("prefill", "num_requests_running"): "P running (vLLM)",
    ("decode", "num_requests_waiting"): "D waiting (vLLM)",
    ("decode", "num_requests_running"): "D running (vLLM)",
    ("prefill", 'num_requests_waiting_by_reason[reason="capacity"]'): "P capacity wait",
    ("prefill", 'num_requests_waiting_by_reason[reason="deferred"]'): "P deferred wait",
    ("decode", 'num_requests_waiting_by_reason[reason="capacity"]'): "D capacity wait",
    ("decode", 'num_requests_waiting_by_reason[reason="deferred"]'): "D deferred wait",
    ("decode", 'num_requests_kv_fetch_by_stage[stage="waiting_to_start"]'): "D KV fetch waiting",
    ("decode", 'num_requests_kv_fetch_by_stage[stage="in_progress"]'): "D KV fetch active",
    (
        "decode",
        'num_requests_kv_fetch_by_stage[stage="completed_waiting"]',
    ): "D KV fetch completed waiting",
}
VLLM_USAGE = [
    ("prefill", "kv_cache_usage_perc"),
    ("decode", "kv_cache_usage_perc"),
    ("prefill", "kv_offload_cpu_cache_usage_perc"),
]
# vLLM v1 observes each request_{queue,prefill,decode}_time histogram of a role when a
# request finishes on that role (v0.34.0 vllm/v1/metrics/loggers.py), so every one of their
# count deltas is the role's finished-request rate. A main gauge takes the rate of its
# matching histogram, listed first, and otherwise of another such counter of the same role.
VLLM_COUNTER_RATES = (
    ("prefill", "num_requests_waiting", ("queue", "prefill", "decode")),
    ("decode", "num_requests_waiting", ("queue", "prefill", "decode")),
    ("decode", "num_requests_running", ("decode", "queue", "prefill")),
    ("prefill", "num_requests_running", ("prefill", "queue", "decode")),
)


def rank_cv(values):
    """Population coefficient of variation of one rank snapshot; an all-zero snapshot is 0."""
    values = list(values)
    return pstdev(values) / mean(values) if sum(values) > 0 else 0.0


def read_window(path: Path, start: float, end: float):
    snapshots = defaultdict(lambda: defaultdict(dict))
    scrapes = defaultdict(set)
    missing_identity = Counter()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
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


def complete_samples(samples, ranks):
    return [
        (timestamp, row)
        for timestamp, row in sorted(samples.items())
        if row.keys() == ranks
        and all(math.isfinite(value) and value >= 0 for value in row.values())
    ]


def print_estimates(
    snapshots: dict,
    scrapes: dict,
    visits_per_second: float,
    expected: dict[str, set[str]] | None = None,
    rates: dict[tuple[str, str], float | None] | None = None,
    observations: list[dict] | None = None,
    gauges: dict | None = None,
    sources: dict[tuple[str, str], str] | None = None,
) -> set[str]:
    gauges = GAUGES if gauges is None else gauges
    observed = defaultdict(set)
    for key in gauges:
        for row in snapshots.get(key, {}).values():
            observed[key[0]].update(row)
    populations = {**observed, **(expected or {})}
    roles_with_estimates = set()
    for (role, metric), name in gauges.items():
        if role not in scrapes:
            continue
        grouped = snapshots.get((role, metric), {})
        ranks = populations.get(role, set())
        complete = [row for _, row in complete_samples(grouped, ranks)]
        totals = [sum(row.values()) for row in complete]
        total_scrapes = len(scrapes[role])
        # Reason and transfer substates can be subsets of a parent queue.
        # Their independent visit rate must be identified before estimating W.
        rate = (rates or {}).get((role, metric), None if "[" in metric else visits_per_second)
        source = (sources or {}).get((role, metric), None if "[" in metric else "visits_per_second")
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
                    "residence_seconds": mean(totals) / rate if totals and rate else None,
                    "crossing_rate_per_second": rate,
                    # --rate, the worker counter delta that supplied the rate, or the
                    # positional visits_per_second; null when no rate is declared.
                    "crossing_rate_source": source,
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
                    "mean_snapshot_rank_cv": mean(rank_cv(row.values()) for row in complete)
                    if complete
                    else None,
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
        residence = (
            f"{occupancy / rate:6.2f} s" if rate else "unavailable (undeclared crossing rate)"
        )
        print(
            f"{name:34s} mean_sum={occupancy:6.2f}  residence={residence}  max_sum={max(totals):.0f}  {coverage}"
        )
    return roles_with_estimates


def print_usage(
    snapshots: dict, start: float, observations: list[dict] | None = None, usage=None, expected=None
) -> None:
    for role, metric in USAGE if usage is None else usage:
        vals = defaultdict(list)
        for row in snapshots.get((role, metric), {}).values():
            for rank, value in row.items():
                if math.isfinite(value):
                    vals[rank].append(value)
        if vals:
            if observations is not None:
                expected_ranks = (expected or {}).get(role, set(vals))
                complete = [
                    row
                    for row in snapshots.get((role, metric), {}).values()
                    if set(row) == expected_ranks
                    and all(math.isfinite(v) and v >= 0 for v in row.values())
                ]
                observations.append(
                    {
                        "signal": f"{role}.{metric}",
                        "role": role,
                        "rank_values": {
                            rank: {"mean": mean(values), "max": max(values), "samples": len(values)}
                            for rank, values in sorted(vals.items())
                        },
                        "unit": "ratio",
                        "complete_rank_snapshots": len(complete),
                        "expected_ranks": sorted(expected_ranks),
                        "mean_snapshot_rank_cv": mean(rank_cv(row.values()) for row in complete)
                        if complete
                        else None,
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


def counter_observations(snapshots, expected):
    """Use first/last complete rank samples, preserving counter resets and spans."""
    result = []
    for (role, metric), samples in sorted(snapshots.items()):
        base = metric.split("[", 1)[0]
        if not base.endswith(("_total", "_count", "_sum")):
            continue
        ranks = expected.get(role) or {rank for row in samples.values() for rank in row}
        complete = complete_samples(samples, ranks)
        # A partial scrape can expose a reset even if that counter has
        # already passed its old value by the next complete scrape.
        previous = {}
        reset = False
        for timestamp, row in sorted(samples.items()):
            if not complete or not complete[0][0] <= timestamp <= complete[-1][0]:
                continue
            for rank, value in row.items():
                if rank in ranks and math.isfinite(value) and value >= 0:
                    reset |= value < previous.get(rank, 0)
                    previous[rank] = value
        span = complete[-1][0] - complete[0][0] if len(complete) >= 2 else 0
        delta = (
            sum(complete[-1][1][rank] - complete[0][1][rank] for rank in ranks)
            if span and not reset
            else None
        )
        result.append(
            {
                "signal": f"{role}.{metric}.delta",
                "role": role,
                "expected_ranks": sorted(ranks),
                "complete_samples": len(complete),
                "counter_reset": reset,
                "span_seconds": span,
                "start_epoch_s": complete[0][0] if complete else None,
                "end_epoch_s": complete[-1][0] if complete else None,
                "delta": delta,
                "per_second": delta / span if delta is not None and span else None,
                "method": "first/last complete rank counter samples; reject observed resets",
            }
        )
    return result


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
    parser.add_argument("tsv", type=Path, help="plain TSV or gzip-compressed TSV (.gz)")
    parser.add_argument("date")
    parser.add_argument("start_utc")
    parser.add_argument("end_utc")
    parser.add_argument("visits_per_second", type=float)
    parser.add_argument("--engine", choices=("sglang", "vllm"), default="sglang")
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
    gauges = GAUGES if args.engine == "sglang" else VLLM_GAUGES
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
    except (EOFError, OSError, ValueError) as exc:
        parser.error(str(exc))

    expected = {}
    for entry in args.expect_ranks:
        role, _, names = entry.partition("=")
        ranks = names.split(",")
        if (
            role not in {"prefill", "decode"}
            or role in expected
            or len(set(ranks)) != len(ranks)
            or not all(rank.isascii() and rank.isdecimal() for rank in ranks)
        ):
            parser.error("--expect-ranks needs unique prefill/decode roles and numeric rank IDs")
        expected[role] = set(ranks)
        scrapes.setdefault(role, set())

    rates = {}
    for entry in args.rate:
        # A reason or stage label has its own '=' inside the metric name.
        key, _, rate_string = entry.rpartition("=")
        role, _, metric = key.partition(".")
        try:
            rate = float(rate_string)
        except ValueError:
            parser.error("--rate needs ROLE.METRIC=VISITS_PER_SECOND")
        if (
            (role, metric) not in gauges
            or (role, metric) in rates
            or not math.isfinite(rate)
            or rate <= 0
        ):
            parser.error(
                "--rate needs a unique supported queue boundary and a positive finite rate"
            )
        rates[(role, metric)] = rate
    sources = dict.fromkeys(rates, "--rate")

    for role, count in sorted(missing_identity.items()):
        print(f"{role}: discarded {count} rows with unknown rank identity", file=sys.stderr)
    observations = []
    if args.engine == "vllm":
        # A missing counter rank cannot be treated as a smaller population
        # and then combined with a full-rank gauge (or vice versa).
        observed = defaultdict(set)
        for (role, _), samples in snapshots.items():
            for row in samples.values():
                observed[role].update(row)
        expected = {**observed, **expected}
        counters = counter_observations(snapshots, expected)
        observations.extend(counters)
        by_signal = {row["signal"]: row for row in counters}
        for role, metric, histograms in VLLM_COUNTER_RATES:
            measured = {}
            for histogram in histograms:
                measured = by_signal.get(f"{role}.request_{histogram}_time_seconds_count.delta", {})
                if measured:
                    break
            if measured:
                rate = measured["per_second"]
                queue = complete_samples(snapshots.get((role, metric), {}), expected[role])
                aligned_window = (
                    queue
                    and queue[0][0] == measured["start_epoch_s"]
                    and queue[-1][0] == measured["end_epoch_s"]
                )
                # Do not silently replace an invalid worker counter with a
                # global rate. An explicit boundary override is still valid.
                rates.setdefault((role, metric), rate if aligned_window and rate else None)
                sources.setdefault((role, metric), measured["signal"])
            # The histogram mean always comes from the matching histogram.
            histogram = histograms[0]
            count = by_signal.get(f"{role}.request_{histogram}_time_seconds_count.delta", {})
            total = by_signal.get(f"{role}.request_{histogram}_time_seconds_sum.delta", {})
            aligned = (
                count.get("delta")
                and total.get("delta") is not None
                and count.get("start_epoch_s") == total.get("start_epoch_s")
                and count.get("end_epoch_s") == total.get("end_epoch_s")
            )
            if aligned:
                observations.append(
                    {
                        "signal": f"{role}.{histogram}_histogram_mean",
                        "unit": "s",
                        "count": count["delta"],
                        "mean": total["delta"] / count["delta"],
                        "span_seconds": count["span_seconds"],
                        "start_epoch_s": count["start_epoch_s"],
                        "end_epoch_s": count["end_epoch_s"],
                        "method": "matched count/sum counter deltas",
                    }
                )
    estimated = print_estimates(
        snapshots, scrapes, args.visits_per_second, expected, rates, observations, gauges, sources
    )
    print_usage(
        snapshots, start, observations, VLLM_USAGE if args.engine == "vllm" else USAGE, expected
    )
    missing = (scrapes.keys() & {"prefill", "decode"}) - estimated
    if args.json:
        report = {
            "schema_version": 1,
            "task": "queue-residence",
            "boundary": {
                "start_epoch_s": start,
                "end_epoch_s": end,
                "clock": "UTC",
                "engine": args.engine,
            },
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
        if args.engine == "vllm":
            report["limitations"].append(
                "For vLLM each request_*_time histogram of a role counts the requests that finish on that role. A main queue divides by its role's finished-request rate, from the matching histogram count (waiting: queue, P running: prefill, D running: decode) or else another count of that role; crossing_rate_source names it. A worker counter with missing ranks, zero crossings, a reset or a different gauge span cannot establish residence. A queue-specific --rate overrides the counter. The general rate applies only to main queues of a role without such a counter. Nested states require their own rates."
            )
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
