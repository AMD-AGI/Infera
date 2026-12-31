#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay calculations available from retained diagnostic summaries."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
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


def expected_rank_sets(point):
    """Return the declared rank set of each role at one point."""
    declared = point["expected_ranks"]
    if not isinstance(declared, dict) or not declared:
        raise ValueError("declare expected_ranks for each gauge role")
    sets = {}
    for role, ranks in declared.items():
        if (
            not isinstance(ranks, list)
            or not ranks
            or any(type(rank) is not int or rank < 0 for rank in ranks)
            or len(set(ranks)) != len(ranks)
        ):
            raise ValueError(f"invalid expected_ranks for {role}")
        sets[role] = set(ranks)
    return sets


def joined_residence(path, tolerance=None):
    """Recompute occupancy demand from joined request summaries and rank means.

    Each gauge's rank means must cover exactly the declared rank set of its role.
    With a relative tolerance, each pair also reports whether it closes within it.
    """
    data = json.loads(path.read_text())
    rows = []
    for point in data["points"]:
        seconds = point["measured_window_seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("invalid measured window")
        expected = expected_rank_sets(point)
        for mapping in point["closure"]:
            stage = point["stages"][mapping["stage"]]
            gauge = point["gauges"][mapping["gauge"]]
            ranks = gauge["rank_means"]
            if (
                not ranks
                or len({rank["rank"] for rank in ranks}) != len(ranks)
                or any(
                    type(rank["samples"]) is not int
                    or rank["samples"] <= 0
                    or type(rank["mean"]) not in (int, float)
                    or not math.isfinite(rank["mean"])
                    or rank["mean"] < 0
                    for rank in ranks
                )
            ):
                raise ValueError("invalid or duplicate rank sample summary")
            # A missing rank is not a zero; the sum of the remaining means would
            # look like a shorter wait, with or without retained sums to compare.
            if gauge["role"] not in expected:
                raise ValueError(f"no expected_ranks for gauge role {gauge['role']}")
            present = {rank["rank"] for rank in ranks}
            if present != expected[gauge["role"]]:
                raise ValueError(
                    f"{mapping['gauge']} at concurrency {point['concurrency']} has ranks "
                    f"{sorted(present)}, expected {sorted(expected[gauge['role']])}"
                )
            if (
                type(stage["n"]) is not int
                or stage["n"] < 0
                or type(stage["mean_s"]) not in (int, float)
                or not math.isfinite(stage["mean_s"])
                or stage["mean_s"] < 0
            ):
                raise ValueError("invalid request cohort summary")
            rate = stage["n"] / seconds
            demand = rate * stage["mean_s"]
            # fsum is correctly rounded on every Python version; sum() changed in 3.12.
            occupancy = math.fsum(rank["mean"] for rank in ranks)
            residual = occupancy - demand
            relative = residual / occupancy if occupancy else None
            # Cross-check the original stage and gauge summaries, including
            # their pairing, against the recomputed values.
            for record, field, observed in (
                (stage, "cohort_demand", demand),
                (mapping, "cohort_demand", demand),
                (gauge, "sum_rank_means", occupancy),
                (mapping, "sampled_mean", occupancy),
                (mapping, "absolute_delta", residual),
                (mapping, "relative_delta", relative),
            ):
                if field in record and (
                    observed is None or not math.isclose(record[field], observed)
                ):
                    raise ValueError(f"inconsistent retained {field} for {mapping['stage']}")
            row = {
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
                "residual_requests": residual,
                "relative_residual": relative,
                "estimated_residence_seconds": occupancy / rate if rate else None,
                "expected_ranks": sorted(expected[gauge["role"]]),
                "rank_samples": ranks,
                "coverage": point["coverage"],
            }
            if tolerance is not None:
                row["closes_within_tolerance"] = abs(residual) <= tolerance * occupancy
            rows.append(row)
    limitations = [
        "Replays actual retained joined-cohort summaries and rank sample means. The original per-request trace and raw scrape population are necessary for an independent new join.",
        "Each stage and gauge pair retains its own boundary; overlapping PD states cannot be added as disjoint residence intervals.",
        "Every gauge covers exactly its role's declared expected ranks; a missing rank is rejected, not treated as zero. relative_residual divides the residual by the sampled occupancy.",
    ]
    if tolerance is not None:
        limitations.append(
            f"closes_within_tolerance compares each residual with the declared relative tolerance {tolerance}."
        )
    return rows, limitations


def rank_skew(path, hot, spare):
    """Recompute time-sampled rank imbalance with explicit occupancy thresholds.

    A snapshot is one run at one elapsed_seconds value. An exact repeat of a
    snapshot row counts once; a repeat with different rank values is rejected.
    """
    if not (0 <= spare < hot <= 1):
        raise ValueError("require 0 <= spare < hot <= 1")
    snapshots = defaultdict(dict)
    incomplete = Counter()
    duplicates = Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        ranks = [name for name in columns if re.fullmatch(r"rank\d+", name)]
        if (
            not ranks
            or len(ranks) != len(set(ranks))
            or not {"run", "elapsed_seconds"} <= set(columns)
        ):
            raise ValueError("expected run, elapsed_seconds and unique rank columns")
        for line, row in enumerate(reader, 2):
            identifier = row["run"]
            if not isinstance(identifier, str) or not identifier:
                raise ValueError(f"line {line}: missing run identifier")
            try:
                elapsed = float(row["elapsed_seconds"])
                values = [float(row[rank]) for rank in ranks]
                if not math.isfinite(elapsed) or any(
                    not math.isfinite(value) or not 0 <= value <= 1 for value in values
                ):
                    raise ValueError("invalid snapshot time or occupancy")
            except (ValueError, TypeError):
                incomplete[identifier] += 1
                continue
            previous = snapshots[identifier].setdefault(elapsed, values)
            if previous is not values:
                if previous != values:
                    raise ValueError(
                        f"line {line}: conflicting {identifier} snapshot at elapsed_seconds {elapsed}"
                    )
                duplicates[identifier] += 1
    observations = []
    for identifier in sorted(snapshots.keys() | incomplete.keys()):
        complete = list(snapshots[identifier].values())
        observations.append(
            {
                "signal": "rank.kv_occupancy_skew",
                "run": identifier,
                "unit": "ratio",
                "expected_ranks": ranks,
                "complete_samples": len(complete),
                "incomplete_samples": incomplete[identifier],
                "duplicate_samples": duplicates[identifier],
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
        "Each complete sampled rank snapshot contributes once; all-zero snapshots retain zero coefficient of variation. Missing or invalid ranks or snapshot times are excluded with an explicit count. A repeated run and elapsed_seconds row is counted once as a duplicate; a conflicting repeat is rejected.",
        "The declared occupancy thresholds describe a diagnostic observation and should be matched to the workload and actual rank-local capacity before causal interpretation.",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["closure", "load-shapes", "joined-residence", "rank-skew"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--hot", type=float, default=0.90)
    parser.add_argument("--spare", type=float, default=0.50)
    parser.add_argument(
        "--tolerance",
        type=float,
        help="joined-residence: relative closure tolerance; exit 1 if a pair exceeds it",
    )
    args = parser.parse_args()
    if args.mode == "rank-skew" and not 0 <= args.spare < args.hot <= 1:
        parser.error("rank-skew requires 0 <= --spare < --hot <= 1")
    if args.tolerance is not None and (
        args.mode != "joined-residence" or not 0 <= args.tolerance < math.inf
    ):
        parser.error("--tolerance needs joined-residence and a finite nonnegative fraction")
    try:
        if args.mode == "rank-skew":
            rows, limitations = rank_skew(args.source, args.hot, args.spare)
        elif args.mode == "joined-residence":
            rows, limitations = joined_residence(args.source, args.tolerance)
        else:
            procedure = {"closure": closure, "load-shapes": load_shapes}[args.mode]
            rows, limitations = procedure(args.source)
    except KeyError as error:
        parser.error(f"{args.source}: missing field {error}")
    except (OSError, ValueError, TypeError, IndexError, csv.Error) as error:
        parser.error(f"{args.source}: {error}")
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
    return int(any(row.get("closes_within_tolerance") is False for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
