#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Analyze rank-local vLLM execute_model step logs within an explicit window.

Give the step logs of one engine instance and role. Rows are counted per rank and per
writing process (the pid in the recorder's steps-r<rank>-<pid>.csv name). A rank whose
selected rows from several processes overlap in time, as when two engine instances share
one step-log directory, is rejected. Sequential processes, such as a restart, are kept.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_analysis import distribution

# The source recorder names each process's log steps-r<rank>-<pid>.csv.
RECORDER_LOG = re.compile(r"steps-r[0-9]+-([0-9]+)\.csv(\.gz)?$")


@dataclass(frozen=True)
class Step:
    rank: str
    wall: float
    cadence_ms: float
    host_execute_ms: float
    dummy: bool
    requests: int
    tokens: int
    decode_requests: int
    new_requests: int
    big_requests: int
    preempted: int
    mode: str
    descriptor_tokens: int | None
    context: int


def parse_step(row):
    if not row["rank"].isascii() or not row["rank"].isdecimal() or row["dummy"] not in {"0", "1"}:
        raise ValueError("invalid step rank or dummy flag")
    desc = row.get("desc_toks")
    step = Step(
        rank=row["rank"],
        wall=float(row["wall"]),
        cadence_ms=float(row["dt_ms"]),
        host_execute_ms=float(row["cpu_ms"]),
        dummy=bool(int(row["dummy"])),
        requests=int(row["reqs"]),
        tokens=int(row["toks"]),
        decode_requests=int(row["n_dec"]),
        new_requests=int(row["n_new"]),
        big_requests=int(row["n_big"]),
        preempted=int(row["n_preempted"]),
        mode=row["mode"],
        descriptor_tokens=int(desc) if desc and desc != "None" else None,
        context=int(row["ctx_sum"]),
    )
    numbers = (
        step.wall,
        step.cadence_ms,
        step.host_execute_ms,
        step.requests,
        step.tokens,
        step.context,
        step.decode_requests,
        step.new_requests,
        step.big_requests,
        step.preempted,
    )
    if any(not math.isfinite(value) or value < 0 for value in numbers):
        raise ValueError("invalid numerical step field")
    if any(
        value > step.requests
        for value in (step.decode_requests, step.new_requests, step.big_requests)
    ):
        raise ValueError("inconsistent scheduled request counts")
    return step


def process_name(path):
    """The writing process: the recorder's pid, or the file itself for other names."""
    match = RECORDER_LOG.search(path.name)
    return match[1] if match else str(path)


def read_steps(paths, start, end):
    steps = defaultdict(list)
    coverage = Counter()
    # Selected rows and their first and last wall time, per rank and process.
    processes = defaultdict(Counter)
    spans = {}
    # Exact duplicate rows can occur within a log or across overlapping archives.
    # Include the rank and the complete row in the identity.
    seen = set()
    for path in paths:
        process = process_name(path)
        opener = gzip.open if path.suffix == ".gz" else open
        header = None
        with opener(path, "rt", encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                if not row:
                    continue
                if row[0] == "#S":
                    header = row[1:]
                    if len(set(header)) != len(header):
                        raise ValueError("duplicate step header field")
                    continue
                if row[0] != "S":
                    continue
                coverage["step_rows"] += 1
                if header is None or len(row) != len(header) + 1:
                    coverage["malformed_rows"] += 1
                    continue
                try:
                    step = parse_step(dict(zip(header, row[1:])))
                except (ValueError, KeyError):
                    coverage["malformed_rows"] += 1
                    continue
                processes[step.rank][process] += 0
                if not start <= step.wall < end:
                    coverage["outside_window"] += 1
                    continue
                key = tuple(row)
                if key in seen:
                    coverage["duplicate_rows"] += 1
                    continue
                seen.add(key)
                steps[step.rank].append(step)
                coverage["selected_rows"] += 1
                processes[step.rank][process] += 1
                first, last = spans.get((step.rank, process), (step.wall, step.wall))
                spans[step.rank, process] = (min(first, step.wall), max(last, step.wall))
    return steps, coverage, processes, spans


def overlapping_processes(spans):
    """Return the first pair of processes whose selected rows overlap in time."""
    latest = None
    for first, last, process in sorted((first, last, process) for process, (first, last) in spans):
        if latest is not None and first <= latest[0]:
            return latest[1], process
        if latest is None or last > latest[0]:
            latest = (last, process)
    return None


def fit(rows, predictors):
    """Fit an intercept and one or two centered predictors; report singular or insufficient fits.

    An exactly determined fit (samples = predictors + 1) has no residual degree of
    freedom and reproduces any data with R² = 1, so it is not reported as available.
    """
    if len(rows) <= len(predictors) + 1:
        return {"samples": len(rows), "available": False, "reason": "insufficient samples"}
    columns = [[getter(row) for row in rows] for _, getter in predictors]
    response = [row.cadence_ms for row in rows]
    centers = [mean(column) for column in columns]
    response_center = mean(response)
    centered = [[value - center for value in column] for column, center in zip(columns, centers)]
    y = [value - response_center for value in response]
    squares = [math.fsum(value * value for value in column) for column in centered]
    if any(value == 0 for value in squares):
        return {"samples": len(rows), "available": False, "reason": "constant predictor"}
    covariance = [math.fsum(a * b for a, b in zip(column, y)) for column in centered]
    if len(centered) == 1:
        coefficients = [covariance[0] / squares[0]]
    else:
        cross = math.fsum(a * b for a, b in zip(*centered))
        determinant = squares[0] * squares[1] - cross * cross
        if determinant <= 1e-10 * squares[0] * squares[1]:
            return {"samples": len(rows), "available": False, "reason": "collinear predictors"}
        coefficients = [
            (covariance[0] * squares[1] - covariance[1] * cross) / determinant,
            (covariance[1] * squares[0] - covariance[0] * cross) / determinant,
        ]
    intercept = response_center - sum(
        coefficient * center for coefficient, center in zip(coefficients, centers)
    )
    errors = [
        observed
        - intercept
        - sum(coefficient * values[index] for coefficient, values in zip(coefficients, columns))
        for index, observed in enumerate(response)
    ]
    unexplained = math.fsum(error * error for error in errors)
    variation = math.fsum(value * value for value in y)
    return {
        "samples": len(rows),
        "available": True,
        "intercept_ms": intercept,
        "coefficients": {name: value for (name, _), value in zip(predictors, coefficients)},
        "r_squared": 1 - unexplained / variation if variation else None,
        "rmse_ms": math.sqrt(unexplained / len(rows)),
    }


def request_bins(rows, width):
    bins = defaultdict(list)
    for row in rows:
        bins[((row.requests - 1) // width) * width + 1].append(row)
    return [
        {
            "min_requests": low,
            "max_requests": low + width - 1,
            "cadence_ms": distribution([row.cadence_ms for row in group]),
            "host_execute_ms": distribution([row.host_execute_ms for row in group]),
            "scheduled_tokens": distribution([row.tokens for row in group]),
            "context_tokens": distribution([row.context for row in group]),
        }
        for low, group in sorted(bins.items())
    ]


def rank_observation(rank, rows, role, min_prefill_tokens, bin_width):
    real = [row for row in rows if not row.dummy and row.requests > 0]
    if role == "d":
        # Exclude new request admission and prefill from the matched decode fit.
        matched = [
            row
            for row in real
            if row.new_requests == 0
            and row.big_requests == 0
            and row.decode_requests == row.requests
            and row.cadence_ms > 0
        ]
        predictors = [
            ("per_request_ms", lambda row: row.requests),
            ("per_million_context_tokens_ms", lambda row: row.context / 1e6),
        ]
    else:
        matched = [row for row in real if row.tokens >= min_prefill_tokens and row.cadence_ms > 0]
        predictors = [("per_million_context_tokens_ms", lambda row: row.context / 1e6)]
    return {
        "signal": f"{role}.step_cadence_by_rank",
        "rank": rank,
        "method": "execute_model entry-to-entry cadence, with separately recorded host execution duration",
        "unit": "ms",
        "population": "real scheduled steps; regression subset described by role and boundary",
        "step_count": len(rows),
        "real_step_count": len(real),
        "dummy_count": sum(row.dummy for row in rows),
        "preempted_requests": sum(row.preempted for row in real),
        "cadence_ms": distribution([row.cadence_ms for row in real if row.cadence_ms > 0]),
        "host_execute_ms": distribution([row.host_execute_ms for row in real]),
        "running_requests": distribution([row.requests for row in real]),
        "scheduled_tokens": distribution([row.tokens for row in real]),
        "graph_modes": dict(sorted(Counter(row.mode for row in real).items())),
        "descriptor_tokens": dict(
            sorted(Counter(str(row.descriptor_tokens) for row in real).items())
        ),
        "matched_step_count": len(matched),
        "matched_step_fit": fit(matched, predictors),
        "matched_request_bins": request_bins(matched, bin_width),
    }


def analyze(paths, *, role, start, end, expected_ranks, min_prefill_tokens=1, bin_width=25):
    if not (math.isfinite(start) and math.isfinite(end) and end > start):
        raise ValueError("invalid measurement window")
    if min_prefill_tokens <= 0 or bin_width <= 0:
        raise ValueError("filter and bin sizes must be positive")
    if (
        not expected_ranks
        or len(set(expected_ranks)) != len(expected_ranks)
        or any(not rank.isascii() or not rank.isdecimal() for rank in expected_ranks)
    ):
        raise ValueError("declare unique numeric expected ranks")
    steps, coverage, processes, spans = read_steps(paths, start, end)
    if not steps.keys() & set(expected_ranks):
        raise ValueError("no steps from the expected ranks in the selected window")
    if unexpected := steps.keys() - set(expected_ranks):
        coverage["unexpected_rank_rows"] = sum(len(steps.pop(rank)) for rank in unexpected)
        coverage["selected_rows"] -= coverage["unexpected_rank_rows"]
    for rank in sorted(steps):
        if pair := overlapping_processes(
            (process, span) for (owner, process), span in spans.items() if owner == rank
        ):
            raise ValueError(
                f"rank {rank} has step rows from processes {pair[0]} and {pair[1]} that "
                "overlap in time; analyze each engine instance's step-log directory separately"
            )
    observations = [
        rank_observation(rank, rows, role, min_prefill_tokens, bin_width)
        for rank, rows in sorted(steps.items())
    ]
    return {
        "schema_version": 1,
        "task": "trace-analysis",
        "boundary": {
            "start_epoch_s": start,
            "end_epoch_s": end,
            "interval": "[start,end)",
            "role": role,
            "min_prefill_tokens": min_prefill_tokens,
            "request_bin_width": bin_width,
        },
        "sources": [str(path) for path in paths],
        "coverage": {
            **coverage,
            "expected_ranks": sorted(expected_ranks),
            "observed_ranks": sorted(steps),
            "missing_ranks": sorted(set(expected_ranks) - steps.keys()),
            "selected_rows_by_rank_process": {
                rank: dict(sorted(processes[rank].items())) for rank in sorted(steps)
            },
        },
        "observations": observations,
        "limitations": [
            "Cadence is host call-to-call time; host execute duration, GPU kernel time and TPOT have separate meanings. The first zero-cadence row is excluded from cadence fits.",
            "Fits use only the declared role-specific matched subset. The D fit selects pure decode steps without newly admitted requests; the P fit selects full steps by the supplied token threshold.",
            "Step counts are not request completions or time-weighted queue occupancy. Rank-local sampled rows, scheduled tokens and graph descriptors retain separate meanings.",
            "Context counts are computed tokens before the step as recorded by the source model runner. MTP, graph and actual load must match when comparing bins or fit coefficients.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--role", choices=("p", "d"), required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--rank", action="append", required=True)
    parser.add_argument("--min-prefill-tokens", type=int, default=1)
    parser.add_argument("--bin-width", type=int, default=25)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        report = analyze(
            args.logs,
            role=args.role,
            start=args.start,
            end=args.end,
            expected_ranks=args.rank,
            min_prefill_tokens=args.min_prefill_tokens,
            bin_width=args.bin_width,
        )
    except (EOFError, OSError, ValueError) as error:
        # A truncated gzip step log ends in EOFError, as in the other diagnostic tools.
        parser.error(str(error))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
