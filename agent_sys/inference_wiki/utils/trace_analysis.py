#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compute workload observations from an AIPerf AgentX request export."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import TypeGuard


def finite(value: object) -> TypeGuard[int | float]:
    return (type(value) is int or type(value) is float) and math.isfinite(value) and value >= 0


def metric(record, name):
    entry = record.get("metrics", {}).get(name)
    value = entry.get("value") if isinstance(entry, dict) else None
    return float(value) if finite(value) else None


@dataclass(frozen=True)
class Request:
    start: float
    end: float
    cancelled: bool | None
    isl: float | None
    osl: float | None
    ttft_s: float | None

    @property
    def decode_start(self):
        if self.ttft_s is not None and self.start + self.ttft_s < self.end:
            return self.start + self.ttft_s
        return None


def read_export(path, phase, latency_unit):
    opener = gzip.open if path.suffix == ".gz" else open
    scale = 1e3 if latency_unit == "ms" else 1.0
    requests = []
    counts = Counter()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            counts["records"] += 1
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("record must be an object")
                metadata = record.get("metadata", {})
                if not isinstance(metadata, dict) or not isinstance(
                    record.get("metrics", {}), dict
                ):
                    raise ValueError("metadata and metrics must be objects")
            except (ValueError, TypeError):
                counts["malformed"] += 1
                continue
            if phase and metadata.get("benchmark_phase") != phase:
                counts["outside_phase"] += 1
                continue
            counts["selected_phase"] += 1
            start = metadata.get("request_start_ns")
            end = metadata.get("request_end_ns")
            if not finite(start) or not finite(end) or end <= start:
                counts["invalid_interval"] += 1
                continue
            ttft = metric(record, "time_to_first_token")
            ttft_s = ttft / scale if ttft is not None else None
            if ttft_s is not None and ttft_s > (end - start) / 1e9:
                counts["invalid_ttft"] += 1
                ttft_s = None
            cancellation = metadata.get("was_cancelled")
            if type(cancellation) is not bool:
                cancellation = None
            requests.append(
                Request(
                    start / 1e9,
                    end / 1e9,
                    cancellation,
                    metric(record, "input_sequence_length"),
                    metric(record, "output_sequence_length"),
                    ttft_s,
                )
            )
    return requests, counts


def distribution(values):
    if not values:
        return {"samples": 0, "mean": None, "p10": None, "p50": None, "p90": None, "p99": None}
    ordered = sorted(values)
    summary = {"samples": len(ordered), "mean": mean(ordered)}
    # Use the observed sample at the nearest rank, with a one-based rank.
    for percentile in (10, 50, 90, 99):
        index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
        summary[f"p{percentile}"] = ordered[index]
    return summary


def time_integrals(requests, start, end):
    request_seconds = decode_seconds = context_seconds = context_known_seconds = 0.0
    for request in requests:
        request_seconds += max(0, min(end, request.end) - max(start, request.start))
        first_token = request.decode_start
        if first_token is None:
            continue
        left, right = max(start, first_token), min(end, request.end)
        duration = right - left
        if duration <= 0:
            continue
        decode_seconds += duration
        if request.isl is not None and request.osl is not None:
            # This interpolates the client tokens across decode elapsed
            # time, as in the archived agentx_context_load.py method.
            context_seconds += request.isl * duration + request.osl * duration * (
                (left - first_token) + (right - first_token)
            ) / (2 * (request.end - first_token))
            context_known_seconds += duration
    return request_seconds, decode_seconds, context_seconds, context_known_seconds


def observe_window(requests, start, end, gpus=None):
    arrivals = [request for request in requests if start <= request.start < end]
    completions = [request for request in requests if start < request.end <= end]
    known_cancelled = sum(request.cancelled is True for request in completions)
    known_non_cancelled = sum(request.cancelled is False for request in completions)
    span = end - start
    request_seconds, decode_seconds, context_seconds, known_context_seconds = time_integrals(
        requests, start, end
    )
    observations = [
        {
            "signal": "client.arrivals",
            "population": "requests started inside the window",
            "unit": "requests",
            "count": len(arrivals),
            "per_second": len(arrivals) / span,
        },
        {
            "signal": "client.ends",
            "population": "requests ended inside the window, regardless of success",
            "unit": "requests",
            "count": len(completions),
            "per_second": len(completions) / span,
            "cancelled": known_cancelled,
            "non_cancelled": known_non_cancelled,
            "unknown_cancellation": len(completions) - known_cancelled - known_non_cancelled,
        },
        {
            "signal": "client.isl",
            "population": "arrival cohort, available input lengths",
            "unit": "tokens",
            "possible_samples": len(arrivals),
            **distribution([r.isl for r in arrivals if r.isl is not None]),
        },
        {
            "signal": "client.osl",
            "population": "end cohort, available output lengths",
            "unit": "tokens",
            "possible_samples": len(completions),
            **distribution([r.osl for r in completions if r.osl is not None]),
        },
        {
            "signal": "client.ttft",
            "population": "end cohort, available valid first token latencies",
            "unit": "s",
            "possible_samples": len(completions),
            **distribution([r.ttft_s for r in completions if r.ttft_s is not None]),
        },
        {
            "signal": "client.request_duration",
            "population": "end cohort, valid lifetimes",
            "unit": "s",
            **distribution([r.end - r.start for r in completions]),
        },
        {
            "signal": "client.in_flight",
            "population": "overlapping valid request lifetimes",
            "unit": "requests",
            "time_weighted_mean": request_seconds / span,
        },
        {
            "signal": "client.decode_concurrency",
            "population": "overlapping first-token to request-end intervals",
            "unit": "requests",
            "time_weighted_mean": decode_seconds / span,
        },
        {
            "signal": "client.decode_context",
            "population": "estimated decode intervals with both token lengths",
            "unit": "tokens",
            "coverage": {
                "decode_request_seconds": decode_seconds,
                "length_known_request_seconds": known_context_seconds,
            },
            "time_weighted_sum_context": context_seconds / span if known_context_seconds else None,
            "mean_context_per_known_request": (
                context_seconds / known_context_seconds if known_context_seconds else None
            ),
            "method": "linear interpolation of output tokens over observed decode elapsed time",
        },
    ]
    if gpus is not None:
        tokens = [r for r in completions if r.isl is not None and r.osl is not None]
        noncancelled = [r for r in tokens if r.cancelled is False]
        for name, cohort, population in (
            ("all_end_records", tokens, len(completions)),
            ("noncancelled_end_records", noncancelled, known_non_cancelled),
        ):
            # A partial sum over the whole interval understates throughput.
            complete = len(cohort) == population
            input_tokens = sum(r.isl for r in cohort) if complete else None
            output_tokens = sum(r.osl for r in cohort) if complete else None
            observations.append(
                {
                    "signal": f"client.{name}_token_rate",
                    "method": "sum recorded lengths for the end cohort divided by declared measurement seconds and GPUs",
                    "unit": "tokens/s/GPU",
                    "records_with_both_lengths": len(cohort),
                    "possible_records": population,
                    "complete_length_coverage": complete,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens_per_second_per_gpu": (input_tokens + output_tokens) / span / gpus
                    if input_tokens is not None and output_tokens is not None
                    else None,
                    "output_tokens_per_second_per_gpu": output_tokens / span / gpus
                    if output_tokens is not None
                    else None,
                }
            )
    return observations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_export", type=Path)
    parser.add_argument("--phase", default="profiling")
    parser.add_argument("--latency-unit", choices=["ms", "s"], required=True)
    parser.add_argument("--start", type=float, help="UTC epoch seconds")
    parser.add_argument("--end", type=float, help="UTC epoch seconds")
    parser.add_argument("--bin-seconds", type=float)
    parser.add_argument(
        "--gpus", type=int, help="also calculate observed end-cohort token rates per declared GPU"
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        requests, counts = read_export(args.profile_export, args.phase, args.latency_unit)
    except (EOFError, OSError, ValueError) as error:
        # A truncated gzip export ends in EOFError, as in the other diagnostic tools.
        parser.error(str(error))
    if not requests:
        parser.error("no valid request intervals in selected phase")
    observed_start, observed_end = min(r.start for r in requests), max(r.end for r in requests)
    start = observed_start if args.start is None else args.start
    end = observed_end if args.end is None else args.end
    if not finite(start) or not finite(end) or end <= start:
        parser.error("the window must be finite and positive")
    if args.bin_seconds is not None and (not finite(args.bin_seconds) or args.bin_seconds <= 0):
        parser.error("--bin-seconds must be positive")
    if args.gpus is not None and args.gpus <= 0:
        parser.error("--gpus must be positive")

    report = {
        "schema_version": 1,
        "task": "trace-analysis",
        "boundary": {
            "start_epoch_s": start,
            "end_epoch_s": end,
            "phase": args.phase,
            "arrival_interval": "[start,end)",
            "end_interval": "(start,end]",
            "ttft_input_unit": args.latency_unit,
        },
        "sources": [str(args.profile_export)],
        "coverage": dict(counts),
        "observations": observe_window(requests, start, end, args.gpus),
        "limitations": [
            "Only observed request intervals are included; missing exports and in-flight work outside coverage remain unknown.",
            "Request ends and non-cancelled records do not establish benchmark success or goodput.",
            "Decode intervals are a client-side proxy; context length assumes uniform output-token arrival.",
        ],
    }
    if args.gpus is not None:
        report["boundary"]["declared_gpus"] = args.gpus
        report["limitations"].append(
            "End-cohort token rates use the selected interval and available lengths. Official scoring additionally requires the benchmark's success, duration and token-accounting policy."
        )
    if args.bin_seconds:
        bins = []
        left = start
        while left < end:
            right = min(left + args.bin_seconds, end)
            if right <= left:
                parser.error("--bin-seconds is too small for the epoch precision")
            bins.append(
                {
                    "start_epoch_s": left,
                    "end_epoch_s": right,
                    "observations": observe_window(requests, left, right, args.gpus),
                }
            )
            left = right
        report["bins"] = bins
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
