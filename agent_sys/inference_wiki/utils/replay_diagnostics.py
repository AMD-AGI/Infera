#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay calculations available from retained diagnostic summaries."""

import argparse
import json
import math
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["closure", "load-shapes"])
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    procedure = closure if args.mode == "closure" else load_shapes
    rows, limitations = procedure(args.source)
    print(
        json.dumps(
            {
                "schema_version": 1,
                "task": "queue-residence" if args.mode == "closure" else "trace-analysis",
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
