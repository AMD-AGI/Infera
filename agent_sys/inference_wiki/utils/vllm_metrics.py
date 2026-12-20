#!/usr/bin/env python3
"""Read AIPerf server metric exports using explicit PD endpoint/rank mappings."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result >= 0 else None


def read_metrics(path):
    """AIPerf exports separate gauge, counter and histogram CSV sections."""
    rows = []
    coverage = Counter()
    header = None
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if not row or row[0].startswith("#"):
                continue
            if row[0] == "Endpoint":
                header = row
                continue
            if header is None or len(row) != len(header):
                coverage["malformed_rows"] += 1
                continue
            item = dict(zip(header, row))
            kind = item.get("Type")
            if kind in {"gauge", "counter", "histogram"}:
                rows.append(item)
                coverage[kind] += 1
    return rows, coverage


def mapped_metrics(rows, endpoints):
    expected = defaultdict(set)
    for endpoint, mapping in endpoints.items():
        role = mapping["role"]
        ranks = mapping["ranks"]
        if role not in {"p", "d", "router"} or not ranks or len(set(ranks)) != len(ranks):
            raise ValueError(f"invalid role/rank mapping for {endpoint}")
        expected[role].update(f"{endpoint}/{rank}" for rank in ranks)

    grouped = defaultdict(list)
    ignored = Counter()
    for row in rows:
        endpoint = row["Endpoint"]
        mapping = endpoints.get(endpoint)
        if mapping is None:
            ignored["unmapped_endpoint"] += 1
            continue
        role = mapping["role"]
        # Router-proxied worker metrics also appear in some exports. Use the
        # original worker endpoint once, and keep the router's own metrics.
        if role == "router" and not row["Metric"].startswith("infera_"):
            ignored["router_worker_mirror"] += 1
            continue
        rank = row.get("engine", "") if role != "router" else mapping["ranks"][0]
        identity = f"{endpoint}/{rank}"
        if identity not in expected[role]:
            ignored["unmapped_rank"] += 1
            continue
        grouped[role, row["Type"], row["Metric"]].append((identity, row))
    return grouped, expected, ignored


def rank_values(rows, expected, fields):
    values = {}
    duplicates = set()
    for rank, row in rows:
        if rank in values:
            duplicates.add(rank)
        values[rank] = {field: number(row.get(field)) for field in fields}
    complete = (
        set(values) == expected
        and not duplicates
        and all(all(value is not None for value in row.values()) for row in values.values())
    )
    return values, complete, sorted(duplicates)


def histogram_quantiles(rows):
    """Merge cumulative bucket counts only when all bucket layouts agree."""
    total = Counter()
    bounds = None
    for _, row in rows:
        try:
            buckets = {
                float(bound): float(count)
                for bound, count in (pair.split("=") for pair in row["buckets"].split(";"))
            }
        except (KeyError, ValueError):
            return {}
        ordered = sorted(buckets)
        counts = [buckets[bound] for bound in ordered]
        if (
            not ordered
            or ordered[-1] != math.inf
            or any(math.isnan(bound) or bound < 0 for bound in ordered)
            or any(not math.isfinite(count) or count < 0 for count in counts)
            or counts != sorted(counts)
            or counts[-1] != number(row.get("count"))
            or (bounds is not None and ordered != bounds)
        ):
            return {}
        bounds = ordered
        total.update(buckets)
    if not bounds or total[math.inf] == 0:
        return {}

    result = {}
    for percentile in (50, 90, 99):
        target = total[math.inf] * percentile / 100
        prior_bound, prior_count = 0.0, 0.0
        for bound in bounds:
            count = total[bound]
            if count >= target:
                result[f"p{percentile}_estimate"] = (
                    prior_bound
                    + (bound - prior_bound) * (target - prior_count) / (count - prior_count)
                    if math.isfinite(bound) and count > prior_count
                    else None
                )
                break
            prior_bound, prior_count = bound, count
    return result


def gauge_observation(role, metric, rows, expected):
    values, complete, duplicates = rank_values(rows, expected, ("avg",))
    result = {
        "signal": f"{role}.{metric}",
        "method": "exported sampled gauge mean by rank",
        "unit": "ratio" if metric == "vllm:kv_cache_usage_perc" else "requests",
        "rank_values": values,
        "expected_ranks": sorted(expected),
        "duplicate_ranks": duplicates,
        "complete_rank_coverage": complete,
    }
    if result["unit"] == "requests":
        result["mean_sum"] = sum(value["avg"] for value in values.values()) if complete else None
    return result


def histogram_observation(role, metric, rows, expected):
    values, complete, duplicates = rank_values(rows, expected, ("count", "sum", "count_rate"))
    count = sum(value["count"] for value in values.values()) if complete else None
    rate = sum(value["count_rate"] for value in values.values()) if complete else None
    total = sum(value["sum"] for value in values.values()) if complete else None
    return {
        "signal": f"{role}.{metric}",
        "method": "sum/count pooled across actual worker ranks; bucket estimates when compatible",
        "unit": "s",
        "rank_values": values,
        "expected_ranks": sorted(expected),
        "duplicate_ranks": duplicates,
        "complete_rank_coverage": complete,
        "count": count,
        "crossing_rate_per_second": rate,
        "mean": total / count if count and total is not None else None,
        "implied_counter_window_s": count / rate if count is not None and rate else None,
        **(histogram_quantiles(rows) if complete else {}),
    }


def prompt_observation(role, rows, expected):
    grouped = defaultdict(list)
    for rank, row in rows:
        if row.get("source"):
            grouped[row["source"]].append((rank, row))
    totals = {}
    coverage = {}
    for source, items in sorted(grouped.items()):
        values, complete, duplicates = rank_values(items, expected, ("total",))
        totals[source] = sum(row["total"] for row in values.values()) if complete else None
        coverage[source] = {"rank_values": values, "complete": complete, "duplicates": duplicates}
    total = (
        sum(totals.values())
        if totals and all(value is not None for value in totals.values())
        else None
    )
    return {
        "signal": f"{role}.prompt_tokens_by_source",
        "method": "exported interval counter totals, pooled by explicit role and source label",
        "unit": "tokens",
        "source_totals": totals,
        "source_shares": {key: value / total for key, value in totals.items()} if total else None,
        "total": total,
        "coverage": coverage,
    }


GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")
HISTOGRAMS = (
    "vllm:request_queue_time_seconds",
    "vllm:request_prefill_time_seconds",
    "vllm:request_decode_time_seconds",
    "vllm:time_to_first_token_seconds",
    "vllm:e2e_request_latency_seconds",
    "vllm:mooncake_xfer_time_seconds",
    "vllm:inter_token_latency_seconds",
    "infera_time_to_first_token_seconds",
    "infera_request_duration_seconds",
)


def analyze(path: Path, mapping: dict) -> dict:
    boundary = mapping["boundary"]
    if not isinstance(boundary, dict) or not boundary:
        raise ValueError("declare the actual export window or measurement boundary")
    rows, coverage = read_metrics(path)
    grouped, expected, ignored = mapped_metrics(rows, mapping["endpoints"])
    observations = []
    for role, ranks in sorted(expected.items()):
        for metric in GAUGES:
            if group := grouped.get((role, "gauge", metric)):
                observations.append(gauge_observation(role, metric, group, ranks))
        for metric in HISTOGRAMS:
            if group := grouped.get((role, "histogram", metric)):
                observations.append(histogram_observation(role, metric, group, ranks))
        if group := grouped.get((role, "counter", "vllm:prompt_tokens_by_source")):
            observations.append(prompt_observation(role, group, ranks))

    by_signal = {item["signal"]: item for item in observations}
    for role, gauge, hist in (
        ("p", "waiting", "queue"),
        ("d", "waiting", "queue"),
        ("d", "running", "decode"),
    ):
        occupancy = by_signal.get(f"{role}.vllm:num_requests_{gauge}", {}).get("mean_sum")
        crossing = by_signal.get(f"{role}.vllm:request_{hist}_time_seconds", {})
        rate, mean = crossing.get("crossing_rate_per_second"), crossing.get("mean")
        residence = occupancy / rate if occupancy is not None and rate else None
        observations.append(
            {
                "signal": f"{role}.{gauge}_residence",
                "method": "Little's-law estimate using sampled mean and corresponding worker histogram count rate",
                "unit": "s",
                "mean_occupancy_requests": occupancy,
                "crossing_rate_requests_per_second": rate,
                "estimated_residence_seconds": residence,
                "observed_histogram_mean_seconds": mean,
                "residual_seconds": residence - mean
                if residence is not None and mean is not None
                else None,
            }
        )
    return {
        "schema_version": 1,
        "task": "queue-residence",
        "boundary": boundary,
        "sources": [str(path)],
        "coverage": {
            **coverage,
            **ignored,
            "expected_ranks_by_role": {key: sorted(value) for key, value in expected.items()},
        },
        "observations": observations,
        "limitations": [
            "The export contains aggregate scrapes, not synchronized rank snapshots or request joins. Residence closure is approximate and requires consistent population, role mapping and window.",
            "Histogram counts may differ across stages from cancellations, measurement boundaries and exporter behavior. Add only aligned stage means, and never add quantiles.",
            "Prompt-token source labels are engine-specific; retain P and D separately. External transfer counts on decode do not measure prefill host-cache hits.",
            "Missing rank rows and missing rates are unavailable measurements; router worker mirrors are excluded to avoid double counting.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server_metrics_export", type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        report = analyze(args.server_metrics_export, json.loads(args.mapping.read_text()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    report["sources"].append(str(args.mapping))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
