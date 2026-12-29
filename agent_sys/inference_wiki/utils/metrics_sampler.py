#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sample SGLang or vLLM scheduler metrics (adapted from the archived PD handbook)."""

from __future__ import annotations

import argparse
import http.client
import math
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

KEEP = frozenset(
    """
    num_running_reqs num_queue_reqs num_decode_prealloc_queue_reqs
    num_decode_transfer_queue_reqs num_decode_host_receive_queue_reqs
    num_decode_deferred_kv_release_reqs kv_used_tokens kv_available_tokens
    kv_evictable_tokens decode_sum_seq_lens token_usage full_token_usage
    pending_prealloc_token_usage num_retracted_reqs num_paused_reqs
    num_prefill_bootstrap_queue_reqs num_prefill_inflight_queue_reqs
    hicache_host_used_tokens hicache_host_total_tokens cache_hit_rate gen_throughput
    num_used_tokens num_transfer_failed_reqs_total num_bootstrap_failed_reqs_total
    new_token_ratio max_total_num_tokens spec_accept_length evicted_tokens_total
    load_back_tokens_total hicache_backup_tokens_total
    """.split()
)
VLLM_KEEP = frozenset(
    """
    num_requests_running num_requests_waiting num_requests_waiting_by_reason
    num_requests_kv_fetch_by_stage kv_cache_usage_perc kv_offload_cpu_cache_usage_perc
    request_queue_time_seconds_count request_queue_time_seconds_sum
    request_prefill_time_seconds_count request_prefill_time_seconds_sum
    request_decode_time_seconds_count request_decode_time_seconds_sum
    time_to_first_token_seconds_count time_to_first_token_seconds_sum
    mooncake_xfer_time_seconds_count mooncake_xfer_time_seconds_sum
    mooncake_bytes_transferred_count mooncake_bytes_transferred_sum
    prompt_tokens_total prompt_tokens_by_source_total generation_tokens_total
    prefix_cache_queries_total prefix_cache_hits_total
    external_prefix_cache_queries_total external_prefix_cache_hits_total num_preemptions_total
    """.split()
)
# vLLM metrics whose state or source label identifies a distinct population.
VLLM_LABELED = {
    "num_requests_waiting_by_reason": "reason",
    "num_requests_kv_fetch_by_stage": "stage",
    "prompt_tokens_by_source_total": "source",
}
LINE = re.compile(
    r'^(sglang|vllm):([a-z_0-9]+)(\{(?:[^}"\\]|"(?:[^"\\]|\\.)*")*\})?\s+(\S+)(?:\s+\S+)?$'
)
LABEL = re.compile(r'(?:^|,)\s*([a-z_][a-z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"')
RANK_MODES = {"auto", "single", "dp_rank", "attn_dp_rank", "tp_rank", "engine"}


def sample_metrics(body: str, rank_by: str, engine: str = "sglang") -> dict[tuple[str, str], float]:
    """Resolve one request population per (rank, metric) without guessing TP replicas."""
    grouped = defaultdict(list)
    keep = KEEP if engine == "sglang" else VLLM_KEEP
    for line in body.splitlines():
        if not (match := LINE.fullmatch(line)) or match[1] != engine or match[2] not in keep:
            continue
        labels = dict(LABEL.findall(match[3][1:-1])) if match[3] else {}
        # SGLang publishes the total at priority="" alongside subdivisions.
        if labels.get("priority"):
            continue
        metric = match[2]
        if engine == "vllm":
            # Preserve mutually distinct state/source labels, rather than
            # merging them with the scheduler's total gauge.
            if label := VLLM_LABELED.get(metric):
                value = labels.get(label, "")
                if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
                    raise ValueError(f"{metric} has a missing or invalid {label} label")
                metric += f'[{label}="{value}"]'
        grouped[metric].append((labels, float(match[4])))
    if not grouped:
        raise ValueError(f"no supported aggregate {engine} metrics in the scrape")

    result = {}
    for metric, series in grouped.items():
        selector = rank_by
        if selector == "auto":
            preferred = "dp_rank" if engine == "sglang" else "engine"
            if all(preferred in labels for labels, _ in series):
                selector = preferred
            elif len(series) == 1:
                selector = "single"
            else:
                raise ValueError(
                    f"{metric} has multiple series without complete {preferred} labels. "
                    "Verify the exporter and select --rank-by ROLE=MODE."
                )
        for labels, value in series:
            rank = "0" if selector == "single" else labels.get(selector, "")
            if not (rank.isascii() and rank.isdecimal()):
                raise ValueError(f"{metric} has a missing or invalid {selector} label")
            key = (rank, metric)
            previous = result.get(key, math.nan)
            if math.isfinite(previous) and math.isfinite(value) and previous != value:
                raise ValueError(f"{metric} has conflicting samples for {selector} rank {rank}")
            # A missing replica reading must neither hide its identity nor
            # replace a finite reading for the same population.
            result[key] = value if math.isfinite(value) else previous
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("seconds", type=float)
    parser.add_argument("interval", type=float)
    parser.add_argument("endpoint", metavar="ROLE=URL", nargs="+")
    parser.add_argument("--rank-by", metavar="ROLE=MODE", action="append", default=[])
    parser.add_argument("--engine", choices=("sglang", "vllm"), default="sglang")
    args = parser.parse_args()
    if not all(math.isfinite(n) and n > 0 for n in (args.seconds, args.interval)):
        parser.error("duration and interval must be positive and finite")

    endpoints = {}
    for entry in args.endpoint:
        role, sep, url = entry.partition("=")
        if not (role and sep and url) or role in endpoints:
            parser.error("each endpoint needs a unique ROLE=URL")
        endpoints[role] = url.rstrip("/") + "/metrics"
    modes = dict.fromkeys(endpoints, "auto")
    configured = set()
    for entry in args.rank_by:
        role, _, mode = entry.partition("=")
        if role not in endpoints or mode not in RANK_MODES or role in configured:
            parser.error(
                "--rank-by needs a unique endpoint role and auto, single, dp_rank, attn_dp_rank, tp_rank or engine"
            )
        modes[role] = mode
        configured.add(role)

    received = set()
    deadline = time.monotonic() + args.seconds
    with args.output.open("a", buffering=1) as output:
        while (start := time.monotonic()) < deadline:
            for role, url in endpoints.items():
                timestamp = time.time()
                try:
                    with urllib.request.urlopen(url, timeout=4) as response:
                        body = response.read().decode("utf-8")
                    samples = sample_metrics(body, modes[role], args.engine)
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    # Preserve the missing scrape in the observation window. Incomplete
                    # reads, decoding errors and ambiguous populations are never samples.
                    output.write(f"{timestamp:.6f}\t{role}\t-\t_error\t{type(exc).__name__}\n")
                    print(f"{role}: {exc}", file=sys.stderr)
                    continue
                for (rank, metric), value in samples.items():
                    output.write(f"{timestamp:.6f}\t{role}\t{rank}\t{metric}\t{value}\n")
                received.add(role)
            time.sleep(max(0, min(start + args.interval, deadline) - time.monotonic()))
    if missing := endpoints.keys() - received:
        print(f"no successful metrics scrapes for: {', '.join(sorted(missing))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
