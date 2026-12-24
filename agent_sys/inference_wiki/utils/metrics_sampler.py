#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sample SGLang scheduler metrics (adapted from the archived PD handbook)."""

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
LINE = re.compile(r'^sglang:([a-z_]+)(\{(?:[^}"\\]|"(?:[^"\\]|\\.)*")*\})?\s+(\S+)(?:\s+\S+)?$')
LABEL = re.compile(r'(?:^|,)\s*([a-z_][a-z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"')
RANK_MODES = {"auto", "single", "dp_rank", "attn_dp_rank", "tp_rank"}


def sample_metrics(body: str, rank_by: str) -> dict[tuple[str, str], float]:
    """Resolve one request population per (rank, metric) without guessing TP replicas."""
    grouped = defaultdict(list)
    for line in body.splitlines():
        if not (match := LINE.fullmatch(line)) or match[1] not in KEEP:
            continue
        labels = dict(LABEL.findall(match[2][1:-1])) if match[2] else {}
        # SGLang publishes the total at priority="" alongside subdivisions.
        if labels.get("priority"):
            continue
        grouped[match[1]].append((labels, float(match[3])))
    if not grouped:
        raise ValueError("no supported aggregate SGLang metrics in the scrape")

    result = {}
    for metric, series in grouped.items():
        selector = rank_by
        if selector == "auto":
            if all("dp_rank" in labels for labels, _ in series):
                selector = "dp_rank"
            elif len(series) == 1:
                selector = "single"
            else:
                raise ValueError(
                    f"{metric} has multiple series without complete dp_rank labels. "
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
                "--rank-by needs a unique endpoint role and auto, single, dp_rank, attn_dp_rank or tp_rank"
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
                    samples = sample_metrics(body, modes[role])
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
