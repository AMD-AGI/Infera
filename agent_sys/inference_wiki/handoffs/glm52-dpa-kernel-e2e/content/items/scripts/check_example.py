#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Recheck retained historical evidence; this does not run a GPU experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def check(content: Path) -> dict:
    content = content.resolve()
    provenance = json.loads((content / "items/provenance.json").read_text())
    for item in provenance["files"]:
        path = (content / item["published_path"]).resolve()
        if not path.is_relative_to(content) or not path.is_file():
            raise ValueError(f"Missing or escaping artifact: {item['published_path']}")
        data = path.read_bytes()
        if (
            len(data) != item["published_size"]
            or hashlib.sha256(data).hexdigest() != item["published_sha256"]
        ):
            raise ValueError(f"Artifact integrity mismatch: {item['published_path']}")

    evidence = content / "items/evidence"
    results: dict[str, dict] = {}
    for mode in ("baseline", "candidate"):
        status = (evidence / f"{mode}.status.tsv").read_text()
        for stage in ("bothlegs", "smoke"):
            if not re.search(rf"\t{stage}\tok(?:\n|:)", status):
                raise ValueError(f"{mode}: missing successful {stage} status")
        if len(re.findall(r"\tbench\tok rc=0 AgentX passed:", status)) != 2:
            raise ValueError(f"{mode}: expected two completed benchmark runs")
        audit = (evidence / f"{mode}.audit.txt").read_text()
        if not audit.rstrip().endswith("AUDIT PASS"):
            raise ValueError(f"{mode}: passing deployment audit missing")
        settings = (evidence / f"{mode}.benchmark.env").read_text()
        if "AIPERF_FAILED_REQUEST_THRESHOLD=0.10" not in settings:
            raise ValueError(f"{mode}: historical benchmark acceptance setting missing")
        for repetition in ("A1", "A2"):
            data = json.loads((evidence / f"{mode}-{repetition}.json").read_text())
            accounting = data["request_accounting"]
            if accounting["records_error_dropped"] < 0 or data["num_requests_successful"] <= 0:
                raise ValueError(f"{mode}-{repetition}: request completion criterion failed")
            if (
                data["conc"] != 56
                or data["request_metrics"]["throughput"]["duration_seconds"] < 3600
            ):
                raise ValueError(f"{mode}-{repetition}: benchmark configuration differs")
            results[f"{mode}-{repetition}"] = {
                "tpot_mean_ms": data["request_metrics"]["latency"]["tpot"]["mean"] * 1000,
                "ttft_p50_s": data["request_metrics"]["latency"]["ttft"]["p50"],
                "successful_requests": data["num_requests_successful"],
                "request_errors": accounting["records_error_dropped"],
                "error_categories": accounting["error_categories"],
            }

    audit = (evidence / "candidate.audit.txt").read_text()
    for kernel in ("SPARSE", "INDEXER", "MOE"):
        if f"INFERA_KERNEL_{kernel}='1'" not in audit:
            raise ValueError(f"Candidate switch not observed: {kernel}")
    activation = (evidence / "activation.txt").read_text()
    for entry in ("sparse_mla", "indexer_logits", "indexer_topk", "moe"):
        if not re.search(rf"\[infera-kernels\] {entry} (?:rows|M)=\d+ -> KF", activation):
            raise ValueError(f"Candidate dispatch not observed: {entry}")
    sets = re.findall(r"identical index sets in (\d+)/(\d+) rows", activation)
    if not sets or any(int(a) != int(b) or int(a) == 0 for a, b in sets):
        raise ValueError("Retained top-k comparison is missing or failed")
    for entry in ("sparse_mla", "moe"):
        if f"CHECK {entry}" not in activation:
            raise ValueError(f"Retained warm-up comparison missing: {entry}")
    for repetition in ("A1", "A2"):
        baseline = results[f"baseline-{repetition}"]["tpot_mean_ms"]
        candidate = results[f"candidate-{repetition}"]["tpot_mean_ms"]
        if candidate >= baseline:
            raise ValueError(f"{repetition}: historical TPOT improvement is not supported")
    return {
        "status": "historical runtime/performance evidence confirmed",
        "new_gpu_run": False,
        "model_quality_validated": False,
        "zero_error_reliability_claim": False,
        "sanitized_overlay_gpu_validated": False,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    try:
        result = check(args.content)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Evidence check failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
