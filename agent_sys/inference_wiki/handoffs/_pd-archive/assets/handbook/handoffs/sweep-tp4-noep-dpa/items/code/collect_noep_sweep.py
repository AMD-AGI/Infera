#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Collect the TP4/EP1/DPA-on sweep without treating smoke or partial runs as success.

Desensitized copy of the collector that gated the GLM-5.2 sweep (2026-09-11). Logic unchanged;
only the per-point directory and result-file names were generalized (the originals carried a user
suffix). Exit 0 only if every expected point is `pass`.
"""

import argparse
import csv
import json
from pathlib import Path

CONCURRENCIES = (4, 8, 16, 20, 24, 32, 40, 48)
EXPECTED_TOPOLOGY = (1, 4, 4, True)  # (ep_size, tp_size, dp_size, enable_dp_attention)
INPUT_LEN, OUTPUT_LEN = 70000, 10000


def _result_file(run):
    hits = sorted(run.glob("result_*.json"))
    return hits[0] if hits else run / "result.json"


def collect(root):
    rows = []
    for concurrency in CONCURRENCIES:
        run = root / f"noep_dpa_on_c{concurrency}"
        row = {"dpa": "on", "ep_size": 1, "concurrency": concurrency, "status": "missing"}
        result_path = _result_file(run)
        if result_path.exists():
            result = json.loads(result_path.read_text())
            expected = concurrency * OUTPUT_LEN
            if not result["complete"] or result["useful_output_tokens"] != expected:
                row["status"] = "incomplete"
            elif (
                result["batch_size"] != concurrency
                or result["input_len"] != INPUT_LEN
                or result["output_len"] != OUTPUT_LEN
            ):
                row["status"] = "configuration_mismatch"
            elif (
                result.get("ep_size"),
                result.get("tp_size"),
                result.get("dp_size"),
                result.get("enable_dp_attention"),
            ) != EXPECTED_TOPOLOGY:
                row["status"] = "topology_mismatch"
            else:
                row.update(
                    status="pass",
                    decode_seconds=result["elapsed_seconds"],
                    output_tokens_per_second=result["output_tokens_per_second"],
                    tpot_ms=result["effective_token_latency_ms_per_user"],
                    realized_accept_length=result["realized_accept_length"],
                    verify_iterations=result["verify_iterations"],
                )
                launch = run / "launch_status.json"
                if launch.exists():
                    status = json.loads(launch.read_text())
                    row["launch_wall_seconds"] = status["launch_wall_seconds"]
                    if status["exit_code"] != 0:
                        row["status"] = "process_failed"
                else:
                    # A valid result without the launcher's exit-code attestation (e.g. the driver
                    # shell died) is kept as evidence but not reported.
                    row["status"] = "process_unconfirmed"
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("iterations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = collect(args.iterations)
    fields = [
        "dpa",
        "ep_size",
        "concurrency",
        "status",
        "tpot_ms",
        "output_tokens_per_second",
        "decode_seconds",
        "launch_wall_seconds",
        "realized_accept_length",
        "verify_iterations",
    ]
    with args.output.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))
    raise SystemExit(0 if all(row["status"] == "pass" for row in rows) else 1)
