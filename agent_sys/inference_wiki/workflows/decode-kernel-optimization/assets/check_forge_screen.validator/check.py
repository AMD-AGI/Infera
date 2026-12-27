#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate live integration on the paired workset scope and Forge screening."""

import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    require(
        type(value) in (float, int) and math.isfinite(value) and value > 0,
        "timing and speedup values must be positive and finite",
    )
    return value


def check(parity, campaign, args):
    scope = campaign["candidate_scope"]
    allowed = parity["forge_scope"]
    require(scope["bins"], "candidate scope has no verified buckets")
    for name, values in scope["bins"].items():
        require(
            values and set(values) <= set(allowed["bins"][name]),
            f"{name}: candidate scope widens paired workset evidence",
        )
    for key in ("isl_cap", "osl_cap"):
        require(
            positive(scope[key]) <= positive(allowed[key]), f"{key}: candidate widens verified cap"
        )
    require(campaign["status"] == "ready", "Forge result is not ready for live integration")
    candidates = {row["operator"] for row in campaign["candidates"]}
    require(candidates, "no selected Forge candidates")
    measurements = campaign["independent_remeasure"]
    require(
        {row["operator"] for row in measurements} == candidates,
        "each selected candidate needs independent remeasurement",
    )
    for row in measurements:
        require(
            row["correctness_passed"] is True and row["evidence"],
            f"{row['operator']}: missing independent correctness or timing evidence",
        )
    test = campaign["inproc_ab"]
    control, candidate = positive(test["control_ms"]), positive(test["candidate_ms"])
    require(
        test["evidence"] and test["correctness_passed"] is True, "Tool 3 comparison is unqualified"
    )
    gain = (control - candidate) / control * 100
    speedups = [positive(row["speedup"]) for row in measurements]
    if gain < args["step_gain_pct"] or min(speedups) < args["operator_speedup"]:
        exception = campaign.get("user_exception", {})
        require(
            exception.get("authorization") and exception.get("reason"),
            "Forge screen below historical policy; explicit user exception required",
        )


def main():
    ids = read(Path("inputs.json"))
    materials = read(Path("materials.json"))
    args = read(Path("args.json"))
    try:
        records = [read(Path(materials[identifier]) / "items/text.json") for identifier in ids]
        parity = next(record for record in records if "forge_scope" in record)
        campaign = next(record for record in records if "candidate_scope" in record)
        check(parity, campaign, args)
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OverflowError,
        StopIteration,
    ) as error:
        passed, report = False, str(error)
    else:
        passed, report = True, "Forge screen passed"
    Path("verdict.json").write_text(json.dumps({identifier: passed for identifier in ids}) + "\n")
    Path("validator_report.txt").write_text(report + "\n")


if __name__ == "__main__":
    main()
