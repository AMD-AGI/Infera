#!/usr/bin/env python3
"""Replay same-cohort A/A, A/B and time-bracketed A/B/A score comparisons."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def eligible(arm):
    return (
        arm.get("prewarmed") is True
        and arm.get("valid") is True
        and finite(arm.get("score"))
        and arm["score"] > 0
    )


def compare(candidate, before, after, *, time_weighted):
    controls = [row for row in (before, after) if row is not None]
    if not controls:
        return {
            "candidate": candidate["id"],
            "available": False,
            "reason": "no qualifying control in cohort",
        }
    if len(controls) == 2:
        fraction = 0.5
        if time_weighted:
            fraction = (candidate["midpoint"] - before["midpoint"]) / (
                after["midpoint"] - before["midpoint"]
            )
        reference = before["score"] + fraction * (after["score"] - before["score"])
        drift = after["score"] / before["score"] - 1
    else:
        fraction = None
        reference = controls[0]["score"]
        drift = None
    return {
        "candidate": candidate["id"],
        "available": True,
        "controls": [row["id"] for row in controls],
        "control_scores": [row["score"] for row in controls],
        "candidate_score": candidate["score"],
        "reference_score": reference,
        "bracket_interpolation_fraction": fraction,
        "relative_change": candidate["score"] / reference - 1,
        "control_drift": drift,
        "above_both_controls": candidate["score"] > max(row["score"] for row in controls)
        if len(controls) == 2
        else None,
        "relative_change_range": [
            candidate["score"] / max(row["score"] for row in controls) - 1,
            candidate["score"] / min(row["score"] for row in controls) - 1,
        ],
    }


def analyze(data, source):
    boundary = data["boundary"]
    if not isinstance(boundary, dict) or not boundary:
        raise ValueError("declare the comparison boundary and changed dimensions")
    groups = data["cohorts"]
    if not groups:
        raise ValueError("provide at least one measured cohort")
    observations = []
    run_ids = set()
    for cohort in groups:
        arms = cohort["arms"]
        if not arms or not cohort.get("id") or not cohort.get("context"):
            raise ValueError("each cohort needs a context and ordered measured arms")
        if any(row.get("id") in run_ids for row in arms) or len({row["id"] for row in arms}) != len(
            arms
        ):
            raise ValueError(
                "duplicate physical run identity; declare repeated measurements separately"
            )
        run_ids.update(row["id"] for row in arms)
        timestamps = [row.get("midpoint") for row in arms]
        time_weighted = all(finite(value) for value in timestamps)
        if time_weighted and (
            timestamps != sorted(timestamps) or len(set(timestamps)) != len(timestamps)
        ):
            raise ValueError("cohort arms must be in strict measured time order")
        if any(row.get("arm") not in {"A", "B"} for row in arms):
            raise ValueError("use A for the matched control and B for the declared candidate")
        good = [row for row in arms if eligible(row)]
        controls = [row for row in good if row["arm"] == "A"]
        comparisons = []
        for index, row in enumerate(good):
            if row["arm"] != "B":
                continue
            before = next((item for item in reversed(good[:index]) if item["arm"] == "A"), None)
            after = next((item for item in good[index + 1 :] if item["arm"] == "A"), None)
            comparisons.append(compare(row, before, after, time_weighted=time_weighted))
        control_scores = [row["score"] for row in controls]
        observations.append(
            {
                "signal": "experiment.matched_score_comparison",
                "method": "same-cohort controls; time interpolation when all midpoints are available, otherwise bracket average",
                "unit": boundary.get("unit", "declared score unit"),
                "cohort": cohort["id"],
                "context": cohort["context"],
                "control_scores": control_scores,
                "control_range_relative": max(control_scores) / min(control_scores) - 1
                if len(control_scores) >= 2
                else None,
                "excluded_arms": [row["id"] for row in arms if not eligible(row)],
                "comparisons": comparisons,
                "time_weighted": time_weighted,
            }
        )
    return {
        "schema_version": 1,
        "task": "agentx_experiment_review",
        "boundary": boundary,
        "sources": [str(source)],
        "observations": observations,
        "limitations": [
            "Each cohort must have the same actual node/device allocation, benchmark regime, effective candidate-independent configuration and comparable load. The input declares those facts; arithmetic does not prove them.",
            "Only explicitly prewarmed and valid arms enter the comparison. First-round and preempted-job effects must be resolved at source review.",
            "An A/B/A drift interval is an empirical control range, not a confidence interval. Check repetitions, component metrics, active paths and independent correctness before judging effectiveness.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        report = analyze(json.loads(args.input.read_text()), args.input)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
