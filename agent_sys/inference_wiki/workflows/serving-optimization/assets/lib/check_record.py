# SPDX-License-Identifier: Apache-2.0
"""Check the record shape and claims declared by the serving workflow."""

import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def text_fields(record, *keys):
    for key in keys:
        value = record[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must contain text")


def evidence_list(value):
    if not isinstance(value, list) or not value:
        raise ValueError("evidence must list at least one artifact or run reference")
    for reference in value:
        text_fields({"reference": reference}, "reference")


def number(record, key):
    value = record[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite and nonnegative")


def smoke(record):
    if "max_tokens" in record and (
        type(record["max_tokens"]) is not int or record["max_tokens"] <= 0
    ):
        raise ValueError("smoke.max_tokens must be a positive integer")
    if record.get("chat_template_kwargs") is not None and not isinstance(
        record["chat_template_kwargs"], dict
    ):
        raise ValueError("smoke.chat_template_kwargs must be an object or null")
    if record["completion"] is not True or record["needle"] is not True:
        raise ValueError("a serving candidate needs both passing smoke requests")


def check_baseline(record):
    text_fields(
        record,
        "baseline",
        "metric",
        "unit",
        "workload",
        "goodput_gate",
        "noise_band",
        "configuration",
        "initial_bottleneck",
    )
    number(record, "score")
    smoke(record["smoke"])
    evidence_list(record["evidence"])


def check_optimization(record):
    text_fields(record, "baseline", "selected", "stop_reason")
    rounds = record["rounds"]
    if not isinstance(rounds, list):
        raise ValueError("rounds must be an ordered list")
    current = record["baseline"]
    for round_record in rounds:
        text_fields(
            round_record,
            "control",
            "observation",
            "hypothesis",
            "alternative",
            "candidate",
            "change",
            "next_question",
        )
        evidence_list(round_record["evidence"])
        if round_record["control"] != current:
            raise ValueError("round control must be the current incumbent")
        verdict = round_record["verdict"]
        if verdict not in {"kept", "neutral", "rejected", "invalid", "open"}:
            raise ValueError(f"unknown round verdict {verdict!r}")
        if verdict == "kept":
            smoke(round_record["smoke"])
            number(round_record, "improvement_pct")
            number(round_record, "noise_band_pct")
            if round_record["improvement_pct"] <= round_record["noise_band_pct"]:
                raise ValueError("kept round must clear the measured noise band")
            current = round_record["candidate"]
    if record["selected"] != current:
        raise ValueError("selected candidate must match the last incumbent")


def check_qualification(record):
    text_fields(record, "baseline", "selected", "status", "scope")
    evidence_list(record["evidence"])
    if record["status"] == "no-qualified-stack":
        text_fields(record, "reason")
        if "qualified" in record or "score" in record:
            raise ValueError("a blocked qualification cannot report a qualified score")
        return
    if record["status"] != "qualified":
        raise ValueError("unknown qualification status")
    text_fields(record, "qualified", "operating_point", "metric", "unit", "restart_recipe")
    if record["qualified"] != record["selected"]:
        text_fields(record, "fallback_reason")
    if record["acceptance"] not in {"native", "not-applicable"}:
        raise ValueError("forced acceptance may appear only as separate timing evidence")
    if record["acceptance"] == "not-applicable":
        text_fields(record, "acceptance_reason")
    number(record, "score")
    for key in ("quality_passed", "goodput_passed", "profiler_off"):
        if record[key] is not True:
            raise ValueError(f"{key} must pass for a qualified result")
    if type(record["repeated_runs"]) is not int or record["repeated_runs"] < 2:
        raise ValueError("qualification must record repeated profiler-off runs")


CHECKS = {
    "baseline": check_baseline,
    "optimization": check_optimization,
    "qualification": check_qualification,
}


def main():
    args = read_json(Path("args.json"))
    materials = read_json(Path("materials.json"))
    check = CHECKS[args["phase"]]
    verdict = {}
    for handoff_id in read_json(Path("inputs.json")):
        try:
            content = Path(materials[handoff_id])
            check(read_json(content / "items" / "text.json"))
        except (KeyError, OSError, TypeError, ValueError, OverflowError) as error:
            print(f"{handoff_id}: {error}")
            verdict[handoff_id] = False
        else:
            verdict[handoff_id] = True
    Path("verdict.json").write_text(json.dumps(verdict) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
