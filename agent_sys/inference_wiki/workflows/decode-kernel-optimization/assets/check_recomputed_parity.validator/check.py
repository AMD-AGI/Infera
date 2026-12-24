#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Qualify exact DeepSeek decode buckets using independently produced stage records."""

import argparse
import json
import math
import os
from pathlib import Path

INPUTS = {
    "load": "DECODE_LOAD_SHAPES",
    "served": "SERVED_PROFILE_SUMMARY",
    "workset": "OPERATOR_WORKSET_SUMMARY",
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def numeric(value, label, *, integer=False, minimum=0):
    types = (int,) if integer else (int, float)
    require(
        type(value) in types and math.isfinite(value) and value >= minimum,
        f"{label}: invalid number",
    )
    return value


def text(value, label):
    require(isinstance(value, str) and value.strip(), f"{label}: missing evidence description")
    return value


def indexed(records, key):
    result = {}
    for row in records:
        identifier = row[key]
        require(identifier not in result, f"duplicate {key} {identifier}")
        result[identifier] = row
    return result


def integers(values, label):
    checked = [numeric(value, label, integer=True, minimum=1) for value in values]
    require(checked and len(checked) == len(set(checked)), f"{label}: empty or duplicated values")
    return set(checked)


def bucket_targets(load):
    buckets = sorted(integers(load["graph_buckets"], "graph buckets"))
    bins = indexed(load["bins"], "id")
    require(bins, "missing target bins")
    seen, targets = set(), {}
    for name, entry in bins.items():
        text(name, "bin name")
        low = numeric(entry["min_running"], name, integer=True, minimum=1)
        high = numeric(entry["max_running"], name, integer=True, minimum=low)
        require(high <= buckets[-1], f"{name}: exceeds captured graph buckets")
        sizes = set(range(low, high + 1))
        require(not sizes & seen, f"{name}: overlapping running-request bins")
        seen.update(sizes)
        targets[name] = {next(bucket for bucket in buckets if bucket >= size) for size in sizes}
    return targets


def check_shapes(load, served, workset, targets):
    tokens = numeric(load["verify_tokens"], "VERIFY tokens", integer=True, minimum=1)
    ranks = numeric(load["attention_dp_ranks"], "attention DP ranks", integer=True, minimum=1)
    factors = {
        "dsv41_mhc_boundary_decode": tokens,
        "dsv41_moe_experts_decode": tokens * ranks,
        "dsv41_mxfp8_gemm_decode": tokens,
        "dsv41_sparse_mla_decode": tokens,
    }
    exact = workset["exact_rows"]
    require(set(exact) == set(factors), "missing a required exact-row operator contract")
    buckets = set().union(*targets.values())
    for operator, factor in factors.items():
        wanted = {bucket * factor for bucket in buckets}
        actual = integers(exact[operator], operator)
        require(
            actual == wanted,
            f"{operator}: missing rows {sorted(wanted - actual)}, extra {sorted(actual - wanted)}",
        )

    shapes = workset["gemm_shapes"]
    require(shapes, "missing Tool 2 GEMM shape export")
    for shape, rows in shapes.items():
        require(shape in served["gemm_shapes"], f"GEMM {shape}: missing served shape evidence")
        observed = integers(served["gemm_shapes"][shape], f"served GEMM {shape}")
        require(
            integers(rows, f"workset GEMM {shape}") <= observed, f"GEMM {shape}: unserved M values"
        )


def compare(point, bench):
    label = f"bin {point['bin']}, bucket {point['bucket']}"
    require(point["capture"] == "calibrated-live", f"{label}: missing calibrated live capture")
    for key in ("image_digest", "phase_basis", "acceptance_mode"):
        require(text(point[key], key) == bench[key], f"{label}: served and bench {key} differ")
    for arm in (point, bench):
        text(arm["source"], f"{label} source")
        text(arm["context_basis"], f"{label} context basis")
        total = numeric(arm["kernel_ms"], f"{label} total", minimum=0.01)
        accounted = sum(numeric(value, family) for family, value in arm["family_ms"].items())
        require(
            0.90 <= accounted / total <= 1.02,
            f"{label}: family coverage below 90% or possible double count",
        )
    if point["context_basis"] != bench["context_basis"]:
        text(bench.get("context_comparison"), f"{label} different context basis")

    delta = (bench["kernel_ms"] - point["kernel_ms"]) / point["kernel_ms"]
    require(abs(delta) <= 0.05, f"{label}: Tool 3 step differs by {delta:+.1%} (5% limit)")
    left, right = point["family_ms"], bench["family_ms"]
    for family in sorted(left.keys() | right.keys()):
        measured, estimate = left.get(family, 0), right.get(family, 0)
        left_share, right_share = measured / point["kernel_ms"], estimate / bench["kernel_ms"]
        if max(left_share, right_share) >= 0.05:
            require(
                min(left_share, right_share) >= 0.04, f"{label}: missing material family {family}"
            )
            require(
                abs(estimate - measured) / measured <= 0.10,
                f"{label}: {family} differs by more than 10%",
            )

    anchors = indexed(bench["tool2_anchors"], "family")
    require(anchors, f"{label}: missing Tool 2 per-op comparison")
    for family, anchor in anchors.items():
        text(anchor["source"], f"{label} Tool 2 source")
        text(anchor["input_basis"], f"{label} Tool 2 input basis")
        estimate = numeric(anchor["kernel_ms"], f"{family} Tool 2 timing", minimum=0.01)
        require(left.get(family, 0) > 0, f"{label}: Tool 2 {family} lacks a served counterpart")
        require(
            abs(estimate - left[family]) / left[family] <= 0.10,
            f"{label}: Tool 2 {family} differs by more than 10%",
        )
    return round(delta * 100, 4)


def evaluate(evidence):
    load, served, workset = (evidence[name] for name in INPUTS)
    targets = bucket_targets(load)
    by_name = {entry["id"]: entry for entry in load["bins"]}
    require(isinstance(workset.get("bin_gaps"), dict), "bin_gaps must map bins to gap reasons")
    check_shapes(load, served, workset, targets)
    points = indexed(served["measurements"], "id")
    comparisons = indexed(workset["comparisons"], "served_id")
    require(comparisons, "no paired serving and in-process measurements")
    found = {name: {} for name in targets}
    for identifier, bench in sorted(comparisons.items()):
        require(identifier in points, f"{identifier}: missing serving measurement")
        point = points[identifier]
        name = point["bin"]
        bucket = numeric(point["bucket"], identifier, integer=True, minimum=1)
        require(
            name in targets and bucket in targets[name], f"{identifier}: bucket outside target bin"
        )
        low, high = point["verify_bs"]
        numeric(low, "min VERIFY bs", integer=True, minimum=1)
        numeric(high, "max VERIFY bs", integer=True, minimum=low)
        bounds = by_name[name]
        require(
            bounds["min_running"] <= low <= high <= bounds["max_running"],
            f"{identifier}: VERIFY range outside named bin",
        )
        smallest, largest = (
            min(size for size in load["graph_buckets"] if size >= bs) for bs in (low, high)
        )
        require(bucket == largest, f"{identifier}: graph bucket differs from padded VERIFY maximum")
        # SGLang pads a step per rank or to the largest batch over attention-DP
        # ranks. The record cannot show which, so the whole range must pad alike.
        require(
            bucket == smallest,
            f"{identifier}: VERIFY range spans several graph buckets (can be a false refusal "
            "when steps pad to the largest batch over ranks; see the profile_served_decode brief)",
        )
        require(bench["bucket"] == bucket, f"{identifier}: Tool 3 graph bucket differs")
        found[name].setdefault(bucket, []).append(compare(point, bench))

    bins, qualified = {}, {}
    for name, required in targets.items():
        tested = found[name]
        missing = sorted(required - tested.keys())
        gap = text(workset["bin_gaps"].get(name), f"{name} coverage gap") if missing else None
        bins[name] = {
            "qualified_buckets": sorted(tested),
            "unmeasured_buckets": missing,
            "tool3_delta_pct": {str(bucket): tested[bucket] for bucket in sorted(tested)},
            "gap": gap,
        }
        if tested:
            qualified[name] = sorted(tested)
    return {
        "status": "partial" if any(entry["gap"] for entry in bins.values()) else "pass",
        "bins": bins,
        "forge_scope": {
            "bins": qualified,
            "isl_cap": numeric(load["isl_cap"], "ISL cap", integer=True, minimum=1),
            "osl_cap": numeric(load["osl_cap"], "OSL cap", integer=True, minimum=1),
        },
    }


def produce(sources, output):
    evidence = {name: read(path / "items/text.json") for name, path in sources.items()}
    write(output / "items/text.json", {"evidence": evidence, **evaluate(evidence)})
    (output / "README.md").write_text(
        "# Decode workset parity\n\n"
        "## Purpose\n\nQualify graph buckets from paired serving and in-process measurements.\n\n"
        "## Schema\n\nThe receipt embeds three stage input records and the recomputed Forge scope.\n"
    )


def validate(content):
    record = read(content / "items/text.json")
    evidence = record.pop("evidence")
    if "publication_scope" in record:
        # An optional annotation on a published evidence projection. Every
        # computed field remains subject to the exact recomputation below.
        text(record.pop("publication_scope"), "publication scope")
    require(record == evaluate(evidence), "parity receipt differs from the recomputed evidence")


def astk_check():
    inputs, materials = read(Path("inputs.json")), read(Path("materials.json"))
    verdicts, reports = {}, []
    for identifier in inputs:
        try:
            validate(Path(materials[identifier]))
        except (OSError, KeyError, ValueError, TypeError, OverflowError, AttributeError) as error:
            verdicts[identifier] = False
            reports.append(f"{identifier}: REFUSED. {error}")
        else:
            verdicts[identifier] = True
            reports.append(f"{identifier}: passed")
    write(Path("verdict.json"), verdicts)
    Path("validator_report.txt").write_text("\n".join(reports) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode")
    modes.add_parser("produce")
    replay = modes.add_parser("replay")
    for name in (*INPUTS, "output"):
        replay.add_argument(name, type=Path)
    modes.add_parser("validate").add_argument("content", type=Path)
    args = parser.parse_args()
    if args.mode is None:
        astk_check()
    elif args.mode == "validate":
        validate(args.content)
    elif args.mode == "replay":
        produce({name: getattr(args, name) for name in INPUTS}, args.output)
    else:
        produce(
            {name: Path(os.environ[f"AGENT_SYS_INPUT_{kind}"]) for name, kind in INPUTS.items()},
            Path(os.environ["AGENT_SYS_OUTPUT_WORKSET_PARITY"]),
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError, OverflowError, AttributeError) as error:
        raise SystemExit(f"C320 workset parity: {error}") from error
