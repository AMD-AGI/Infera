#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check source-stage extracts and bind the stage's downstream summary to them."""

import csv
import gzip
import importlib.util
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import check_agentx_baseline_evidence as baseline_source
import check_aklr_merge_bars as aklr_source
import check_load_shapes_recompute as shapes_source
import check_reintegration_evidence as reintegration_source


def reject_constant(value):
    raise ValueError(f"non-finite JSON number {value}")


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject_constant)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def number(value, label, *, minimum=0):
    require(
        type(value) in (int, float) and math.isfinite(value) and value >= minimum,
        f"{label}: invalid number",
    )
    return value


def close(actual, expected, name, tolerance=0.005):
    actual = number(actual, name)
    expected = number(expected, name)
    require(abs(actual - expected) <= tolerance, f"{name}: summary differs from source evidence")


def contained(root, relative):
    require(isinstance(relative, str) and relative, "missing evidence path")
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), "evidence path leaves its handoff")
    return path


def check_baseline(root, record, source, args):
    for run in source["runs"]:
        contained(root, run["dir"])
    problems, notes = [], []
    baseline_source.judge(root, args, problems, notes)
    require(not problems, "\n".join(problems))
    for key in ("headline", "decode_step_ms", "isl_osl", "image_digest", "layout"):
        require(record[key] == source[key], f"{key} differs from baseline source")
    for key, upstream, required in (
        ("running_per_rank", "d_running_per_rank", {"p50", "p90"}),
        ("acceptance", "accept_len", {"simulated", "value"}),
    ):
        values = record[key]
        require(
            isinstance(values, dict)
            and required <= values.keys()
            and all(value == source[upstream][name] for name, value in values.items()),
            f"{key} differs from baseline source",
        )
    require(record["workload"]["concurrency"] == source["concurrency"], "concurrency differs")
    by_id = {run["id"]: run for run in source["runs"]}
    require(
        len(record["runs"]) == len(by_id) == len(source["runs"])
        and {run["id"] for run in record["runs"]} == set(by_id),
        "run IDs differ or repeat",
    )
    noise = source["noise"]
    require(
        record["replicate_delta_pct"]
        == {k: v for k, v in noise.items() if k.endswith("_delta_pct")},
        "replicate_delta_pct differs from source noise",
    )
    if "replicate_scope" in record:
        nodes = [by_id[identifier].get("node") for identifier in noise["runs"]]
        require(
            all(isinstance(node, str) and node.strip() for node in nodes),
            "replicate_scope requires node identities for every repeat",
        )
        scope = "same-node" if len(set(nodes)) == 1 else "cross-node"
        require(record["replicate_scope"] == scope, "replicate_scope differs from repeat placement")
    head = by_id[source["headline_run"]]
    ranks = decode_attention_ranks(contained(root, head["dir"]) / "d0_decode_batch.log.gz")
    require(
        len(ranks) == declared_decode_ranks(source["layout"]),
        "baseline decode log rank identities disagree with placement",
    )
    for run in record["runs"]:
        original = by_id[run["id"]]
        require({"tok_s_gpu", "tpot_ms_p50", "image"} <= run.keys(), "missing run metrics or image")
        for key in run.keys() & original.keys():
            require(run[key] == original[key], f"{run['id']}: {key} differs from source")


def decode_attention_ranks(path):
    """Read actual rank labels from D Decode-batch records in the captured log."""
    ranks = set()
    missing = 0
    with gzip.open(path, "rt", errors="replace") as stream:
        for line in stream:
            header, sep, _ = line.partition("] Decode batch,")
            if not sep:
                continue
            label = re.search(r"\bDP(\d+)\b", header)
            if label is None:
                missing += 1
            else:
                ranks.add(int(label.group(1)))
    require(ranks and not missing, "decode log has missing attention-DP rank identities")
    require(
        ranks == set(range(len(ranks))), "decode rank population is incomplete or non-contiguous"
    )
    return ranks


def declared_decode_ranks(layout):
    if isinstance(layout, dict):
        ranks = layout["decode"]["attention_dp_ranks"]
        require(type(ranks) is int and ranks > 0, "invalid baseline decode topology")
        return ranks
    match = re.search(r"\bD(?:ecode)?\s+(?:TP\d+\s+)?attn[-_ ]?DP(\d+)\b", layout, re.I)
    require(match is not None, "baseline layout must record the decode attention-DP population")
    return int(match.group(1))


def check_bin_ids(record):
    names = [entry["id"] for entry in record["bins"]]
    require(
        names
        and all(isinstance(name, str) and name.strip() for name in names)
        and len(set(names)) == len(names),
        "running bins require unique nonempty IDs",
    )


def check_load_topology(baseline_root, load_root):
    baseline = read(baseline_root / "items/result/summary.json")
    head = next(run for run in baseline["runs"] if run["id"] == baseline["headline_run"])
    rank_population = decode_attention_ranks(
        contained(baseline_root, head["dir"]) / "d0_decode_batch.log.gz"
    )
    require(
        len(rank_population) == declared_decode_ranks(baseline["layout"]),
        "baseline rank labels disagree with declared decoder placement",
    )
    load_population = decode_attention_ranks(
        load_root / "items/result/inputs/d_decode_lines.log.gz"
    )
    record = read(load_root / "items/text.json")
    require(
        load_population == rank_population
        and type(record["attention_dp_ranks"]) is int
        and record["attention_dp_ranks"] == len(rank_population),
        "load-shape attention-DP population differs from verified baseline placement",
    )
    check_bin_ids(record)


def check_load(root, record, source, args):
    problems = shapes_source.check(root, args)
    require(not problems, "\n".join(problems))
    ranks = decode_attention_ranks(root / "items/result/inputs/d_decode_lines.log.gz")
    count = record["attention_dp_ranks"]
    require(
        type(count) is int and count == len(ranks),
        "attention_dp_ranks differs from observed decode rank population",
    )
    graph = source["graph"]
    require(record["graph_buckets"] == graph["captured_bs"], "graph buckets differ from source")
    require(record["verify_tokens"] == graph["verify_num_tokens_per_req"], "VERIFY rows differ")
    require(record["draft_tokens"] == graph["draft_num_tokens_per_req"], "draft rows differ")
    for key in ("isl_cap", "osl_cap"):
        require(record[key] == round(source["caps"][key]), f"{key}: source cap differs")
    check_bin_ids(record)
    actual_bins = [(entry["min_running"], entry["max_running"]) for entry in record["bins"]]
    require(
        actual_bins
        == [(a + 1, b) for a, b in zip(source["bins"][:-1], source["bins"][1:], strict=True)],
        "running bins differ from source",
    )


def check_capture(result, point):
    """Bind the observed VERIFY range and family times to the same worker tables."""
    ranks = read(result / "table.json")
    sizes = []
    for rank in ranks:
        events = read(result / "steps" / f"steps-{rank['pid']}.json")["steps"]
        observed = [event["bs"] for event in events if event["stage"] == "VERIFY"]
        require(
            observed and all(type(bs) is int and bs > 0 for bs in observed),
            "missing or invalid VERIFY batch size",
        )
        verify = rank["stages"]["VERIFY"]
        require(
            (min(observed), max(observed)) == (verify["bs_min"], verify["bs_max"]),
            "VERIFY batch range differs between worker sidecar and table",
        )
        sizes.extend(observed)
    require(
        point["verify_bs"] == [min(sizes), max(sizes)]
        and all(type(bs) is int for bs in point["verify_bs"]),
        "verify_bs differs from the observed VERIFY range",
    )

    # The family report groups kernels differently from the dispatch table.
    # Compare each phase against the mean time over the same worker population.
    families = defaultdict(float)
    totals = defaultdict(float)
    phase = None
    for line in (result / "calib_families.md").read_text().splitlines():
        if line.startswith("## "):
            phase = line[3:].partition(":")[0]
        row = re.match(r"\| ([a-z0-9_]+) \| ([0-9.]+) \|", line)
        if row and phase in ("VERIFY", "DRAFT"):
            value = float(row[2])
            families[row[1]] += value
            totals[phase] += value
    for phase in ("VERIFY", "DRAFT"):
        mean = statistics.fmean(
            number(rank["stages"][phase]["kernel_ms_per_step"], phase) for rank in ranks
        )
        require(
            mean > 0 and abs(totals[phase] - mean) <= 0.02 * mean,
            f"{phase} family timing differs from measured rank mean by more than 2%",
        )
    require(set(families) == set(point["family_ms"]), "profile families differ from source")
    for name, value in families.items():
        close(point["family_ms"][name], value, name)
    close(point["kernel_ms"], sum(families.values()), "combined family timing", tolerance=0.05)


def check_profile(root, record, args):
    path = Path(__file__).resolve().parents[1] / "check_calibprof_evidence.validator/check.py"
    spec = importlib.util.spec_from_file_location("wiki_profile_evidence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(record["measurements"], "no measured profile windows")
    for point in record["measurements"]:
        capture = contained(root / "items/captures", point["id"])
        problems = module.check(capture, args)
        require(not problems, "\n".join(problems))
        check_capture(capture / "items/result", point)
    shapes = defaultdict(set)
    with (root / "items/result/gemm_shape_observations.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            n, k, m = (int(row[key]) for key in ("n", "k", "m"))
            require(min(n, k, m) > 0, "invalid GEMM dimension")
            shapes[f"{n}x{k}"].add(m)
    require(
        shapes and {key: set(rows) for key, rows in record["gemm_shapes"].items()} == dict(shapes),
        "GEMM shapes differ from observed rows",
    )


def check_reintegration(root, record, source, args):
    problems, _ = reintegration_source.check(root, args)
    require(not problems, "\n".join(problems))
    require(record["status"] == source["status"], "status differs from source")
    # A kept record has a verified source table, same-node noise bar and
    # engagement/routing guard (checked by the source validator).
    require(record["serving_ab"] == source["e2e"], "serving A/B differs from source")
    require(
        isinstance(record["inproc_ab"], dict)
        and record["inproc_ab"]
        and record["inproc_ab"] == source["inproc_ab"],
        "in-process A/B differs from source or is empty",
    )
    for key, upstream in (("engagement", "engagement"), ("correctness", "accuracy_guard")):
        value = record[key]
        require(isinstance(value, dict) and value == source[upstream], f"{key} differs from source")
        if not value or value.get("status") == "not_measured":
            require(record["status"] != "kept", f"kept result requires measured {key}")
            if value:
                require(
                    isinstance(value.get("reason"), str) and value["reason"].strip(),
                    f"missing {key} requires a reason",
                )
    require(
        isinstance(record["candidate_scope"], dict)
        and record["candidate_scope"]
        and record["candidate_scope"] == source["candidate_scope"],
        "candidate scope differs from source or is empty",
    )
    if record["status"] == "kept":
        guard = record["correctness"]
        require(
            guard["independent_reference_passed"] is True and guard["evidence"],
            "kept serving scope requires independent correctness evidence",
        )
        require(
            guard["acceptance_mode"] == "native", "kept serving scope requires native acceptance"
        )


def check_aklr(root, record, source, args):
    problems = aklr_source.check(root, args)
    require(not problems, "\n".join(problems))
    require(record["status"] == source["status"], "status differs from source")
    prs = {entry["number"]: entry for entry in source["prs"]}
    require(
        record["contributions"] == source["prs"], "contributions differ from validated PR records"
    )
    require(
        record["route_evidence"] == {str(number): pr["e2e_bar"] for number, pr in prs.items()},
        "per-PR route evidence differs from source",
    )
    require(
        record["status"] in {"open", "production-qualified"},
        "unsupported AKLR qualification status",
    )
    unresolved = record["unresolved"]
    require(
        isinstance(unresolved, list)
        and all(isinstance(item, str) and item.strip() for item in unresolved),
        "unresolved must be a list of nonempty qualification issues",
    )
    if record["status"] == "open":
        require(unresolved, "open qualification must record outstanding issues")
    if record["status"] == "production-qualified":
        require(not unresolved, "production qualification cannot have outstanding issues")
        require(
            all(pr["kernel_bar"]["claim"] == "met" for pr in prs.values()),
            "production qualification requires all kernel merge bars to pass",
        )
        for pr in prs.values():
            route = pr["e2e_bar"]
            if route["claim"] == "not_required":
                require(
                    route.get("required") is False
                    and isinstance(route.get("reason"), str)
                    and route["reason"].strip(),
                    "not_required route gate needs explicit applicability and reason",
                )
        require(
            all(pr["e2e_bar"]["claim"] in {"met", "not_required"} for pr in prs.values()),
            "production qualification lacks per-route evidence",
        )
        guard = source["serving_correctness"]
        require(
            guard["independent_reference_passed"] is True
            and guard["evidence"]
            and guard["acceptance_mode"] == "native",
            "production qualification lacks exact serving correctness evidence",
        )
        # An output validator sees only this output. Carry the upstream record
        # and replay its own gate, including the actual same-node comparison.
        integrated = root / "items/result/reintegration"
        require(
            (integrated / "items/text.json").is_file(),
            "production qualification requires a kernel_reintegration_result snapshot",
        )
        receipt = read(integrated / "items/text.json")
        require(receipt["status"] == "kept", "production qualification requires kept reintegration")
        require(
            source["candidate_scope"] == receipt["candidate_scope"],
            "production candidate scope differs from reintegration",
        )
        check_reintegration(integrated, receipt, read(integrated / "items/result/summary.json"), {})


def validate(root, args):
    phase = args["phase"]
    record = read(root / "items/text.json")
    if phase == "profile":
        check_profile(root, record, args["bars"])
    else:
        source = read(root / "items/result/summary.json")
        checks = {
            "baseline": check_baseline,
            "load": check_load,
            "reintegration": check_reintegration,
            "aklr": check_aklr,
        }
        checks[phase](root, record, source, args["bars"])


def main():
    args = read(Path("args.json"))
    materials = read(Path("materials.json"))
    verdicts, reports = {}, []
    for identifier in read(Path("inputs.json")):
        try:
            validate(Path(materials[identifier]), args)
        except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError) as error:
            verdicts[identifier] = False
            reports.append(f"{identifier}: REFUSED. {error}")
        else:
            verdicts[identifier] = True
            reports.append(f"{identifier}: passed source-stage checks")
    Path("verdict.json").write_text(json.dumps(verdicts) + "\n")
    Path("validator_report.txt").write_text("\n".join(reports) + "\n")


if __name__ == "__main__":
    main()
