"""Validate closed-loop experiment numbers and the standalone replay kit."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from jsonschema import Draft202012Validator, FormatChecker

SCHEMA = "summary.schema.json"
REPLAY_VERSIONS = "replay_versions.json"
REPLAY_FILES = {
    "items/code/check.py": "check.py",
    "items/code/summary.schema.json": SCHEMA,
    "items/command": "replay_command.sh",
}
ROUNDING_TOLERANCE = 0.0051
README_SECTIONS = ("Tree position", "Propose reason", "Feed back", "Sources")


def reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        reject_constant(value)
    return parsed


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(
            stream,
            parse_constant=reject_constant,
            parse_float=finite_float,
            object_pairs_hook=unique_object,
        )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(values, field):
    result = {item[field]: item for item in values}
    require(len(result) == len(values), f"Duplicate {field}")
    return result


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_replay_files(content, trusted):
    released = load(trusted / REPLAY_VERSIONS)
    for relative, trusted_name in REPLAY_FILES.items():
        path = content / relative
        require(path.is_file() and not path.is_symlink(), f"{relative}: regular file required")
        accepted = {sha256(trusted / trusted_name), *released[relative]}
        require(
            sha256(path) in accepted,
            f"{relative}: copy the trusted replay file or a version listed in {REPLAY_VERSIONS}",
        )


def check(content, schema_path):
    summary = load(content / "items/result/summary.json")
    schema = load(schema_path)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(summary)
    period = summary["period_utc"]
    require(period["start"] <= period["end"], "UTC evidence dates are reversed")
    layout_tags = {tag for tag in summary["tags"] if tag.startswith("layout:")}
    require(layout_tags == {f"layout:{summary['layout']}"}, "Use exactly the canonical layout tag")
    runs = keyed(summary["runs"], "id")
    sources = keyed(summary["sources"], "id")
    comparisons = keyed(summary["comparisons"], "id")
    observations = set()
    for run in runs.values():
        require(run["source"] in sources, f"{run['id']}: undefined source")
        require(math.isfinite(run["value"]), f"{run['id']}: non-finite value")
        record = sources[run["source"]]
        observation = (record["sha256"], record["locator"])
        require(observation not in observations, f"{run['id']}: reused source observation")
        observations.add(observation)
    for comparison in comparisons.values():
        label = comparison["id"]
        control_ids = comparison["control"]
        candidate_ids = comparison["candidate"]
        require(not set(control_ids).intersection(candidate_ids), f"{label}: arms overlap")
        require(set(control_ids + candidate_ids) <= runs.keys(), f"{label}: undefined run ID")
        control = [runs[key] for key in control_ids]
        candidate = [runs[key] for key in candidate_ids]
        if comparison["class"] == "matched":
            for field in ("node", "regime", "concurrency"):
                values = {row[field] for row in control + candidate}
                require(
                    len(values) == 1 and None not in values,
                    f"{label}: matched arms differ on {field}",
                )
        a = mean(row["value"] for row in control)
        b = mean(row["value"] for row in candidate)
        derived = (b / a - 1) * 100
        require(math.isfinite(derived), f"{label}: non-finite computed delta")
        require(
            math.isclose(derived, comparison["delta_pct"], rel_tol=0, abs_tol=ROUNDING_TOLERANCE),
            f"{label}: reported {comparison['delta_pct']}%, computed {derived:.4f}%",
        )
    headline = summary["headline"]
    require(headline["comparison_id"] in comparisons, "Headline reference does not resolve")
    comparison = comparisons[headline["comparison_id"]]
    value = mean(runs[key]["value"] for key in comparison["candidate"])
    require(
        math.isclose(value, headline["value"], rel_tol=0, abs_tol=ROUNDING_TOLERANCE),
        f"Headline value {headline['value']} differs from candidate mean {value:.4f}",
    )
    return summary


def run_validator():
    from handoff.readme import check as check_readme

    zone = Path.cwd()
    trusted = Path(__file__).parent
    materials = load(zone / "materials.json")
    verdict = {}
    report = []
    for handoff_id, path in materials.items():
        try:
            content = Path(path)
            check_readme(content, README_SECTIONS)
            check_replay_files(content, trusted)
            check(content, trusted / SCHEMA)
        except Exception as error:
            verdict[handoff_id] = False
            report.append(f"{handoff_id}: {type(error).__name__}: {str(error).splitlines()[0]}")
        else:
            verdict[handoff_id] = True
            report.append(
                f"{handoff_id}: README sections, schema, source references, arithmetic and replay kit pass"
            )
    (zone / "verdict.json").write_text(json.dumps(verdict) + "\n", encoding="utf-8")
    (zone / "validator_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("content", nargs="?", type=Path)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name(SCHEMA))
    args = parser.parse_args()
    if args.content is None:
        run_validator()
        return
    summary = check(args.content, args.schema)
    headline = summary["headline"]
    print(f"{summary['node_id']} — {headline['value']:.2f} {headline['metric']}")
    for comparison in summary["comparisons"]:
        print(f"{comparison['id']} [{comparison['class']}] {comparison['delta_pct']:+.2f}%")


if __name__ == "__main__":
    main()
