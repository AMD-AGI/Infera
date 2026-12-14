#!/usr/bin/env python3
"""Find an optimization path and trace it back to the source comparison."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from build_paths import CATALOG, GUIDE, verdict_counts


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(catalog: dict, args: argparse.Namespace) -> list[dict]:
    words = [word.casefold() for word in args.words]
    tags = set(args.tag)
    rows = []
    for path in catalog["paths"]:
        if args.topic and args.topic != path["topic"]:
            continue
        if args.status and f"status:{args.status}" not in path["tags"]:
            continue
        if not tags <= set(path["tags"]):
            continue
        if words:
            text = " ".join(
                path[key]
                for key in (
                    "id",
                    "intervention",
                    "applies_when",
                    "reported_result",
                    "reported_risk",
                    "reference_text",
                )
            ).casefold()
            if any(word not in text for word in words):
                continue
        rows.append(path)
    return rows


def next_evidence(path: dict) -> str:
    status = set(path["statuses"])
    if len(status) > 1:
        return "Use the verdict for the matching arm. Keep variant, regime and comparator separate."
    if "rejected" in status:
        return "Reopen when a changed bottleneck, implementation or control predicts a different outcome."
    if "void" in status:
        return "Confirm the candidate activates and completes before accepting a throughput comparison."
    if set(path["comparison_flags"]) & {"bundled-effects", "confounded-comparison"}:
        return "Choose a matched control and isolate the change before assigning its share of the effect."
    if status & {"open", "info", "fixed"}:
        return (
            "Check the described premise, then measure the isolated change before assigning a gain."
        )
    if "neutral" in status:
        return "Repeat at a relevant operating point only if the expected change exceeds the comparison spread."
    return (
        "Reproduce the effect in the matching regime and qualify the exact milestone configuration."
    )


def show(path: dict, topic: dict, catalog: dict) -> None:
    print(f"{path['id']}  {path['intervention']}")
    print(f"Tags  {' '.join(path['tags'])}")
    print(
        f"Applicability  {path['applies_when'] if path['applies_when'] != '—' else 'Unspecified by the source row. Confirm the topic premise locally.'}"
    )
    print(f"Discriminate  {topic['discriminate']}")
    print(f"First experiment  {topic['trial']}")
    print(f"Readout  {topic['readout']}")
    print(f"Historical result  {path['reported_result']}")
    print(f"Status and evidence  {path['source_status_and_evidence']}")
    print(f"Transferability  {path['transferability']}")
    print(f"Reported risk  {path['reported_risk']}")
    if flags := path["comparison_flags"]:
        print(f"Comparison context  {', '.join(flags)}")
    print(f"Next evidence  {next_evidence(path)}")
    guide_path = GUIDE.relative_to(GUIDE.parents[1])
    print(f"Source row  {guide_path / catalog['lever_source']}:{path['source_line']}")
    for reference in path["references"]:
        print(
            f"Reference  {reference['kind']}:{reference['id']}  "
            f"(python3 {guide_path}/tools/route.py show "
            f"{reference['id']} from the repository root)"
        )


def stats(catalog: dict) -> None:
    paths = catalog["paths"]
    counts = Counter(path["topic"] for path in paths)
    refs = {(ref["kind"], ref["id"]) for path in paths for ref in path["references"]}
    print(
        f"{len(paths)} primary rows across {len(catalog['topics'])} topics with {len(refs)} typed refs"
    )
    for topic, count in counts.items():
        print(f"  {topic}: {count}")
    print("Primary verdicts (disjoint)")
    for status, count in sorted(verdict_counts(paths).items()):
        print(f"  {status}: {count}")
    print("Other source views")
    for group, rows in catalog["context"].items():
        print(f"  {group}: {len(rows)}")
    print(f"  case-ledger: {len(catalog['case_ledger'])}")


def check(catalog: dict) -> None:
    paths = catalog["paths"]
    nodes = {
        node["id"]
        for name in ("handbook.json", "supplement.json")
        for node in read_json(GUIDE / "graph" / name)["nodes"]
    }
    all_ids = [path["id"] for path in paths]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate optimization-path IDs")
    topic_ids = {topic["id"] for topic in catalog["topics"]}
    if missing_topics := {path["topic"] for path in paths} - topic_ids:
        raise ValueError(f"Unknown path topics: {sorted(missing_topics)}")
    refs = {ref["id"] for path in paths for ref in path["references"]}
    if unknown := refs - nodes:
        raise ValueError(f"Unknown graph evidence references: {sorted(unknown)}")
    for field, items in (
        ("lever_source", paths + [row for rows in catalog["context"].values() for row in rows]),
        ("case_source", catalog["case_ledger"]),
    ):
        source = GUIDE / catalog[field]
        if not source.is_file():
            raise ValueError(f"Missing source: {source}")
        lines = source.read_text(encoding="utf-8").splitlines()
        for row in items:
            line = row["source_line"]
            if line < 1 or line > len(lines) or not lines[line - 1].startswith("|"):
                raise ValueError(f"Invalid table location: {source}:{line}")
    print(f"Validated {len(paths)} primary paths and {len(refs)} referenced graph nodes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("list", help="filter entries by text, tags, topic or verdict")
    find.add_argument("words", nargs="*")
    find.add_argument("--tag", action="append", default=[])
    find.add_argument("--topic")
    find.add_argument(
        "--status",
        choices=("kept", "rejected", "neutral", "void", "open", "fixed", "info", "mixed"),
    )
    find.add_argument("--json", action="store_true")
    item = commands.add_parser("show", help="read one path and its original references")
    item.add_argument("id")
    item.add_argument("--json", action="store_true")
    commands.add_parser("stats", help="count variants and distinguish other archival views")
    commands.add_parser("check", help="check source locations and evidence references")
    args = parser.parse_args()
    catalog = read_json(CATALOG)
    topics = {topic["id"]: topic for topic in catalog["topics"]}
    if args.command == "list":
        if args.topic and args.topic not in topics:
            parser.error(f"unknown topic {args.topic}")
        matches = records(catalog, args)
        if args.json:
            print(json.dumps(matches, ensure_ascii=False))
        else:
            for path in matches:
                print(f"{path['id']}\t{path['intervention']}\t{path['source_status_and_evidence']}")
    elif args.command == "show":
        path = next((row for row in catalog["paths"] if row["id"] == args.id), None)
        if path is None:
            parser.error(f"unknown path {args.id}")
        if args.json:
            print(json.dumps(path, ensure_ascii=False))
        else:
            show(path, topics[path["topic"]], catalog)
    elif args.command == "stats":
        stats(catalog)
    else:
        check(catalog)


if __name__ == "__main__":
    main()
