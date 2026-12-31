#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Query the shared cause/solution graph and its canonical Wiki references."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from difflib import get_close_matches

from check_wiki import unmatched_query_notes, validate_query_tags
from route_records import (
    GRAPH,
    WIKI,
    coverage_text,
    entry_paths,
    handoff_index_text,
    handoff_paths,
    handoff_query,
    index_text,
    load_routes,
    select,
    validate_coverage,
    validate_routes,
)


def matching_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cause", action="append", default=[], help="candidate cause ID; repeat to include several"
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="exact applicability tag; repeat to require several",
    )
    parser.add_argument("--diagnostic", help="canonical diagnostic Task ID")
    parser.add_argument("--handoff", help="reference to a practical evidence Handoff")
    parser.add_argument("--query", default="", help="search the relationship text")
    parser.add_argument("--json", action="store_true", help="return the records as JSON")


def dump(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


RECOVERY_INVENTORY = "graph/missing-handoffs.json"


def recovery_records() -> dict[tuple[str, str], dict]:
    """Index the source recovery inventory by relationship and experience ID."""
    path = WIKI / RECOVERY_INVENTORY
    if not path.is_file():
        return {}
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    return {(item["relationship"], item["experience"]): item for item in records}


def describe(route: dict) -> None:
    tasks = entry_paths(WIKI, ("tasks", "workflows"))
    handoffs = handoff_paths(WIKI)
    recovery = recovery_records()
    print(f"{route['id']}  {route['solution']['title']}")
    cause = route["cause"]
    print(f"Cause: {cause['id']} — {cause['description']}")
    print("Observed signals:")
    for signal in cause["signals"]:
        print(f"  {signal}")
    print("Diagnostic Tasks:")
    for item in route["diagnostics"]:
        print(f"  {item['task']}  {tasks[item['task']]}")
        for observation in item["observations"]:
            print(f"    {observation}")
        print(f"    Discriminate: {item['discriminate']}")
    solution = route["solution"]
    print(f"Action Task: {solution['task']}  {tasks[solution['task']]}")
    print(f"Action: {solution['action']}")
    print(f"Parameters: {json.dumps(solution['parameters'], ensure_ascii=False)}")
    print(f"Mechanism: {solution['mechanism']}")
    print(f"Verification: {solution['verification']}")
    for item in solution["pitfalls"]:
        print(f"  Pitfall: {item}")
    print(f"Tags: {' '.join(route['tags'])}")
    print("Source evidence:")
    for item in route["sources"]:
        print(f"  {item.get('path', item.get('url'))} [{item['locator']}] — {item['description']}")
    print("Individual experiences:")
    for item in route["experiences"]:
        print(f"  {item['score']:+g}  {item['id']}  {item['description']}")
        print(f"    Context: {item['context']}")
        if item.get("tags"):
            print("    Measured context tags: " + " ".join(item["tags"]))
        if item.get("handoff"):
            print(f"    Handoff: {handoffs[item['handoff']]}")
        print(
            f"    Source: {item['source'].get('path', item['source'].get('url'))} [{item['source']['locator']}]"
        )
        if record := recovery.get((route["id"], item["id"])):
            print(f"    Recovery record: {RECOVERY_INVENTORY}")
            print(f"      Original run: {record['run']}")
            for value in record["missing"]:
                print(f"      Missing: {value}")
            for value in record["checked"]:
                print(f"      Checked: {value}")


def grouped(records: list[dict], key: str) -> list[dict]:
    groups = defaultdict(list)
    for route in records:
        identifiers = (
            [route["cause"]["id"]]
            if key == "cause"
            else [item["task"] for item in route["diagnostics"]]
        )
        for identifier in identifiers:
            groups[identifier].append(route)
    return [
        {
            "id": identifier,
            "title": rows[0]["cause"]["title"] if key == "cause" else identifier,
            "causes": sorted({row["cause"]["id"] for row in rows}),
            "routes": [row["id"] for row in rows],
        }
        for identifier, rows in sorted(groups.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("candidates", "find all eligible cause/solution relationships"),
        ("causes", "browse candidate causes and their solutions"),
        ("diagnostics", "find reusable diagnostic Tasks and related routes"),
    ):
        matching_options(commands.add_parser(name, help=help_text))
    show = commands.add_parser("show", help="read the full relationship and evidence")
    show.add_argument("id")
    show.add_argument("--json", action="store_true")
    for name, help_text in (
        ("task", "resolve a canonical executable Task or Workflow ID"),
        ("handoff", "resolve a canonical Handoff ID"),
    ):
        lookup = commands.add_parser(name, help=help_text)
        lookup.add_argument("id")
    build = commands.add_parser(
        "build-index", help="generate reverse lookups from authored records"
    )
    build.add_argument("--check", action="store_true")
    commands.add_parser(
        "check", help="check the route contract, coverage references and generated index"
    )
    args = parser.parse_args()

    try:
        execute(parser, args)
    except ValueError as exc:
        parser.error(str(exc))


def execute(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command in {"task", "handoff"}:
        records = (
            entry_paths(WIKI, ("tasks", "workflows"))
            if args.command == "task"
            else handoff_paths(WIKI)
        )
        identifier = handoff_query(args.id) if args.command == "handoff" else args.id
        if identifier not in records:
            parser.error(f"unknown {args.command} ID: {args.id}")
        print(WIKI / records[identifier])
        return

    routes = load_routes()
    if args.command in {"check", "build-index"}:
        validate_routes(routes)
        count = validate_coverage(routes)
        target = GRAPH / "index.json"
        expected = index_text(routes)
        catalog = WIKI / "handoffs/INDEX.md"
        catalog_text = handoff_index_text(WIKI)
        coverage = GRAPH / "coverage.md"
        report = coverage_text(routes, WIKI)
        if args.command == "check" or args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != expected:
                parser.error("graph/index.json is stale; run route.py build-index")
            if not catalog.is_file() or catalog.read_text(encoding="utf-8") != catalog_text:
                parser.error("handoffs/INDEX.md is stale; run route.py build-index")
            if not coverage.is_file() or coverage.read_text(encoding="utf-8") != report:
                parser.error("graph/coverage.md is stale; run route.py build-index")
        else:
            target.write_text(expected, encoding="utf-8")
            catalog.write_text(catalog_text, encoding="utf-8")
            coverage.write_text(report, encoding="utf-8")
        print(f"{len(routes)} cause/solution relationships, {count} reviewed source records")
        return
    if args.command == "show":
        if args.id not in routes:
            parser.error(f"unknown relationship: {args.id}")
        if args.json:
            dump(routes[args.id])
        else:
            describe(routes[args.id])
        return

    available = {tag for route in routes.values() for tag in route["tags"]}
    validate_query_tags(args.tag, available)
    for note in unmatched_query_notes(args.tag, available):
        print(f"note: {note}", file=sys.stderr)

    def require_id(name, value, choices):
        if value not in choices:
            matches = get_close_matches(value, sorted(choices))
            hint = f". Did you mean {', '.join(matches)}?" if matches else ""
            parser.error(f"unknown {name} ID: {value}{hint}")

    for cause in args.cause:
        require_id("cause", cause, {route["cause"]["id"] for route in routes.values()})
    if args.diagnostic is not None:
        require_id(
            "diagnostic",
            args.diagnostic,
            {method["task"] for route in routes.values() for method in route["diagnostics"]},
        )
    if args.handoff is not None:
        require_id("handoff", handoff_query(args.handoff), handoff_paths(WIKI))
    result = select(
        routes,
        causes=args.cause,
        tags=args.tag,
        diagnostic=args.diagnostic,
        handoff=args.handoff,
        query=args.query,
    )
    if args.command == "candidates":
        if args.json:
            dump(result)
        else:
            for item in result:
                print(
                    f"{item['id']}\t{item['cause']['id']}\t{item['solution']['title']}\t{' '.join(item['tags'])}"
                )
    else:
        groups = grouped(result, "cause" if args.command == "causes" else "diagnostic")
        if args.json:
            dump(groups)
        else:
            for item in groups:
                print(f"{item['id']}\t{item['title']}\t{', '.join(item['routes'])}")


if __name__ == "__main__":
    main()
