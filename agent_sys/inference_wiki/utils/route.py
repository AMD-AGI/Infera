#!/usr/bin/env python3
"""Follow diagnosis decisions and original relationships in the Inference Wiki."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

from evidence_tags import HANDBOOK_DIR, direct_artifact, source_tags

GUIDE = Path(__file__).resolve().parents[1]
AGENT_SYS = GUIDE.parent
GRAPH = GUIDE / "graph"
SOURCE_MAP = (
    (GUIDE / HANDBOOK_DIR / "references/knowledge-map.md").relative_to(AGENT_SYS).as_posix()
)


class Reference(NamedTuple):
    path: str
    kind: str
    inherited_from: str | None = None


def load_json(name: str):
    return json.loads((GRAPH / name).read_text(encoding="utf-8"))


def load() -> tuple[dict, dict, list]:
    handbook = load_json("handbook.json")
    supplement = load_json("supplement.json")
    decisions = {item["id"]: item for item in load_json("decisions.json")}
    nodes = {item["id"]: item for item in handbook["nodes"]}
    for item in supplement["nodes"]:
        base = nodes.get(item["id"], {})
        node = {**base, **item}
        tags = set(base.get("tags", ())) | set(item.get("tags", ()))
        artifact = None
        if resource := node.get("resource"):
            # A pointer to a chapter section uses its own curated graph context.
            candidate = GUIDE / resource
            if (
                "#" not in resource
                and candidate.name == "README.md"
                and candidate.is_file()
                and candidate.resolve().is_relative_to(GUIDE)
            ):
                artifact = candidate
        else:
            artifact = direct_artifact(GUIDE, node)
        node["tags"] = sorted(source_tags(tags, artifact, GUIDE))
        nodes[item["id"]] = node
    return nodes, decisions, handbook["edges"] + supplement["edges"]


def reference(node: dict, nodes: dict) -> Reference:
    """Find the published target and identify how it relates to the source node."""
    if resource := node.get("resource"):
        kind = "held" if node.get("availability") == "held" else "direct"
        return Reference(f"{GUIDE.name}/{resource}", kind)
    if node["kind"] == "external-skill":
        skill = AGENT_SYS / "tools" / "skill" / node["id"] / "SKILL.md"
        if skill.is_file():
            return Reference(skill.relative_to(AGENT_SYS).as_posix(), "bundled skill")
        return Reference(f"{SOURCE_MAP}#38-external-skills-referenced", "external skill")
    if path := direct_artifact(GUIDE, node):
        return Reference(path.relative_to(AGENT_SYS).as_posix(), "direct")
    if parent := node.get("parent"):
        parent_ref = reference(nodes[parent], nodes)
        if parent_ref.kind in {"direct", "held", "inherited"}:
            return Reference(parent_ref.path, "inherited", parent_ref.inherited_from or parent)
    return Reference(SOURCE_MAP, "source map")


def validate(nodes: dict, decisions: dict, edges: list) -> None:
    ids = set(nodes)
    for edge in edges:
        if not {edge["from"], edge["to"]} <= ids:
            raise ValueError(f"Edge refers to an unknown node: {edge}")
    for decision in decisions.values():
        if missing := set(decision["evidence"]) - ids:
            raise ValueError(f"{decision['id']} refers to unknown nodes: {sorted(missing)}")
    for node in nodes.values():
        visited = {node["id"]}
        parent = node.get("parent")
        while parent:
            if parent not in nodes:
                raise ValueError(f"{node['id']} refers to an unknown parent: {parent}")
            if parent in visited:
                raise ValueError(f"Cycle in handbook outline at {parent}")
            visited.add(parent)
            parent = nodes[parent].get("parent")
        ref = reference(node, nodes)
        if (node.get("handoff") or node.get("task")) and ref.kind not in {"direct", "held"}:
            raise ValueError(f"{node['id']} declares a handoff without a direct or held reference")
        path = AGENT_SYS / ref.path.split("#", 1)[0]
        if not path.resolve().is_relative_to(AGENT_SYS) or not path.is_file():
            raise ValueError(f"{node['id']} has an unavailable resource: {path}")


def show_node(node: dict, nodes: dict) -> None:
    ref = reference(node, nodes)
    print(f"{node['id']}  {node['title']}")
    print(f"  Tags: {' '.join(node['tags'])}")
    if transferability := node.get("transferability"):
        print(f"  Source applicability: {transferability}")
    if status := node.get("status"):
        print(f"  Evidence status: {status}")
    elif node["kind"] != "external-skill":
        print("  Evidence status: Historical handbook record")
    if (
        node["kind"] != "external-skill"
        and "model:glm-5-2" in node["tags"]
        and "scope:di" in node["tags"]
        and "layout:pd-disaggregated" in node["tags"]
    ):
        print(
            "  Historical GLM PD scores use simulated acceptance unless the source specifies otherwise."
        )
    if summary := node.get("summary"):
        print(f"  Source observation: {summary}")
    provenance = f"inherited from {ref.inherited_from}" if ref.inherited_from else ref.kind
    print(f"  Reference: {provenance}")
    print(f"  From agent_sys/: {ref.path}")


def show_decision(decision: dict, nodes: dict) -> None:
    print(decision["question"])
    print("\nStart from these observed signals")
    for signal in decision["signals"]:
        print(f"  - {signal}")
    print("\nCompare the competing explanations")
    for hypothesis, prediction in decision["alternatives"]:
        print(f"  - {hypothesis}. {prediction}")
    print(f"\nFirst test\n  {decision['first_test']}")
    print(f"\nDecision gate\n  {decision['keep_gate']}")
    print("\nSource evidence")
    for identifier in decision["evidence"]:
        show_node(nodes[identifier], nodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("decide", help="find decision routes by exact tags")
    find.add_argument("tags", nargs="*")
    sources = commands.add_parser("sources", help="find original evidence by exact tags")
    sources.add_argument("tags", nargs="*")
    show = commands.add_parser("show", help="inspect a decision or source node")
    show.add_argument("id")
    neighbors = commands.add_parser("neighbors", help="show typed incoming and outgoing edges")
    neighbors.add_argument("id")
    neighbors.add_argument("--relation")
    commands.add_parser("check", help="validate graph references and records")
    args = parser.parse_args()
    nodes, decisions, edges = load()
    if args.command == "check":
        validate(nodes, decisions, edges)
        print(f"{len(decisions)} decisions, {len(nodes)} nodes, {len(edges)} relationships")
    elif args.command == "decide":
        tags = set(args.tags)
        for item in decisions.values():
            if tags <= set(item["tags"]):
                print(f"{item['id']}\t{item['question']}\t{' '.join(item['tags'])}")
    elif args.command == "sources":
        tags = set(args.tags)
        for node in nodes.values():
            if tags <= set(node["tags"]):
                ref = reference(node, nodes)
                title = node["title"]
                if ref.kind != "direct":
                    title += f" [{ref.kind}]"
                print(f"{node['id']}\t{title}\t{ref.path}")
    elif args.command == "show":
        if args.id in decisions:
            show_decision(decisions[args.id], nodes)
        elif args.id in nodes:
            show_node(nodes[args.id], nodes)
        else:
            parser.error(f"unknown decision or node {args.id}")
    else:
        if args.id not in nodes:
            parser.error(f"unknown node {args.id}")
        for edge in edges:
            if args.id not in (edge["from"], edge["to"]):
                continue
            if not args.relation or edge["relation"] == args.relation:
                print(f"{edge['from']}\t{edge['relation']}\t{edge['to']}\t{edge.get('note', '')}")


if __name__ == "__main__":
    main()
