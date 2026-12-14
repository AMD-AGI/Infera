#!/usr/bin/env python3
"""Convert the promoted handbook's outline and evidence tables to a graph."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from evidence_tags import HANDBOOK_DIR, applicability_tags, direct_artifact, source_tags

GUIDE = Path(__file__).resolve().parents[1]
HANDBOOK = GUIDE / HANDBOOK_DIR / "references/knowledge-map.md"
OUTPUT = GUIDE / "graph/handbook.json"
TOPIC_STAGES = {
    "prefill": ("p",),
    "decode": ("d",),
    "kv-transfer": ("p", "d", "kv"),
    "deployment-shape": ("p", "d", "kv"),
    "router": ("router", "p", "d"),
    "memory": ("p", "d"),
    "spec-decoding": ("p", "d"),
    "kernels": ("p", "d"),
}
IDENTIFIER = re.compile(r"`([a-z][a-z0-9_-]*)`")
OUTLINE = re.compile(r"^( *)([a-z][a-z0-9-]*) \(([a-z][a-z-]*)\)(?: \[([HS])\])?$")


def cell_ids(value: str) -> list[str]:
    return IDENTIFIER.findall(value)


def build_graph(text: str) -> dict:
    """Recover the published rows, with stable IDs and explicit relations."""
    nodes: dict[str, dict] = {}
    edges: dict[tuple[str, str, str], dict] = {}
    stack: list[tuple[int, str]] = []
    section = ""
    table = ""

    def make_node(node_id: str) -> dict:
        if node_id not in nodes:
            nodes[node_id] = {"id": node_id, "kind": "reference", "title": node_id}
        return nodes[node_id]

    def add_edge(source: str, relation: str, target: str, note: str = "") -> None:
        make_node(source)
        make_node(target)
        edge = {"from": source, "relation": relation, "to": target}
        if note:
            edge["note"] = note
        edges.setdefault((source, relation, target), edge)

    for line in text.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            section = line.lstrip("# ").partition(" ")[0]
            table = ""
            continue
        if section == "1b." and (match := OUTLINE.fullmatch(line)):
            indent, node_id, kind, placement = match.groups()
            while stack and stack[-1][0] >= len(indent):
                stack.pop()
            node = make_node(node_id)
            node["kind"] = kind
            if placement:
                node["handoff"] = node_id
                node["source_layout"] = {"H": "bundled", "S": "standalone"}[placement]
            if stack:
                node["parent"] = stack[-1][1]
                add_edge(node_id, "part-of", stack[-1][1])
            stack.append((len(indent), node_id))
            continue
        if not line.startswith("|") or not line.rstrip().endswith("|"):
            continue
        cells = [field.strip() for field in line.strip().strip("|").split("|")]
        if cells[0] == "Node (depth)":
            table = "node"
        elif cells[0] == "Node" and cells[1] == "See also":
            table = "related"
        elif len(cells) == 4 and cells[1] == "Relation":
            table = "edge"
        elif cells[0].lower() == "id" and cells[1] == "Title":
            table = "kernel"
        elif table and (ids := cell_ids(cells[0])):
            if table == "node":
                node = make_node(ids[0])
                _, title, kind, transferability, summary, handoff = cells
                node.update(
                    title=title, kind=kind, transferability=transferability, summary=summary
                )
                recorded = re.search(r"`handoff:([a-z0-9-]+)`", handoff)
                if recorded:
                    node["handoff"] = recorded[1]
            elif table == "kernel":
                _, title, contract, parent, status, summary = cells
                node = make_node(ids[0])
                kinds = cell_ids(contract)
                node.update(title=title, kind="handoff", status=status, summary=summary)
                if len(kinds) == 2:
                    node.update(output_kind=kinds[0], task=kinds[1], handoff=ids[0])
                if parent.startswith("`") and (parents := cell_ids(parent)):
                    node["parent"] = parents[0]
                    add_edge(ids[0], "part-of", parents[0])
            else:
                relation = "related" if table == "related" else cells[1]
                targets = cell_ids(cells[1] if table == "related" else cells[2])
                note = "" if table == "related" else cells[3]
                if relation == "skill":
                    for target in targets:
                        make_node(target)["kind"] = "external-skill"
                for source in ids:
                    for target in targets:
                        add_edge(source, relation, target, note)

    for node in nodes.values():
        lineage = node
        while lineage.get("parent") and lineage["parent"] != "root":
            lineage = nodes[lineage["parent"]]
        topic = lineage["id"]
        tags = {f"kind:{node['kind']}", f"topic:{topic}", "workload:agentic", "goal:max-tput"}
        tags.update(applicability_tags(node.get("transferability", "")))
        tags.update(f"stage:{stage}" for stage in TOPIC_STAGES.get(topic, ("all",)))
        if node.get("task"):
            tags.add(f"task:{node['task'].replace('_', '-')}")
        if topic.startswith("case-muse") or node["id"].startswith("muse-"):
            tags.update(
                (
                    "scope:aggregated",
                    "model:muse-spark-open",
                    "layout:aggregated",
                    "hardware:mi355x",
                )
            )
        else:
            tags.update(("scope:di", "layout:pd-disaggregated", "model:glm-5-2", "hardware:mi355x"))
        if node["id"] in {"shape-pd-vs-aggregated", "prefill-delayer-agg"}:
            tags.update(("scope:aggregated", "layout:aggregated"))
        if node["id"] == "prefill-delayer-agg":
            # The measured delayer controls were aggregated. The PD arm was unmeasured.
            tags.difference_update(("scope:di", "layout:pd-disaggregated"))
        if node["kind"] == "external-skill":
            tags = {"kind:external-skill"}
        else:
            tags = source_tags(tags, direct_artifact(GUIDE, node), GUIDE)
        node["tags"] = sorted(tags)
    return {
        "version": 1,
        "source": "pd_agentx_tuning handbook / Knowledge map for AgentX serving experiments",
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HANDBOOK)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="verify the checked-in graph")
    args = parser.parse_args()
    graph = build_graph(args.source.read_text(encoding="utf-8"))
    data = json.dumps(graph, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if args.output.read_text(encoding="utf-8") != data:
            parser.error(f"{args.output} differs from the handbook tables")
    else:
        args.output.write_text(data, encoding="utf-8")
    print(f"{len(graph['nodes'])} nodes and {len(graph['edges'])} typed relationships")


if __name__ == "__main__":
    main()
