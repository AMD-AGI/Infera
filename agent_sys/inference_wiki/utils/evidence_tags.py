"""Use the guide's canonical tags at an evidence boundary."""

from __future__ import annotations

import re
from pathlib import Path

from find import TAG, TAG_LINE

APPLICABILITY = re.compile(r"\b(arch|layout):([a-z0-9][a-z0-9+/-]*)", re.IGNORECASE)
CONTEXT = {
    "deployment",
    "engine",
    "goal",
    "hardware",
    "layout",
    "model",
    "scope",
    "stage",
    "workload",
}
HANDBOOK_DIR = Path("handoffs/_pd-archive/assets/handbook")
# The archived handbook retains the original IDs used by the graph.
PUBLIC_HANDOFF_IDS = {"tools": "misc"}
PRIMARY_EVIDENCE = re.compile(r"^\*\*Primary evidence\*\*\s*:?\s*\[[^\]\n]+\]\(([^)\n]+)\)", re.M)


def applicability_tags(text: str) -> set[str]:
    return {
        f"{dimension.lower()}:{part.lower()}"
        for dimension, values in APPLICABILITY.findall(text)
        for part in re.split(r"[+/]", values)
        if part
    }


def direct_artifact(guide: Path, node: dict) -> Path | None:
    identifier = node.get("handoff", node["id"])
    public_id = PUBLIC_HANDOFF_IDS.get(identifier, identifier)
    candidates = [
        guide / "handoffs" / public_id / "README.md",
        guide / "handoffs" / f"pdx-{identifier}" / "README.md",
    ]
    tasks = guide / "tasks"
    if task := node.get("task"):
        candidates.append(tasks / task / "assets/examples" / identifier / "README.md")
    candidates.append(guide / HANDBOOK_DIR / "handoffs" / identifier / "README.md")
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def declared_tags(artifact: Path) -> set[str]:
    with artifact.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("## "):
                break
            if TAG_LINE.fullmatch(line.rstrip()):
                return {
                    tag for tag in re.findall(rf"`({TAG})`", line) if not tag.startswith("kind:")
                }
    return set()


def source_tags(tags: set[str], artifact: Path | None, guide: Path) -> set[str]:
    """Use the actual evidence's context and the Wiki entry's classification."""
    if artifact is None:
        return tags
    declared = declared_tags(artifact)
    with artifact.open(encoding="utf-8") as stream:
        if match := PRIMARY_EVIDENCE.search(stream.read(20_000)):
            evidence = (artifact.parent / match[1].strip("<>").split("#", 1)[0]).resolve()
            if evidence.is_relative_to(guide.resolve()) and evidence.is_file():
                classification = {
                    tag for tag in declared if tag.startswith(("main_propose:", "agent_sys_type:"))
                }
                declared = declared_tags(evidence) | classification
    dimensions = {tag.split(":", 1)[0] for tag in declared} & CONTEXT
    if "scope" in dimensions and "layout" not in dimensions:
        if "scope:di" not in declared:
            tags = tags - {"layout:pd-disaggregated"}
        if "scope:aggregated" not in declared:
            tags = tags - {"layout:aggregated"}
    return {tag for tag in tags if tag.split(":", 1)[0] not in dimensions} | declared
