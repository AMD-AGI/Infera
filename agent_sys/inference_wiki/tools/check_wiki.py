#!/usr/bin/env python3
"""Check the Wiki entry templates and their reusable handoff references."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

WIKI = Path(__file__).resolve().parents[1]
PURPOSES = {"analysis", "e2e", "inprocess", "auxiliary", "kernel-forge"}
TAG = re.compile(r"`([a-z_]+):([a-z0-9-]+)`")
LINK = re.compile(r"\[[^\]]*\]\(([^\s()]+)\)")


def sections(text: str) -> dict[str, str]:
    """Read level-two headings and their bodies outside Markdown fences."""
    heading = ""
    fence = ""
    lines: dict[str, list[str]] = {"": []}
    for line in text.splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            token = marker[1]
            if not fence:
                fence = token
            elif token.startswith(fence) and not line.strip()[len(token) :].strip():
                fence = ""
        elif not fence and line.startswith("## "):
            heading = line[3:].strip()
            if heading in lines:
                raise ValueError(f"repeated heading {heading!r}")
            lines[heading] = []
            continue
        lines[heading].append(line)
    return {title: "\n".join(body) for title, body in lines.items()}


def entries(wiki: Path, layer: str) -> list[Path]:
    return sorted(
        page
        for page in (wiki / layer).glob("*/README.md")
        if not page.parent.name.startswith("_") and page.parent.name != "by-model"
    )


def related_targets(page: Path, text: str) -> set[Path]:
    targets = set()
    for href in LINK.findall(text):
        link = urlsplit(href)
        if not link.scheme and not link.netloc and link.path:
            targets.add((page.parent / unquote(link.path)).resolve())
    return targets


def check(wiki: Path = WIKI) -> list[str]:
    findings = []
    handoffs = entries(wiki, "handoffs")
    handoff_pages = {page.resolve() for page in handoffs}
    handoff_ids = {page.parent.name.removeprefix("pdx-"): page.resolve() for page in handoffs}
    if len(handoff_ids) != len(handoffs):
        findings.append("handoffs: duplicate canonical evidence ID")

    for layer, template in (("handoffs", "handoff"), ("tasks", "task"), ("workflows", "workflow")):
        expected = list(
            sections((wiki / "templates" / f"{template}.md").read_text(encoding="utf-8"))
        )
        expected_type = "handoff" if layer == "handoffs" else "task"
        pages = entries(wiki, layer)
        if not pages:
            findings.append(f"{layer}: no entries")
        for page in pages:
            label = page.relative_to(wiki)
            text = page.read_text(encoding="utf-8")
            try:
                document = sections(text)
            except ValueError as exc:
                findings.append(f"{label}: {exc}")
                continue
            if list(document) != expected:
                findings.append(f"{label}: level-two headings must match the {template} template")
            summary = document[""]
            definitions = [line for line in summary.splitlines() if line.startswith("**Tags**")]
            tags = TAG.findall(definitions[0]) if len(definitions) == 1 else []
            if [value for name, value in tags if name == "agent_sys_type"] != [expected_type]:
                findings.append(f"{label}: expected agent_sys_type:{expected_type}")
            purposes = {value for name, value in tags if name == "main_propose"}
            if not purposes or not purposes <= PURPOSES:
                findings.append(f"{label}: missing or invalid main_propose")

            if template == "handoff":
                primary = "\n".join(
                    line for line in summary.splitlines() if line.startswith("**Primary evidence**")
                )
                sources = related_targets(page, primary)
                if len(sources) != 1 or not all(
                    item.is_file()
                    and item.is_relative_to(wiki.resolve())
                    and item != page.resolve()
                    for item in sources
                ):
                    findings.append(
                        f"{label}: primary evidence must resolve to one local source file"
                    )
                continue

            examples = document.get("Examples and handoffs", "")
            linked = related_targets(page, examples)
            native = (page.parent / "main.yaml.in").is_file()
            if template == "workflow" and not native:
                findings.append(f"{label}: workflow lacks a main.yaml.in package template")
            if not linked & handoff_pages and not (not native and "**Simple tool**" in examples):
                findings.append(
                    f"{label}: link a canonical handoff or explain the simple-tool exception"
                )
            for mirror in sorted(page.parent.glob("assets/examples/*/README.md")):
                expected_page = handoff_ids.get(mirror.parent.name.removeprefix("pdx-"))
                if not expected_page or expected_page not in linked:
                    findings.append(
                        f"{label}: missing handoff for bundled example {mirror.parent.name}"
                    )
    return findings


def main() -> int:
    findings = check()
    if findings:
        for finding in findings:
            print(finding)
        return 1
    print(
        "Wiki templates and example links verified "
        f"({len(entries(WIKI, 'handoffs'))} handoffs, "
        f"{len(entries(WIKI, 'tasks'))} tasks, {len(entries(WIKI, 'workflows'))} workflows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
