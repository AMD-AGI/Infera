#!/usr/bin/env python3
"""Check the Wiki entry templates and their reusable handoff references."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

WIKI = Path(__file__).resolve().parents[1]
PURPOSES = {"analysis", "e2e", "inprocess", "auxiliary", "kernel-forge"}
TAG = re.compile(r"`([a-z][a-z0-9_-]*):([a-z0-9]+(?:-[a-z0-9]+)*)`")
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
    if layer == "handoffs":
        root = wiki / layer
        return sorted(
            page
            for page in root.glob("*/*/README.md")
            if not page.relative_to(root).parts[0].startswith("_")
            and page.relative_to(root).parts[0] != "by-model"
        )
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
    task_pages = {
        page.resolve() for layer in ("tasks", "workflows") for page in entries(wiki, layer)
    }
    task_ids = {page.parent.name for page in task_pages}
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
                models = {value for name, value in tags if name == "model"}
                if not models:
                    findings.append(f"{label}: expected recorded model tag")
                elif page.parent.parent.name != (
                    next(iter(models)) if len(models) == 1 else "multi-model"
                ):
                    findings.append(f"{label}: model directory must match the model tag(s)")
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
                producer = next(
                    (
                        line
                        for line in summary.splitlines()
                        if line.startswith("**Producing task**")
                    ),
                    "",
                )
                if not producer:
                    findings.append(
                        f"{label}: declare the producing Task or original informal operation"
                    )
                elif any(target not in task_pages for target in related_targets(page, producer)):
                    findings.append(
                        f"{label}: producing Task must resolve to a canonical Task or Workflow"
                    )
                else:
                    for target in related_targets(page, producer):
                        examples = sections(target.read_text(encoding="utf-8")).get(
                            "Examples and handoffs", ""
                        )
                        if page.resolve() not in related_targets(target, examples):
                            findings.append(f"{label}: producing Task must index this Handoff")
                continue

            examples = document.get("Examples and handoffs", "")
            linked = related_targets(page, examples)
            native = (page.parent / "main.yaml.in").is_file()
            if template == "workflow" and not native:
                findings.append(f"{label}: workflow lacks a main.yaml.in package template")
            elif template == "workflow":
                from yaml import safe_load

                association = page.parent / "task-links.json"
                if not association.is_file():
                    findings.append(f"{label}: workflow must declare Task references")
                else:
                    links = json.loads(association.read_text(encoding="utf-8"))
                    manifest = safe_load((page.parent / "main.yaml.in").read_text(encoding="utf-8"))
                    closures = {leaf["closure"] for leaf in manifest["task"]["subgraph"]}
                    if set(links) != closures:
                        findings.append(
                            f"{label}: Task references must cover the native workflow closures"
                        )
                    for closure, names in links.items():
                        if not names or not isinstance(names, list) or set(names) - task_ids:
                            findings.append(
                                f"{label}: {closure} has invalid canonical Task references"
                            )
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


def validate_versions(wiki: Path = WIKI) -> None:
    """Verify the shared source cutoff and cumulative adoption history."""
    versions = json.loads((wiki / "versions.json").read_text(encoding="utf-8"))
    if not isinstance(versions, list) or not versions:
        raise ValueError("versions.json must contain a nonempty revision history")
    previous_time = None
    previous_prs = None
    for entry in versions:
        if not isinstance(entry, dict) or set(entry) != {"timestamp", "knowledge_prs"}:
            raise ValueError("revision entry requires timestamp and knowledge_prs")
        timestamp = entry["timestamp"]
        if not isinstance(timestamp, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", timestamp
        ):
            raise ValueError("revision cutoff must be a UTC timestamp")
        current_time = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        prs = entry["knowledge_prs"]
        if (
            not isinstance(prs, list)
            or any(type(pr) is not int or pr <= 0 for pr in prs)
            or prs != sorted(set(prs))
        ):
            raise ValueError("knowledge_prs must contain unique positive PR numbers in order")
        current_prs = set(prs)
        if previous_time is not None and current_time >= previous_time:
            raise ValueError("revision cutoffs must be strictly newest first")
        if previous_prs is not None and not current_prs <= previous_prs:
            raise ValueError("knowledge_prs must be cumulative")
        previous_time = current_time
        previous_prs = current_prs


def _verify_published_file(base: Path, name: str, digest: str, manifest: Path) -> None:
    """Check a published file within the declaring manifest's path scope."""
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"{manifest}: invalid published path {name!r}")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{manifest}: invalid published SHA-256 for {name}")
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError(f"{manifest}: published path escapes its scope: {name}")
    if not target.is_file():
        raise ValueError(f"{manifest}: missing published artifact: {name}")
    actual = hashlib.sha256()
    with target.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(block)
    if actual.hexdigest() != digest:
        raise ValueError(f"{manifest}: published SHA-256 mismatch: {name}")


def validate_published_artifacts(wiki: Path = WIKI) -> int:
    """Verify public payload checksums without accessing original source paths."""
    wiki = wiki.resolve()
    count = 0

    def read_manifest(manifest: Path) -> dict:
        if not manifest.parent.resolve().is_relative_to(
            wiki
        ) or not manifest.resolve().is_relative_to(wiki):
            raise ValueError(f"{manifest}: manifest escapes the Wiki")
        return json.loads(manifest.read_text(encoding="utf-8"))

    for manifest in sorted((wiki / "handoffs").glob("*/*/SOURCE.json")):
        if manifest.relative_to(wiki / "handoffs").parts[0].startswith("_"):
            continue
        for row in read_manifest(manifest).get("source_files", []):
            if not {"public_path", "public_sha256", "published_sha256"} & row.keys():
                continue
            digest = row.get("public_sha256", row.get("published_sha256"))
            if "published_sha256" in row and row["published_sha256"] != digest:
                raise ValueError(f"{manifest}: inconsistent published checksums")
            _verify_published_file(manifest.parent, row.get("public_path"), digest, manifest)
            count += 1

    for ledger in sorted((wiki / "graph/source-coverage").glob("*.json")):
        for row in read_manifest(ledger)["records"]:
            provenance = row.get("provenance", {})
            if "public_file_sha256" in provenance:
                _verify_published_file(
                    wiki, row["source"].get("path"), provenance["public_file_sha256"], ledger
                )
                count += 1

    promotion = wiki / "handoffs/_pd-archive/PROMOTION.tsv"
    if promotion.parent.exists():
        if not promotion.is_file():
            raise ValueError(f"{promotion}: missing published archive manifest")
        if not promotion.parent.resolve().is_relative_to(
            wiki
        ) or not promotion.resolve().is_relative_to(wiki):
            raise ValueError(f"{promotion}: manifest escapes the Wiki")
        with promotion.open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream, delimiter="\t")
            if not {"public_path", "published_sha256"} <= set(rows.fieldnames or ()):
                raise ValueError(f"{promotion}: missing published checksum columns")
            for row in rows:
                _verify_published_file(
                    promotion.parent, row.get("public_path"), row.get("published_sha256"), promotion
                )
                count += 1
    return count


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
    from route_records import (
        coverage_text,
        handoff_index_text,
        index_text,
        load_routes,
        validate_coverage,
        validate_routes,
    )

    routes = load_routes(WIKI)
    try:
        validate_versions(WIKI)
        published = validate_published_artifacts(WIKI)
        validate_routes(routes, WIKI)
        count = validate_coverage(routes, WIKI)
        index = WIKI / "graph/index.json"
        if not index.is_file() or index.read_text(encoding="utf-8") != index_text(routes):
            raise ValueError("graph/index.json is stale; run utils/route.py build-index")
        catalog = WIKI / "handoffs/INDEX.md"
        if not catalog.is_file() or catalog.read_text(encoding="utf-8") != handoff_index_text(WIKI):
            raise ValueError("handoffs/INDEX.md is stale; run utils/route.py build-index")
        coverage = WIKI / "graph/coverage.md"
        if not coverage.is_file() or coverage.read_text(encoding="utf-8") != coverage_text(
            routes, WIKI
        ):
            raise ValueError("graph/coverage.md is stale; run utils/route.py build-index")
    except ValueError as exc:
        print(exc)
        return 1
    print(f"Validated {len(routes)} cause/solution relationships and {count} source dispositions")
    print(f"Validated {published} published artifact checksums")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
