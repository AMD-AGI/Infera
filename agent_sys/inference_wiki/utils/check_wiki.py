#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the Wiki entry templates and their reusable handoff references."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import subprocess
import zlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit

WIKI = Path(__file__).resolve().parents[1]
PURPOSES = {"analysis", "e2e", "inprocess", "auxiliary", "kernel-forge"}
TAG_PATTERN = r"[a-z][a-z0-9_-]*:[a-z0-9]+(?:-[a-z0-9]+)*"
TAG_LINE = re.compile(rf"^\*\*Tags\*\* (?:`{TAG_PATTERN}`\s*)+$")
TAG_VALUES = {
    "agent_sys_type": {"task", "handoff"},
    "main_propose": PURPOSES,
    "scope": {"di", "aggregated"},
    "goal": {"max-tput", "reduce-tpot"},
    "kind": {"wiki", "index", "notes", "prompt", "route", "workflow", "task", "tool", "handoff"},
    "stage": {"p", "d", "kv", "router", "all"},
    "quality": {"operator-validated"},
    "role": {"diagnostic"},
}
TAG_DIMENSIONS = TAG_VALUES.keys() | {
    "workload",
    "cause",
    "bottleneck",
    "method",
    "deployment",
    "layout",
    "parallel",
    "engine",
    "model",
    "arch",
    "hardware",
    "attention",
    "moe",
    "main-kernel",
    "evidence",
}
LINK = re.compile(r"\[[^\]]*\]\((<[^>\n]+>|[^\s()]+)(?:\s+['\"][^'\"]+['\"])?\)")
# A backtick fence cannot carry a backtick in its info string, so a one-line
# "``` text ```" is an inline code span and does not open a fence.
FENCE = r"^ {0,3}(`{3,}(?=[^`]*$)|~{3,})"
# Shared generic sentences that stood in for source-specific pitfalls. The first,
# with a final newline, is the 175-byte items/watchout placeholder (SHA-256
# 3956cb0e64fabe48937c7bb8653a794c4ac87cfe4955ea6507538f1fd34a46f8).
GENERIC_PITFALLS = (
    "Preserve the published measurement, hardware, workload and acceptance scope. "
    "Revalidate accuracy, engagement and the matched control when changing the "
    "deployment or operator.",
    "Use the exact context and applicable correctness/measurement boundary in the "
    "retained evidence. Required controls supply comparison context; they carry the "
    "selected solution's scope and measurement constraints.",
)
PITFALL_SECTIONS = ("Watch out", "Boundary", "Applicability")
# Citations of a page's own "Watch out" section: 'see Watch out', 'in Watch out',
# '(Watch out)', 'README "Watch out"' and numbered 'Watch out N'. Prose such as
# 'Watch out for ...' and lists of section names are not citations.
WATCH_OUT_CITATION = re.compile(
    r"(?P<lead>(?<![\w-])(?:[Ss]ee|[Ii]n|README)\s+|\()?"
    r"(?P<open>[\"“]?)\bWatch out\b(?P<close>[\"”]?)(?:\s+(?P<item>\d+)\b)?"
)
WATCH_OUT_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+Watch out\b")
TEXT_LINK = re.compile(r"\[([^\]]*)\]\((<[^>\n]+>|[^\s()]+)(?:\s+['\"][^'\"]+['\"])?\)")
# Bundled command inputs. HANDOFF_DIR is the entry directory and $(dirname "$0") the
# command's own items/ directory; KIT_DIR is the external deployment kit.
SHELL_NAME = re.compile(r"[A-Za-z_]\w*")
SHELL_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)=")
SHELL_DEFAULT = re.compile(r"\$\{([A-Za-z_]\w*):([=?])")
SHELL_EXPANSION = re.compile(r"\$(?:[{(]|[A-Za-z_]\w*)")
SHELL_PATH = re.compile(r"/[\w.*/-]+")
SCRIPT_DIRECTORY = re.compile(
    r"\$\(\s*dirname\s+\"?\$(?:0|\{BASH_SOURCE(?:\[0\])?\})\"?\s*\)(?P<path>/[\w.*/-]*)?"
)
ROOT_VARIABLES = {"HANDOFF_DIR": "handoff", "KIT_DIR": "kit"}
PAYLOAD_DIRECTORIES = ("code", "codes")
CODE_SPAN = re.compile(r"`([^`\n]+)`")
DOCUMENTED_INPUT = re.compile(r"(?<![\w./-])items/codes?/[\w.*/-]*")
PAYLOAD_LAYOUT = re.compile(r"(?:^|/)items/codes?/")


def sections(text: str) -> dict[str, str]:
    """Read level-two headings and their bodies outside Markdown fences."""
    heading = ""
    fence = ""
    lines: dict[str, list[str]] = {"": []}
    for line in text.splitlines():
        marker = re.match(FENCE, line)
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


def page_tags(page: Path) -> list[str]:
    """Parse one canonical header with a usable source location."""
    try:
        return entry_tags(sections(page.read_text(encoding="utf-8"))[""])
    except ValueError as exc:
        raise ValueError(f"{page}: {exc}") from exc


def lookup_pages(wiki: Path):
    """The same public navigation surface for lookup and validation."""
    pages = set(wiki.glob("*.md"))
    for layer in ("handoffs", "tasks", "workflows"):
        pages.update(entries(wiki, layer))
    for layer in ("handoffs", "tasks", "workflows", "prompts", "utils"):
        pages.update((wiki / layer).glob("*.md"))
    pages.update((wiki / "handoffs/by-model").glob("*.md"))
    pages.update((wiki / "handoffs/by-model").glob("*/*.md"))
    pages.update((wiki / "workflows").glob("*/*.md"))
    return sorted(pages)


def numbered_prose_lines(text: str):
    """Yield line numbers and lines outside Markdown fences."""
    fence = ""
    for number, line in enumerate(text.splitlines(), 1):
        marker = re.match(FENCE + r"(.*)$", line)
        if marker:
            if not fence:
                fence = marker[1]
            elif marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif not fence:
            yield number, line


def prose_lines(text: str):
    """Yield only lines outside Markdown fences."""
    for _, line in numbered_prose_lines(text):
        yield line


def entry_tags(summary: str) -> list[str]:
    definitions = [line for line in prose_lines(summary) if line.startswith("**Tags**")]
    if len(definitions) != 1 or not TAG_LINE.fullmatch(definitions[0]):
        raise ValueError("expected one well-formed Tags line")
    return re.findall(rf"`({TAG_PATTERN})`", definitions[0])


def validate_tags(tags: list[str], required: set[str] | frozenset[str] = frozenset()) -> None:
    dimensions = set()
    if len(set(tags)) != len(tags):
        raise ValueError("duplicate tags")
    for tag in tags:
        name, _, value = tag.partition(":")
        if not re.fullmatch(TAG_PATTERN, tag) or name not in TAG_DIMENSIONS:
            raise ValueError(f"unknown or invalid tag {tag!r}; see tags.md")
        if name in TAG_VALUES and value not in TAG_VALUES[name]:
            raise ValueError(f"invalid tag {tag!r}; expected one of {sorted(TAG_VALUES[name])}")
        dimensions.add(name)
    if missing := required - dimensions:
        raise ValueError(f"missing required tag dimensions {sorted(missing)}")


def validate_query_tags(tags: list[str], available: set[str]) -> None:
    for tag in tags:
        try:
            validate_tags([tag])
        except ValueError as exc:
            dimension = tag.partition(":")[0]
            alternatives = sorted(item for item in available if item.startswith(dimension + ":"))
            hint = (
                ", ".join(alternatives)
                if alternatives
                else "use the tag index to browse known dimensions"
            )
            raise ValueError(f"unknown tag {tag!r}; {hint}") from exc


def unmatched_query_notes(tags: list[str], available: set[str]) -> list[str]:
    """Describe valid query tags that no current entry carries."""
    notes = []
    for tag in dict.fromkeys(tags):
        if tag not in available:
            dimension = tag.partition(":")[0]
            values = sorted(item for item in available if item.startswith(dimension + ":"))
            notes.append(
                f"no current entries for {tag}; {dimension} values in use: "
                + (", ".join(values) if values else "none")
            )
    return notes


def related_targets(page: Path, text: str) -> set[Path]:
    targets = set()
    for line in prose_lines(text):
        for href in LINK.findall(re.sub(r"`+[^`]*`+", "", line)):
            link = urlsplit(href.strip("<>"))
            if not link.scheme and not link.netloc and link.path:
                targets.add((page.parent / unquote(link.path)).resolve())
    return targets


def check_documentation(wiki: Path, canonical: set[Path]) -> list[str]:
    """Check authored Markdown, including reference links and images."""
    from markdown_it import MarkdownIt

    findings = []
    for page in lookup_pages(wiki):
        lines = list(prose_lines(page.read_text(encoding="utf-8")))
        if page.resolve() in canonical:
            # check() validates the header; tagged body sections are lookup results too.
            body = next((i for i, line in enumerate(lines) if line.startswith("## ")), len(lines))
            lines = lines[body:]
        for line in lines:
            if line.startswith("**Tags**"):
                try:
                    validate_tags(entry_tags(line), {"kind"})
                except ValueError as exc:
                    findings.append(f"{page.relative_to(wiki)}: {exc}")

    parser = MarkdownIt()
    root = wiki.resolve().parents[1]
    for page in sorted(wiki.rglob("*.md")):
        relative = page.relative_to(wiki)
        if page.is_symlink() or set(relative.parts) & {"_pd-archive", "items"}:
            continue
        for token in parser.parse(page.read_text(encoding="utf-8")):
            for child in token.children or [token]:
                if child.type in {"html_inline", "html_block"} and re.search(
                    r"\b(?:src|href)\s*=", child.content, re.I
                ):
                    findings.append(f"{relative}: use Markdown links instead of HTML")
                if child.type not in {"link_open", "image"}:
                    continue
                link = urlsplit(child.attrGet("href") or child.attrGet("src") or "")
                if link.scheme and link.scheme != "file":
                    continue
                if not link.path and not link.netloc:
                    continue
                path = Path(unquote(link.path))
                target = (page.parent / path).resolve()
                if (
                    link.scheme
                    or link.netloc
                    or path.is_absolute()
                    or not target.is_relative_to(root)
                ):
                    findings.append(f"{relative}: link outside the repository: {link.path}")
                elif not target.exists():
                    findings.append(f"{relative}: unresolved local link {link.path}")
    return findings


def pitfall_readmes(wiki: Path) -> list[Path]:
    """Canonical, payload, example and archive READMEs that carry their own sections."""
    handoffs = wiki / "handoffs"
    pages = [
        page
        for page in handoffs.glob("*/*/content/README.md")
        if not page.relative_to(handoffs).parts[0].startswith("_")
        and page.relative_to(handoffs).parts[0] != "by-model"
    ]
    for layer in ("handoffs", "tasks", "workflows"):
        pages.extend(entries(wiki, layer))
    for layer in ("tasks", "workflows"):
        pages.extend((wiki / layer).glob("*/assets/examples/*/README.md"))
    pages.extend((handoffs / "_pd-archive/assets/handbook/handoffs").glob("*/README.md"))
    return sorted({page.resolve(): page for page in pages}.values())


def watch_out_citations(line: str, command: bool = False) -> list[int | None]:
    """Return the item cited (or None) by each reference to a README's own Watch out.

    In an items/command line only a 'README Watch out' reference counts.
    """
    if not command:
        # Code spans and links to another page do not cite this page's section.
        line = re.sub(r"`+[^`]*`+", " CODE ", line)
        line = TEXT_LINK.sub(
            lambda link: " LINK " if urlsplit(link[2].strip("<>")).path else link[1], line
        )
    cited = []
    for match in WATCH_OUT_CITATION.finditer(line):
        lead = match["lead"] or ""
        if command:
            citation = lead.startswith("README")
        else:
            citation = bool(lead or match["item"] or (match["open"] and match["close"]))
        if citation:
            cited.append(int(match["item"]) if match["item"] else None)
    return cited


def numbered_items(body: str) -> int:
    """Count the top-level ordered list items of one section body."""
    from markdown_it import MarkdownIt

    count = 0
    ordered = False
    for token in MarkdownIt().parse(body):
        if token.level == 0 and token.type in {"ordered_list_open", "bullet_list_open"}:
            ordered = token.type == "ordered_list_open"
        elif ordered and token.level == 1 and token.type == "list_item_open":
            count += 1
    return count


def check_watch_out_citations(wiki: Path) -> list[str]:
    """A cited Watch out section, and each numbered item cited, must exist."""
    findings = []
    canonical = {
        page.resolve()
        for layer in ("handoffs", "tasks", "workflows")
        for page in entries(wiki, layer)
    }
    for page in pitfall_readmes(wiki):
        label = page.relative_to(wiki)
        text = page.read_text(encoding="utf-8")
        try:
            section = sections(text).get("Watch out")
        except ValueError as exc:
            if page.resolve() not in canonical:  # the template check reports canonical pages
                findings.append(f"{label}: {exc}")
            continue
        citations = [
            (label, number, item)
            for number, line in numbered_prose_lines(text)
            if not WATCH_OUT_HEADING.match(line)
            for item in watch_out_citations(line)
        ]
        command = page.parent / "items/command"
        if command.is_file():
            lines = command.read_text(encoding="utf-8").splitlines()
            citations.extend(
                (command.relative_to(wiki), number, item)
                for number, line in enumerate(lines, 1)
                for item in watch_out_citations(line, command=True)
            )
        items = None if section is None else numbered_items(section)
        for source, number, item in citations:
            owner = "this README" if source == label else label
            if items is None:
                findings.append(
                    f"{source}: line {number} cites Watch out, "
                    f"but {owner} has no '## Watch out' section"
                )
            elif item and item > items:
                findings.append(
                    f"{source}: line {number} cites Watch out {item}, "
                    f"but the Watch out section of {owner} has {items} numbered items"
                )
    return findings


def generic_pitfall(text: str) -> bool:
    """Whether a nonempty text holds only the shared generic pitfall sentences."""
    remainder = " ".join(text.split())
    for sentence in GENERIC_PITFALLS:
        remainder = remainder.replace(sentence, "")
    return bool(text.strip()) and not remainder.strip()


def check_generic_pitfalls(wiki: Path) -> list[str]:
    """Reject the shared placeholder text in place of source-backed pitfalls."""
    findings = []
    for watchout in sorted(wiki.rglob("items/watchout")):
        if (
            watchout.is_file()
            and not watchout.is_symlink()
            and generic_pitfall(watchout.read_text(encoding="utf-8"))
        ):
            findings.append(
                f"{watchout.relative_to(wiki)}: shared placeholder instead of source-backed pitfalls"
            )
    for page in pitfall_readmes(wiki):
        try:
            document = sections(page.read_text(encoding="utf-8"))
        except ValueError:
            continue  # reported by the citation and template checks
        for heading in PITFALL_SECTIONS:
            if heading in document and generic_pitfall(document[heading]):
                findings.append(
                    f"{page.relative_to(wiki)}: '## {heading}' holds the shared placeholder "
                    "instead of source-backed pitfalls"
                )
    return findings


def whitespace_findings(label: Path, text: str) -> list[str]:
    """Report what the pre-commit whitespace hooks would rewrite on a page they exempt."""
    findings = []
    for number, line in enumerate(text.split("\n"), 1):
        content = line.removesuffix("\r")
        if content != content.rstrip(" \t\r\v\f"):
            findings.append(f"{label}: trailing whitespace on line {number}")
            break
    if text and text[len(text.rstrip("\r\n")) :] not in {"\n", "\r\n", "\r"}:
        findings.append(f"{label}: end the file with exactly one newline")
    return findings


def check(wiki: Path = WIKI) -> list[str]:
    findings = []
    handoffs = entries(wiki, "handoffs")
    handoff_pages = {page.resolve() for page in handoffs}
    task_pages = {
        page.resolve() for layer in ("tasks", "workflows") for page in entries(wiki, layer)
    }
    task_ids = {page.parent.name for page in task_pages}
    if len(task_ids) != len(task_pages):
        findings.append("tasks/workflows: duplicate canonical Task ID")
    findings.extend(check_documentation(wiki, handoff_pages | task_pages))
    findings.extend(check_watch_out_citations(wiki))
    findings.extend(check_generic_pitfalls(wiki))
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
            if template == "handoff":
                # Source ledgers pin some canonical pages, so the hooks exempt them all.
                findings.extend(whitespace_findings(label, text))
            try:
                document = sections(text)
            except ValueError as exc:
                findings.append(f"{label}: {exc}")
                continue
            if list(document) != expected:
                findings.append(f"{label}: level-two headings must match the {template} template")
            summary = document[""]
            native = (page.parent / "main.yaml.in").is_file()
            expected_kind = "tool" if template == "task" and not native else template
            try:
                values = entry_tags(summary)
            except ValueError as exc:
                findings.append(f"{label}: {exc}")
                continue
            try:
                validate_tags(values, {"scope", "goal", "kind"})
            except ValueError as exc:
                findings.append(f"{label}: {exc}")
            tags = [tag.split(":", 1) for tag in values]
            kinds = [value for name, value in tags if name == "kind"]
            if len(kinds) != 1 or kinds[0] != expected_kind:
                findings.append(f"{label}: expected one kind: {expected_kind}")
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
                if (
                    len(LINK.findall(primary)) != 1
                    or len(sources) != 1
                    or not all(
                        item.is_file()
                        and item.is_relative_to(wiki.resolve())
                        and item != page.resolve()
                        for item in sources
                    )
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
                        try:
                            examples = sections(target.read_text(encoding="utf-8")).get(
                                "Examples and handoffs", ""
                            )
                        except ValueError as exc:
                            findings.append(f"{target.relative_to(wiki)}: {exc}")
                            continue
                        if page.resolve() not in related_targets(target, examples):
                            findings.append(f"{label}: producing Task must index this Handoff")
                continue

            examples = document.get("Examples and handoffs", "")
            linked = related_targets(page, examples)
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


def json_strings(value):
    """Yield every string value of a JSON document."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from json_strings(item)


def validate_versions(wiki: Path = WIKI) -> None:
    """Verify the shared source cutoff and adoption snapshots."""
    versions = json.loads((wiki / "versions.json").read_text(encoding="utf-8"))
    if not isinstance(versions, list) or not versions:
        raise ValueError("versions.json must contain a nonempty revision history")
    previous_time = None
    for entry in versions:
        if (
            not isinstance(entry, dict)
            or not {"timestamp", "knowledge_prs"} <= set(entry)
            or not set(entry) <= {"timestamp", "knowledge_prs", "original_sources"}
        ):
            raise ValueError("revision entry requires timestamp and knowledge_prs")
        # Original experiment records adopted at this cutoff, pinned at their reviewed revision.
        pins = entry.get("original_sources")
        if pins is not None and (
            not isinstance(pins, list)
            or not pins
            or any(
                not isinstance(pin, dict)
                or set(pin) != {"source", "revision"}
                or not isinstance(pin["source"], str)
                or not pin["source"].strip()
                or not isinstance(pin["revision"], str)
                or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", pin["revision"])
                for pin in pins
            )
            or len({pin["source"] for pin in pins}) != len(pins)
            or len({pin["revision"] for pin in pins}) != len(pins)
        ):
            raise ValueError("original_sources requires unique source and revision pins")
        timestamp = entry["timestamp"]
        if not isinstance(timestamp, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", timestamp
        ):
            raise ValueError("revision cutoff must be a UTC timestamp")
        current_time = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
        if current_time > datetime.now(timezone.utc):
            raise ValueError("revision cutoff cannot be in the future")
        prs = entry["knowledge_prs"]
        if (
            not isinstance(prs, list)
            or any(type(pr) is not int or pr <= 0 for pr in prs)
            or prs != sorted(set(prs))
        ):
            raise ValueError("knowledge_prs must contain unique positive PR numbers in order")
        if previous_time is not None and current_time >= previous_time:
            raise ValueError("revision cutoffs must be strictly newest first")
        previous_time = current_time

    # Keep snapshots minimal. Explicit withdrawals belong to source review.
    adopted = set(versions[0]["knowledge_prs"])
    pinned = {pin["revision"] for pin in versions[0].get("original_sources", [])}
    originals = set()
    reviewed = set()
    retired = {}
    cited = {}
    for ledger in sorted((wiki / "graph/source-coverage").glob("*.json")):
        data = json.loads(ledger.read_text(encoding="utf-8"))
        reviews = data.get("source_reviews", [])
        if not isinstance(reviews, list) or any(
            not isinstance(item, dict) or type(item.get("pr")) is not int for item in reviews
        ):
            raise ValueError(f"{ledger.name}: source review requires a PR number")
        prs = [item["pr"] for item in reviews]
        prs.extend(
            row["provenance"]["pr"] for row in data["records"] if "pr" in row.get("provenance", {})
        )
        for row in data["records"]:
            provenance = row.get("provenance", {})
            # A Knowledge alias such as pr23-DC9 names an adopted Knowledge PR.
            prs.extend(
                int(match.group(1))
                for alias in provenance.get("source_records", [])
                if isinstance(alias, str)
                and (match := re.fullmatch(r"pr([1-9][0-9]*)-[A-Z]+[0-9]+[a-z]?", alias))
            )
            originals.update(
                item["revision"]
                for item in provenance.get("source_files", [])
                if isinstance(item, dict) and isinstance(item.get("revision"), str)
            )
        if any(type(pr) is not int or pr <= 0 for pr in prs):
            raise ValueError(f"{ledger.name}: invalid source PR number")
        reviewed.update(prs)
        for text in json_strings([data["records"], reviews]):
            cited.setdefault(text, ledger.relative_to(wiki).as_posix())
        for row in data.get("retirements", []):
            if (
                not isinstance(row, dict)
                or type(row.get("pr")) is not int
                or not isinstance(row.get("timestamp"), str)
                or not isinstance(row.get("revision"), str)
                or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", row["revision"])
                or not isinstance(row.get("reason"), str)
                or not row["reason"].strip()
            ):
                raise ValueError(f"{ledger.name}: invalid source retirement")
            retired[(row["timestamp"], row["pr"])] = (ledger.name, row["revision"])
        if missing := set(prs) - adopted:
            raise ValueError(
                f"{ledger.name}: source PRs absent from current adoption list: {sorted(missing)}"
            )

    # Published payload manifests can name their source PR or revision directly.
    for manifest in sorted(wiki.rglob("SOURCE.json")):
        label = manifest.relative_to(wiki).as_posix()
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for text in json_strings(data):
            cited.setdefault(text, label)
        prs = [data[key] for key in ("knowledge_pr", "source_pr") if key in data]
        if any(type(pr) is not int or pr <= 0 for pr in prs):
            raise ValueError(f"{label}: invalid source PR number")
        if missing := set(prs) - adopted:
            raise ValueError(
                f"{label}: source PRs absent from current adoption list: {sorted(missing)}"
            )
    for (_, pr), (name, revision) in sorted(retired.items()):
        if revision in cited:
            raise ValueError(
                f"{name}: retired PR {pr} revision is still cited by {cited[revision]}"
            )

    if reviewed and adopted - reviewed:
        raise ValueError(f"adopted PRs missing source review: {sorted(adopted - reviewed)}")
    if pinned != originals:
        raise ValueError(
            "original_sources of the current versions.json entry must pin exactly the "
            f"revisions cited by ledger source_files: unpinned {sorted(originals - pinned)}, "
            f"uncited {sorted(pinned - originals)}"
        )
    dropped = {
        (new["timestamp"], pr)
        for new, old in zip(versions, versions[1:])
        for pr in set(old["knowledge_prs"]) - set(new["knowledge_prs"])
    }
    if set(retired) != dropped:
        raise ValueError(
            f"source retirements disagree with adoption history: {sorted(set(retired) ^ dropped)}"
        )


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


def _expansion_end(text: str, start: int) -> int:
    """Return the index just past the ${...} or $(...) expansion at text[start]."""
    opener = text[start + 1]
    closer = "}" if opener == "{" else ")"
    depth, index, quote = 0, start + 1, None
    while index < len(text):
        char = text[index]
        if quote == "'":
            quote = None if char == "'" else quote
        elif char == "\\":
            index += 1
        elif char == "$" and text[index + 1 : index + 2] in ("{", "("):
            index = _expansion_end(text, index)
            continue
        elif quote:
            quote = None if char == quote else quote
        elif char in "\"'" and opener == "(":
            quote = char
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if not depth:
                return index + 1
        index += 1
    return len(text)


def _shell_word(text: str, start: int) -> str:
    """Return the shell word at text[start:] with quotes removed and expansions kept."""
    word, index, quote = [], start, None
    while index < len(text):
        char = text[index]
        if quote != "'" and char == "$" and text[index + 1 : index + 2] in ("{", "("):
            end = _expansion_end(text, index)
            word.append(text[index:end])
            index = end
            continue
        if quote:
            if char == quote:
                quote = None
            else:
                word.append(char)
        elif char in "\"'":
            quote = char
        elif char.isspace() or char in ";&|<>()":
            break
        else:
            word.append(char)
        index += 1
    return "".join(word)


def _command_bindings(lines: list[str]) -> dict[str, str]:
    """Map each variable of a command to its first value; ${NAME:?} marks a required input."""
    bound: dict[str, str] = {}
    for line in lines:
        if line.lstrip().startswith("#"):
            continue
        assignment = SHELL_ASSIGNMENT.match(line)
        if assignment:
            name = assignment[1]
            value = _shell_word(line, assignment.end())
            default = "${" + name + ":"
            if value.startswith(default) and value[len(default) : len(default) + 1] in "-=":
                end = _expansion_end(value, 0)
                value = value[len(default) + 1 : end - 1] + value[end:]
            bound.setdefault(name, value)
        for default in SHELL_DEFAULT.finditer(line):
            end = _expansion_end(line, default.start())
            value = line[default.end() : end - 1] if default[2] == "=" else ""
            bound.setdefault(default[1], value)
    return bound


def _command_root(
    text: str, bound: dict[str, str], seen: frozenset[str] = frozenset()
) -> tuple[str | None, str]:
    """Return the root of a command path ('handoff', 'items', 'kit' or None) and the rest."""
    if text.startswith("$("):
        end = _expansion_end(text, 0)
        rest = text[end:].lstrip("/")
        script = SCRIPT_DIRECTORY.search(text[:end])
        if not script:
            return None, rest
        return "items", "/".join(part for part in ((script["path"] or "").strip("/"), rest) if part)
    name = SHELL_NAME.match(text, 2 if text.startswith("${") else 1)
    if not text.startswith("$") or not name:
        return None, text
    end = _expansion_end(text, 0) if text.startswith("${") else name.end()
    rest = text[end:].lstrip("/")
    if name[0] in ROOT_VARIABLES:
        return ROOT_VARIABLES[name[0]], rest
    if bound.get(name[0]) and name[0] not in seen:
        kind, base = _command_root(bound[name[0]], bound, seen | {name[0]})
        return kind, "/".join(part for part in (base, rest) if part)
    return None, rest


def _command_paths(line: str):
    """Yield each $NAME/..., ${...}/... or $(...)/... path of one command line."""
    index = 0
    while match := SHELL_EXPANSION.search(line, index):
        start = match.start()
        if line[start + 1] in "{(":
            end = _expansion_end(line, start)
        else:
            end = match.end()
        path = SHELL_PATH.match(line, end)
        index = path.end() if path else end
        if path:
            yield line[start:index]


def _ships(base: Path, path: str, entry: Path) -> bool:
    """Whether a relative path (or glob) names existing files inside the entry."""
    targets = sorted(base.glob(path)) if "*" in path else [base / path]
    root = entry.resolve()
    return bool(targets) and all(
        target.exists() and target.resolve().is_relative_to(root) for target in targets
    )


def _names_payload(entry: Path, path: str) -> bool:
    """Whether a path names the entry's own items/code(s) payload."""
    parts = path.split("/")
    for index, part in enumerate(parts):
        if part in PAYLOAD_DIRECTORIES and (
            (index and parts[index - 1] == "items")
            or (index + 1 < len(parts) and (entry / "items" / part / parts[index + 1]).exists())
        ):
            return True
    return False


def check_bundled_inputs(entry: Path) -> list[str]:
    """Check the bundled inputs that an entry's command, README and environment notes name.

    A command path through HANDOFF_DIR or the command's own directory, directly or through
    a variable bound to them in the same file, must exist inside the entry in full.
    KIT_DIR is the external deployment kit, so it must not reach the entry's own payload.
    Under any other root, an items/code path names a user copy of this or a sibling entry
    (.../items/... or .../<entry>/items/...) and must name a file that entry ships.
    A backticked items/code path in the README or an environment note must exist in this
    entry or in a sibling entry named on the same line.
    """
    findings = []
    command = entry / "items/command"
    if command.is_file():
        lines = command.read_text(encoding="utf-8").splitlines()
        bound = _command_bindings(lines)
        for number, line in enumerate(lines, 1):
            if line.lstrip().startswith("#"):
                continue
            for reference in _command_paths(line):
                kind, rest = _command_root(reference, bound)
                parts = []
                for part in rest.split("/"):
                    if not part or "$" in part:
                        break
                    parts.append(part)
                path = "/".join(parts)
                if not path:
                    continue
                if kind in ("handoff", "items"):
                    base = entry if kind == "handoff" else entry / "items"
                    if not _ships(base, path, entry):
                        findings.append(
                            f"{command}: line {number}: missing bundled command input {path}"
                        )
                elif kind == "kit":
                    if _names_payload(entry, path):
                        findings.append(
                            f"{command}: line {number}: bundled command input {path} is "
                            "reached through KIT_DIR, the external kit; use HANDOFF_DIR"
                        )
                elif layout := PAYLOAD_LAYOUT.search(path):
                    name = path[: layout.start()].rpartition("/")[2]
                    owner = entry if name in ("", entry.name) else entry.parent / name
                    if not _ships(owner, path[layout.start() :].lstrip("/"), owner):
                        findings.append(
                            f"{command}: line {number}: missing bundled command input {path}"
                        )
    for document in (entry / "README.md", *sorted((entry / "items/env").glob("*.md"))):
        if not document.is_file():
            continue
        for number, line in enumerate(document.read_text(encoding="utf-8").splitlines(), 1):
            for span in CODE_SPAN.finditer(line):
                for match in DOCUMENTED_INPUT.finditer(span[1]):
                    path = match[0].rstrip("/.")
                    if _ships(entry, path, entry):
                        continue
                    siblings = [
                        sibling
                        for sibling in entry.parent.iterdir()
                        if sibling != entry
                        and sibling.is_dir()
                        and re.search(rf"(?<![\w-]){re.escape(sibling.name)}(?![\w-])", line)
                    ]
                    if not any(_ships(sibling, path, sibling) for sibling in siblings):
                        findings.append(f"{document}: line {number}: missing bundled input {path}")
    return findings


def check_archive_commands(archive: Path) -> None:
    """Check the bundled inputs named by every archive Handoff."""
    for command in sorted(archive.rglob("items/command")):
        findings = check_bundled_inputs(command.parent.parent)
        if findings:
            raise ValueError("\n".join(findings))


def _verify_gzip_streams(manifest: Path, rows: list[dict], declared: set[Path]) -> None:
    """Check the logical projection after its physical member hashes and paths pass."""
    names = {path.relative_to(manifest.parent).as_posix() for path in declared}
    numbered = {name for name in names if re.search(r"\.part\d{3,}-of-\d{3,}\.gz$", name)}
    streams = set()
    for row in rows:
        if "gzip_parts" in row or "logical_path" in row:
            logical = row.get("logical_path")
            parts = row.get("gzip_parts")
            if (
                not isinstance(logical, str)
                or not logical.endswith(".gz")
                or Path(logical).is_absolute()
                or ".." in Path(logical).parts
                or logical in streams
                or logical in names
                or "public_path" in row
            ):
                raise ValueError(f"{manifest}: invalid or duplicate logical_path {logical!r}")
            streams.add(logical)
            if (
                not isinstance(parts, list)
                or len(parts) < 2
                or parts
                != [
                    f"{logical[:-3]}.part{i:03d}-of-{len(parts):03d}.gz"
                    for i in range(1, len(parts) + 1)
                ]
            ):
                raise ValueError(f"{manifest}: missing or unordered gzip_parts for {logical}")
            numbered.difference_update(parts)
        elif "uncompressed_sha256" in row:
            logical = row.get("public_path")
            if not isinstance(logical, str) or not logical.endswith(".gz"):
                raise ValueError(f"{manifest}: expected gzip public_path for uncompressed digest")
            parts = [logical]
        else:
            continue

        digest = row.get("uncompressed_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{manifest}: invalid uncompressed_sha256 for {logical}")
        actual = hashlib.sha256()
        for name in parts:
            if name not in names:
                raise ValueError(f"{manifest}: undeclared gzip member {name}")
            path = manifest.parent / name
            try:
                if not path.stat().st_size:
                    raise ValueError(f"{manifest}: empty gzip member {name}")
                with gzip.open(path, "rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        actual.update(block)
            except (OSError, EOFError, zlib.error) as exc:
                raise ValueError(f"{manifest}: invalid gzip member {name}") from exc
        if actual.hexdigest() != digest:
            raise ValueError(f"{manifest}: uncompressed SHA-256 mismatch for {logical}")
    if numbered:
        raise ValueError(f"{manifest}: gzip members without a logical stream: {sorted(numbered)}")


def validate_published_artifacts(wiki: Path = WIKI) -> int:
    """Verify public payload inventories and hashes without accessing original sources."""
    wiki = wiki.resolve()
    count = 0

    def read_manifest(manifest: Path) -> dict:
        if not manifest.parent.resolve().is_relative_to(
            wiki
        ) or not manifest.resolve().is_relative_to(wiki):
            raise ValueError(f"{manifest}: manifest escapes the Wiki")
        return json.loads(manifest.read_text(encoding="utf-8"))

    handoffs = wiki / "handoffs"
    manifests = {
        manifest: manifest.parent / "content"
        for manifest in handoffs.glob("*/*/SOURCE.json")
        if not manifest.relative_to(handoffs).parts[0].startswith("_")
    }
    for payload in handoffs.glob("*/*/content"):
        if payload.is_symlink():
            continue
        manifest = payload.parent / "SOURCE.json"
        manifests[manifest] = payload
    for layer in ("tasks", "workflows"):
        for example in (wiki / layer).glob("*/assets/examples/*"):
            payload = example / "items"
            if example.is_symlink() or not payload.is_dir():
                continue
            manifests[example / "SOURCE.json"] = payload
            findings = check_bundled_inputs(example)
            if findings:
                raise ValueError("\n".join(findings))
    for manifest, items in sorted(manifests.items()):
        if not manifest.is_file():
            raise ValueError(f"{manifest}: missing published payload manifest")
        data = read_manifest(manifest)
        declared = set()
        rows = data.get("source_files", []) + data.get("published_files", [])
        for row in rows:
            if not {"public_path", "public_sha256", "published_sha256"} & row.keys():
                continue
            digest = row.get("public_sha256", row.get("published_sha256"))
            if "published_sha256" in row and row["published_sha256"] != digest:
                raise ValueError(f"{manifest}: inconsistent published checksums")
            _verify_published_file(manifest.parent, row.get("public_path"), digest, manifest)
            target = manifest.parent / row["public_path"]
            if target in declared:
                raise ValueError(f"{manifest}: duplicate published artifact: {target}")
            declared.add(target)
            count += 1
        _verify_gzip_streams(manifest, rows, declared)
        # Payloads in a manifest-backed Handoff must remain covered even if
        # someone drops a checksum declaration. Authored/derived payloads
        # can use published_files without claiming an original source hash.
        # A symlink counts as a payload: only a declared file link within the
        # manifest scope passes, so directory and dangling links are rejected.
        for payload in items.rglob("*"):
            if (payload.is_file() or payload.is_symlink()) and payload not in declared:
                raise ValueError(f"{manifest}: undeclared published artifact: {payload}")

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
        declared = set()
        with promotion.open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream, delimiter="\t")
            if not {"public_path", "published_sha256"} <= set(rows.fieldnames or ()):
                raise ValueError(f"{promotion}: missing published checksum columns")
            for row in rows:
                _verify_published_file(
                    promotion.parent, row.get("public_path"), row.get("published_sha256"), promotion
                )
                target = promotion.parent / row["public_path"]
                if target in declared:
                    raise ValueError(f"{promotion}: duplicate published artifact: {target}")
                declared.add(target)
                count += 1
        check_archive_commands(promotion.parent)
        for payload in promotion.parent.rglob("*"):
            if payload == promotion or not (payload.is_file() or payload.is_symlink()):
                continue
            if payload not in declared:
                raise ValueError(f"{promotion}: undeclared published artifact: {payload}")
    return count


REVISION = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
DIGEST = re.compile(r"[0-9a-f]{64}")
LINE_SPAN = re.compile(r"L?(\d+)(?:-(?:L?(\d+)|end))?")


def repository_path(value) -> bool:
    """Return whether a source locator is a normalized repository-relative path."""
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = Path(value)
    return not path.is_absolute() and ".." not in path.parts and path.as_posix() == value


def line_spans(selector: str) -> list[tuple[int, int | None]] | None:
    """Parse a line selector such as ``L10-L15,20,30-end``; return None for a field selector."""
    matches = [LINE_SPAN.fullmatch(part.strip()) for part in selector.split(",")]
    if not all(matches):
        if re.fullmatch(r"[L0-9,\s-]+", selector):
            raise ValueError(f"invalid line selector {selector!r}")
        return None
    spans = []
    for match in matches:
        start = int(match.group(1))
        end = None if match.group(0).endswith("end") else int(match.group(2) or start)
        if start < 1 or (end is not None and end < start):
            raise ValueError(f"invalid line selector {selector!r}")
        spans.append((start, end))
    return spans


def _original_rows(wiki: Path):
    """Yield every original locator in the source ledgers, manifests and result records.

    Each item is (label, revision, path, sha256, size, lines, redacted, handoff); unknown
    fields are None. A manifest row without a Git revision is a digest-only record.
    """
    for ledger in sorted((wiki / "graph/source-coverage").glob("*.json")):
        label = ledger.relative_to(wiki).as_posix()
        for row in json.loads(ledger.read_text(encoding="utf-8"))["records"]:
            for item in row.get("provenance", {}).get("source_files", []):
                yield (
                    f"{label}#{row.get('id')}",
                    item.get("revision"),
                    item.get("path"),
                    item.get("sha256"),
                    item.get("bytes"),
                    item.get("lines"),
                    item.get("path_redacted", False),
                    None,
                )
    for manifest in sorted(wiki.rglob("SOURCE.json")):
        label = manifest.relative_to(wiki).as_posix()
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for row in data.get("source_files", []):
            if "source_revision" in row:
                yield (
                    label,
                    row["source_revision"],
                    row.get("source_path"),
                    row.get("source_sha256"),
                    row.get("source_bytes"),
                    None,
                    row.get("source_path_redacted", False),
                    manifest.parent,
                )
        result = manifest.parent / "content/result.json"
        record = json.loads(result.read_text(encoding="utf-8")) if result.is_file() else {}
        for locator in record.get("source_locators", []) if isinstance(record, dict) else []:
            yield (
                result.relative_to(wiki).as_posix(),
                locator.get("revision"),
                locator.get("path"),
                locator.get("sha256"),
                locator.get("bytes"),
                locator.get("lines"),
                locator.get("path_redacted", False),
                manifest.parent,
            )


def validate_source_manifests(wiki: Path = WIKI) -> int:
    """Check original locators in Handoff manifests and result records, without the sources.

    A Git-pinned manifest row or result locator needs a full revision, a repository-relative
    path and a valid line selector. An alias carries an explicit redaction flag and no path
    digest; otherwise a recorded path digest must hash the published path.
    """
    count = 0
    for manifest in sorted(wiki.rglob("SOURCE.json")):
        label = manifest.relative_to(wiki).as_posix()
        data = json.loads(manifest.read_text(encoding="utf-8"))
        redacted, known = set(), set()
        for row in data.get("source_files", []):
            if "source_revision" not in row:
                if "source_path_sha256" in row or "source_path_redacted" in row:
                    raise ValueError(f"{label}: path digest or redaction without a revision")
                continue
            path = row.get("source_path")
            if (
                not isinstance(row["source_revision"], str)
                or not REVISION.fullmatch(row["source_revision"])
                or not repository_path(path)
                or not isinstance(row.get("source_sha256"), str)
                or not DIGEST.fullmatch(row["source_sha256"])
                or ("source_bytes" in row and type(row["source_bytes"]) is not int)
                or row.get("source_bytes", 0) < 0
            ):
                raise ValueError(f"{label}: invalid original source identity for {path!r}")
            flag = row.get("source_path_redacted", False)
            digest = hashlib.sha256(path.encode()).hexdigest()
            if type(flag) is not bool or (
                "source_path_sha256" in row
                if flag
                else row.get("source_path_sha256", digest) != digest
            ):
                raise ValueError(
                    f"{label}: source path digest mismatch for {path}; an alias sets "
                    "source_path_redacted and omits source_path_sha256"
                )
            if flag:
                redacted.add((row["source_revision"], path))
            known.add((row["source_revision"], path))
            count += 1
        result = manifest.parent / "content/result.json"
        record = json.loads(result.read_text(encoding="utf-8")) if result.is_file() else {}
        locators = record.get("source_locators", []) if isinstance(record, dict) else []
        label = result.relative_to(wiki).as_posix() if result.is_file() else label
        for locator in locators if isinstance(locators, list) else [None]:
            if not isinstance(locator, dict):
                raise ValueError(f"{label}: invalid source locator {locator!r}")
            revision, path, lines = (locator.get(key) for key in ("revision", "path", "lines"))
            flag = locator.get("path_redacted", False)
            if (
                not isinstance(revision, str)
                or not REVISION.fullmatch(revision)
                or not repository_path(path)
                or not isinstance(lines, str)
                or not lines.strip()
                or type(flag) is not bool
            ):
                raise ValueError(f"{label}: invalid source locator {path!r}")
            try:
                line_spans(lines)
            except ValueError as exc:
                raise ValueError(f"{label}: {path}: {exc}") from exc
            own_digest = isinstance(locator.get("sha256"), str) and DIGEST.fullmatch(
                locator["sha256"]
            )
            if (revision, path) in known:
                mismatch = flag != ((revision, path) in redacted)
            else:
                mismatch = flag and not own_digest
            if mismatch:
                raise ValueError(
                    f"{label}: locator {path} must set path_redacted exactly when its "
                    "SOURCE.json row redacts the same path; without such a row, an alias "
                    "carries its own sha256"
                )
            count += 1
    return count


class _GitObjects:
    """Read files of pinned revisions from a local repository with one batch process."""

    def __init__(self, repository: Path | str):
        self.repository = str(repository)
        self.trees = {}
        self.folders = {}
        self.facts = {}
        self.sizes = {}
        self.batch = None

    def tree(self, revision: str) -> dict[str, tuple[str, int]] | None:
        """Return path -> (blob ID, size) at a revision, or None when it is unavailable."""
        if revision not in self.trees:
            listing = subprocess.run(
                [
                    "git",
                    "-C",
                    self.repository,
                    "ls-tree",
                    "--full-tree",
                    "-r",
                    "-l",
                    "-z",
                    revision,
                ],
                capture_output=True,
            )
            entries = None
            if listing.returncode == 0:
                entries = {}
                for record in filter(None, listing.stdout.split(b"\0")):
                    meta, name = record.split(b"\t", 1)
                    _, kind, blob, size = meta.split()
                    if kind == b"blob":
                        path = name.decode("utf-8", "surrogateescape")
                        entries[path] = (blob.decode(), int(size))
                self.folders[revision] = {
                    parent.as_posix() for path in entries for parent in Path(path).parents
                }
            self.trees[revision] = entries
        return self.trees[revision]

    def by_size(self, revision: str) -> dict[int, list[tuple[str, tuple[str, int]]]]:
        """Index a revision's files by byte size, so that an alias is matched without a full scan."""
        if revision not in self.sizes:
            index: dict[int, list[tuple[str, tuple[str, int]]]] = {}
            for name, (blob, length) in (self.tree(revision) or {}).items():
                index.setdefault(length, []).append((name, (blob, length)))
            self.sizes[revision] = index
        return self.sizes[revision]

    def nearest_folder(self, revision: str, path: str) -> str:
        """Return the closest existing ancestor folder of a path at a revision."""
        folder = Path(path).parent
        while folder.parts and folder.as_posix() not in self.folders[revision]:
            folder = folder.parent
        return f"{folder.as_posix()}/" if folder.parts else ""

    def facts_of(self, blob: str) -> tuple[str, int]:
        """Return the SHA-256 and the gzip-aware line count of a blob."""
        if blob not in self.facts:
            if self.batch is None:
                self.batch = subprocess.Popen(
                    ["git", "-C", self.repository, "cat-file", "--batch"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            self.batch.stdin.write(blob.encode() + b"\n")
            self.batch.stdin.flush()
            size = int(self.batch.stdout.readline().split()[2])
            data = self.batch.stdout.read(size)
            self.batch.stdout.read(1)
            text = data
            if data[:2] == b"\x1f\x8b":
                try:
                    text = gzip.decompress(data)
                except (OSError, EOFError, zlib.error):
                    text = data
            self.facts[blob] = (
                hashlib.sha256(data).hexdigest(),
                len(text.decode("utf-8", "replace").splitlines()),
            )
        return self.facts[blob]

    def close(self) -> None:
        if self.batch is not None:
            self.batch.stdin.close()
            self.batch.wait()


def verify_original_sources(wiki: Path, repository: Path | str) -> tuple[list[str], int, int]:
    """Verify original locators against a local checkout that holds the pinned revisions.

    An unredacted path must exist at its revision with the recorded content digest and
    size, and its line selector must end within the file (gzip members decompressed). A
    redacted alias must resolve, by its recorded content digest, to a file at its revision.
    Return the findings, the verified locator count and the count of locators whose
    revision the repository lacks.
    """
    git = _GitObjects(repository)
    sizes = {}
    rows = list(_original_rows(wiki))
    aliases = {}
    for label, revision, path, digest, size, _, flag, handoff in rows:
        if digest and size is not None:
            sizes.setdefault(digest, size)
        if flag and handoff is not None and digest:
            aliases[(handoff, revision, path)] = digest
    findings, verified, skipped = [], 0, 0
    try:
        for label, revision, path, digest, size, lines, flag, handoff in rows:
            if not isinstance(revision, str) or not isinstance(path, str):
                findings.append(f"{label}: incomplete original locator {path!r}")
                continue
            entries = git.tree(revision)
            if entries is None:
                skipped += 1
                continue
            if flag:
                digest = digest or aliases.get((handoff, revision, path))
                size = size if size is not None else sizes.get(digest)
                prefix = git.nearest_folder(revision, path)
                candidates = (
                    git.by_size(revision).get(size, ()) if size is not None else entries.items()
                )
                blobs = {
                    blob
                    for name, (blob, length) in candidates
                    if name.startswith(prefix) and (size is None or length == size)
                }
                found = [blob for blob in sorted(blobs) if git.facts_of(blob)[0] == digest]
                if not digest or not found:
                    findings.append(
                        f"{label}: redacted alias {path} does not resolve at {revision}"
                    )
                    continue
                blob = found[0]
            elif path not in entries:
                findings.append(
                    f"{label}: {path} is absent at {revision}; mark an alias as redacted"
                )
                continue
            else:
                blob, length = entries[path]
                if digest and git.facts_of(blob)[0] != digest:
                    findings.append(f"{label}: content digest mismatch for {path}")
                if size is not None and length != size:
                    findings.append(f"{label}: byte count mismatch for {path}")
            spans = line_spans(lines) if isinstance(lines, str) else None
            total = git.facts_of(blob)[1] if spans else 0
            if spans and any(start > total or (end or start) > total for start, end in spans):
                findings.append(f"{label}: lines {lines} exceed the {total} lines of {path}")
            verified += 1
    finally:
        git.close()
    return findings, verified, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        metavar="REPOSITORY",
        help="also verify original locators against a checkout holding the pinned revisions",
    )
    args = parser.parse_args(argv)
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

    try:
        routes = load_routes(WIKI)
        validate_routes(routes, WIKI)
        count = validate_coverage(routes, WIKI)
        validate_versions(WIKI)
        published = validate_published_artifacts(WIKI)
        locators = validate_source_manifests(WIKI)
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
    print(f"Validated {locators} original source locators in Handoff manifests and results")
    if args.sources:
        problems, verified, skipped = verify_original_sources(WIKI, args.sources)
        for problem in problems:
            print(problem)
        print(f"Verified {verified} original locators; {skipped} cite revisions absent from it")
        if problems:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
