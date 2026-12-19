#!/usr/bin/env python3
"""Find tagged sections in the Inference Wiki."""

import argparse
import re
from pathlib import Path

from check_wiki import entries

GUIDE_ROOT = Path(__file__).resolve().parents[1]
TAG = r"[a-z][a-z0-9_-]*:[a-z0-9]+(?:-[a-z0-9]+)*"
TAG_LINE = re.compile(rf"^\*\*Tags\*\* (?:`{TAG}`\s*)+$")
HEADING = re.compile(r"^(#{1,6}) (.+)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def tagged_sections():
    """Yield the path, title and tags of each tagged Markdown section."""
    pages = {
        page for layer in ("handoffs", "tasks", "workflows") for page in entries(GUIDE_ROOT, layer)
    }
    # Include navigation and working guidance while keeping archived evidence
    # projections and entry templates out of the canonical lookup.
    pages.update(GUIDE_ROOT.glob("*.md"))
    for layer in ("handoffs", "tasks", "workflows", "prompts", "utils"):
        pages.update((GUIDE_ROOT / layer).glob("*.md"))
    pages.update((GUIDE_ROOT / "handoffs/by-model").glob("*.md"))
    pages.update((GUIDE_ROOT / "handoffs/by-model").glob("*/*.md"))
    pages.update((GUIDE_ROOT / "workflows").glob("*/*.md"))
    for file in sorted(pages):
        title, anchor = file.stem, ""
        anchors = {}
        fence = ""
        for line in file.read_text(encoding="utf-8").splitlines():
            marker = FENCE.match(line)
            if fence:
                if marker and marker[1].startswith(fence) and not marker[2].strip():
                    fence = ""
                continue
            if marker:
                fence = marker[1]
                continue
            heading = HEADING.match(line)
            if heading:
                title = heading[2]
                slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                count = anchors.get(slug, 0)
                anchors[slug] = count + 1
                anchor = f"{slug}-{count}" if count else slug
                if heading[1] == "#":
                    anchor = ""
                continue
            if TAG_LINE.fullmatch(line):
                path = file.relative_to(GUIDE_ROOT).as_posix()
                link = f"{path}#{anchor}" if anchor else path
                yield link, title, set(re.findall(rf"`({TAG})`", line))

    from route_records import load_routes

    for route in load_routes(GUIDE_ROOT).values():
        yield (
            f"graph/routes/{route['id']}.json",
            route["solution"]["title"],
            {*route["tags"], "kind:route", f"cause:{route['cause']['id']}"},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", metavar="dimension:value")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--any", action="store_true", help="match at least one tag")
    group.add_argument("--list-tags", action="store_true", help="list all available tags")
    args = parser.parse_args()

    entries = list(tagged_sections())
    if args.list_tags:
        if args.tags:
            parser.error("--list-tags takes no query tags")
        print("\n".join(sorted({tag for _, _, tags in entries for tag in tags})))
        return
    if not args.tags or any(
        not re.fullmatch(TAG, tag) and tag != "unverified_by_experiment" for tag in args.tags
    ):
        parser.error("provide at least one lowercase dimension:value tag")

    query = set(args.tags)
    for path, title, tags in entries:
        matches = bool(query & tags) if args.any else query <= tags
        if matches:
            print(f"{path}\t{title}\t{' '.join(sorted(tags))}")


if __name__ == "__main__":
    main()
