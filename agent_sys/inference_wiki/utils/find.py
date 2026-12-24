#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Find tagged sections in the Inference Wiki."""

import argparse
import re
import sys
from pathlib import Path

from check_wiki import (
    TAG_LINE,
    TAG_PATTERN,
    lookup_pages,
    prose_lines,
    unmatched_query_notes,
    validate_query_tags,
)

GUIDE_ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^(#{1,6}) (.+)$")


def tagged_sections():
    """Yield the path, title and tags of each tagged Markdown section."""
    for file in lookup_pages(GUIDE_ROOT):
        title, anchor = file.stem, ""
        anchors = {}
        for line in prose_lines(file.read_text(encoding="utf-8")):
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
                yield link, title, set(re.findall(rf"`({TAG_PATTERN})`", line))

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
    available = {tag for _, _, tags in entries for tag in tags}
    if args.list_tags:
        if args.tags:
            parser.error("--list-tags takes no query tags")
        print("\n".join(sorted(available)))
        return
    if not args.tags or any(not re.fullmatch(TAG_PATTERN, tag) for tag in args.tags):
        parser.error("provide at least one lowercase dimension:value tag")
    try:
        validate_query_tags(args.tags, available)
    except ValueError as exc:
        parser.error(str(exc))
    for note in unmatched_query_notes(args.tags, available):
        print(f"note: {note}", file=sys.stderr)

    query = set(args.tags)
    for path, title, tags in entries:
        matches = bool(query & tags) if args.any else query <= tags
        if matches:
            print(f"{path}\t{title}\t{' '.join(sorted(tags))}")


if __name__ == "__main__":
    main()
