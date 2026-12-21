#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export a Wiki task template as a standard native ASTK package."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

WIKI = Path(__file__).resolve().parents[1]
PACKAGE_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")


def export(identifier: str, destination: Path) -> Path:
    if not PACKAGE_ID.fullmatch(identifier):
        raise ValueError(f"invalid Wiki package ID: {identifier!r}")
    sources = [
        WIKI / layer / identifier
        for layer in ("tasks", "workflows")
        if (WIKI / layer / identifier / "main.yaml.in").is_file()
    ]
    if len(sources) != 1:
        raise ValueError(f"expected one Wiki package template for {identifier!r}")
    source = sources[0]
    destination = destination.absolute()
    destination = destination.parent.resolve() / destination.name
    if destination.is_relative_to(WIKI.parent):
        raise ValueError("choose a package destination outside agent_sys")

    def ignore(directory: str, entries: list[str]) -> set[str]:
        # Export copies linked assets so the native package can run in scratch.
        for name in entries:
            entry = Path(directory) / name
            if entry.is_symlink() and not entry.resolve(strict=True).is_relative_to(WIKI):
                raise ValueError(f"package link leaves the Wiki: {entry.relative_to(WIKI)}")
        ignored = {"__pycache__", ".pytest_cache", ".ruff_cache"} & set(entries)
        if Path(directory) == source:
            ignored |= {"tests"} & set(entries)
        return ignored

    shutil.copytree(source, destination, ignore=ignore)
    for name in ("LICENSE", "NOTICE"):
        notice = WIKI / name
        if notice.is_file() and not (destination / name).exists():
            shutil.copy2(notice, destination / name)
    # Publish the native entry point after the other templates are ready.
    manifest = destination / "main.yaml.in"
    for template in destination.rglob("*.yaml.in"):
        if template != manifest and not template.is_relative_to(destination / "assets"):
            template.rename(template.with_suffix(""))
    manifest.rename(destination / "main.yaml")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_id")
    parser.add_argument("destination", type=Path, help="fresh directory in an external workspace")
    args = parser.parse_args()
    try:
        destination = export(args.package_id, args.destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
