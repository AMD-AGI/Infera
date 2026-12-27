#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Materialize the Wiki requirements and mission in a planned workspace."""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
BEGIN = "<!-- INFERA-WIKI:BEGIN -->"
END = "<!-- INFERA-WIKI:END -->"


def _merge(text: str, requirements: str, unmarked: str | None = None) -> str:
    """Refresh the managed section and preserve everything outside it."""
    body = requirements.rstrip()
    block = f"{BEGIN}\n{body}\n{END}"
    if BEGIN not in text and END not in text:
        # Adopt an exact, already copied template section in place.
        previous = unmarked if unmarked is not None else body
        if previous and text.count(previous) == 1:
            start = text.index(previous)
            stop = start + len(previous)
            if (not start or text[start - 1] == "\n") and (
                stop == len(text) or text[stop] in "\r\n"
            ):
                return text[:start] + block + text[stop:]
        separator = "\n" if text.endswith("\n") else "\n\n"
        return (text + separator if text else "") + block + "\n"
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(END) < text.index(BEGIN):
        raise ValueError("malformed Wiki requirements block; reconcile the existing file first")
    start = text.index(BEGIN)
    stop = text.index(END) + len(END)
    return text[:start] + block + text[stop:]


def _mission(text: str | None, template: str) -> str:
    heading = "## Operating rules\n"
    start = template.index(heading)
    stop = template.index("\n## ", start + len(heading))
    original_rules = template[start:stop].rstrip()
    rules = original_rules.replace(heading, "## Wiki operating rules\n", 1)
    if text is None:
        return template[:start] + _merge("", rules) + template[stop:]
    return _merge(text, rules, unmarked=original_rules)


def _read(path: Path) -> tuple[str | None, int]:
    # Avoid following an instruction link into a different project.
    if path.is_symlink():
        raise ValueError(f"instruction file is a symlink; reconcile its target first: {path}")
    if not path.exists():
        return None, 0o600
    if not path.is_file():
        raise ValueError(f"instruction path is not a regular file: {path}")
    return path.read_bytes().decode("utf-8"), stat.S_IMODE(path.stat().st_mode)


def _backup(path: Path, original: str, mode: int) -> Path:
    sequence = 0
    while True:
        suffix = f".{sequence}" if sequence else ""
        backup = path.with_name(f"{path.name}.before-wiki{suffix}")
        try:
            descriptor = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        except FileExistsError:
            sequence += 1
            continue
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(original.encode("utf-8"))
        except OSError:
            backup.unlink(missing_ok=True)
            raise
        return backup


def initialize(workspace: Path) -> dict[str, dict[str, str]]:
    workspace = workspace.resolve(strict=True)
    if not workspace.is_dir():
        raise ValueError("choose an existing optimization workspace directory")
    claude = workspace / "CLAUDE.md"
    mission = workspace / "mission.md"
    claude_old, claude_mode = _read(claude)
    mission_old, mission_mode = _read(mission)
    # Prepare both updates before modifying either file.
    claude_new = _merge(claude_old or "", (PROMPTS / "CLAUDE.md").read_text(encoding="utf-8"))
    mission_new = _mission(mission_old, (PROMPTS / "mission.md").read_text(encoding="utf-8"))
    updates = [
        (claude, claude_old, claude_new, claude_mode),
        (mission, mission_old, mission_new, mission_mode),
    ]
    records = {}
    staged = {}
    path = workspace
    try:
        for path, original, result, mode in updates:
            records[path.stem.lower()] = {"path": str(path), "status": "unchanged"}
            if original != result:
                with tempfile.NamedTemporaryFile(
                    dir=workspace, prefix=f".{path.name}.", delete=False
                ) as tmp:
                    staged[path] = Path(tmp.name)
                    tmp.write(result.encode("utf-8"))
                os.chmod(staged[path], mode)
        # Stage both files and all backups before publishing either update.
        for path, original, _, mode in updates:
            if _read(path) != (original, mode):
                raise ValueError(f"instruction file changed during initialization: {path}")
            if path in staged and original is not None:
                records[path.stem.lower()]["backup"] = str(_backup(path, original, mode))
        for path, original, _, mode in updates:
            if path not in staged:
                continue
            # Separate renames are not a transaction. On a race or failure,
            # report every completed rename and every available backup.
            if _read(path) != (original, mode):
                raise ValueError(f"instruction file changed during initialization: {path}")
            os.replace(staged[path], path)
            del staged[path]
            records[path.stem.lower()]["status"] = "created" if original is None else "updated"
        return records
    except (OSError, ValueError) as error:
        message = f"failed to initialize {path}: {error}"
        for temp in staged.values():
            try:
                temp.unlink(missing_ok=True)
            except OSError as cleanup_error:
                message += f". Could not remove {temp}: {cleanup_error}"
        raise ValueError(f"{message}. Progress: {json.dumps(records)}") from error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="existing approved optimization workspace")
    args = parser.parse_args()
    try:
        print(json.dumps(initialize(args.workspace), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
