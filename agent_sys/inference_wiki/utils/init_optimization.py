#!/usr/bin/env python3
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
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(original.encode("utf-8"))
        return backup


def _write(path: Path, result: str, original: str | None, mode: int) -> dict[str, str]:
    if original == result:
        return {"path": str(path), "status": "unchanged"}
    if _read(path)[0] != original:
        raise ValueError(f"instruction file changed during initialization: {path}")
    backup = _backup(path, original, mode) if original is not None else None
    # A task-owned temporary file keeps the instruction file intact on a partial write.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        tmp.write(result.encode("utf-8"))
    os.chmod(tmp.name, mode)
    os.replace(tmp.name, path)
    info = {"path": str(path), "status": "updated" if backup else "created"}
    if backup:
        info["backup"] = str(backup)
    return info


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
    return {
        "claude": _write(claude, claude_new, claude_old, claude_mode),
        "mission": _write(mission, mission_new, mission_old, mission_mode),
    }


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
