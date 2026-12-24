# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Standard-library veto checks shared by the Claude entry hook, door and analysis jobs."""

from __future__ import annotations

import json
import os
from pathlib import Path


def disabled_value(value: object) -> bool:
    return str(value).strip().lower() not in ("", "0", "false", "no", "off")


def launch_disabled(pid: int) -> bool:
    """Claude may replace a launch-time 1 with a project 0 before calling plugins."""
    try:
        fields = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return True
    return any(
        disabled_value(field.partition(b"=")[2].decode(errors="replace"))
        for field in fields
        if field.startswith(b"AGENT_SYS_DISABLED=")
    )


def _ancestor(pid: int) -> bool:
    """`pid` is this process or one of its ancestors. A process that outlives its Claude keeps
    the inherited CLAUDE_PID, whose pid may be gone or reused."""
    current = os.getpid()
    while current > 0:
        if current == pid:
            return True
        try:
            current = int(Path(f"/proc/{current}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return False
    return False


def _veto(path: Path) -> bool:
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    env = settings.get("env") if isinstance(settings, dict) else None
    return isinstance(env, dict) and disabled_value(env.get("AGENT_SYS_DISABLED", ""))


def project_disabled(cwd: Path) -> bool:
    """Check both scopes independently, including shared local settings of Git worktrees."""
    cwd = cwd.absolute()
    for directory in (cwd, *cwd.parents):
        if any(
            _veto(directory / ".claude" / name) for name in ("settings.json", "settings.local.json")
        ):
            return True
        git = directory / ".git"
        if git.is_dir():
            break
        if git.is_file():
            try:
                target = git.read_text().strip()
                if not target.startswith("gitdir: "):
                    return True
                gitdir = directory / target[len("gitdir: ") :]
                common = gitdir / "commondir"
                if common.is_file():
                    checkout = (gitdir / common.read_text().strip()).resolve().parent
                    return _veto(checkout / ".claude/settings.local.json")
            except (OSError, ValueError, RuntimeError):
                return True
            break
    return False


def disabled(pid: int | None = None) -> bool:
    if disabled_value(os.environ.get("AGENT_SYS_DISABLED", "")):
        return True
    raw = os.environ.get("CLAUDE_PID", "")
    if pid is None and raw.isdecimal() and _ancestor(int(raw)):
        pid = int(raw)  # only the Claude this process still runs under
    if pid is not None and launch_disabled(pid):
        return True
    project = os.environ.get("CLAUDE_PROJECT_DIR")
    return bool(project and project_disabled(Path(project)))
