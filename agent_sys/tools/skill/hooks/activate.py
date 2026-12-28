#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Claude Code UserPromptSubmit. Only an explicit user instruction can start a workflow."""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))

from skillkit import settings  # noqa: E402


def authorize(session_id: str) -> None:
    """Share consent with o11y for this Claude process and session only. Never store prompt text."""
    pid = int(os.environ.get("CLAUDE_PID") or os.getppid())
    # Linux /proc field 22 disambiguates reused pids, as in the o11y writer lease.
    start = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    prefix = Path(
        os.environ.get("AGENT_SYS_HOME") or Path.home() / ".infera_agent_sys"
    ).expanduser()
    directory = prefix / "state" / "activation"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
        json.dump({"v": 1, "session_id": session_id, "proc": f"{pid}:{start}"}, tmp)
    os.replace(tmp.name, directory / f"{session_id}.json")


def main() -> None:
    event = json.load(sys.stdin)
    prompt = event.get("prompt") or ""
    sid = event.get("session_id")
    valid_session = isinstance(sid, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", sid)
    # CLAUDE_PID is normally exported to hooks. An exec-based hook also
    # knows the parent when the variable is absent.
    if not os.environ.get("CLAUDE_PID"):
        os.environ["CLAUDE_PID"] = str(os.getppid())
    if not os.environ.get("CLAUDE_PROJECT_DIR") and isinstance(event.get("cwd"), str):
        os.environ["CLAUDE_PROJECT_DIR"] = event["cwd"]
    if not valid_session or not settings.engaged(prompt):
        if settings.ENTRY_COMMAND.match(prompt.lstrip()):
            reason = (
                "agent_sys is disabled by AGENT_SYS_DISABLED."
                if settings.disabled()
                else "Give an explicit performance goal, e.g. /infera-agent-sys optimize throughput."
            )
            print(json.dumps({"decision": "block", "reason": reason}))
        return
    context = (
        f"The user explicitly requested agent_sys performance optimization. Read and follow "
        f"{ROOT}/infera-agent-sys/SKILL.md for this task. The skill root is {ROOT}. "
        "Read supporting SKILL.md files directly from there. Use each file's containing "
        "directory for CLAUDE_SKILL_DIR."
    )
    if os.environ.get("AGENT_SYS_O11Y") in (None, "true"):
        try:
            authorize(sid)
        except (OSError, ValueError, IndexError):
            context += " Could not authorize o11y for this process. Leave observability off."
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": context,
                }
            }
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, TypeError, AttributeError):
        pass  # A malformed event must neither activate the workflow nor interrupt an ordinary prompt.
