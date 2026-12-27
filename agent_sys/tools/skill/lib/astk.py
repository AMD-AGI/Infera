#!/usr/bin/env python3
"""astk — the agent_sys task kit behind the skills in `agent_sys/tools/skill/`.

    python3 <agent_sys>/tools/skill/lib/astk.py <command> --help

Launched by path from a SKILL.md. The path is resolved first, so a skill
(a plugin of the `agent-sys` marketplace, or an older symlink into the checkout)
still imports this checkout's `agent_sys` and not whatever an editable install
points at.

Exit codes are in `skillkit/cli.py`; 4 means astk itself failed, so a broken
install never reads as an answer (`mode` answers with 0 or 1).
"""

import os
import sys
import traceback
from pathlib import Path

_LIB = Path(__file__).resolve().parent
_AGENT_SYS = _LIB.parents[2]
for p in (str(_AGENT_SYS), str(_LIB)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _python() -> str | None:
    """The python `agent_sys/install.sh` chose when python3 lacks agent_sys's dependencies
    (a conda python, or agent_sys's own venv), recorded under the prefix."""
    home = os.environ.get("AGENT_SYS_HOME") or Path.home() / ".infera_agent_sys"
    try:
        python = (Path(home) / "share" / "agent_sys" / "python").read_text().strip()
    except OSError:
        return None
    return python if python and os.access(python, os.X_OK) else None


if __name__ == "__main__":
    python = _python()
    # once, whatever the paths look like; popped so that an astk this one starts may switch too
    switched = os.environ.pop("ASTK_REEXEC", None)
    if python and os.path.abspath(sys.executable) != python and not switched:
        os.environ["ASTK_REEXEC"] = "1"
        os.execv(python, [python, *sys.argv])  # the same command, with the dependencies
    try:
        from skillkit.cli import main
    except Exception:  # noqa: BLE001 — 4, not the 1 that `mode` uses for "step aside"
        traceback.print_exc()
        sys.exit(4)
    sys.exit(main())
