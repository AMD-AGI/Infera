# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The door and backstop share the entry hook's process-bound authorization."""

from __future__ import annotations

import os
from pathlib import Path

from o11y_protocol import fleet

from . import claude_sessions


def allowed(sid: str | None, pid: int, root: Path | None = None) -> bool:
    """Only a live opt-in or a child of that main may access the fleet."""
    flag = os.environ.get(fleet.ACTIVATION_ENV_VAR)
    if fleet.disabled() or not sid or flag not in (None, "true", "child"):
        return False
    main = flag != "child" and fleet.granted(sid, pid)
    # A child pin locates the registry. It cannot authorize an unrelated session.
    if not main and fleet.pinned_role(sid) != "child":
        return False
    from . import api

    root = root or fleet.fleet_dir(session_id=sid)
    if sid in api.not_in_fleet(root):
        return False
    if main:
        return True
    rows, _ = api.read_registry(root)
    child = any(
        s["role"] == "child" and s["alive"] and s["session_id"] == sid and s["pid"] == pid
        for s in rows
    )
    return child and any(
        s["role"] == "main"
        and s["alive"]
        and s.get("active")
        and fleet.granted(s["session_id"], s["pid"])
        and claude_sessions.session_of_pid(s["pid"], fleet.claude_config_dir()) == s["session_id"]
        for s in rows
    )
