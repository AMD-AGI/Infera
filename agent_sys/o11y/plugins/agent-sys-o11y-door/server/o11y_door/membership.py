# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The door and backstop share the entry hook's process-bound authorization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from o11y_protocol import fleet

from . import claude_sessions

if TYPE_CHECKING:
    from . import api


def authorized_context(sid: str | None, pid: int, root: Path | None = None) -> api.Context | None:
    """Return the exact identity and fleet checked, or deny the operation."""
    flag = os.environ.get(fleet.ACTIVATION_ENV_VAR)
    if fleet.disabled(pid) or not sid or flag not in (None, "true", "child"):
        return None
    # Adopted children have no launch flag and can even have a main grant of
    # their own. The child pin takes precedence until the registration ends.
    child = fleet.pinned_role(sid) == "child"
    if not child and (flag == "child" or not fleet.granted(sid, pid)):
        return None
    from . import api

    root = root or fleet.fleet_dir(session_id=sid)
    revoked = api.not_in_fleet(root)
    if sid in revoked:
        return None
    if not child:
        return api.Context(root=root, session_id=sid, role="main")

    rows, _ = api.read_registry(root)
    parent = next(
        (
            s.get("parent_session_id")
            for s in rows
            if s["role"] == "child" and s["alive"] and s["session_id"] == sid and s["pid"] == pid
        ),
        None,
    )
    if not parent or parent in revoked or fleet.pinned_role(parent) == "child":
        return None
    if any(
        s["session_id"] == parent
        and s["role"] == "main"
        and s["alive"]
        and s.get("active")
        and fleet.granted(parent, s["pid"])
        and claude_sessions.session_of_pid(s["pid"], fleet.claude_config_dir()) == parent
        for s in rows
    ):
        return api.Context(root=root, session_id=sid, role="child")
    return None


def allowed(sid: str | None, pid: int, root: Path | None = None) -> bool:
    return authorized_context(sid, pid, root) is not None
