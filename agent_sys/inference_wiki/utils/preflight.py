#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the CPU-side prerequisites for an Agent System serving optimization."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

AGENT_SYS = Path(__file__).resolve().parents[2]
SKILL_LIB = AGENT_SYS / "tools" / "skill" / "lib"
TIMEOUT = 25
REQUIRED_PLUGINS = {
    "agent-sys-skills",
    "agent-sys-kernel-registry",
    "agent-sys-o11y-door",
    "agent-sys-o11y",
    "agent-sys-o11y-dash",
}


def command(*args: str, cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            args,
            cwd=cwd,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def as_json(output: str | None) -> object:
    try:
        return json.loads(output or "")
    except ValueError:
        return None


def plugins_ready(output: str | None, project: Path) -> bool:
    rows = as_json(output)
    if not isinstance(rows, list):
        return False

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SKILL_LIB))
    from skillkit import settings

    try:
        by_scope = settings.plugin_rows(rows, project)
    except OSError:
        return False
    plugins = {}
    for scope in ("user", "project", "local", "managed"):
        plugins.update(by_scope.get(scope, {}))
    enabled = {
        name.removesuffix("@agent-sys")
        for name, row in plugins.items()
        if name.endswith("@agent-sys") and row.get("enabled") is True
    }
    active_entries = enabled.intersection(settings.ENTRY_PLUGIN.values())
    return REQUIRED_PLUGINS <= enabled and len(active_entries) == 1


def mcp_ready(name: str, project: Path) -> bool:
    output = command("claude", "mcp", "get", name, cwd=project) or ""
    return bool(re.search(r"(?m)^\s*Status:\s*(?:✔\s*)?Connected\s*$", output))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="Claude launch directory")
    parser.add_argument("--serena-mcp", default="serena", help="Claude MCP server name for Serena")
    parser.add_argument("--package-only", action="store_true", help="run the offline ASTK smoke")
    parser.add_argument(
        "--skip-github", action="store_true", help="for optimizations without GitHub CLI"
    )
    args = parser.parse_args()
    project = args.project.resolve()
    if not project.is_dir():
        parser.error("--project must point to an existing directory")

    astk = str(SKILL_LIB / "astk.py")
    package = str(AGENT_SYS / "examples" / "01_hello_world")
    checks = []
    for operation in ("inspect", "show"):
        output = command(sys.executable, "-B", astk, operation, package, cwd=project)
        checks.append((f"ASTK {operation} with bundled CPU package", output is not None))

    if not args.package_only:
        auth = as_json(command("claude", "auth", "status", "--json", cwd=project))
        inventory = command("claude", "plugin", "list", "--json", cwd=project)
        checks.extend(
            [
                (
                    "Docker daemon",
                    bool(command("docker", "info", "--format", "{{.ServerVersion}}", cwd=project)),
                ),
                (
                    "Claude Code authentication",
                    isinstance(auth, dict) and auth.get("loggedIn") is True,
                ),
                ("Agent System plugins in launch scope", plugins_ready(inventory, project)),
                ("Serena command", bool(command("serena", "--version", cwd=project))),
                ("Serena MCP connection", mcp_ready(args.serena_mcp, project)),
                ("o11y door MCP connection", mcp_ready("plugin:agent-sys-o11y-door:o11y", project)),
            ]
        )
        if args.skip_github:
            print("SKIP GitHub CLI authentication")
        else:
            auth_status = command(
                "gh", "auth", "status", "--active", "--hostname", "github.com", cwd=project
            )
            checks.append(("GitHub CLI active authentication", auth_status is not None))

    for label, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'} {label}")
    return 0 if all(passed for _, passed in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
