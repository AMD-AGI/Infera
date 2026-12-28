"""Analysis configuration (config.analysis.v1: models, effort, prompts, lookback, data locations) plus the
code constants of review F4. The task book is the trigger's setting. An invalid document keeps the last valid
one in effect; `problems_new` is True the first time a given invalid document is seen (report once)."""

from __future__ import annotations

import os
from pathlib import Path

from o11y_sources import otel as otel_src
from o11y_sources import registry

from .door import api, claude_sessions
from .door import fleet as fleet_mod

PLUGIN_DIR = Path(__file__).resolve().parent.parent.parent  # plugins/agent-sys-o11y/

CONSTANTS = {
    "claude_bin": "claude",
    "timeout_s": 240,
    "max_slice_bytes": {"log": 200_000, "extract": 120_000},
    "ledger_tail": 40,
    "token_step": 1_000_000,
    "perm_wait_s": 600,
    "idle_warn_s": 1200,
    "api_error_k": 3,
    "crash_grace_s": 60,
    "forge_stale_s": 1800,
    "facts_stale_after_s": 900,
}


def prompt_text(spec: str | None, default_file: Path) -> str:
    """A prompt path relative to the plugin, an absolute path, or inline text; else the job's default."""
    if spec and "\n" in spec:
        return spec
    for cand in [Path(os.path.expanduser(spec)), PLUGIN_DIR / spec] if spec else []:
        if cand.is_file():
            return cand.read_text(encoding="utf-8")
    return default_file.read_text(encoding="utf-8")


class ConsentLost(Exception):
    """The current request must stop without serving or forwarding another sequence."""


def _permitted(root: Path, row: dict, revoked: set[str], writer: str | None = None) -> bool:
    sid, pid = row["session_id"], row["pid"]
    if sid in revoked:
        return False
    for base in {row.get("launch_dir"), row.get("cwd")}:
        if base and fleet_mod.project_disabled(Path(base)):
            return False
    if row["role"] not in ("main", "child"):
        return False
    if row["role"] == "child":
        return not fleet_mod.launch_disabled(pid)
    if not fleet_mod.granted(sid, pid, writer=writer):
        return False
    pin = fleet_mod.pin(sid)
    if pin is None:
        return writer is None and bool(row.get("active"))
    return pin.get("role") == "main" and pin.get("fleet_dir") == str(root)


def _named_writer(expected: str) -> dict | None:
    """The writer the trigger launched this job for (`<sid>:<pid>:<start>`), as a registry row."""
    sid, _, proc = expected.partition(":")
    pid = proc.partition(":")[0]
    if not pid.isdecimal():
        return None
    launch_dir = (fleet_mod.pin(sid) or {}).get("launch_dir")
    return {"session_id": sid, "pid": int(pid), "role": "main", "launch_dir": launch_dir}


def authorized_rows(root: Path) -> tuple[list[dict], str | None]:
    """Use the current grant and parent at every read, independently of registry refreshes."""
    rows, problem = api.read_registry(root)
    revoked = api.not_in_fleet(root)
    writer = next((r for r in rows if r["role"] == "main" and r.get("active") and r["alive"]), None)
    expected = os.environ.get("AGENT_SYS_O11Y_WRITER")
    if problem and expected and not writer:
        # An unreadable registry names no writer: verify ours, report the problem without history.
        writer, rows = _named_writer(expected), []
    if fleet_mod.disabled() or (expected and not writer):
        raise ConsentLost
    if not writer:
        # Allow the log detector to report a crash or unavailable registry, without history.
        return [row for row in rows if not row["alive"]], problem
    sid, pid = writer["session_id"], writer["pid"]
    if not _permitted(root, writer, revoked, expected):
        raise ConsentLost
    if expected and claude_sessions.session_of_pid(pid, fleet_mod.claude_config_dir()) != sid:
        raise ConsentLost
    allowed = []
    for row in rows:
        if row is writer or not row["alive"]:
            allowed.append(row)
        elif row["role"] == "child" and row.get("parent_session_id") != sid:
            continue
        elif _permitted(root, row, revoked):
            allowed.append(row)
    return allowed, problem


def fleet(root: Path, cfg: dict) -> tuple[list, str | None]:
    rows, problem = authorized_rows(root)
    return registry.fleet_sessions(rows, cfg["sources"]["claude_config_dir"]), problem


def load(root: Path, state_dir: Path) -> tuple[dict, list[str], bool]:
    """(config, problems, problems_are_new) for one job; the task book path is relative to the main's launch dir."""
    cfg, problems, new = api.load_config(root, "analysis", state_dir / "config")
    trig, _, _ = api.load_config(root, "trigger", state_dir / "config")
    src = cfg.get("sources") or {}
    book = trig.get("task_book")
    if book and not os.path.isabs(os.path.expanduser(book)):
        rows, _ = api.read_registry(root)
        launch = next(
            (r.get("launch_dir") or r.get("cwd") for r in rows if r.get("role") == "main"), None
        )
        book = os.path.join(launch, book) if launch else None
    out = {
        **CONSTANTS,
        "rotate_bytes": int(float(trig.get("rotate_mb", 100)) * 1024 * 1024),
        "log": dict(cfg.get("log") or {}),
        "extract": dict(cfg.get("extract") or {}),
        "sources": {
            "pool_dir": src.get("machine_pool_dir"),
            "e2e_flow_globs": list(src.get("e2e_flow_globs") or []),
            "campaign_roots": list(src.get("campaign_roots") or []),
            "otel_dir": os.path.expanduser(src["otel_dir"])
            if src.get("otel_dir")
            else otel_src.default_otel_dir(),
            "task_book": os.path.expanduser(book) if book else None,
            "claude_config_dir": str(fleet_mod.claude_config_dir()),
        },
    }
    return out, problems, new
