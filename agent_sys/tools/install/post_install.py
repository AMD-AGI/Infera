#!/usr/bin/env python3
"""Post-install steps for agent_sys in Claude Code: what a plugin cannot do.

A Claude Code plugin cannot add a permission rule or a keybinding, and an optional
third-party plugin is not a dependency, so `agent_sys/install.sh` runs these steps
after it has installed the plugins (or run this file on its own):

  permission     let the o11y door's tools run without a prompt each time
                 (`mcp__plugin_agent-sys-o11y-door_o11y__*` in permissions.allow)
  keybindings    the o11y shortcuts, prefix ctrl+q (merged into keybindings.json)
  claude-dashboard   third-party status line plugin, plus its calibrate-pricing
                 command from uppinote20/claude-dashboard#118

  python3 post_install.py [--check] [--yes] [--dashboard yes|no] [--repo] [--no-o11y]

Each step asks first on a terminal and skips without one; `--yes` answers yes for
the first two (claude-dashboard needs its own `--dashboard yes`). A file is backed
up (`<file>.bak-astk-<time>`) before it is changed; a file this script cannot parse
is left alone; nothing is ever deleted or overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

AGENT_SYS = Path(__file__).resolve().parents[2]
DOOR_RULE = "mcp__plugin_agent-sys-o11y-door_o11y__*"
KEYS = AGENT_SYS / "o11y" / "plugins" / "agent-sys-o11y-dash" / "keybindings.snippet.json"
INSTALL = "sh agent_sys/install.sh"

DASH_REPO, DASH_PR = "uppinote20/claude-dashboard", 118
DASH_SHA = "99a8a7bcc61c5fb9e5ff2d5eea742a14e441fe50"  # #118's reviewed commit
DASH_ID = "claude-dashboard@claude-dashboard"
DASH_FILES = ("dist/calibrate-pricing.js", "commands/calibrate-pricing.md")


def config_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def _git(*args: str) -> Path:
    out = subprocess.run(
        ["git", "-C", str(AGENT_SYS), *args], capture_output=True, text=True, check=True
    )
    return Path(out.stdout.strip())


def repo_root() -> Path:
    """This checkout's top directory (a worktree's own)."""
    return _git("rev-parse", "--show-toplevel")


def local_settings() -> Path:
    """Claude Code's local-scope settings file: in a git worktree it is the MAIN checkout's,
    shared by every worktree (measured, Claude Code 2.1.325)."""
    common = _git("rev-parse", "--path-format=absolute", "--git-common-dir")
    root = common.parent if common.name == ".git" else repo_root()
    return root / ".claude" / "settings.local.json"


def ask(question: str) -> bool | None:
    """yes / no from the terminal, or None when there is none to ask."""
    if not (sys.stdin.isatty() and os.access("/dev/tty", os.R_OK)):
        return None
    print(f"  {question} [Y/n] ", end="", flush=True)
    try:
        with open("/dev/tty") as tty:
            answer = tty.readline().strip()
    except OSError:
        return False
    return answer in ("", "y", "Y", "yes", "YES")


def load_json(path: Path) -> dict:
    """The object in `path` ({} when there is no file); ValueError for anything else."""
    data = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return data


def save_json(path: Path, data: dict) -> None:
    if path.is_file():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = path.with_name(f"{path.name}.bak-astk-{stamp}")
        n = 1
        while backup.exists():  # two writes in one second keep both backups
            backup = path.with_name(f"{path.name}.bak-astk-{stamp}-{n}")
            n += 1
        shutil.copy2(path, backup)
        print(f"  backup   {backup}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def decide(a: argparse.Namespace, what: str, question: str) -> bool:
    if a.yes:
        return True
    answer = ask(question)
    if answer is None:
        print(f"  skipped  not a terminal; {INSTALL} --yes adds {what}")
    elif not answer:
        print(f"  skipped  ({INSTALL} --yes adds {what} later)")
    return bool(answer)


# -- permission ------------------------------------------------------------- #


def permission(a: argparse.Namespace) -> None:
    path = local_settings() if a.repo else config_dir() / "settings.json"
    print(f"== permission (o11y door tools, {path})")
    try:
        data = load_json(path)
        allow = data.setdefault("permissions", {}).setdefault("allow", [])
        if not isinstance(allow, list):
            raise ValueError("permissions.allow is not a list")
    except (OSError, ValueError, AttributeError) as exc:
        print(
            f"  ERROR    {path} is not a settings file this script understands ({exc}); left untouched"
        )
        return
    if DOOR_RULE in allow:
        print(f"  ok       {DOOR_RULE}")
    elif a.check:
        print(f"  missing  {DOOR_RULE} (without it each door tool call asks)")
    elif decide(a, "it", f"Allow the o11y door's tools ({DOOR_RULE}) without a prompt?"):
        allow.append(DOOR_RULE)
        save_json(path, data)
        print(f"  added    {DOOR_RULE}")


# -- keybindings ------------------------------------------------------------ #


def keybindings(a: argparse.Namespace) -> None:
    path = config_dir() / "keybindings.json"
    print(f"== keybindings (o11y, prefix ctrl+q, {path})")
    want = [b for b in json.loads(KEYS.read_text())["bindings"]]
    try:
        data = load_json(path)
        blocks = data.setdefault("bindings", [])
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            raise ValueError("bindings is not a list of blocks")
        if not all(isinstance(b.get("bindings", {}), dict) for b in blocks):
            raise ValueError("a block's bindings is not an object")
    except (OSError, ValueError, AttributeError) as exc:
        print(
            f"  ERROR    {path} is not a keybindings file this script understands ({exc}); left untouched"
        )
        return
    add, clash = [], []
    for block in want:
        # every block of the context; key names compare case-insensitively, as Claude Code's do
        have_keys = {
            k.lower(): v
            for b in blocks
            if b.get("context") == block["context"]
            for k, v in (b.get("bindings") or {}).items()
        }
        for key, action in block["bindings"].items():
            if key.lower() not in have_keys:
                add.append((block["context"], key, action))
            elif have_keys[key.lower()] != action:
                clash.append(f"{key} is {have_keys[key.lower()]!r}")
    for c in clash:
        print(f"  skipped  {c} (yours, left as it is)")
    if not add:
        print(
            "  ok       "
            + ("the other shortcuts are in place" if clash else "all shortcuts in place")
        )
        return
    if a.check:
        print(f"  missing  {len(add)} shortcut(s), e.g. {add[0][1]} -> {add[0][2]}")
        return
    if not decide(a, "them", f"Add {len(add)} o11y shortcuts (ctrl+q then a key) to {path}?"):
        return
    for context, key, action in add:
        block = next((b for b in blocks if b.get("context") == context), None)
        if block is None:
            block = {"context": context, "bindings": {}}
            blocks.append(block)
        block.setdefault("bindings", {})[key] = action
    save_json(path, data)
    print(f"  added    {len(add)} shortcut(s)")


# -- claude-dashboard ------------------------------------------------------- #
# uppinote20/claude-dashboard: context, rate limits and cost in the status line,
# always installed from upstream. Its calibrate-pricing command (fits per-model
# token prices from a gateway's per-request cost header and produces Claude
# Code's modelPricing managed setting) comes from uppinote20/claude-dashboard#118;
# until an installed version ships it, this adds the PR's two runtime files from
# the PR's reviewed commit, and only to an install from the upstream marketplace.
# Optional and never blocking: every failure is reported only.


def dash_path() -> Path | None:
    """The user-scope claude-dashboard install (project/local installs belong to one project)."""
    try:
        reg = json.loads((config_dir() / "plugins" / "installed_plugins.json").read_text())
        return next(
            Path(r["installPath"])
            for r in reg["plugins"][DASH_ID]
            if r.get("scope", "user") == "user" and os.path.isdir(r["installPath"])
        )
    except Exception:  # noqa: BLE001 — an unreadable registry means "not installed"
        return None


def dash_source() -> str:
    """ "upstream", the marketplace's other source, or "none"."""
    try:
        known = json.loads((config_dir() / "plugins" / "known_marketplaces.json").read_text())
        src = known["claude-dashboard"]["source"]
        repo = src.get("repo") if src.get("source") == "github" else None
        if repo is None:
            m = re.fullmatch(
                r"(?:https://|git@)github\.com[/:](.+?)(?:\.git)?/?", str(src.get("url", ""))
            )
            repo = m.group(1) if m else None
        ref = src.get("ref")
        if repo and repo.lower() == DASH_REPO.lower() and not ref:
            return "upstream"
        return (src.get("repo") or src.get("url") or "?") + (f"#{ref}" if ref else "")
    except Exception:  # noqa: BLE001
        return "none"


def dash_add_pr_files(root: Path) -> None:
    base = (
        os.environ.get("ASTK_DASHBOARD_FILES")
        or f"https://raw.githubusercontent.com/{DASH_REPO}/{DASH_SHA}"
    )
    for name in DASH_FILES:
        dest = root / name
        if dest.exists():
            continue  # never overwritten
        data = urllib.request.urlopen(f"{base.rstrip('/')}/{name}", timeout=30).read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def dash_calibrate_note() -> None:
    print("  calibrate: if your API gateway bills at contracted rates and returns each request's")
    print(
        "             cost in a response header, calibrate once (billed probes, a few cents per model):"
    )
    print(
        "               /claude-dashboard:calibrate-pricing --models <model,...> --cost-header <header>"
    )
    print(
        "             It prints /etc/claude-code/managed-settings.json with modelPricing merged into the"
    )
    print(
        "             existing file; install that (root). Recommended: otherwise /cost and the status"
    )
    print("             line show list-price estimates.")


def _quiet(*argv: str) -> None:
    subprocess.run(argv, capture_output=True, check=False, stdin=subprocess.DEVNULL)


def dashboard(a: argparse.Namespace) -> None:
    print("== claude-dashboard (third-party status line plugin)")
    path, fresh, choice = dash_path(), False, a.dashboard
    if path is None and not a.check:
        if choice == "ask":
            if sys.stdin.isatty() and os.access("/dev/tty", os.R_OK):
                print(
                    f"  claude-dashboard is a THIRD-PARTY plugin (https://github.com/{DASH_REPO}, MIT)."
                )
                print(
                    "  It is not written, reviewed or supported by infera / agent_sys; it is installed from"
                )
                print(
                    "  GitHub and runs as your status line with your user's permissions, reading Claude Code's"
                )
                print("  local session data. You install and use it at your own risk.")
                print(
                    "  It also offers price calibration (calibrate-pricing): recommended if your gateway bills"
                )
                print(
                    "  at contracted rates, so /cost and the status line show what you actually pay."
                )
                choice = "yes" if ask("Install claude-dashboard? (recommended)") else "no"
            else:
                print(f"  skipped  not a terminal; {INSTALL} --dashboard yes installs it")
        if choice == "no":
            print(f"  skipped  ({INSTALL} --dashboard yes installs it later)")
        elif choice == "yes" and not shutil.which("claude"):
            print("  skipped  claude CLI not on PATH")
        elif choice == "yes":
            # add fails harmlessly when the marketplace is already registered (an earlier
            # partial install); success is judged by the installed plugin alone.
            _quiet("claude", "plugin", "marketplace", "add", DASH_REPO)
            src = dash_source()
            if src == "upstream":
                _quiet("claude", "plugin", "install", DASH_ID)
                path = dash_path()
            if src != "upstream":
                print(
                    f"  skipped  marketplace claude-dashboard is {src}, not {DASH_REPO}; not installing from it"
                )
            elif path is None:
                print(
                    f"  FAILED   try: claude plugin marketplace add {DASH_REPO}; claude plugin install {DASH_ID}"
                )
            else:
                fresh = True
                print(
                    f"  installed claude-dashboard from {DASH_REPO}; run /claude-dashboard:setup in Claude Code to configure it"
                )
    if path is None:
        if a.check:
            print(f"  off      ({INSTALL} --dashboard yes installs it)")
        return
    src = dash_source()
    if not fresh:
        print(f"  ok       installed: {path}")
    if all((path / n).is_file() for n in DASH_FILES):
        print("  ok       calibrate-pricing available")
    elif src != "upstream":
        print(
            f"  missing  calibrate-pricing; not added: marketplace claude-dashboard is {src}, not {DASH_REPO}"
        )
    elif a.check or choice == "no":
        print(f"  missing  calibrate-pricing ({INSTALL} adds it from {DASH_REPO}#{DASH_PR})")
    else:
        try:
            dash_add_pr_files(path)
            print(
                f"  added    calibrate-pricing from {DASH_REPO}#{DASH_PR} (not in this version yet)"
            )
        except Exception as exc:  # noqa: BLE001 — reported, never fatal
            print(f"  FAILED   adding calibrate-pricing from {DASH_REPO}#{DASH_PR}: {exc}")
    dash_calibrate_note()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--check", action="store_true", help="report only; change nothing")
    p.add_argument(
        "--yes", action="store_true", help="add the permission rule and shortcuts without asking"
    )
    p.add_argument("--dashboard", choices=("ask", "yes", "no"), default="ask")
    p.add_argument(
        "--repo", action="store_true", help="permission rule in the repo's local-scope settings"
    )
    p.add_argument(
        "--no-o11y", action="store_true", help="skip the o11y steps (permission, keybindings)"
    )
    return p


def run(a: argparse.Namespace) -> int:
    if not a.no_o11y:
        permission(a)
        keybindings(a)
    dashboard(a)
    return 0


if __name__ == "__main__":
    sys.exit(run(parser().parse_args()))
