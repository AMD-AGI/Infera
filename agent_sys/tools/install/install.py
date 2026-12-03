#!/usr/bin/env python3
"""Install agent_sys for Claude Code from this checkout (run through `agent_sys/install.sh`).

  sh agent_sys/install.sh                  register the marketplace `agent-sys` (this checkout's
                                           agent_sys/), install its plugins, the o11y runtime, then
                                           the post-install steps (permission, shortcuts, dashboard)
  sh agent_sys/install.sh --hook           also turn on the keyword hint hook (--no-hook: off)
  sh agent_sys/install.sh --mode explicit  entry skills engage only when agent_sys is named
  sh agent_sys/install.sh --remote <git url> [--user <name>] [--clone <dir>]
                                           configure the shared knowledge repo now
  sh agent_sys/install.sh --check          report what is installed; change nothing
  sh agent_sys/install.sh --repo           install only for the git repository that holds this checkout
                                           (Claude Code's local scope) instead of for your user; in a git
                                           worktree Claude Code keeps that in the main checkout, shared by
                                           all its worktrees. Not the knowledge repo: that is --remote
  sh agent_sys/install.sh --migrate        move an older install (o11y's agent-sys-local plugins)
  sh agent_sys/install.sh --uninstall      uninstall the plugins (their data is kept)
  options: --no-o11y  --no-post  --yes  --dashboard yes|no

Plugins of a directory marketplace run in place, so they track this checkout like the
symlinks of the older installer did; running this from another checkout re-points the
marketplace there. Never deletes a file: an older install is reported, with the
commands that would remove it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_SYS = HERE.parents[1]
SKILL = AGENT_SYS / "tools" / "skill"
ASTK = SKILL / "lib" / "astk.py"
sys.path[:0] = [str(HERE), str(SKILL / "lib")]

import post_install as post  # noqa: E402
from skillkit import settings as s  # noqa: E402

MKT = s.MARKETPLACE
BASE = ("agent-sys-skills", "agent-sys-kernel-registry")
O11Y = ("agent-sys-o11y-door", "agent-sys-o11y", "agent-sys-o11y-dash")
ENTRIES = tuple(s.ENTRY_PLUGIN.values())
OLD_MKT = "agent-sys-local"  # o11y's own marketplace before this installer
OLD_HOOK = "/tools/skill/hooks/prompt_hint.py"  # the older installer's settings.json hook
OLD_LINK_PARTS = ("/tools/skill/", "/kernel_registry/skills/", "/infera-agent-sys/rendered/")
DEPS = "yaml, ruamel.yaml, jsonschema, markdown_it, pydantic, packaging"
VENV_CHECK = "import mcp, jsonschema, pydantic, referencing"


class Ctx:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.scope = "local" if a.repo else "user"
        self.cwd = post.repo_root() if a.repo else Path.cwd()
        self.claude = shutil.which("claude")
        self.rc = 0
        self._rows: dict[str, dict[str, dict]] | None = None

    def run_claude(self, *args: str) -> subprocess.CompletedProcess:
        if args[-2:] != ("list", "--json"):
            self._rows = None  # it may change what is installed
        try:
            return subprocess.run(
                [self.claude or "claude", "plugin", *args],
                cwd=self.cwd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(args, 124, "", "claude CLI timed out after 300 s")

    def by_scope(self) -> dict[str, dict[str, dict]]:
        """Installed plugins as they apply here, by scope, then id (cached until a change)."""
        if self._rows is None:
            try:
                self._rows = s.plugin_rows(
                    json.loads(self.run_claude("list", "--json").stdout), self.cwd
                )
            except ValueError:
                self._rows = {}
        return self._rows

    def rows(self) -> dict[str, dict]:
        """Installed plugins of this scope, by id."""
        return self.by_scope().get(self.scope, {})

    def old(self) -> list[tuple[str, str]]:
        """(id, scope) of the o11y plugins installed from OLD_MKT that apply here, any scope."""
        return [
            (i, sc)
            for sc, rows in self.by_scope().items()
            for i in rows
            if i.endswith(f"@{OLD_MKT}")
        ]


def migrate_cmd(scope: str) -> str:
    """The command that migrates the older o11y plugins of `scope`."""
    return "sh agent_sys/install.sh --migrate" + (" --repo" if scope == "local" else "")


def report(ctx: Ctx, res: subprocess.CompletedProcess, done: str, what: str) -> None:
    """One status line for a `claude plugin` call; a failure sets the exit code."""
    if res.returncode == 0:
        print(f"  {done:<8} {what}")
        return
    ctx.rc = ctx.rc or 1
    lines = (res.stderr or res.stdout).strip().splitlines()
    print(f"  FAILED   {what}: {lines[-1] if lines else f'rc={res.returncode}'}")


def section_python(a: argparse.Namespace) -> bool:
    """agent_sys's own dependencies, for astk (the skills' toolkit) and the kernel-registry CLI:
    `pip install -e agent_sys` into this python3, asked first (or --yes)."""
    print(f"== python ({sys.executable})")

    def ready() -> bool:
        probe = [sys.executable, "-c", f"import {DEPS}"]
        return subprocess.run(probe, capture_output=True, check=False).returncode == 0

    if ready():
        print("  ok       pyyaml, ruamel.yaml, jsonschema, markdown-it-py, pydantic, packaging")
        return True
    cmd = [sys.executable, "-m", "pip", "install", "-e", str(AGENT_SYS)]
    print(
        "  missing  agent_sys's dependencies (astk's package/handoff/remote commands, kernel-registry)"
    )
    if a.check or not post.decide(a, "them", f"Install them now ({' '.join(cmd)})?"):
        print(f"           {' '.join(cmd)}")
        return False
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if ready():
        print(f"  installed agent_sys (editable, {AGENT_SYS}) and its dependencies")
        return True
    print(f"  FAILED   {' '.join(cmd)}: {(res.stderr or res.stdout).strip()[-300:]}")
    return False


def section_marketplace(ctx: Ctx) -> bool:
    print(f"== marketplace {MKT} -> {AGENT_SYS}")
    res = ctx.run_claude("marketplace", "list", "--json")
    try:
        known = {m["name"]: m for m in json.loads(res.stdout)}
    except (ValueError, KeyError, TypeError):
        known = {}
    path = (known.get(MKT) or {}).get("path") or (known.get(MKT) or {}).get("installLocation")
    if path and Path(path).resolve() == AGENT_SYS:
        print(f"  ok       {path}")
        return True
    if ctx.a.check:
        if path:
            print(f"  other    points at {path} (install.sh from this checkout re-points it here)")
        else:
            print("  missing  (install.sh adds it)")
        return bool(path)
    flags = ["--scope", ctx.scope] if ctx.scope != "user" else []
    res = ctx.run_claude("marketplace", "add", *flags, str(AGENT_SYS))
    report(
        ctx,
        res,
        "re-pointed" if path else "added",
        str(AGENT_SYS) + (f" (was {path})" if path else ""),
    )
    return res.returncode == 0


def section_plugins(ctx: Ctx, trigger: str) -> None:
    a = ctx.a
    print(f"== plugins ({ctx.scope} scope; mode {trigger})")
    rows = ctx.rows()
    want = list(BASE)
    old = ctx.old()
    if a.no_o11y:
        print("  skipped  o11y plugins (--no-o11y)")
    elif old:
        listed = ", ".join(f"{i} ({sc} scope)" for i, sc in old)
        print(f"  skipped  o11y plugins: installed from {OLD_MKT} ({listed});")
        print("           two copies would run twice in every session. Moved by:")
        for sc in sorted({sc for _, sc in old}):
            cmd = migrate_cmd(sc)
            failed = a.migrate and not a.check and sc == ctx.scope
            print(f"           {cmd}" + (" (it failed above)" if failed else ""))
    else:
        want += O11Y
    hook = None if a.check else {True: "true", False: "false"}.get(a.hook)
    for name in want:
        pid = f"{name}@{MKT}"
        row = rows.get(pid)
        config = ["--config", f"hint_hook={hook}"] if name == BASE[0] and hook else []
        if row and row.get("enabled") and not config:
            where = row.get("readFromFolder") or ""
            note = (
                ""
                if not where or Path(where).resolve().is_relative_to(AGENT_SYS)
                else f" (from {where})"
            )
            print(f"  ok       {name}{note}")
        elif a.check:
            print(
                f"  {'disabled' if row else 'missing '} {name} (install.sh {'enables' if row else 'installs'} it)"
            )
        elif row and not row.get("enabled") and not config:
            report(ctx, ctx.run_claude("enable", pid, "--scope", ctx.scope), "enabled", name)
        else:  # install, or re-install to set the hook option (an installed plugin keeps its files)
            res = ctx.run_claude("install", pid, "--scope", ctx.scope, *config)
            report(ctx, res, "updated" if row else "installed", name)
            if res.returncode == 0 and row and not row.get("enabled"):
                ctx.run_claude("enable", pid, "--scope", ctx.scope)
    # the entry plugin of the mode, here and in every other scope holding one: the mode is per user
    done = {"install": "installed", "enable": "enabled", "disable": "disabled"}
    steps = s.entry_steps(ctx.by_scope(), trigger, ctx.scope)
    if not any(sc == ctx.scope and verb != "disable" for verb, _, sc in steps):
        print(f"  ok       {s.ENTRY_PLUGIN[trigger]}")
    for verb, name, scope in steps:
        what = f"{name}" + ("" if scope == ctx.scope else f" ({scope} scope)")
        if a.check:
            state = {"install": "missing ", "enable": "disabled", "disable": "STALE   "}[verb]
            print(f"  {state} {what} (the mode is {trigger}; install.sh {verb}s it)")
        else:
            res = ctx.run_claude(verb, f"{name}@{MKT}", "--scope", scope)
            report(
                ctx,
                res,
                done[verb],
                what + (f" (the mode is {trigger})" if verb == "disable" else ""),
            )
    stale = s.explicit_stale(SKILL)
    if stale:
        print(f"  STALE    explicit-mode copies of {', '.join(stale)} (python3 {ASTK} render)")


def section_hook(ctx: Ctx) -> None:
    a = ctx.a
    print("== hook (keyword hint)")
    try:
        opts = post.load_json(post.config_dir() / "settings.json").get("pluginConfigs", {})
        on = (opts.get(f"{BASE[0]}@{MKT}") or {}).get("options", {}).get("hint_hook")
    except (OSError, ValueError, AttributeError):
        on = None
    # read back, not taken from --hook: it shows whether the install above applied it
    print(
        f"  {'on ' if on is True else 'off'}      plugin option hint_hook"
        + ("" if on else " (install.sh --hook turns it on)")
    )
    if a.repo and a.hook is not None:
        print("           (Claude Code keeps plugin options per user: it holds wherever")
        print(f"           {BASE[0]} is enabled, not only in this repository)")
    # The older installer wrote the hook into settings.json; the plugin's hook replaces it.
    path = (post.repo_root() / ".claude" if a.repo else post.config_dir()) / "settings.json"
    try:
        data = post.load_json(path)
        groups = data.get("hooks", {}).get("UserPromptSubmit", [])
        if not isinstance(groups, list) or not all(
            isinstance(g.get("hooks", []), list) for g in groups
        ):
            raise ValueError("unexpected structure under hooks.UserPromptSubmit")
        ours = [
            h for g in groups for h in g.get("hooks", []) if OLD_HOOK in str(h.get("command", ""))
        ]
    except (OSError, ValueError, AttributeError) as exc:
        print(
            f"  ERROR    {path} is not a settings file this installer understands ({exc}); left untouched"
        )
        if a.hook is not None and not a.check:
            ctx.rc = ctx.rc or 1
        return
    if not ours:
        return
    if a.hook is None or a.check:
        print(
            f"  older    keyword hint hook in {path} ({len(ours)} entr{'y' if len(ours) == 1 else 'ies'});"
        )
        print("           install.sh --hook (or --no-hook) replaces it with the plugin's")
        return
    for g in groups:
        g["hooks"] = [h for h in g.get("hooks", []) if OLD_HOOK not in str(h.get("command", ""))]
    groups[:] = [g for g in groups if g["hooks"]]
    post.save_json(path, data)
    print(f"  moved    the older keyword hint hook out of {path} (the plugin's hook replaces it)")


def section_runtime(ctx: Ctx) -> None:
    if ctx.a.no_o11y:
        return
    prefix = Path(os.environ.get("AGENT_SYS_HOME") or Path.home() / ".infera_agent_sys").resolve()
    print(f"== o11y runtime ({prefix})")
    py = prefix / "share" / "o11y" / "venv" / "bin" / "python"

    def ready() -> bool:
        return (
            py.is_file()
            and subprocess.run(
                [str(py), "-c", VENV_CHECK], capture_output=True, check=False
            ).returncode
            == 0
        )

    recipe = ["env-mgr", "install", "env_mgr/recipes/o11y.yaml", "--path", str(prefix)]
    hint = f"cd {AGENT_SYS} && uv run {' '.join(recipe)}"
    if ready():
        print(f"  ok       {py.parent.parent}")
    elif ctx.a.check:
        print(f"  missing  ({hint})")
    elif not shutil.which("uv"):
        print(f"  MISSING  uv, which builds the venv; install uv, then: {hint}")
    else:
        prefix.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["uv", "run", "--project", str(AGENT_SYS), *recipe],
            cwd=AGENT_SYS,
            capture_output=True,
            text=True,
            check=False,
        )
        if ready():
            print(f"  installed {py.parent.parent}")
        else:  # o11y never fails an install: the door reports a missing runtime itself
            print(f"  FAILED   {hint}: {(res.stderr or res.stdout).strip()[-300:]}")


def section_older(ctx: Ctx) -> None:
    """An older install: symlinked skills, o11y's own marketplace. Reported; never deleted."""
    print("== older installs")
    found = False
    dirs = [post.config_dir() / "skills"] + (
        [post.repo_root() / ".claude" / "skills"] if ctx.a.repo else []
    )
    for d in dirs:
        for link in sorted(d.glob("*")) if d.is_dir() else []:
            target = os.readlink(link) if link.is_symlink() else ""
            if any(part in target for part in OLD_LINK_PARTS):
                found = True
                print(f"  older    skill link {link} -> {target}")
                print(
                    f"           the plugin's skill replaces it (both would load); remove it: rm {link}"
                )
    old = ctx.old() if ctx.claude else []
    for pid, scope in old:
        found = True
        what = f"{pid} ({scope} scope"
        if ctx.a.migrate and not ctx.a.check and scope == ctx.scope:
            res = ctx.run_claude("uninstall", pid, "--scope", scope, "--keep-data")
            report(
                ctx, res, "removed", f"{what}; data kept; {pid.split('@')[0]}@{MKT} replaces it)"
            )
        else:
            print(
                f"  older    {what}; {migrate_cmd(scope)} replaces it with {pid.split('@')[0]}@{MKT})"
            )
    if any(sc == ctx.scope for _, sc in old) and ctx.a.migrate and not ctx.a.check:
        print(
            f"           the marketplace {OLD_MKT} stays registered: claude plugin marketplace remove {OLD_MKT}"
        )
    rendered = s.config_dir() / "rendered"
    if rendered.is_dir():
        found = True
        print(f"  older    {rendered} (rendered entry skills; unused once no link points there)")
    if not found:
        print("  none")


def section_settings_and_repo(ctx: Ctx, deps_ok: bool) -> None:
    a = ctx.a
    print("== settings")
    d = s.load()
    print(
        f"  trigger: {d['trigger']}  ask_remote: {'yes' if d['ask_remote'] else 'no'}  ({s.path()})"
    )
    print("== knowledge repo")
    if not deps_ok:
        print("  (skipped: install the dependencies above first)")
        if a.remote:
            ctx.rc = ctx.rc or 1
        return
    if a.remote and not a.check:
        argv = (
            ["--url", a.remote]
            + (["--user", a.user] if a.user else [])
            + (["--clone", a.clone] if a.clone else [])
        )
        res = subprocess.run(
            [sys.executable, str(ASTK), "remote", "init", *argv],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in (res.stdout + res.stderr).rstrip().splitlines():
            print(f"  {line}")
        if res.returncode:
            ctx.rc = res.returncode
        return
    res = subprocess.run(
        [sys.executable, str(ASTK), "remote", "status", "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in (res.stdout + res.stderr).rstrip().splitlines():
        print(f"  {line}")


def uninstall(ctx: Ctx) -> int:
    print(f"== uninstall ({ctx.scope} scope)")
    if not ctx.claude:
        print("  MISSING  claude CLI")
        return 1
    rows = ctx.rows()
    for name in (*BASE, *ENTRIES, *O11Y):
        pid = f"{name}@{MKT}"
        if pid in rows:
            report(
                ctx,
                ctx.run_claude("uninstall", pid, "--scope", ctx.scope, "--keep-data"),
                "removed",
                pid,
            )
    print(
        "  kept     (yours to remove) the marketplace registration: claude plugin marketplace remove agent-sys;"
    )
    print(
        f"           the permission rule {post.DOOR_RULE}, the o11y shortcuts in keybindings.json,"
    )
    print(f"           claude-dashboard, {s.path()}, the knowledge clone, the o11y venv")
    return ctx.rc


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="install.sh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--repo",
        action="store_true",
        help="install only for the git repository that holds this checkout (Claude Code's local scope), "
        "not for your user; unrelated to the knowledge repo (--remote)",
    )
    hook = p.add_mutually_exclusive_group()
    hook.add_argument(
        "--hook",
        dest="hook",
        action="store_const",
        const=True,
        help="turn the keyword hint hook on",
    )
    hook.add_argument(
        "--no-hook", dest="hook", action="store_const", const=False, help="turn it off"
    )
    p.add_argument("--mode", choices=[*s.TRIGGERS, *s.ALIASES], help="when the entry skills engage")
    p.add_argument("--remote", help="the knowledge repo's git URL")
    p.add_argument("--user", help="your name in the knowledge repo (with --remote)")
    p.add_argument("--clone", help="where to clone the knowledge repo (with --remote)")
    p.add_argument("--check", action="store_true", help="report what is installed; change nothing")
    p.add_argument(
        "--dashboard",
        choices=("ask", "yes", "no"),
        default="ask",
        help="claude-dashboard (default: ask)",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="install python deps, add the permission rule and shortcuts without asking",
    )
    p.add_argument(
        "--no-o11y", action="store_true", help="leave out the o11y plugins and their steps"
    )
    p.add_argument("--no-post", action="store_true", help="skip the post-install steps")
    p.add_argument(
        "--migrate", action="store_true", help=f"uninstall o11y plugins of {OLD_MKT} (data kept)"
    )
    p.add_argument(
        "--uninstall", action="store_true", help="uninstall this marketplace's plugins (data kept)"
    )
    p.set_defaults(hook=None)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    ctx = Ctx(a)
    if a.uninstall:
        return uninstall(ctx)
    deps_ok = section_python(a)
    if a.mode and not a.check:
        s.save(trigger=a.mode)
    trigger = s.load()["trigger"]
    print(f"== claude ({ctx.claude or 'NOT FOUND'})")
    if not ctx.claude:
        print(
            "  MISSING  Claude Code's claude CLI; the plugins need it (https://code.claude.com/docs)"
        )
        ctx.rc = 0 if a.check else 1
    else:
        version = subprocess.run(
            [ctx.claude, "--version"], capture_output=True, text=True, check=False
        )
        print(f"  ok       {version.stdout.strip() or version.stderr.strip()}")
        if a.migrate and not a.check:
            section_older(ctx)  # first, so the o11y plugins install from the new marketplace
        if section_marketplace(ctx):
            section_plugins(ctx, trigger)
        section_hook(ctx)
    section_runtime(ctx)
    if not (a.migrate and not a.check and ctx.claude):
        section_older(ctx)
    if not a.no_post:
        post.run(
            argparse.Namespace(
                check=a.check, yes=a.yes, dashboard=a.dashboard, repo=a.repo, no_o11y=a.no_o11y
            )
        )
    section_settings_and_repo(ctx, deps_ok)
    if ctx.claude and not a.check:
        print("Start a new Claude Code session (or /reload-plugins) to load what changed.")
    return ctx.rc


if __name__ == "__main__":
    sys.exit(main())
