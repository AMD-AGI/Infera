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
marketplace there (--repo refuses while other installs use it). Never deletes a file: an older install is reported, with the
commands that would remove it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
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
#: Is this python ready: every dependency of agent_sys's pyproject at a version it allows,
#: and its console scripts installed. argv: the requirements, the script names (JSON).
PROBE = r"""
import json, os, re, sys, sysconfig
from importlib import metadata
try:
    from packaging.requirements import Requirement
except ImportError:  # still name every missing package; versions need packaging
    Requirement = None
bad = []
for spec in json.loads(sys.argv[1]):
    req = Requirement(spec) if Requirement else None
    if req and req.marker and not req.marker.evaluate():
        continue
    name = req.name if req else re.match(r"[A-Za-z0-9_.-]+", spec).group(0)
    try:
        have = metadata.version(name)
    except metadata.PackageNotFoundError:
        bad.append(name); continue
    if req and not req.specifier.contains(have, prereleases=True):
        bad.append(f"{name} {have} (wants {req.specifier})")
dirs = {sysconfig.get_path("scripts"), sysconfig.get_path("scripts", f"{os.name}_user")}
for name in json.loads(sys.argv[2]):
    if not any(d and os.path.exists(os.path.join(d, name)) for d in dirs):
        bad.append(f"command {name}")
print(", ".join(bad)); sys.exit(1 if bad else 0)
"""
VENV_CHECK = "import mcp, jsonschema, pydantic, referencing"


class Ctx:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.scope = "local" if a.repo else "user"
        self.cwd = post.repo_root() if a.repo else Path.cwd()
        self.claude = shutil.which("claude")
        self.rc = 0
        self._raw: list | None = None

    def run_claude(self, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
        if args[-2:] != ("list", "--json"):
            self._raw = None  # it may change what is installed
        try:
            return subprocess.run(
                [self.claude or "claude", "plugin", *args],
                cwd=cwd or self.cwd,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(args, 124, "", "claude CLI timed out after 300 s")

    def raw(self) -> list:
        """`claude plugin list --json`, every repository's rows (cached until a change)."""
        if self._raw is None:
            try:
                rows = json.loads(self.run_claude("list", "--json").stdout)
            except ValueError:
                rows = []
            self._raw = rows if isinstance(rows, list) else []
        return self._raw

    def by_scope(self) -> dict[str, dict[str, dict]]:
        """Installed plugins as they apply here, by scope, then id."""
        return s.plugin_rows(self.raw(), self.cwd)

    def elsewhere(self) -> list[str]:
        """Plugins of this marketplace installed for another repository or, with --repo, for
        the user: they follow wherever the one `agent-sys` registration points."""
        mine = s.local_settings(self.cwd)
        out = []
        for r in self.raw():
            if not (isinstance(r, dict) and str(r.get("id", "")).endswith(f"@{MKT}")):
                continue
            scope, where = r.get("scope", "user"), r.get("projectPath")
            if scope == "user" and self.scope == "user":
                continue
            if scope == "local" and where and s.local_settings(Path(where)) == mine:
                continue
            if (
                scope == "project"
                and where
                and s.project_settings(Path(where)) == s.project_settings(self.cwd)
            ):
                continue
            out.append(f"{r['id'].split('@')[0]} ({scope}" + (f", {where})" if where else ")"))
        return out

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


def project_meta() -> tuple[list[str], list[str]]:
    """agent_sys's dependencies and console scripts, from its pyproject.toml."""
    text = (AGENT_SYS / "pyproject.toml").read_text()
    try:
        import tomllib  # noqa: PLC0415 (3.11+)

        project = tomllib.loads(text)["project"]
        return list(project["dependencies"]), list(project.get("scripts", {}))
    except ImportError:  # 3.10: the two plain tables, read by hand
        deps = re.search(r"^dependencies = \[(.*?)^\]", text, re.S | re.M)
        scripts = re.search(r"^\[project\.scripts\]\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
        return (
            re.findall(r'^\s*"([^"]+)"', deps.group(1), re.M) if deps else [],
            re.findall(r"^([A-Za-z0-9_.-]+)\s*=", scripts.group(1), re.M) if scripts else [],
        )


def prefix() -> Path:
    """agent_sys's prefix: the o11y venv and agent_sys's own venv live under share/."""
    return Path(os.environ.get("AGENT_SYS_HOME") or Path.home() / ".infera_agent_sys").resolve()


def agent_sys_venv() -> Path:
    """agent_sys's own venv (editable install of this checkout), built when no python has
    its dependencies."""
    return prefix() / "share" / "agent_sys" / "venv"


def python_pointer() -> Path:
    """The python agent_sys runs with when python3 lacks its dependencies (a conda python, or
    agent_sys's venv): astk re-runs itself with it, so the skills need no PATH change."""
    return prefix() / "share" / "agent_sys" / "python"


#: Pythons a user often has besides python3 on PATH, under ~ (conda distributions).
CONDA_DIRS = ("miniconda3", "anaconda3", "miniforge3", "mambaforge")


def conda_pythons() -> list[Path]:
    out = []
    for name in CONDA_DIRS:
        py = Path.home() / name / "bin" / "python3"
        if os.access(py, os.X_OK) and py.resolve() != Path(sys.executable).resolve():
            out.append(py)
    return out


class Uv:
    """uv, which builds both venvs; installed from astral.sh only when needed and asked for."""

    URL = "https://astral.sh/uv/install.sh"

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.asked = False

    @staticmethod
    def find() -> str | None:
        local = Path.home() / ".local" / "bin" / "uv"  # where astral's installer puts it
        return shutil.which("uv") or (str(local) if os.access(local, os.X_OK) else None)

    def get(self) -> str | None:
        uv = self.find()
        if uv or self.asked or self.a.check:
            return uv
        self.asked = True
        cmd = f"curl -LsSf {self.URL} | sh"
        if not post.decide(self.a, "uv", f"Install uv, which builds the venvs ({cmd})?"):
            print(f"           uv: {cmd}")
            return None
        # UV_NO_MODIFY_PATH: the installer leaves the shell profiles alone
        env = {**os.environ, "UV_NO_MODIFY_PATH": "1"}
        res = subprocess.run(
            ["sh", "-c", cmd], capture_output=True, text=True, env=env, check=False
        )
        uv = self.find()
        if uv:
            print(f"  installed uv ({uv})")
        else:
            print(f"  FAILED   {cmd}: {(res.stderr or res.stdout).strip()[-300:]}")
        return uv


def section_python(a: argparse.Namespace, uv: Uv) -> str | None:
    """agent_sys's own dependencies, for astk (the skills' toolkit), env-mgr and the
    kernel-registry CLI. In order: python3 if it has them; the python chosen earlier
    (`python_pointer`); a conda python under ~ that has them (asked), or whose pip can add
    them (asked); else agent_sys's own venv, built with uv (asked). Returns the python."""
    print(f"== python ({sys.executable})")
    deps, scripts = project_meta()
    pointer = python_pointer()

    def missing(python: Path | str) -> str:
        probe = [str(python), "-c", PROBE, json.dumps(deps), json.dumps(scripts)]
        try:
            res = subprocess.run(probe, capture_output=True, text=True, check=False)
        except OSError as exc:
            return str(exc)
        return "" if res.returncode == 0 else (res.stdout.strip() or "the probe failed")

    def use(py: Path, how: str) -> str:
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(f"{py}\n")
        print(f"  {how} (astk uses it: {pointer})")
        link_commands(a, py.parent, scripts)
        return str(py)

    lack = missing(sys.executable)
    chosen = Path(pointer.read_text().strip()) if pointer.is_file() else None
    if not lack:
        print(f"  ok       {len(deps)} dependencies, commands {', '.join(scripts)}")
        if chosen and missing(chosen) and not a.check:  # astk would switch to a broken one
            pointer.write_text(f"{sys.executable}\n")
            print(f"  updated  {pointer}: {chosen} lacks them now; astk uses {sys.executable}")
        return sys.executable
    if chosen and chosen.is_file() and not missing(chosen):
        print(f"  ok       {chosen} (chosen earlier; astk uses it: {pointer})")
        link_commands(a, chosen.parent, scripts)
        return str(chosen)
    print(f"  missing  {lack}")
    pip = f"-m pip install -e {AGENT_SYS}"
    for py in conda_pythons():
        if not missing(py):
            if a.check:
                print(f"  found    {py} has them (install.sh offers it)")
            elif post.decide(a, f"{py}", f"Use {py}, which has them, for agent_sys?"):
                return use(py, f"chosen   {py}")
            continue
        has_pip = (
            subprocess.run(
                [str(py), "-m", "pip", "--version"], capture_output=True, check=False
            ).returncode
            == 0
        )
        if not has_pip:
            continue
        if a.check:
            print(f"  found    {py} (install.sh offers: {py} {pip})")
        elif post.decide(a, f"them into {py}", f"Install them into {py} ({py} {pip})?"):
            res = subprocess.run(
                [str(py), *pip.split()], capture_output=True, text=True, check=False
            )
            if not missing(py):
                return use(py, f"installed agent_sys (editable, {AGENT_SYS}) into {py}")
            print(f"  FAILED   {py} {pip}: {(res.stderr or res.stdout).strip()[-300:]}")
    venv = agent_sys_venv()
    py = venv / "bin" / "python"
    hint = f"uv venv {venv} && uv pip install --python {py} -e {AGENT_SYS}"
    if py.is_file() and not missing(py):
        if not a.check:
            return use(py, f"ok       agent_sys's venv {venv}")
        print(f"  ok       agent_sys's venv {venv}")
        return str(py)
    if a.check or not post.decide(a, "it", f"Build agent_sys's venv ({hint})?"):
        print(f"           {hint}")
        return None
    tool = uv.get()
    if not tool:
        print("  skipped  agent_sys's venv: needs uv")
        return None
    venv.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [tool, "venv", "--quiet", "--allow-existing", str(venv)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        cmd = [tool, "pip", "install", "--quiet", "--python", str(py), "-e", str(AGENT_SYS)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if py.is_file() and not missing(py):
        return use(py, f"installed agent_sys's venv {venv} (editable, {AGENT_SYS})")
    print(f"  FAILED   {hint}: {(res.stderr or res.stdout).strip()[-300:]}")
    return None


def link_commands(a: argparse.Namespace, bindir_of: Path, scripts: list[str]) -> None:
    """The commands (kernel-registry, agent-sys, env-mgr) in `bindir_of`, for the shell:
    links in ~/.local/bin, asked first; never over an existing file."""
    bindir = Path.home() / ".local" / "bin"
    todo = [
        n
        for n in scripts
        if (bindir_of / n).exists()
        and not shutil.which(n)
        and not (bindir / n).exists()
        and not (bindir / n).is_symlink()  # a dangling link is still the user's file
    ]
    if not todo:
        return
    if a.check or not post.decide(
        a, "the links", f"Link {', '.join(todo)} from {bindir_of} into {bindir}?"
    ):
        print(f"           commands: ln -s {bindir_of}/<name> {bindir}/  ({', '.join(todo)})")
        return
    bindir.mkdir(parents=True, exist_ok=True)
    for name in todo:
        (bindir / name).symlink_to(bindir_of / name)
    on_path = str(bindir) in os.environ.get("PATH", "").split(os.pathsep)
    print(
        f"  linked   {', '.join(todo)} into {bindir}" + ("" if on_path else " (not on PATH here)")
    )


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
    others = ctx.elsewhere() if path else []
    if others and ctx.a.repo:  # one registration per user: re-pointing it moves theirs too
        ctx.rc = ctx.rc or 1
        print(f"  ERROR    it points at {path}, which these installs use: {', '.join(others)}.")
        print(
            "           Claude Code keeps one marketplace of a name per user, so re-pointing it here"
        )
        print(f"           would move them to this checkout. Run install.sh --repo from {path}, or")
        print(
            "           install.sh without --repo from here to move every install to this checkout."
        )
        return False
    flags = ["--scope", ctx.scope] if ctx.scope != "user" else []
    res = ctx.run_claude("marketplace", "add", *flags, str(AGENT_SYS))
    report(
        ctx,
        res,
        "re-pointed" if path else "added",
        str(AGENT_SYS) + (f" (was {path})" if path else ""),
    )
    if others and res.returncode == 0:
        print(f"           these installs now load from here too: {', '.join(others)}")
    return res.returncode == 0


def section_plugins(ctx: Ctx, trigger: str) -> bool:
    """The plugins, the mode's entry plugin, and --migrate. Returns whether the mode's
    entry plugin is in place (the mode is saved only then)."""
    a = ctx.a
    print(f"== plugins ({ctx.scope} scope; mode {trigger})")
    rows = ctx.rows()
    want = list(BASE)
    old = ctx.old()
    migrating = a.migrate and not a.check and old and all(sc == ctx.scope for _, sc in old)
    if a.no_o11y:
        print("  skipped  o11y plugins (--no-o11y)")
    elif old and not migrating:
        listed = ", ".join(f"{i} ({sc} scope)" for i, sc in old)
        print(f"  skipped  o11y plugins: installed from {OLD_MKT} ({listed});")
        print("           two copies would run twice in every session. Moved by:")
        for sc in sorted({sc for _, sc in old}):
            print(f"           {migrate_cmd(sc)}")
    else:
        want += O11Y
    hook = None if a.check else {True: "true", False: "false"}.get(a.hook)
    new = []  # installed by this run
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
            if res.returncode == 0 and not row:
                new.append(pid)
            if res.returncode == 0 and row and not row.get("enabled"):
                ctx.run_claude("enable", pid, "--scope", ctx.scope)
    if migrating and not a.no_o11y:
        migrate(ctx, [i for i, _ in old], new)
    ok = section_entry(ctx, trigger)
    stale = s.explicit_stale(SKILL)
    if stale:
        print(f"  STALE    explicit-mode copies of {', '.join(stale)} (python3 {ASTK} render)")
    return ok


def migrate(ctx: Ctx, old: list[str], new: list[str]) -> None:
    """Replace the OLD_MKT o11y plugins of this scope with this marketplace's, which the
    caller has just installed: the old ones go only once every new one is enabled; if
    not, what this run installed is uninstalled again and the old install stays."""
    rows = ctx.rows()
    if not all((rows.get(f"{n}@{MKT}") or {}).get("enabled") for n in O11Y):
        ctx.rc = ctx.rc or 1
        print(f"  FAILED   migration: the new o11y plugins are not all in place; {OLD_MKT}'s stay")
        for pid in new:
            res = ctx.run_claude("uninstall", pid, "--scope", ctx.scope, "--keep-data")
            report(ctx, res, "undone", f"{pid} (installed above)")
        return
    for pid in old:
        res = ctx.run_claude("uninstall", pid, "--scope", ctx.scope, "--keep-data")
        report(ctx, res, "removed", f"{pid} (data kept; {pid.split('@')[0]}@{MKT} replaces it)")
        if res.returncode:
            print(
                f"           both copies run until: claude plugin uninstall {pid} --scope {ctx.scope}"
            )
    print(
        f"           the marketplace {OLD_MKT} stays registered: claude plugin marketplace remove {OLD_MKT}"
    )


def section_entry(ctx: Ctx, trigger: str) -> bool:
    """The entry plugin of the mode, here and wherever else one is installed: the mode is
    per user. The new mode's plugin goes in first; the old one is disabled only after."""
    plan = s.entry_plan(ctx.raw(), trigger, ctx.cwd, ctx.scope)
    if not any(w == ctx.cwd and sc == ctx.scope and v != "disable" for w, v, _, sc in plan):
        print(f"  ok       {s.ENTRY_PLUGIN[trigger]}")
    if ctx.a.check:
        state = {"install": "missing ", "enable": "disabled", "disable": "STALE   "}
        for where, verb, name, scope in plan:
            print(
                f"  {state[verb]} {name}{_place(ctx, where, scope)} (the mode is {trigger}; install.sh {verb}s it)"
            )
        return True

    def run(verb, plugin, scope, where):
        return ctx.run_claude(verb, f"{plugin}@{MKT}", "--scope", scope, cwd=where)

    done, ok = s.apply_entry(plan, run)
    word = {"install": "installed", "enable": "enabled", "disable": "disabled"}
    for (where, verb, name, scope), res in done:
        what = name + _place(ctx, where, scope)
        if res is None:
            print(f"  kept     {what} enabled: the mode's plugin failed above")
        else:
            report(
                ctx,
                res,
                word[verb],
                what + (f" (the mode is {trigger})" if verb == "disable" else ""),
            )
    return ok


def _place(ctx: Ctx, where: Path, scope: str) -> str:
    if where == ctx.cwd and scope == ctx.scope:
        return ""
    return f" ({scope} scope" + ("" if where == ctx.cwd else f", {where}") + ")"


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
    skills = ctx.rows().get(f"{BASE[0]}@{MKT}") if ctx.claude else None
    applied = bool(skills and skills.get("enabled")) and on is a.hook
    if a.hook is None or a.check or not applied:
        print(
            f"  older    keyword hint hook in {path} ({len(ours)} entr{'y' if len(ours) == 1 else 'ies'});"
        )
        if a.hook is not None and not a.check:  # removed only once the plugin's hook took over
            print(f"           kept: {BASE[0]} is not enabled with the option set; see above")
        else:
            print("           install.sh --hook (or --no-hook) replaces it with the plugin's")
        return
    for g in groups:
        g["hooks"] = [h for h in g.get("hooks", []) if OLD_HOOK not in str(h.get("command", ""))]
    groups[:] = [g for g in groups if g["hooks"]]
    post.save_json(path, data)
    print(f"  moved    the older keyword hint hook out of {path} (the plugin's hook replaces it)")


def section_runtime(ctx: Ctx, uv: Uv, python: str | None) -> None:
    """The o11y venv, by env_mgr's recipe; env-mgr runs with `python` (agent_sys's
    dependencies) when there is one, else through `uv run`."""
    if ctx.a.no_o11y:
        return
    pre = prefix()
    print(f"== o11y runtime ({pre})")
    py = pre / "share" / "o11y" / "venv" / "bin" / "python"

    def ready() -> bool:
        if not py.is_file():
            return False
        return (
            subprocess.run([str(py), "-c", VENV_CHECK], capture_output=True, check=False).returncode
            == 0
        )

    recipe = ["install", "env_mgr/recipes/o11y.yaml", "--path", str(pre)]
    hint = f"cd {AGENT_SYS} && uv run env-mgr {' '.join(recipe)}"
    if ready():
        print(f"  ok       {py.parent.parent}")
        return
    if ctx.a.check:
        print(f"  missing  ({hint})")
        return
    tool = uv.get()
    if not tool:  # o11y never fails an install: the door reports a missing runtime itself
        print(f"  MISSING  uv, which builds the venv; install uv, then: {hint}")
        return
    pre.mkdir(parents=True, exist_ok=True)
    cmd = (
        [python, "-m", "env_mgr", *recipe]
        if python
        else [tool, "run", "--project", str(AGENT_SYS), "env-mgr", *recipe]
    )
    # the recipe itself calls uv
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(Path(tool).parent), os.environ.get("PATH", "")]),
    }
    res = subprocess.run(cmd, cwd=AGENT_SYS, capture_output=True, text=True, env=env, check=False)
    if ready():
        print(f"  installed {py.parent.parent}")
    else:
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
    for pid, scope in ctx.old() if ctx.claude else []:
        found = True
        print(
            f"  older    {pid} ({scope} scope; {migrate_cmd(scope)} replaces it with {pid.split('@')[0]}@{MKT})"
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
    policy, reason = s.private_knowledge_policy()
    print(f"  private_knowledge: {policy}" + (f"  ({reason})" if reason else ""))
    print("== knowledge repo")
    if policy == "disabled":
        print("  Private Knowledge is disabled for this project or session.")
        for link in s.private_skill_links():
            print(f"  unavailable private skill link: {link} (do not invoke in this session)")
        if a.remote and not a.check:
            ctx.rc = ctx.rc or 5
        return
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
            ctx.rc = ctx.rc or res.returncode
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
    print(
        f"           claude-dashboard, {s.path()}, the knowledge clone, the venvs under {prefix() / 'share'}"
    )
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
    p = parser()
    a = p.parse_args(argv)
    if a.check and a.uninstall:
        p.error("--check changes nothing; --uninstall changes the install: pick one")
    if a.migrate and a.no_o11y:
        p.error("--migrate installs the o11y plugins that replace the older ones; drop --no-o11y")
    ctx = Ctx(a)
    if a.uninstall:
        return uninstall(ctx)
    uv = Uv(a)
    python = section_python(a, uv)
    # a new mode is saved once its entry plugin is in place (or there is no claude CLI to ask)
    trigger = s.ALIASES.get(a.mode, a.mode) if a.mode else s.load()["trigger"]
    if hint := s.trigger_alias_hint(a.mode):
        print(hint)
    entry_ok = None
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
        entry_ok = section_plugins(ctx, trigger) if section_marketplace(ctx) else False
        section_hook(ctx)
    if a.mode and not a.check:
        if entry_ok is False:
            ctx.rc = ctx.rc or 1
            print("== mode")
            print(
                f"  mode not changed ({s.load()['trigger']}): the {trigger} entry plugin is not in place"
            )
        else:
            s.save(trigger=trigger)
    section_runtime(ctx, uv, python)
    section_older(ctx)
    if not a.no_post:
        post.run(
            argparse.Namespace(
                check=a.check, yes=a.yes, dashboard=a.dashboard, repo=a.repo, no_o11y=a.no_o11y
            )
        )
    section_settings_and_repo(ctx, bool(python))
    if ctx.claude and not a.check:
        print("Start a new Claude Code session (or /reload-plugins) to load what changed.")
    return ctx.rc


if __name__ == "__main__":
    sys.exit(main())
