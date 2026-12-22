"""The unified installer (agent_sys/install.sh) and its post-install steps.

A stand-in `claude` CLI keeps Claude Code's plugin state in a JSON file, so these
run without Claude Code; one test drives the real CLI when it is on PATH, in an
isolated config dir.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

AGENT_SYS = Path(__file__).resolve().parents[2]
INSTALL = AGENT_SYS / "install.sh"
sys.path.insert(0, str(AGENT_SYS / "tools" / "install"))
import install  # noqa: E402

POST = AGENT_SYS / "tools" / "install" / "post_install.py"
SKILL = AGENT_SYS / "tools" / "skill"
MKT = json.loads((AGENT_SYS / ".claude-plugin" / "marketplace.json").read_text())
sys.path.insert(0, str(SKILL / "lib"))

from skillkit import settings  # noqa: E402

BASE = ["agent-sys-skills", "agent-sys-kernel-registry"]
O11Y = ["agent-sys-o11y-door", "agent-sys-o11y", "agent-sys-o11y-dash"]
DOOR_RULE = "mcp__plugin_agent-sys-o11y-door_o11y__*"

#: A stand-in `claude` CLI: logs each call, keeps marketplaces and plugins in
#: $FAKE_STATE, and writes plugin options to settings.json and local-scope state to the
#: repository's settings.local.json as Claude Code does.
FAKE_CLAUDE = r"""#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path
argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(" ".join(argv) + "\n")
if argv[:1] == ["--version"]:
    print("9.9.9 (fake)"); sys.exit(0)
if argv[1:2] == [os.environ.get("FAKE_FAIL")]:
    print("fake failure", file=sys.stderr); sys.exit(1)
state_p = Path(os.environ["FAKE_STATE"])
st = json.loads(state_p.read_text()) if state_p.exists() else {"mkt": {}, "rows": []}
def opt(flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default
scope = opt("--scope", "user")
cmd, rest = argv[1], argv[2:]
rows = [r for r in st["rows"] if r["scope"] == scope]
def find(pid):
    return next((r for r in rows if r["id"] == pid), None)
def git(*args):
    return Path(subprocess.run(["git", "rev-parse", *args], capture_output=True, text=True).stdout.strip())
def set_local(pid, value):
    if scope != "local":
        return
    common = git("--path-format=absolute", "--git-common-dir")
    root = common.parent if common.name == ".git" else git("--show-toplevel")
    f = root / ".claude" / "settings.local.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    plugins = data.setdefault("enabledPlugins", {})
    if value is None:
        plugins.pop(pid, None)
    else:
        plugins[pid] = value
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data))
rc = 0
if cmd == "marketplace" and rest[0] == "list":
    print(json.dumps([{"name": n, "source": "directory", "path": p} for n, p in st["mkt"].items()]))
elif cmd == "marketplace" and rest[0] == "add":
    path = rest[-1]
    st["mkt"][json.loads((Path(path) / ".claude-plugin" / "marketplace.json").read_text())["name"]] = path
elif cmd == "list":
    print(json.dumps(st["rows"]))
elif cmd == "install":
    pid = rest[0]
    if not find(pid):
        mkt = st["mkt"][pid.split("@")[1]]
        st["rows"].append({"id": pid, "scope": scope, "enabled": True, "readFromFolder": mkt})
    set_local(pid, True)
    cfg = [argv[i + 1] for i, a in enumerate(argv) if a == "--config"]
    if cfg:
        sp = Path(os.environ["CLAUDE_CONFIG_DIR"]) / "settings.json"
        data = json.loads(sp.read_text()) if sp.exists() else {}
        opts = data.setdefault("pluginConfigs", {}).setdefault(pid, {}).setdefault("options", {})
        for kv in cfg:
            k, v = kv.split("=", 1)
            opts[k] = v == "true"
        sp.write_text(json.dumps(data))
elif cmd in ("enable", "disable"):
    r = find(rest[0])
    if r is None or r["enabled"] == (cmd == "enable"):
        rc = 1
    else:
        r["enabled"] = cmd == "enable"
        set_local(rest[0], r["enabled"])
elif cmd == "uninstall":
    r = find(rest[0])
    if r is None:
        rc = 1
    else:
        st["rows"].remove(r)
        set_local(rest[0], None)
state_p.write_text(json.dumps(st))
sys.exit(rc)
"""


def _run(cmd: list, env, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, env=env, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )


def _bin_dir(tmp_path: Path, claude: str | None = None) -> Path:
    """A PATH with what the installer runs (no uv: the o11y venv is not built here)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if not (bin_dir / "python3").exists():
        # the interpreter running these tests, which has agent_sys's dependencies; a wrapper,
        # not a link: a link to a venv's python starts it outside the venv
        (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
        (bin_dir / "python3").chmod(0o755)
    for tool in ("git", "sh", "dirname"):
        found = shutil.which(tool)
        if found and not (bin_dir / tool).exists():
            (bin_dir / tool).symlink_to(found)
    if claude:
        (bin_dir / "claude").write_text(claude)
        (bin_dir / "claude").chmod(0o755)
    return bin_dir


@pytest.fixture
def env(tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (tmp_path / "home").mkdir()
    return {
        **os.environ,
        "HOME": str(tmp_path / "home"),  # ~/.local/bin (uv, command links) is the test's own
        "PATH": str(_bin_dir(tmp_path, FAKE_CLAUDE)),
        "CLAUDE_CONFIG_DIR": str(cfg),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "INFERA_AGENT_SYS_SETTINGS": str(tmp_path / "s.json"),
        "INFERA_AGENT_SYS_CONFIG": str(tmp_path / "none.json"),
        "AGENT_SYS_HOME": str(tmp_path / "prefix"),
        "FAKE_STATE": str(tmp_path / "state.json"),
        "FAKE_LOG": str(tmp_path / "claude.log"),
        # unreachable unless a test serves the files: proves which paths stay offline
        "ASTK_DASHBOARD_FILES": "http://127.0.0.1:9/x",
    }


def _install(env: dict, *args: str) -> subprocess.CompletedProcess:
    return _run(["sh", str(INSTALL), *args], env)


def _rows(env: dict) -> dict[str, bool]:
    state = json.loads(Path(env["FAKE_STATE"]).read_text())
    return {r["id"].split("@")[0]: r["enabled"] for r in state["rows"]}


def _calls(env: dict) -> list[str]:
    log = Path(env["FAKE_LOG"])
    return log.read_text().splitlines() if log.exists() else []


def _mutating(calls: list[str]) -> list[str]:
    verbs = ("add", "install", "enable", "disable", "uninstall")
    return [c for c in calls if any(f" {v} " in f" {c} " for v in verbs) and "list" not in c]


# -- the marketplace -------------------------------------------------------- #


def test_marketplace_ships_every_skill_once():
    """Every skill in the tree is in exactly one plugin (the two entry skills once per mode)."""
    plugins = {p["name"]: p for p in MKT["plugins"]}
    assert MKT["name"] == settings.MARKETPLACE
    assert set(settings.ENTRY_PLUGIN.values()) <= set(plugins)
    shipped: dict[str, list[str]] = {}
    for p in MKT["plugins"]:
        root = AGENT_SYS / p["source"]
        assert root.is_dir(), p["source"]
        dirs = [root / s for s in p.get("skills", [])] or list(root.glob("skills/*/"))
        for d in dirs:
            assert (d / "SKILL.md").is_file(), d
            shipped.setdefault(d.name, []).append(p["name"])
    tree = [d.parent.name for d in SKILL.glob("*/SKILL.md")]
    tree += [d.parent.name for d in (AGENT_SYS / "kernel_registry" / "skills").glob("*/SKILL.md")]
    assert sorted(shipped) == sorted(tree)
    for name, owners in shipped.items():
        want = sorted(settings.ENTRY_PLUGIN.values()) if name in settings.GATED else owners[:1]
        assert sorted(owners) == want, (name, owners)


def test_marketplace_validates_with_claude_code():
    claude = shutil.which("claude")
    if not claude:
        pytest.skip("claude CLI not on PATH")
    res = _run([claude, "plugin", "validate", str(AGENT_SYS)], os.environ)
    assert res.returncode == 0, res.stdout + res.stderr


# -- install, check, mode, hook --------------------------------------------- #


def test_install_is_idempotent_and_check_changes_nothing(env):
    res = _install(env, "--no-post")
    assert res.returncode == 0, res.stdout + res.stderr
    assert _rows(env) == dict.fromkeys([*BASE, "agent-sys-entry", *O11Y], True)
    assert f"plugin marketplace add {AGENT_SYS}" in _calls(env)
    assert "== o11y runtime" in res.stdout and "MISSING  uv" in res.stdout  # reported, not fatal
    Path(env["FAKE_LOG"]).write_text("")
    again = _install(env, "--no-post").stdout
    assert _mutating(_calls(env)) == [], _calls(env)
    assert all(f"  ok       {p}" in again for p in [*BASE, "agent-sys-entry", *O11Y])
    check = _install(env, "--check")
    assert check.returncode == 0 and _mutating(_calls(env)) == []
    assert "== permission" in check.stdout and "missing  " + DOOR_RULE in check.stdout
    hook = _install(
        env, "--check", "--hook", "--no-post"
    ).stdout  # --hook is not applied by --check
    assert "  ok       agent-sys-skills" in hook and "disabled" not in hook


def test_mode_explicit_switches_entry_plugins(env):
    _install(env, "--no-post")
    out = _install(env, "--no-post", "--mode", "explicit").stdout
    assert _rows(env)["agent-sys-entry-explicit"] and not _rows(env)["agent-sys-entry"]
    assert "disabled agent-sys-entry (the mode is explicit)" in out
    assert json.loads(Path(env["INFERA_AGENT_SYS_SETTINGS"]).read_text())["trigger"] == "explicit"
    _install(env, "--no-post", "--mode", "on")  # alias of auto: re-enables the auto plugin
    assert _rows(env)["agent-sys-entry"] and not _rows(env)["agent-sys-entry-explicit"]
    assert _install(env, "--mode", "maybe").returncode == 2
    # the new mode's plugin fails to enable: the old one stays enabled, the mode unchanged
    res = _install({**env, "FAKE_FAIL": "enable"}, "--no-post", "--mode", "explicit")
    assert res.returncode == 1 and "mode not changed (auto)" in res.stdout
    assert _rows(env)["agent-sys-entry"] and not _rows(env)["agent-sys-entry-explicit"]
    assert json.loads(Path(env["INFERA_AGENT_SYS_SETTINGS"]).read_text())["trigger"] == "auto"


def test_conflicting_options_are_refused_before_any_change(env):
    _install(env, "--no-post")
    before = Path(env["FAKE_STATE"]).read_text()
    Path(env["FAKE_LOG"]).write_text("")
    for args in (("--check", "--uninstall"), ("--migrate", "--no-o11y")):
        res = _install(env, *args)
        assert res.returncode == 2 and "error:" in res.stderr, args
    assert Path(env["FAKE_STATE"]).read_text() == before and _calls(env) == []


def test_no_o11y_and_no_claude(env, tmp_path):
    _install(env, "--no-post", "--no-o11y")
    assert set(_rows(env)) == {*BASE, "agent-sys-entry"}
    bare = {**env, "PATH": str(_bin_dir(tmp_path / "noclaude"))}
    res = _install(bare, "--no-post")
    assert res.returncode == 1 and "MISSING  Claude Code's claude CLI" in res.stdout
    assert "== knowledge repo" in res.stdout  # the rest still ran
    assert _install(bare, "--check").returncode == 0


def test_hook_option_and_the_older_settings_hook(env):
    cfg = Path(env["CLAUDE_CONFIG_DIR"])
    foreign = {"command": "echo mine"}
    older = {"command": "sh -c x _ /old/agent_sys/tools/skill/hooks/prompt_hint.py"}
    groups = [{"hooks": [foreign, older]}, {"hooks": [dict(older)]}]
    (cfg / "settings.json").write_text(
        json.dumps({"env": {"X": "1"}, "hooks": {"UserPromptSubmit": groups}})
    )
    out = _install(env, "--no-post").stdout
    assert "off      plugin option hint_hook" in out and "older    keyword hint hook" in out
    failed = _install({**env, "FAKE_FAIL": "install"}, "--no-post", "--hook")
    assert failed.returncode == 1 and "kept: agent-sys-skills is not enabled" in failed.stdout
    assert json.loads((cfg / "settings.json").read_text())["hooks"]["UserPromptSubmit"] == groups
    out = _install(env, "--no-post", "--hook").stdout
    assert (
        "plugin install agent-sys-skills@agent-sys --scope user --config hint_hook=true"
        in _calls(env)
    )
    assert "moved    the older keyword hint hook" in out
    data = json.loads((cfg / "settings.json").read_text())
    assert data["env"] == {"X": "1"} and data["hooks"]["UserPromptSubmit"] == [{"hooks": [foreign]}]
    assert data["pluginConfigs"]["agent-sys-skills@agent-sys"]["options"]["hint_hook"] is True
    assert len(list(cfg.glob("settings.json.bak-astk-*"))) == 1
    assert "on       plugin option hint_hook" in _install(env, "--check").stdout


@pytest.mark.parametrize("text", ["{not json", "[]"])
def test_malformed_settings_json_is_reported_and_left_alone(env, text):
    cfg = Path(env["CLAUDE_CONFIG_DIR"])
    (cfg / "settings.json").write_text(text)
    check = _install(env, "--check")
    assert check.returncode == 0 and "ERROR" in check.stdout
    res = _install(env, "--no-post", "--no-hook")
    assert res.returncode == 1 and "left untouched" in res.stdout
    assert "== knowledge repo" in res.stdout
    assert (cfg / "settings.json").read_text() == text and not list(cfg.glob("*.bak-astk-*"))


def test_older_install_is_reported_never_removed_and_migrated(env, tmp_path):
    cfg = Path(env["CLAUDE_CONFIG_DIR"])
    (cfg / "skills").mkdir()
    link = cfg / "skills" / "agent-sys-task-runner"
    link.symlink_to(tmp_path / "old" / "agent_sys" / "tools" / "skill" / "agent-sys-task-runner")
    mine = cfg / "skills" / "my-skill"
    mine.mkdir()
    old = [{"id": f"{p}@agent-sys-local", "scope": "user", "enabled": True} for p in O11Y]
    Path(env["FAKE_STATE"]).write_text(
        json.dumps({"mkt": {"agent-sys-local": "/old"}, "rows": old})
    )
    out = _install(env, "--no-post").stdout
    assert "skipped  o11y plugins: installed from agent-sys-local" in out
    ids = [r["id"] for r in json.loads(Path(env["FAKE_STATE"]).read_text())["rows"]]
    assert not [i for i in ids if i.endswith("@agent-sys") and i.split("@")[0] in O11Y]
    assert f"rm {link}" in out and "my-skill" not in out

    def ids() -> list[str]:
        return [r["id"] for r in json.loads(Path(env["FAKE_STATE"]).read_text())["rows"]]

    # the replacement fails to install: the older plugins stay, nothing half-done is left
    failed = _install({**env, "FAKE_FAIL": "install"}, "--no-post", "--migrate")
    assert failed.returncode == 1 and "FAILED   migration" in failed.stdout
    assert all(f"{p}@agent-sys-local" in ids() for p in O11Y)
    assert not [i for i in ids() if i.endswith("@agent-sys") and i.split("@")[0] in O11Y]
    # the marketplace cannot be registered: nothing is uninstalled
    failed = _install({**env, "FAKE_FAIL": "marketplace"}, "--no-post", "--migrate")
    assert failed.returncode == 1 and all(f"{p}@agent-sys-local" in ids() for p in O11Y)
    out = _install(env, "--no-post", "--migrate").stdout
    assert not [i for i in ids() if i.endswith("@agent-sys-local")]
    assert all(f"{p}@agent-sys" in ids() for p in O11Y)
    assert "removed  agent-sys-o11y@agent-sys-local" in out
    assert link.is_symlink() and mine.is_dir()  # never deleted


def test_uninstall_keeps_data_and_reports_the_rest(env):
    _install(env, "--no-post")
    out = _install(env, "--uninstall").stdout
    assert _rows(env) == {}
    assert all("--keep-data" in c for c in _calls(env) if "uninstall" in c)
    assert "claude plugin marketplace remove agent-sys" in out


def test_real_claude_round_trip(tmp_path):
    """The real CLI, isolated: install, load what Claude Code lists, switch the mode, uninstall."""
    claude = shutil.which("claude")
    if not claude:
        pytest.skip("claude CLI not on PATH")
    cfg = tmp_path / "cfg"
    cfg.mkdir(mode=0o700)
    bin_dir = _bin_dir(tmp_path)
    (bin_dir / "claude").symlink_to(claude)
    real = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_", "CLAUDECODE"))} | {
        "PATH": str(bin_dir),
        "CLAUDE_CONFIG_DIR": str(cfg),
        "DISABLE_AUTOUPDATER": "1",
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "INFERA_AGENT_SYS_SETTINGS": str(tmp_path / "s.json"),
        "INFERA_AGENT_SYS_CONFIG": str(tmp_path / "none.json"),
        "AGENT_SYS_HOME": str(tmp_path / "prefix"),
        "HOME": str(tmp_path),  # no ~/.local/bin/uv: the o11y venv is not built here
    }
    res = _install(real, "--no-post", "--hook")
    assert res.returncode == 0, res.stdout + res.stderr

    def listed() -> dict[str, bool]:
        rows = json.loads(_run([claude, "plugin", "list", "--json"], real, cwd=tmp_path).stdout)
        return {r["id"]: r["enabled"] for r in rows}

    assert listed() == {f"{p}@agent-sys": True for p in [*BASE, "agent-sys-entry", *O11Y]}
    assert json.loads((cfg / "settings.json").read_text())["pluginConfigs"] == {
        "agent-sys-skills@agent-sys": {"options": {"hint_hook": True}}
    }
    _install(real, "--no-post", "--mode", "explicit")
    assert (
        listed()["agent-sys-entry-explicit@agent-sys"] and not listed()["agent-sys-entry@agent-sys"]
    )
    assert "  ok       agent-sys-entry-explicit" in _install(real, "--check").stdout
    assert _install(real, "--uninstall").returncode == 0 and listed() == {}


# -- post-install ------------------------------------------------------------ #


def _post(env: dict, *args: str) -> subprocess.CompletedProcess:
    return _run([sys.executable, str(POST), *args], env)


def test_permission_and_keybindings_are_merged_with_a_backup(env):
    cfg = Path(env["CLAUDE_CONFIG_DIR"])
    (cfg / "settings.json").write_text(json.dumps({"permissions": {"allow": ["Bash(ls)"]}}))
    mine = {
        "context": "Chat",
        "bindings": {"ctrl+q g": "chat:mine", "ctrl+e": "chat:externalEditor"},
    }
    (cfg / "keybindings.json").write_text(json.dumps({"$schema": "x", "bindings": [mine]}))
    out = _post(env, "--dashboard", "no").stdout  # no terminal: nothing changes
    assert "skipped  not a terminal; sh agent_sys/install.sh --yes adds it" in out
    assert not list(cfg.glob("*.bak-astk-*"))
    out = _post(env, "--yes", "--dashboard", "no").stdout
    assert json.loads((cfg / "settings.json").read_text())["permissions"]["allow"] == [
        "Bash(ls)",
        DOOR_RULE,
    ]
    keys = json.loads((cfg / "keybindings.json").read_text())
    chat = keys["bindings"][0]["bindings"]
    assert keys["$schema"] == "x" and chat["ctrl+q g"] == "chat:mine"  # yours wins
    assert chat["ctrl+e"] == "chat:externalEditor" and chat["ctrl+q d"] == "command:as_o11y-detail"
    assert "skipped  ctrl+q g is 'chat:mine'" in out
    assert len(list(cfg.glob("*.bak-astk-*"))) == 2
    out = _post(env, "--yes", "--dashboard", "no").stdout
    assert f"ok       {DOOR_RULE}" in out and "ok       the other shortcuts are in place" in out
    assert len(list(cfg.glob("*.bak-astk-*"))) == 2  # nothing to change, nothing written


def test_malformed_keybindings_are_left_alone(env):
    cfg = Path(env["CLAUDE_CONFIG_DIR"])
    for text in ("{nope", json.dumps({"bindings": [{"context": "Chat", "bindings": None}]})):
        (cfg / "keybindings.json").write_text(text)
        res = _post(env, "--yes", "--dashboard", "no")
        assert res.returncode == 0 and "ERROR" in res.stdout, res.stdout + res.stderr
        assert (cfg / "keybindings.json").read_text() == text


def test_keybindings_check_every_block_of_a_context_case_insensitively(env):
    cfg = Path(env["CLAUDE_CONFIG_DIR"])
    blocks = [
        {"context": "Chat", "bindings": {"ctrl+e": "chat:externalEditor"}},
        {
            "context": "Chat",
            "bindings": {"CTRL+Q G": "chat:mine", "ctrl+q d": "command:as_o11y-detail"},
        },
    ]
    (cfg / "keybindings.json").write_text(json.dumps({"bindings": blocks}))
    out = _post(env, "--yes", "--dashboard", "no").stdout
    assert "skipped  ctrl+q g is 'chat:mine'" in out
    keys = [
        k.lower()
        for b in json.loads((cfg / "keybindings.json").read_text())["bindings"]
        for k in b["bindings"]
    ]
    assert len(keys) == len(set(keys))  # nothing bound twice


UPSTREAM = {"source": "github", "repo": "uppinote20/claude-dashboard"}

#: A stand-in `claude` CLI for the dashboard: logs its arguments; `marketplace add`
#: exits $FAKE_ADD_RC and, on success, registers the upstream marketplace; `install`
#: records a user-scope install in a fresh cache dir.
DASH_CLAUDE = r"""#!/bin/sh
echo "$*" >> "$FAKE_LOG"
case "$2 $3" in
  "marketplace add")
    [ "${FAKE_ADD_RC:-0}" = 0 ] || exit "$FAKE_ADD_RC"
    python3 -c 'import json, sys, pathlib; p = pathlib.Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() else {}; d.setdefault("claude-dashboard", {"source": {"source": "github", "repo": "uppinote20/claude-dashboard"}}); p.write_text(json.dumps(d))' "$CLAUDE_CONFIG_DIR/plugins/known_marketplaces.json" ;;
  "install claude-dashboard@claude-dashboard")
    python3 -c 'import json, sys, pathlib; p = pathlib.Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() else {"version": 2, "plugins": {}}; path = pathlib.Path(sys.argv[2]); (path / "dist").mkdir(parents=True, exist_ok=True); d["plugins"].setdefault("claude-dashboard@claude-dashboard", []).append({"scope": "user", "installPath": str(path)}); p.write_text(json.dumps(d))' "$CLAUDE_CONFIG_DIR/plugins/installed_plugins.json" "$CLAUDE_CONFIG_DIR/plugins/cache/user-install" ;;
esac
"""


def _dash_env(env: dict, tmp_path: Path, *, fake_claude: bool = False, files: str = "") -> dict:
    (Path(env["CLAUDE_CONFIG_DIR"]) / "plugins").mkdir(parents=True, exist_ok=True)
    bin_dir = _bin_dir(tmp_path / "dash", DASH_CLAUDE if fake_claude else None)
    return {
        **env,
        "PATH": str(bin_dir),
        "ASTK_DASHBOARD_FILES": files or env["ASTK_DASHBOARD_FILES"],
    }


def _dash(env: dict, *args: str) -> subprocess.CompletedProcess:
    return _post(env, "--no-o11y", *args)


def _register(claude: Path, tmp_path: Path, *, scope: str = "user", source=UPSTREAM) -> Path:
    """Record a claude-dashboard install the way Claude Code does."""
    path = tmp_path / "cache" / scope / "claude-dashboard" / "1.36.0"
    (path / "dist").mkdir(parents=True)
    plugins = claude / "plugins"
    plugins.mkdir(parents=True, exist_ok=True)
    reg = plugins / "installed_plugins.json"
    data = json.loads(reg.read_text()) if reg.exists() else {"version": 2, "plugins": {}}
    row = {"scope": scope, "installPath": str(path)}
    if scope != "user":
        row["projectPath"] = str(tmp_path / "some-project")
    data["plugins"].setdefault("claude-dashboard@claude-dashboard", []).append(row)
    reg.write_text(json.dumps(data))
    (plugins / "known_marketplaces.json").write_text(
        json.dumps({"claude-dashboard": {"source": source}})
    )
    return path


def _pr_files(tmp_path: Path) -> str:
    """A local stand-in for #118's raw files at its pinned commit."""
    root = tmp_path / "pr118"
    (root / "dist").mkdir(parents=True)
    (root / "commands").mkdir()
    (root / "dist" / "calibrate-pricing.js").write_text("#!/usr/bin/env node\nmain();")
    (root / "commands" / "calibrate-pricing.md").write_text("---\ndescription: calibrate\n")
    return root.as_uri()


def test_dashboard_is_never_installed_unasked(env, tmp_path):
    e = _dash_env(env, tmp_path)  # no claude CLI: asking and declining must not need it
    claude = Path(e["CLAUDE_CONFIG_DIR"])
    assert (
        "skipped  not a terminal; sh agent_sys/install.sh --dashboard yes installs it"
        in _dash(e).stdout
    )
    assert (
        "skipped  (sh agent_sys/install.sh --dashboard yes installs it later)"
        in _dash(e, "--dashboard", "no").stdout
    )
    assert "  off      (sh agent_sys/install.sh --dashboard yes" in _dash(e, "--check").stdout
    assert "skipped  claude CLI not on PATH" in _dash(e, "--dashboard", "yes").stdout
    assert not list((claude / "plugins").iterdir())
    assert _dash(e, "--dashboard", "maybe").returncode == 2


def test_dashboard_install_is_reported_and_completed(env, tmp_path):
    e = _dash_env(env, tmp_path)
    path = _register(Path(e["CLAUDE_CONFIG_DIR"]), tmp_path)
    out = _dash(e, "--check").stdout  # offline: the files URL is unreachable
    assert f"  ok       installed: {path}" in out
    assert (
        "  missing  calibrate-pricing (sh agent_sys/install.sh adds it from uppinote20/claude-dashboard#118)"
        in out
    )
    assert "/claude-dashboard:calibrate-pricing" in out
    (path / "commands").mkdir()
    (path / "commands" / "calibrate-pricing.md").write_text("mine\n")
    e["ASTK_DASHBOARD_FILES"] = _pr_files(tmp_path)
    assert "  added    calibrate-pricing from uppinote20/claude-dashboard#118" in _dash(e).stdout
    assert (path / "dist" / "calibrate-pricing.js").read_text() == "#!/usr/bin/env node\nmain();"
    assert (path / "commands" / "calibrate-pricing.md").read_text() == "mine\n"  # never overwritten
    assert "  ok       calibrate-pricing available" in _dash(e, "--check").stdout
    (path / "dist" / "calibrate-pricing.js").unlink()  # a failed download is reported, never fatal
    e["ASTK_DASHBOARD_FILES"] = (tmp_path / "gone").as_uri()
    res = _dash(e)
    assert res.returncode == 0 and "  FAILED   adding calibrate-pricing" in res.stdout


def test_dashboard_from_another_source_is_left_alone(env, tmp_path):
    fork = {"source": "git", "url": "https://github.com/someone/claude-dashboard.git", "ref": "dev"}
    e = _dash_env(env, tmp_path, files=_pr_files(tmp_path))
    path = _register(Path(e["CLAUDE_CONFIG_DIR"]), tmp_path, source=fork)
    out = _dash(e).stdout
    assert (
        "not added: marketplace claude-dashboard is https://github.com/someone/claude-dashboard.git#dev"
        in out
    )
    assert not (path / "dist" / "calibrate-pricing.js").exists()


def test_dashboard_not_installed_from_a_same_name_marketplace_elsewhere(env, tmp_path):
    e = {**_dash_env(env, tmp_path, fake_claude=True), "FAKE_ADD_RC": "1"}
    (Path(e["CLAUDE_CONFIG_DIR"]) / "plugins" / "known_marketplaces.json").write_text(
        json.dumps(
            {
                "claude-dashboard": {
                    "source": {"source": "github", "repo": "someone/claude-dashboard"}
                }
            }
        )
    )
    out = _dash(e, "--dashboard", "yes").stdout
    assert (
        "skipped  marketplace claude-dashboard is someone/claude-dashboard, not uppinote20/claude-dashboard"
        in out
    )
    log = Path(e["FAKE_LOG"]).read_text()
    assert (
        "plugin marketplace add uppinote20/claude-dashboard" in log and "plugin install" not in log
    )


def test_dashboard_installs_for_the_user_despite_another_projects_install(env, tmp_path):
    e = _dash_env(env, tmp_path, fake_claude=True, files=_pr_files(tmp_path))
    project = _register(Path(e["CLAUDE_CONFIG_DIR"]), tmp_path, scope="project")
    assert "  off      (sh agent_sys/install.sh --dashboard yes" in _dash(e, "--check").stdout
    out = _dash(e, "--dashboard", "yes").stdout
    assert "installed claude-dashboard from uppinote20/claude-dashboard" in out
    user = Path(e["CLAUDE_CONFIG_DIR"]) / "plugins" / "cache" / "user-install"
    assert (user / "dist" / "calibrate-pricing.js").exists()
    assert not (project / "dist" / "calibrate-pricing.js").exists()


def test_dashboard_survives_an_unreadable_plugin_registry(env, tmp_path):
    e = _dash_env(env, tmp_path)
    plugins = Path(e["CLAUDE_CONFIG_DIR"]) / "plugins"
    (plugins / "installed_plugins.json").write_text('{"plugins": "not a map"}')
    (plugins / "known_marketplaces.json").write_text('{"claude-dashboard": {"source": "a string"}}')
    res = _dash(e, "--check")
    assert (
        res.returncode == 0 and "  off      (sh agent_sys/install.sh --dashboard yes" in res.stdout
    )


def test_old_installer_path_forwards():
    res = _run(["sh", str(SKILL / "install.sh"), "--help"], os.environ)
    assert res.returncode == 0 and "--migrate" in res.stdout


# -- dependencies, --repo, --remote ------------------------------------------ #


def test_missing_dependencies_are_reported_and_offered(env, tmp_path):
    """A python3 without agent_sys's dependencies: --check names the fix; no terminal installs nothing."""
    venv = tmp_path / "venv"  # a python3 without them
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    bin_dir = Path(env["PATH"])
    (bin_dir / "python3").unlink()
    (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {venv}/bin/python3 "$@"\n')
    (bin_dir / "python3").chmod(0o755)
    check = _install(env, "--check")
    assert check.returncode == 0 and "missing  pyyaml, packaging, pydantic" in check.stdout
    assert "rfc8785" in check.stdout and "command kernel-registry" in check.stdout
    assert f"/share/agent_sys/venv/bin/python -e {AGENT_SYS}" in check.stdout
    res = _install(env, "--no-post", "--remote", "/nowhere")  # the knowledge repo needs them
    assert "skipped  not a terminal" in res.stdout and res.returncode == 1


#: A stand-in uv: `venv DIR` makes a venv that sees this interpreter's packages, `pip install
#: --python PY -e X` adds the three console scripts (as stubs) to it.
FAKE_UV = f"""#!/bin/sh
echo "uv $*" >> "$FAKE_LOG"
exec {sys.executable} - "$@" <<'PY'
import glob, os, site, subprocess, sys
args = sys.argv[1:]
if args[0] == "venv":  # a venv that sees the test interpreter's packages, through a .pth
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", args[-1]], check=True)
    for d in glob.glob(os.path.join(args[-1], "lib", "python*", "site-packages")):
        with open(os.path.join(d, "test-deps.pth"), "w") as f:
            f.write("\\n".join(site.getsitepackages()) + "\\n")
elif args[0] == "pip":
    bindir = os.path.dirname(args[args.index("--python") + 1])
    for name in ("env-mgr", "agent-sys", "kernel-registry"):
        path = os.path.join(bindir, name)
        with open(path, "w") as f:
            f.write("#!/bin/sh\\necho " + name + "\\n")
        os.chmod(path, 0o755)
PY
"""


def test_without_dependencies_builds_agent_sys_venv_that_astk_uses(env, tmp_path):
    """A python3 without agent_sys's dependencies (no pip, say): --yes builds agent_sys's venv with uv,
    links its commands into ~/.local/bin, and astk run by any python3 re-runs itself with the venv."""
    empty = tmp_path / "empty"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(empty)], check=True)
    bin_dir = Path(env["PATH"])
    (bin_dir / "python3").unlink()
    (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {empty}/bin/python3 "$@"\n')
    (bin_dir / "python3").chmod(0o755)
    local = Path(env["HOME"]) / ".local" / "bin"
    local.mkdir(parents=True)
    (local / "uv").write_text(FAKE_UV)  # where astral's installer puts it
    (local / "uv").chmod(0o755)
    astk = [str(empty / "bin" / "python3"), str(AGENT_SYS / "tools/skill/lib/astk.py")]
    assert _run([*astk, "remote", "status", "--offline"], env).returncode == 4  # no venv yet
    res = _install(env, "--yes", "--no-o11y", "--dashboard", "no")
    venv = Path(env["AGENT_SYS_HOME"]) / "share" / "agent_sys" / "venv"
    assert f"installed agent_sys's venv {venv}" in res.stdout, res.stdout + res.stderr
    assert "linked   env-mgr, agent-sys, kernel-registry" in res.stdout
    assert (local / "kernel-registry").resolve() == (venv / "bin" / "kernel-registry").resolve()
    assert "no knowledge repo configured" in res.stdout  # astk ran, with the venv
    assert _run([*astk, "remote", "status", "--offline"], env).returncode == 3  # 3: not configured
    again = _install(env, "--check", "--no-o11y")
    assert f"ok       {venv}/bin/python (chosen earlier" in again.stdout


def test_a_conda_python_with_the_dependencies_is_offered_and_used(env, tmp_path):
    """python3 lacks agent_sys's dependencies, ~/miniconda3's python has them: it is offered
    (--check names it), chosen with --yes, and astk run by python3 re-runs itself with it."""
    empty = tmp_path / "empty"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(empty)], check=True)
    bin_dir = Path(env["PATH"])
    (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {empty}/bin/python3 "$@"\n')
    conda = Path(env["HOME"]) / "miniconda3" / "bin"
    conda.mkdir(parents=True)
    (conda / "python3").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (conda / "python3").chmod(0o755)
    for name in ("env-mgr", "agent-sys", "kernel-registry"):  # its console scripts
        (conda / name).write_text("#!/bin/sh\n")
        (conda / name).chmod(0o755)
    check = _install(env, "--check", "--no-o11y")
    assert f"found    {conda / 'python3'} has them" in check.stdout
    res = _install(env, "--yes", "--no-o11y", "--dashboard", "no")
    assert f"chosen   {conda / 'python3'}" in res.stdout, res.stdout + res.stderr
    pointer = Path(env["AGENT_SYS_HOME"]) / "share" / "agent_sys" / "python"
    assert pointer.read_text().strip() == str(conda / "python3")
    assert not (Path(env["AGENT_SYS_HOME"]) / "share" / "agent_sys" / "venv").exists()
    astk = [str(empty / "bin" / "python3"), str(AGENT_SYS / "tools/skill/lib/astk.py")]
    assert _run([*astk, "remote", "status", "--offline"], env).returncode == 3  # ran with conda
    # later the conda python loses them while python3 has them: the record follows python3
    (conda / "python3").write_text(f'#!/bin/sh\nexec {empty}/bin/python3 "$@"\n')
    (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    res = _install(env, "--no-o11y", "--no-post")
    assert "updated  " in res.stdout and pointer.read_text().strip() != str(conda / "python3")


def test_uv_is_offered_not_fetched_unasked(env):
    out = _install(env, "--no-post").stdout  # python3 is ready; the o11y venv needs uv
    assert "MISSING  uv" in out and "uv: curl -LsSf https://astral.sh/uv/install.sh | sh" in out


def test_repo_installs_for_the_repository_that_holds_the_checkout(env, tmp_path):
    """--repo = Claude Code's local scope for the repository holding this checkout (not the knowledge repo)."""
    repo = tmp_path / "repo"
    skip = shutil.ignore_patterns("node_modules", ".build", "__pycache__", ".venv", ".ruff_cache")
    shutil.copytree(AGENT_SYS, repo / "agent_sys", ignore=skip, symlinks=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    res = _run(
        ["sh", str(repo / "agent_sys" / "install.sh"), "--repo", "--yes", "--dashboard", "no"], env
    )
    assert res.returncode == 0, res.stdout + res.stderr
    calls = _calls(env)
    assert f"plugin marketplace add --scope local {repo / 'agent_sys'}" in calls
    assert all("--scope local" in c for c in calls if " install " in f" {c} ")
    local = json.loads((repo / ".claude" / "settings.local.json").read_text())
    assert local["permissions"]["allow"] == [DOOR_RULE]
    assert not (
        Path(env["CLAUDE_CONFIG_DIR"]) / "settings.json"
    ).exists()  # the user's settings untouched


def _checkout_in_repo(repo: Path) -> Path:
    """A copy of this agent_sys inside a fresh git repository; returns its install.sh."""
    skip = shutil.ignore_patterns("node_modules", ".build", "__pycache__", ".venv", ".ruff_cache")
    shutil.copytree(AGENT_SYS, repo / "agent_sys", ignore=skip, symlinks=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo / "agent_sys" / "install.sh"


def _scoped(env: dict) -> dict[tuple[str, str], bool]:
    state = json.loads(Path(env["FAKE_STATE"]).read_text())
    return {(r["id"].split("@")[0], r["scope"]): r["enabled"] for r in state["rows"]}


def test_repo_counts_only_its_own_installs_and_follows_the_mode(env, tmp_path):
    """Claude Code lists every repository's local installs; --repo counts only this one's,
    switches the per-user mode in every scope, keeps o11y off beside an older user-scope
    o11y, and never re-points the one marketplace registration that other installs use."""
    old = [{"id": f"{p}@agent-sys-local", "scope": "user", "enabled": True} for p in O11Y]
    Path(env["FAKE_STATE"]).write_text(
        json.dumps({"mkt": {"agent-sys-local": "/old"}, "rows": old})
    )
    a, b = (_checkout_in_repo(tmp_path / n) for n in ("a", "b"))
    assert _run(["sh", str(a), "--no-post"], env).returncode == 0  # the user's install, from a
    res = _run(["sh", str(a), "--repo", "--no-post"], env)
    assert res.returncode == 0, res.stdout + res.stderr
    assert (
        "sh agent_sys/install.sh --migrate\n" in res.stdout
    )  # the user-scope ones: without --repo
    ids = [r["id"] for r in json.loads(Path(env["FAKE_STATE"]).read_text())["rows"]]
    assert not [i for i in ids if i.split("@") in ([p, "agent-sys"] for p in O11Y)]
    check = _run(["sh", str(b), "--repo", "--check", "--no-post"], env).stdout
    assert "missing  agent-sys-skills" in check and "disabled" not in check
    refused = _run(["sh", str(b), "--repo", "--no-post"], env)
    assert refused.returncode == 1 and "Run install.sh --repo from" in refused.stdout
    assert not (tmp_path / "b" / ".claude" / "settings.local.json").exists()
    out = _run(["sh", str(a), "--repo", "--mode", "explicit", "--hook", "--no-post"], env).stdout
    rows = _scoped(env)
    assert not rows["agent-sys-entry", "user"] and rows["agent-sys-entry-explicit", "user"]
    assert rows["agent-sys-entry-explicit", "local"]
    assert "Claude Code keeps plugin options per user" in out
    local = json.loads((tmp_path / "a" / ".claude" / "settings.local.json").read_text())
    assert local["enabledPlugins"]["agent-sys-entry-explicit@agent-sys"] is True
    assert local["enabledPlugins"]["agent-sys-entry@agent-sys"] is False


def test_probe_reports_missing_and_too_old_packages_and_commands():
    probe = [
        sys.executable,
        "-c",
        install.PROBE,
        json.dumps(["packaging>=1", "pyyaml>=999", "no-such-package-x>=1"]),
        json.dumps(["no-such-command-x"]),
    ]
    res = subprocess.run(probe, capture_output=True, text=True)
    assert res.returncode == 1
    assert "pyyaml" in res.stdout and "no-such-package-x" in res.stdout
    assert "command no-such-command-x" in res.stdout and "packaging" not in res.stdout
    deps, scripts = install.project_meta()
    assert "rfc8785>=0.1" in deps and "kernel-registry" in scripts


def _bare(tmp_path: Path) -> Path:
    """A knowledge repo: a bare remote with one commit on main."""
    bare, seed = tmp_path / "knowledge.git", tmp_path / "seed"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    subprocess.run(["git", "clone", "-q", str(bare), str(seed)], check=True)
    (seed / "README.md").write_text("knowledge\n")
    for cmd in (
        ["add", "-A"],
        ["commit", "-q", "-m", "init"],
        ["push", "-q", "origin", "HEAD:main"],
    ):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(seed), *cmd],
            check=True,
        )
    return bare


def test_remote_configures_the_knowledge_repo(env, tmp_path):
    bare, clone = _bare(tmp_path), tmp_path / "clone"
    res = _install(
        env, "--no-post", "--remote", str(bare), "--user", "alice", "--clone", str(clone)
    )
    assert res.returncode == 0, res.stdout + res.stderr
    config = json.loads(Path(env["INFERA_AGENT_SYS_CONFIG"]).read_text())
    assert (
        config["url"] == str(bare) and config["user"] == "alice" and Path(config["clone"]) == clone
    )
    assert (clone / "README.md").read_text() == "knowledge\n"
    status = _install(env, "--check").stdout  # later runs show it
    assert f"url: {bare}" in status or str(bare) in status.split("== knowledge repo")[1]
    bad = _install(
        env, "--no-post", "--remote", str(tmp_path / "none.git"), "--clone", str(tmp_path / "c2")
    )
    assert (
        bad.returncode != 0 and "== knowledge repo" in bad.stdout
    )  # its exit code is the installer's


@pytest.mark.parametrize(
    ("remote", "check", "expected"),
    [(None, True, 0), ("unused", True, 0), ("unused", False, 5)],
)
def test_installer_disabled_knowledge_never_invokes_remote(
    tmp_path, monkeypatch, capsys, remote, check, expected
):
    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"env": {"INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE": "disabled"}}))
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.setenv("INFERA_AGENT_SYS_SETTINGS", str(tmp_path / "user-settings.json"))
    config = tmp_path / "private-config.json"
    clone = tmp_path / "private-clone"
    config.write_text(json.dumps({"clone": str(clone)}))
    monkeypatch.setenv("INFERA_AGENT_SYS_CONFIG", str(config))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    link = tmp_path / "claude/skills/old-private-skill"
    link.parent.mkdir(parents=True)
    link.symlink_to(clone / "release/tasks/example/assets/handbook")
    monkeypatch.delenv("INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE", raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("installer must not enter the private Knowledge path")

    monkeypatch.setattr(install.subprocess, "run", forbidden)
    ctx = SimpleNamespace(a=Namespace(remote=remote, check=check), rc=0)
    install.section_settings_and_repo(ctx, deps_ok=True)
    assert ctx.rc == expected
    output = capsys.readouterr().out
    assert "private_knowledge: disabled" in output
    assert str(link) in output
    assert link.is_symlink()


def test_check_reports_project_skill_links_from_the_working_directory(env, tmp_path):
    """With no session project, `--check` covers the working directory's project
    and every ancestor up to the Git root."""
    project = tmp_path.resolve() / "project"
    working = project / "sub" / "deeper"
    working.mkdir(parents=True)
    (project / ".git").mkdir()
    (project / ".claude").mkdir()
    (project / ".claude/settings.json").write_text(
        json.dumps({"env": {settings.PRIVATE_KNOWLEDGE_ENV: "disabled"}})
    )
    clone = tmp_path / "private-clone"
    Path(env["INFERA_AGENT_SYS_CONFIG"]).write_text(json.dumps({"clone": str(clone)}))
    links = []
    for directory in (project, project / "sub", working):
        link = directory / ".claude/skills/private-skill"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(clone / "release/tasks/example/assets/handbook")
        links.append(link)
    unset = ("CLAUDE_PROJECT_DIR", settings.PRIVATE_KNOWLEDGE_ENV)
    env = {key: value for key, value in env.items() if key not in unset}
    result = _run(["sh", str(INSTALL), "--check", "--no-post"], env, cwd=working)
    assert "private_knowledge: disabled" in result.stdout, result.stdout + result.stderr
    for link in links:
        assert f"unavailable private skill link: {link} " in result.stdout


@pytest.mark.parametrize("mode", ["off", "disable", "disabled"])
def test_install_explicit_alias_explains_private_knowledge(env, mode):
    result = _install(env, "--no-post", "--mode", mode)
    assert result.returncode == 0, result.stdout
    assert "trigger: explicit" in result.stdout
    assert "private_knowledge: enabled" in result.stdout
    assert f"{settings.PRIVATE_KNOWLEDGE_ENV}=disabled" in result.stdout


@pytest.mark.parametrize("policy", ["disabled", "enabled"])
def test_optional_remote_does_not_replace_earlier_failure(env, policy, monkeypatch):
    for key in (
        "CLAUDE_PROJECT_DIR",
        "INFERA_AGENT_SYS_SETTINGS",
        "INFERA_AGENT_SYS_CONFIG",
        "CLAUDE_CONFIG_DIR",
    ):
        monkeypatch.setenv(key, env[key])
    monkeypatch.setenv(settings.PRIVATE_KNOWLEDGE_ENV, policy)
    monkeypatch.setattr(
        install.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a, 2, "", "remote failed"),
    )
    ctx = SimpleNamespace(a=Namespace(remote="unused", check=False, user=None, clone=None), rc=1)
    install.section_settings_and_repo(ctx, deps_ok=True)
    assert ctx.rc == 1
