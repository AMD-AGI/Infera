"""Explicit performance requests and installation settings. Standard library only."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

TRIGGERS = ("explicit",)
DEFAULTS = {"trigger": "explicit", "ask_remote": True}
GATED = ("infera-agent-sys", "agent-sys-prior-work")


def disabled() -> bool:
    """Claude supplies the effective env, including a project's .claude/settings.json."""
    return os.environ.get("AGENT_SYS_DISABLED", "").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


# Match a direct instruction at the start of the request. A reference in a path,
# an example, a question about configuration or a request for prior work is inert.
_NAME = r"(?:infera[-_ ]?)?agent[-_ ]?sys(?![a-z0-9_./-])"
ENTRY_COMMAND = re.compile(r"^/(?:agent-sys-entry(?:-explicit)?:)?infera-agent-sys(?=\s|$)", re.I)
_USE = re.compile(
    r"^(?:(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:use|invoke|run)\s+"
    r"|(?:请你?|麻烦|能否|可以)?(?:帮我|给我)?(?:使用|用|通过|借助|调用|让)\s*)"
    rf"{_NAME}\s*[,，:]?\s*(?:to\s+|for\s+|来)?\s*(?:帮我|帮忙|给我)?\s*",
    re.I,
)
_WITH = re.compile(rf"\s+(?:using|with|via)\s+{_NAME}(?:\s|$)", re.I)
_ACTION = re.compile(
    r"^(?:(?:please\s+)?(?:optimi[sz]e|tune|accelerate|speed up|improve|boost|increase|reduce|lower|cut)\b"
    r"|(?:performance|perf) (?:optimi[sz]ation|tuning)\b"
    r"|(?:对[^，,。]{1,80})?(?:进行|做)(?:一下)?性能(?:优化|调优)"
    r"|(?:性能优化|性能调优|优化|调优|加速|提升|提高|降低|减少))",
    re.I,
)
_METRIC = re.compile(
    r"性能|吞吐|延迟|时延|速度|耗时|部署效率|显存|加速"
    r"|(?<![a-z0-9_])(?:perf(?:ormance)?|throughput|goodput|latency|speed|runtime|ttft|tpot|itl|tok/s|"
    r"memory usage|memory footprint)(?![a-z_])",
    re.I,
)
_TARGET = re.compile(
    r"推理|模型|算子|内核|(?<![a-z0-9_])(?:serving|inference|decod(?:e|ing)|prefill|kernels?|gemm|attention|llm|sglang|vllm|"
    r"qwen|glm|deepseek|llama|moe|triton|rocm|gpu|kv cache)(?![a-z_])",
    re.I,
)
_EXCLUDE = re.compile(
    r"\b(?:not|never|without|disable[ds]?|off|avoid|don['’]t|instead|example|documentation|docs?|readme)\b"
    r"|不要|不用|别用|禁止|关闭|禁用|示例|文档|触发|如何|怎么|什么意思|这句话|的功能|的例子",
    re.I,
)


def engaged(prompt: str, data: dict | None = None, prior_work: bool = False) -> bool:
    """The entry point and prior-work gate share the same opt-in, even with legacy settings."""
    if disabled():
        return False
    # Only the opening instruction can grant access. Ignore any pasted context below it.
    line = prompt.strip().partition("\n")[0]
    if not line or len(line) > 2048 or _EXCLUDE.search(line):
        return False
    if re.search("[?？]", line) and not re.match(
        r"(?:(?:can|could|would) you |能否|可以)", line, re.I
    ):
        return False
    instruction = re.split(r"[。;；!！]|\.\s|\.$", line, maxsplit=1)[0]
    head = ENTRY_COMMAND.match(instruction) or _USE.match(instruction)
    if head:
        goal = instruction[head.end() :].strip()
    elif tail := _WITH.search(instruction):
        goal = instruction[: tail.start()]
    else:
        return False
    if not _ACTION.match(goal):
        return False
    if _METRIC.search(goal):
        return True
    # Only a direct optimization verb can imply performance from a serving target.
    # “Improve model accuracy” and “reduce GPU count” are different requests.
    return bool(
        re.match(r"^(?:please\s+)?(?:optimi[sz]e|tune|accelerate|优化|调优)", goal, re.I)
        and _TARGET.search(goal)
        and not re.search(
            r"accuracy|precision|quality|correctness|readability|准确率|精度|质量|正确性|可读性",
            goal,
            re.I,
        )
    )


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "infera-agent-sys"


def path() -> Path:
    override = os.environ.get("INFERA_AGENT_SYS_SETTINGS")
    return Path(override) if override else config_dir() / "settings.json"


def load() -> dict:
    p = path()
    try:
        data = json.loads(p.read_text()) if p.is_file() else {}
    except (OSError, ValueError):
        data = {}
    # a hand-edited file holding a list or a string is ignored
    data = {**DEFAULTS, **(data if isinstance(data, dict) else {})}
    # Saved auto/on settings from older installations cannot restore automatic activation.
    data["trigger"] = "explicit"
    return data


def save(**changes: object) -> dict:
    data = {**load(), **changes}
    if data["trigger"] not in TRIGGERS:
        raise ValueError("only explicit mode is supported")
    path().parent.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(data, indent=2) + "\n")
    return data


MARKETPLACE = "agent-sys"
ENTRY_PLUGIN = {"explicit": "agent-sys-entry-explicit"}
# Kept for migrating and uninstalling older installs. Its skills are gated too.
ENTRY_PLUGINS = (*ENTRY_PLUGIN.values(), "agent-sys-entry")
#: Where the explicit-mode copies of the gated skills live, under tools/skill/.
EXPLICIT_DIR = Path("modes") / "explicit"
_ROOT_EXPR = '$(realpath "${CLAUDE_SKILL_DIR}/..")'


def explicit_text(skill_root: Path, name: str) -> str:
    """The explicit-mode copy of gated skill `name`.

    Both plugin names use the same policy. This copy finds tools/skill three
    levels up because it lives in `modes/explicit/<name>/`."""
    text = (Path(skill_root) / name / "SKILL.md").read_text()
    _, front, body = text.split("---", 2)
    body = body.replace(_ROOT_EXPR, '$(realpath "${CLAUDE_SKILL_DIR}/../../..")')
    header = (
        f"<!-- generated by astk render from {name}/SKILL.md (explicit mode); edit that file -->"
    )
    return f"---{front}---\n{header}{body}"


def render_explicit(skill_root: Path) -> list[Path]:
    """Write `modes/explicit/<name>/SKILL.md` for each gated skill (committed; the
    `agent-sys-entry-explicit` plugin loads them). Run after editing a gated skill."""
    out = []
    for name in GATED:
        dst = Path(skill_root) / EXPLICIT_DIR / name / "SKILL.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(explicit_text(skill_root, name))
        out.append(dst)
    return out


def explicit_stale(skill_root: Path) -> list[str]:
    """The gated skills whose explicit-mode copy is missing or out of date."""
    stale = []
    for name in GATED:
        dst = Path(skill_root) / EXPLICIT_DIR / name / "SKILL.md"
        try:
            text = explicit_text(skill_root, name)
        except ValueError as exc:
            stale.append(f"{name} ({exc})")
            continue
        if not dst.is_file() or dst.read_text() != text:
            stale.append(name)
    return stale


def _git_path(cwd: Path, *args: str) -> Path | None:
    res = subprocess.run(
        ["git", "-C", str(cwd), "rev-parse", *args], capture_output=True, text=True, check=False
    )
    return Path(res.stdout.strip()) if res.returncode == 0 and res.stdout.strip() else None


def local_settings(cwd: Path) -> Path | None:
    """Claude Code's local-scope settings file for the git repository holding `cwd`: in a
    worktree, the MAIN checkout's, shared by every worktree (measured, Claude Code
    2.1.325). None outside a repository."""
    common = _git_path(cwd, "--path-format=absolute", "--git-common-dir")
    root = common.parent if common and common.name == ".git" else _git_path(cwd, "--show-toplevel")
    return root / ".claude" / "settings.local.json" if root else None


def project_settings(cwd: Path) -> Path | None:
    """Claude Code's project-scope settings file for `cwd`: the work tree's own
    `.claude/settings.json`, a worktree's included (measured, Claude Code 2.1.325)."""
    root = _git_path(cwd, "--show-toplevel")
    return root / ".claude" / "settings.json" if root else None


def _enabled_plugins(path: Path | None) -> dict:
    try:
        data = json.loads(path.read_text()) if path and path.is_file() else {}
        plugins = data.get("enabledPlugins") or {}
    except (OSError, ValueError, AttributeError):
        return {}
    return plugins if isinstance(plugins, dict) else {}


def plugin_rows(rows: list, cwd: Path) -> dict[str, dict[str, dict]]:
    """`claude plugin list --json` rows as they apply in `cwd`, by scope, then id.

    Claude Code lists the local- and project-scope installs of every repository,
    wherever it runs. Such a row counts here only when this repository's settings
    file of that scope names the plugin, and its state is that file's."""
    files = {"local": _enabled_plugins(local_settings(cwd))}
    files["project"] = _enabled_plugins(project_settings(cwd))
    out: dict[str, dict[str, dict]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or "id" not in row:
            continue
        scope = row.get("scope", "user")
        if scope in files:
            if row["id"] not in files[scope]:
                continue
            row = {**row, "enabled": files[scope][row["id"]] is True}
        out.setdefault(scope, {})[row["id"]] = row
    return out


def entry_steps(
    by_scope: dict[str, dict[str, dict]], trigger: str, scope: str | None = None
) -> list[tuple[str, str, str]]:
    """An installer targets its own scope. A manual migration only touches active entries."""
    want = ENTRY_PLUGIN[trigger]
    ids = {f"{p}@{MARKETPLACE}" for p in ENTRY_PLUGINS}
    scopes = (
        {scope}
        if scope
        else {
            sc
            for sc, rows in by_scope.items()
            if any(rows[i].get("enabled") for i in ids & rows.keys())
        }
    )
    steps = []
    for sc in sorted(scopes):
        here = {i.split("@")[0]: r for i, r in by_scope.get(sc, {}).items() if i in ids}
        if want not in here:
            steps.append(("install", want, sc))
        elif not here[want].get("enabled"):
            steps.append(("enable", want, sc))
        steps += [("disable", p, sc) for p, r in here.items() if p != want and r.get("enabled")]
    return steps


def entry_plan(
    rows: list, trigger: str, cwd: Path, scope: str | None = None
) -> list[tuple[Path, str, str, str]]:
    """Both entry names enforce the same gate. Never edit another project's settings."""
    return [
        (cwd, verb, plugin, sc)
        for verb, plugin, sc in entry_steps(plugin_rows(rows, cwd), trigger, scope)
    ]


def apply_entry(plan, run) -> tuple[list[tuple], bool]:
    """Apply a migration plan, retaining the legacy entry if installation fails.

    Return the result for each step (None if skipped) and whether all installs succeeded.
    """
    failed: set[tuple[Path, str]] = set()
    done = []
    for step in plan:
        where, verb, plugin, scope = step
        if verb == "disable" and (where, scope) in failed:
            done.append((step, None))
            continue
        res = run(verb, plugin, scope, where)
        if res.returncode and verb != "disable":
            failed.add((where, scope))
        done.append((step, res))
    return done, not failed


def _claude(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["claude", "plugin", *args],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "", "claude CLI timed out after 120 s")


def switch_entry(trigger: str) -> tuple[list[str], bool]:
    """Migrate active entry plugins here. Changes apply on reload or in the next session."""
    try:
        res = _claude("list", "--json")
        rows = json.loads(res.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return [f"claude CLI not usable: run `sh agent_sys/install.sh --mode {trigger}`"], True
    here = Path.cwd()

    def run(verb, plugin, scope, where):
        return _claude(verb, f"{plugin}@{MARKETPLACE}", "--scope", scope, cwd=where)

    done, ok = apply_entry(entry_plan(rows, trigger, here), run)
    out = []
    for (where, verb, plugin, scope), res in done:
        place = f"{scope} scope" + ("" if where == here else f", {where}")
        if res is None:
            state = "skipped (the mode's plugin failed)"
        elif res.returncode == 0:
            state = "ok"
        else:
            state = f"FAILED: {(res.stderr or res.stdout).strip()[-200:]}"
        out.append(f"{verb} {plugin} ({place}): {state}")
    return out, ok
