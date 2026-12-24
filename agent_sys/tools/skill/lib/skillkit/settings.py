"""Explicit performance requests and installation settings. Standard library only.

Private Knowledge access is independently controlled by the project/session
environment (see `private_knowledge_policy`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from .veto import disabled

TRIGGERS = ("explicit",)
DEFAULTS = {"trigger": "explicit", "ask_remote": True}
PRIVATE_KNOWLEDGE_ENV = "INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE"
PROJECT_SETTINGS = (".claude/settings.json", ".claude/settings.local.json")
GATED = ("infera-agent-sys", "agent-sys-prior-work")


# Match a direct instruction at the start of the request. A reference in a path,
# an example, a question about configuration or a request for prior work is inert.
_NAME = r"(?:infera[-_ ]?)?agent[-_ ]?sys(?![a-z0-9_/-]|\.\w)"
ENTRY_COMMAND = re.compile(r"^/(?:agent-sys-entry(?:-explicit)?:)?infera-agent-sys(?=\s|$)", re.I)
_USE = re.compile(
    r"^(?:(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?(?:use|invoke|run)\s+"
    r"|(?:请你?|麻烦|能否|可以)?(?:帮我|给我)?(?:使用|用|通过|借助|调用|让)\s*)"
    rf"{_NAME}\s*[,，:]?\s*(?:to\s+|for\s+|来)?\s*(?:帮我|帮忙|给我)?\s*",
    re.I,
)
_WITH = re.compile(rf"\s+(?:using|with|via)\s+{_NAME}(?:\s|$)", re.I)
_ADDRESS = re.compile(rf"^{_NAME}\s*[:：]\s*", re.I)  # "agent_sys: optimize throughput"
# "把 X 优化到 Y" names the verb after its object: read it as "优化 X 到 Y".
_BA = re.compile(r"^把(.{1,80}?)(优化|调优|提升|提高|降低|减少|加速)")
_ACTION = re.compile(
    r"^(?:(?:please\s+)?(?:optimi[sz]e|tune|accelerate|speed up|improve|boost|increase|reduce|lower|cut)\b"
    r"|(?:performance|perf) (?:optimi[sz]ation|tuning)\b"
    r"|(?:对[^，,。]{1,80})?(?:进行|做)(?:一下)?性能(?:优化|调优)"
    r"|(?:性能优化|性能调优|优化|调优|加速|提升|提高|降低|减少))",
    re.I,
)
_METRIC = re.compile(
    r"性能|吞吐量?|延迟|时延|速度|耗时|部署效率|显存|加速"
    r"|(?<![a-z0-9_])(?:perf(?:ormance)?|throughput|goodput|latency|speed|runtime|ttft|tpot|itl|tok/s|"
    r"memory usage|memory footprint)(?=$|[,，:：/?？]|\s+(?:\d|tuning\b|optimi[sz]ation\b)|[\u4e00-\u9fff])",
    re.I,
)
_TARGET = re.compile(
    r"(?:推理|模型|算子|内核|(?<![a-z0-9_])(?:serving|inference|decod(?:e|ing)|prefill|kernels?|gemm|"
    r"attention|llm|sglang|vllm|qwen|glm|deepseek|llama|moe|triton|rocm|gpu|kv cache)"
    r"(?:-?\d[\w.-]*)?)[?？]?$",
    re.I,
)
_EXCLUDE = re.compile(
    r"\b(?:not|never|without|disable[ds]?|off|avoid|don['’]t|instead|example|documentation|docs?|readme)\b"
    r"|不要|不用|别用|禁止|关闭|禁用|示例|文档|触发|如何|怎么|什么意思|这句话|的功能|的例子",
    re.I,
)
# Only a veto of the workflow itself or an instruction to wait cancels
# the opening request. A constraint like "do not change the model" is fine.
_VETO = re.compile(
    rf"(?:不要|不用|别|禁止|暂缓|暂停)\s*(?:再|实际)?(?:使用|用|启动|执行|调用|运行|开启)?\s*{_NAME}"
    rf"|\b(?:without|never|not|don['’]t|avoid)\s+(?:actually\s+)?"
    rf"(?:(?:us(?:e|ing)|run(?:ning)?|start(?:ing)?|invok(?:e|ing)|activat(?:e|ing))\s+)?{_NAME}"
    r"|(?:先|暂时)?(?:不要|别)(?:开始|执行|运行|启动)(?:[，,。！! ]|$)"
    r"|(?:等|等待|待)(?:我|我的|用户)?(?:确认|批准|同意|指令)"
    r"|(?:我|用户)(?:确认|批准|同意|允许)(?:了|过)?(?:之?后|以后)?(?:再|才)(?:执行|开始|动手|运行|跑|启动)"
    r"|\b(?:wait for|until|after)\s+(?:my |user |the user's )?(?:confirmation|approval|permission|go[- ]ahead)\b"
    r"|\bwait\s+(?:for|until|till)\s+(?:me|I|my|the user)\b"
    r"|\b(?:until|till|before)\s+I\s+(?:confirm|approve|say\s+(?:go|so|ok))\b"
    r"|\b(?:do not|don['’]t)\s+(?:actually\s+)?(?:start|proceed|run|execute)(?: it)?"
    r"(?:(?: yet| anything| now)\b|(?=\s*(?:[.,;!?]|$)))",
    re.I,
)
_CONSTRAINT = re.compile(
    r"\s+(?:without|while|keeping|maintaining|subject to|but|at (?:the )?(?:same|fixed|constant))\b"
    r"|[,，]\s*(?:do not|don['’]t|avoid|keep|不要|不用|别|禁止|不改变|保持|同时|确保)"
    r"|(?:[,，]\s*|同时|并且?|且)(?:吞吐量?|延迟|时延|性能|速度|显存|耗时|精度)(?:保持)?不变"
    r"|(?:同时|并且?|且)?(?:保持|不改变|不更换|不降低|不影响)",
    re.I,
)
_NONPERF_GOAL = re.compile(
    r"\b(?:accuracy|precision|quality|correctness|readability|errors?|messages?|reporting|estimates?)\b"
    r"|\b(?:logging|monitoring|dashboards?|alerts?|charts?|reports?)\b"
    r"|准确率|准确性|精度|质量|正确性|可读性|报错|错误信息|统计|日志|监控|图表|报告|提示|文案|覆盖率|测试用例|翻译|这几个字",
    re.I,
)
_QUALIFIER = re.compile(
    r"\s+(?:of|on|in|for|to|by|at|under|from|and|with|using|via|about|around)\s+", re.I
)


def engaged(prompt: str, data: dict | None = None, prior_work: bool = False) -> bool:
    """The entry point and prior-work gate share the same opt-in, even with legacy settings."""
    if disabled():
        return False
    # Only the opening instruction can grant access. A later veto still wins.
    line = prompt.strip().partition("\n")[0]
    if not line or len(line) > 2048:
        return False
    instruction = re.split(r"[。;；!！]|\.\s|\.$", line, maxsplit=1)[0]
    instruction = _CONSTRAINT.split(instruction, maxsplit=1)[0].rstrip(" ,，")
    if re.search("[?？]", instruction) and not re.match(
        r"(?:(?:can|could|would) you |能否|可以)", instruction, re.I
    ):
        return False
    if _EXCLUDE.search(instruction):
        return False
    head = (
        ENTRY_COMMAND.match(instruction) or _USE.match(instruction) or _ADDRESS.match(instruction)
    )
    if head:
        goal = instruction[head.end() :].strip()
    elif tail := _WITH.search(instruction):
        goal = instruction[: tail.start()]
    else:
        return False
    goal = _BA.sub(r"\2\1", goal, count=1)
    if not _ACTION.match(goal) or _VETO.search(prompt):
        return False
    # Match the object of the optimization verb. A metric in a qualifier
    # ("improve reliability under high throughput") is not the object.
    goal = re.sub(r"\bend to end\b", "end-to-end", goal, flags=re.I)
    objective = _QUALIFIER.split(goal, maxsplit=1)[0]
    if _NONPERF_GOAL.search(objective):
        return False
    if _METRIC.search(objective) or re.match(r"^(?:please\s+)?speed up\s+\S", objective, re.I):
        return True
    # Only a direct optimization verb can imply performance from a serving target.
    # “Improve model accuracy” and “reduce GPU count” are different requests.
    if not re.match(r"^(?:please\s+)?(?:optimi[sz]e|tune|accelerate|优化|调优)", goal, re.I):
        return False
    if _NONPERF_GOAL.search(goal):
        return False
    # "Optimize this service for throughput" names the metric after "for".
    parts = re.split(r"\s+for\s+", goal, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        return bool(_METRIC.match(_QUALIFIER.split(parts[1], maxsplit=1)[0]))
    return bool(_TARGET.search(objective))


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "infera-agent-sys"


def knowledge_config_path() -> Path:
    override = os.environ.get("INFERA_AGENT_SYS_CONFIG")
    return Path(override) if override else config_dir() / "config.json"


#: Former clone locations that a pre-release ASTK wrote into config.json itself. Every
#: older ASTK builds its config from all keys there and fails on this one, so it is
#: read until `remote` moves it to `knowledge_clones_path()`, and never written again.
LEGACY_CLONES_KEY = "previous_clones"


def knowledge_clones_path() -> Path:
    """Every clone location `remote init` has configured, kept beside config.json.

    config.json is shared by every checkout of the user, and older ASTK versions
    accept only its url, clone, user and branch keys, so nothing else goes there."""
    config = knowledge_config_path()
    return config.with_name(f"{config.stem}.clones.json")


def knowledge_default_clone() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "infera-agent-sys" / "knowledge"


def claude_skills_dir() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "skills"


def _json_object(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def configured_clones() -> set[str]:
    """Current and former clone locations, without opening a repository: the
    config's clone, the recorded clones beside it, and a legacy key not yet moved."""
    config = _json_object(knowledge_config_path())
    recorded = _json_object(knowledge_clones_path()).get("clones", [])
    previous = config.get(LEGACY_CLONES_KEY, [])
    paths = [config.get("clone")]
    for more in (recorded, previous):
        paths += more if isinstance(more, list) else []
    return {p for p in paths if isinstance(p, str) and p}


def _project_dirs(start: Path) -> list[Path]:
    """Walk one project, excluding the user-wide Claude configuration."""
    home = Path.home().resolve()
    directories = []
    for directory in (start, *start.parents):
        if directory == home:
            break
        directories.append(directory)
        if (directory / ".git").exists():
            break
    return directories


def private_skill_links() -> list[Path]:
    """Find direct installed skill links using configuration and link metadata only."""
    roots = set()
    for clone in {str(knowledge_default_clone()), *configured_clones()}:
        try:
            path = Path(os.path.abspath(Path(clone).expanduser()))
            roots.add(path)
            # Installations use the resolved clone, even under a symlinked cache.
            roots.add(path.resolve())
        except (OSError, RuntimeError, ValueError):
            continue
    directories = {claude_skills_dir()}
    starts = {Path.cwd()}
    if project := os.environ.get("CLAUDE_PROJECT_DIR"):
        try:
            starts.add(Path(project).resolve(strict=True))
        except (OSError, RuntimeError, ValueError):
            pass
    for start in starts:
        directories.update(d / ".claude/skills" for d in _project_dirs(start))

    def points_to_clone(link: Path) -> bool:
        if not link.is_symlink():
            return False
        try:
            target = Path(os.readlink(link))
            if not target.is_absolute():
                target = link.parent.resolve() / target
            target = Path(os.path.abspath(target))
        except (OSError, RuntimeError):
            return False
        return any(target.is_relative_to(root) for root in roots)

    links = []
    for directory in sorted(directories):
        if points_to_clone(directory):
            # Do not enumerate a private clone while diagnosing opt-out.
            links.append(directory)
        else:
            links.extend(link for link in sorted(directory.glob("*")) if points_to_clone(link))
    return links


def _project_settings() -> tuple[Path, ...]:
    """Use the session project or nearest settings plus any repository veto.

    A nested project must not bypass a repository opt-out. Claude's local
    settings are shared with the main checkout in a linked worktree.
    """
    project = os.environ.get("CLAUDE_PROJECT_DIR")
    start = Path(project).resolve(strict=True) if project else Path.cwd()
    if not start.is_dir():
        raise ValueError("CLAUDE_PROJECT_DIR is not a directory")
    paths = []
    directories = _project_dirs(start)
    if not directories:
        return ()
    for directory in directories:
        candidates = [directory / name for name in PROJECT_SETTINGS]
        if project:
            paths.extend(candidates)
            break
        for path in candidates:
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            paths.extend(candidates)
            break
        if paths:
            break
    root = directories[-1]
    marker = root / ".git"
    if marker.exists():
        paths.extend(root / name for name in PROJECT_SETTINGS)
        if marker.is_file():
            # Without Git access to the main repository its opt-out is unreadable:
            # fail closed, naming the worktree and the Git failure.
            try:
                local = local_settings(root)
            except OSError as exc:
                raise ValueError(f"linked worktree {root}: cannot run git: {exc}") from exc
            if local is None:
                raise ValueError(
                    f"linked worktree {root}: git cannot locate the main checkout"
                    f"{_gitdir_hint(marker)}: " + _git_failure(root)
                )
            paths.append(local)
    return tuple(dict.fromkeys(paths))


def private_knowledge_policy() -> tuple[str, str]:
    """Return (enabled/disabled, diagnostic), with a project/session veto.

    Claude Code applies its effective env to child processes, including a
    session started with --settings. Direct ASTK invocations also read the
    project settings, so an enabled env cannot undo a project opt-out.
    Missing settings default to enabled; invalid settings disable access.
    """
    value = os.environ.get(PRIVATE_KNOWLEDGE_ENV)
    if value is not None and value != "enabled":
        reason = "disabled" if value == "disabled" else "invalid policy value"
        return "disabled", f"{PRIVATE_KNOWLEDGE_ENV} in the environment: {reason}"
    try:
        paths = _project_settings()
    except (OSError, RuntimeError, ValueError) as exc:
        return "disabled", f"could not determine the project settings location: {exc}"
    for path in paths:
        try:
            data = json.loads(path.read_text())
        except FileNotFoundError:
            if path.is_symlink():
                return "disabled", f"unreadable project settings: {path}"
            continue
        except (OSError, ValueError):
            return "disabled", f"unreadable or malformed project settings: {path}"
        if not isinstance(data, dict) or not isinstance(data.get("env", {}), dict):
            return "disabled", f"invalid project settings: {path}"
        env = data.get("env", {})
        if PRIVATE_KNOWLEDGE_ENV in env and env[PRIVATE_KNOWLEDGE_ENV] != "enabled":
            reason = (
                "disabled" if env[PRIVATE_KNOWLEDGE_ENV] == "disabled" else "invalid policy value"
            )
            return "disabled", f"{PRIVATE_KNOWLEDGE_ENV} in {path}: {reason}"
    return "enabled", ""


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


def _gitdir_hint(marker: Path) -> str:
    """The gitdir a linked worktree's .git file names, for a diagnostic. Git's own
    message names it in some versions and only the .git file in others."""
    try:
        line = marker.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    return f" ({line})" if line.startswith("gitdir:") else ""


def _git_failure(cwd: Path) -> str:
    """Git's own reason for not reading the repository at `cwd`, for a diagnostic."""
    res = subprocess.run(
        ["git", "-C", str(cwd), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stderr.strip() or f"git rev-parse exited {res.returncode}"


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
