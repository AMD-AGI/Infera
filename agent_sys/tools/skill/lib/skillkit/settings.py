"""Per-user settings of the infera-agent-sys skills, and the one decision of
when the entry skills engage.

`trigger`:
  auto      — on a request in the domain (LLM serving, perf, kernels, …), decided
              by `matches()`; the same function drives the hint hook.
  explicit  — only when the user names agent_sys. The entry skills come from the
              plugin `agent-sys-entry-explicit` instead, whose copies have a
              description that says so (`render_explicit`), so Claude does not
              even load them for a generic request.
`ask_remote`: offer to configure the knowledge repo when it is missing.
Private Knowledge access is independently controlled by the project/session
environment (see `private_knowledge_policy`).

Standard library only: `hooks/prompt_hint.py` imports this module directly.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

TRIGGERS = ("auto", "explicit")
ALIASES = {"on": "auto", "enable": "auto"} | dict.fromkeys(
    ("off", "disable", "disabled"), "explicit"
)
DEFAULTS = {"trigger": "auto", "ask_remote": True}
PRIVATE_KNOWLEDGE_ENV = "INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE"
PROJECT_SETTINGS = (".claude/settings.json", ".claude/settings.local.json")
#: The entry skills, one copy per mode; the others are the same in both modes.
GATED = ("infera-agent-sys", "agent-sys-prior-work")

#: Naming agent_sys: agent_sys, agent-sys, agentsys, "agent sys", infera-agent(-sys), the
#: slash command, also as the head of a module or skill name (`agent_sys.closure`,
#: `agent-sys-task-runner`). Not a path component (`.../agent_sys/x.py` is not a
#: request), nor the tail of a dotted or dashed identifier (`dev.example.agentsys.skills`,
#: `my-agentsys-x`).
EXPLICIT = re.compile(
    r"(?<![/.\-A-Za-z0-9_])(?:agent[\s_-]?sys|infera[\s_-]?agent(?:[\s_-]?sys)?)"
    r"(?![A-Za-z0-9_/])",
    re.I,
)


def _terms(text: str) -> list[str]:
    """A comma-separated term list (terms may hold a space: `llm serving`)."""
    return [t.strip() for t in text.split(",") if t.strip()]


#: STRONG terms point at this domain on their own; WEAK ones need a second hit,
#: one of them a SIGNAL term (see `matches`), so "optimise my web page" and
#: "a stack trace from the linux kernel" stay quiet.
STRONG_EN = _terms(
    "agent_sys, agent-sys, infera, inferencex, inference x, sglang, vllm, trt-llm, tensorrt-llm, "
    "llm serving, model serving, ttft, tpot, goodput, rocprof, torch profiler, tracelens, "
    "kernelforge, kernel forge, hyperloom, aklr, forge-loop, geak, magpie, triton, aiter, hipblaslt, ck tile, "
    "composable kernel, attention backend, flash attention, attention kernel, gemm, moe, "
    "fused moe, pd disaggregation, disagg, chunked prefill, mooncake, kv cache, "
    "speculative decoding, mxfp4, cuda graph, hip graph, rocm, mi300x, mi325x, mi355x, gfx942, "
    "gfx950, tensor parallel, expert parallel, deepseek, qwen, kimi, llama, task package, agentx, "
    "tok/s/chip, tok/s/gpu, prefill/decode"
)
WEAK_EN = (
    "atom mla agentic mtp eagle glm handoff itl deploy deployment serving throughput latency "
    "benchmark bench profiling profiler trace kernel occupancy profile e2e end-to-end decode rdma "
    "quantization fp8 fp4 llm inference gpu optimize optimise speedup prefill disaggregation"
).split()
#: Matched case-sensitively: the ATOM engine, not an atom.
STRONG_CASED = ["ATOM"]
STRONG_ZH = _terms(
    "投机解码, kv缓存, 专家并行, 张量并行, 推理加速, pd分离, 大模型, 算子优化, 算子开发, 算子调优, "
    "算子性能, 算子融合, 融合算子, 算子库, 预填充阶段, 首字延迟, 首字时延, 首字时间, 首token, "
    "首 token, 加速比, 投机采样, 推理服务, pd 分离, pd上线, pd 上线"
)
WEAK_ZH = (
    "部署 推理 性能 优化 调优 内核 压测 基准 吞吐 延迟 剖析 性能分析 分离 解码 量化 多机 集群 显卡 "
    "算子 预填充"
).split()
#: A Chinese term inside a longer common word is not a hit: 运算子 (an operator
#: in C++), 演算子.
ZH_GUARD = {"算子": r"(?<![运演])算子"}

#: Asking for prior work: `agent-sys-prior-work` engages on these too (its own
#: description lists them), in auto mode only.
PRIOR_WORK_EN = _terms(
    "prior work, previous work, previous result, earlier result, knowledge repo, knowledge base, "
    "handoff, anyone done, anybody done, done this before"
)
PRIOR_WORK_ZH = "有没有人做过 有人做过 之前的结果 以前的结果 之前做过 知识库 前人".split()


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


def trigger_alias_hint(mode: str | None) -> str:
    if mode and ALIASES.get(mode) == "explicit":
        return (
            "The trigger alias selects explicit entry mode. Use "
            f"{PRIVATE_KNOWLEDGE_ENV}=disabled to opt out of private Knowledge."
        )
    return ""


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
    except ValueError:
        data = {}
    # a hand-edited file holding a list or a string is ignored
    data = {**DEFAULTS, **(data if isinstance(data, dict) else {})}
    # and an alias or unknown trigger reads as its mode, or the default
    trigger = ALIASES.get(str(data["trigger"]), data["trigger"])
    data["trigger"] = trigger if trigger in TRIGGERS else DEFAULTS["trigger"]
    return data


def save(**changes: object) -> dict:
    if "trigger" in changes:
        changes["trigger"] = ALIASES.get(str(changes["trigger"]), changes["trigger"])
    data = {**load(), **changes}
    if data["trigger"] not in TRIGGERS:
        raise ValueError(f"trigger must be one of {TRIGGERS} (or {sorted(ALIASES)})")
    path().parent.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(data, indent=2) + "\n")
    return data


#: The WEAK terms that point at LLM serving or kernels. The others (trace, kernel,
#: decode, deploy, e2e, 部署, 集群, 分离, 解码, ...) are as common in web, devops and
#: debugging work, so two of those alone are "make my web page faster".
SIGNAL = frozenset("mla agentic mtp eagle glm itl rdma quantization fp8 fp4 量化 显卡 算子".split())
#: BROAD terms point at the domain only next to a WEAK term that is not GENERIC:
#: "prefill throughput", "llm inference" engage; "prefill the form and optimize
#: the page", "optimize this GPU shader", "deploy an LLM chatbot" stay quiet.
BROAD = frozenset("llm gpu prefill disaggregation 预填充".split())
GENERIC = frozenset(
    "optimize optimise speedup deploy deployment e2e end-to-end 优化 调优 性能 部署".split()
)
#: Only the head of a huge pasted prompt is examined (the hook has a time budget).
SCAN_CHARS = 20000


def matches(prompt: str) -> list[str]:
    """Domain terms in `prompt`, or [] when it is not in the domain.

    One STRONG term is enough; otherwise two WEAK terms, at least one of them
    a SIGNAL term (or a BROAD one next to a non-GENERIC one). Model and hardware
    names may carry a version (`qwen3.6`, `glm5.2`, `mi300x`)."""
    head = prompt[:SCAN_CHARS]
    low = head.lower()
    strong = (
        _en(STRONG_EN, low)
        + [k for k in STRONG_CASED if re.search(rf"(?<![A-Za-z0-9]){k}(?![A-Za-z])", head)]
        + _zh(STRONG_ZH, low)
    )
    weak = [w for w in _en(WEAK_EN, low) + _zh(WEAK_ZH, low) if not any(w in x for x in strong)]
    if strong or (len(weak) >= 2 and any(_signals(w, weak) for w in weak)):
        return strong + weak
    return []


def _signals(w: str, weak: list[str]) -> bool:
    return w in SIGNAL or (w in BROAD and any(o != w and o not in GENERIC for o in weak))


def _en(words: list[str], low: str) -> list[str]:
    return [k for k in words if re.search(rf"(?<![a-z0-9]){re.escape(k)}(?![a-z])", low)]


def _zh(words: list[str], low: str) -> list[str]:
    hits = [k for k in words if re.search(ZH_GUARD.get(k) or re.escape(k), low)]
    return [k for k in hits if not any(k != o and k in o for o in hits)]  # 性能 inside 性能分析


def asks_prior_work(prompt: str) -> bool:
    """The prompt asks what the team already has (a handoff, the knowledge repo, ...)."""
    low = prompt[:SCAN_CHARS].lower()
    return bool(_en(PRIOR_WORK_EN, low) or _zh(PRIOR_WORK_ZH, low))


#: A slash command of one of these skills names agent_sys too, bare or with its
#: plugin's prefix (`/agent-sys-entry:infera-agent-sys`).
SLASH = re.compile(r"(?:^|\s)/(?:[a-z0-9-]+:)?(?:infera-agent-sys|agent-sys-[a-z-]+)\b")


def named(prompt: str) -> bool:
    head = prompt[:SCAN_CHARS]
    return bool(EXPLICIT.search(head) or SLASH.search(head))


def engaged(prompt: str, data: dict | None = None, prior_work: bool = False) -> bool:
    """The entry skill engages: agent_sys is named, or (auto mode) the prompt is in
    the domain. With `prior_work` (the gate of `agent-sys-prior-work`), auto mode
    also engages on a request for prior work, which is that skill's own trigger."""
    data = data or load()
    if named(prompt):
        return True
    if data["trigger"] != "auto":
        return False
    return bool(matches(prompt)) or (prior_work and asks_prior_work(prompt))


# -- the entry skills, one plugin per mode ------------------------------------- #

#: The Claude Code marketplace of this checkout (`agent_sys/.claude-plugin/marketplace.json`).
MARKETPLACE = "agent-sys"
#: The plugin holding the entry skills in each mode; exactly one of them is enabled.
ENTRY_PLUGIN = {"auto": "agent-sys-entry", "explicit": "agent-sys-entry-explicit"}
#: Where the explicit-mode copies of the gated skills live, under tools/skill/.
EXPLICIT_DIR = Path("modes") / "explicit"
_ROOT_EXPR = '$(realpath "${CLAUDE_SKILL_DIR}/..")'


def explicit_text(skill_root: Path, name: str) -> str:
    """The explicit-mode copy of gated skill `name`.

    The repo's SKILL.md carries both descriptions: `description` (auto) and
    `metadata.explicit_description`. The copy takes the explicit one, and finds
    tools/skill three levels up, because it lives in `modes/explicit/<name>/`."""
    text = (Path(skill_root) / name / "SKILL.md").read_text()
    _, front, body = text.split("---", 2)
    lines = front.strip("\n").splitlines()
    explicit = next((ln for ln in lines if ln.strip().startswith("explicit_description:")), None)
    if explicit is None:
        raise ValueError(f"{name}/SKILL.md has no metadata.explicit_description")
    desc = "description:" + explicit.split(":", 1)[1]
    lines = [desc if ln.startswith("description:") else ln for ln in lines]
    body = body.replace(_ROOT_EXPR, '$(realpath "${CLAUDE_SKILL_DIR}/../../..")')
    header = (
        f"<!-- generated by astk render from {name}/SKILL.md (explicit mode); edit that file -->"
    )
    return "---\n" + "\n".join(lines) + f"\n---\n{header}{body}"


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


def places(rows: list, cwd: Path) -> list[tuple[Path, dict[str, dict[str, dict]]]]:
    """Where a mode switch acts: (directory to run claude in, the rows as they apply
    there). First `cwd` (user, local and project scope); then every other repository
    with a local-scope install, local scope only. Another repository's project scope is
    a tracked file shared with its team, so it is never changed from here."""
    out = [(cwd, plugin_rows(rows, cwd))]
    seen = {local_settings(cwd)}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or row.get("scope") != "local" or not row.get("projectPath"):
            continue
        where = Path(str(row["projectPath"]))
        if not where.is_dir():
            continue
        key = local_settings(where)
        if key is None or key in seen:
            continue
        seen.add(key)
        there = plugin_rows(rows, where).get("local", {})
        if there:
            out.append((where, {"local": there}))
    return out


def entry_steps(
    by_scope: dict[str, dict[str, dict]], trigger: str, scope: str | None = None
) -> list[tuple[str, str, str]]:
    """(verb, plugin, scope) steps that leave only the entry plugin of `trigger` enabled,
    in each scope holding an entry plugin and in `scope`. In each scope the mode's plugin
    comes first: the other one is disabled only after it (see apply_entry)."""
    want = ENTRY_PLUGIN[trigger]
    ids = {f"{p}@{MARKETPLACE}" for p in ENTRY_PLUGIN.values()}
    scopes = {sc for sc, rows in by_scope.items() if ids & rows.keys()} | (
        {scope} if scope else set()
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
    """(where, verb, plugin, scope) for every place of `places`; `scope` gains the entry
    plugin at `cwd` even when none is installed yet."""
    plan = []
    for n, (where, by_scope) in enumerate(places(rows, cwd)):
        for verb, plugin, sc in entry_steps(by_scope, trigger, scope if n == 0 else None):
            plan.append((where, verb, plugin, sc))
    return plan


def apply_entry(plan, run) -> tuple[list[tuple], bool]:
    """Run `plan` with `run(verb, plugin, scope, where) -> CompletedProcess`. Where the
    mode's plugin fails to install or enable, the other one is left enabled, so the
    entry skills keep working in the old mode. Returns ([(step, result or None if
    skipped)], whether every mode plugin is in place)."""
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
    """Enable the entry plugin of `trigger`, and disable the other one, wherever `places`
    finds one (the mode is per user). Returns (what was done, for printing; whether the
    mode's plugin is in place everywhere). Takes effect in the next session (or after
    /reload-plugins). Without a usable claude CLI nothing is done and the fix is named."""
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
