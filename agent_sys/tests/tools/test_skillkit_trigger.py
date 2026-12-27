"""When the entry skills engage: the trigger mode, its explicit-mode copies, the hint hook."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

AGENT_SYS = Path(__file__).resolve().parents[2]
SKILL = AGENT_SYS / "tools" / "skill"
ASTK = SKILL / "lib" / "astk.py"
sys.path.insert(0, str(SKILL / "lib"))

from skillkit import settings  # noqa: E402

#: In the domain: the entry skill engages in auto mode.
ENGAGE = """
优化 sglang
tune qwen3.6 on mi300x
PD分离部署
帮我优化 sglang 在 MI300X 上的 decode 吞吐
首字延迟太高怎么办
首token时间太长
TTFT is too high on our vllm server
算子优化有什么思路
融合算子的性能怎么测
prefill/decode 分离怎么配置
预填充阶段太慢了
chunked prefill makes ttft worse
prefill throughput dropped after the upgrade
set up pd disaggregation with mooncake
帮我调一下 GEMM
ATOM 起不来
attention kernel 的 occupancy 很低
profile 一下 agentic workload
deploy an llm with fp8 quantization
llm inference latency is bad
glm decode throughput regression
rdma bandwidth between gpu nodes
mtp 和 eagle 哪个投机效果好
大模型推理服务怎么压测
fp4 gemm kernel on gfx950
写一个 triton kernel
kv cache 命中率低
deepseek 在 mi355x 上的部署
显卡 推理 性能 不行
量化后 解码 变慢
gpu kernel latency regressed
预填充 吞吐 掉了
优化一下 GLM-5.2 在 AgentX 上的 e2e 吞吐
新模型 PD 上线，提升 tok/s/chip
run a Hyperloom Forge campaign
optimize an AKLR schema
resume forge-loop
""".strip().splitlines()
#: Outside it: quiet, including every false positive the review found.
QUIET = """
what is the capital of France
优化一下网站的性能和延迟
优化一下我的网页
make my web page faster
an eagle flew
the atomic counter overflows
把每个单词首字母大写
C++ 运算子重载
Sobel算子边缘检测
表单预填充怎么做
prefill the form fields with the user's saved address
disaggregation of survey data by region
look at this stack trace from the linux kernel
decode this JWT and trace the request
set up e2e tests and deploy the web app
前后端分离项目怎么部署
k8s集群部署一个nginx
base64解码性能怎么样
benchmark this sorting function
my user profile page has high latency
逻辑推理题怎么做
deploy the django app to kubernetes
git checkout dev.yihou.agentsys.skills
表单预填充怎么优化性能
表单预填充之后怎么优化
prefill the form fields and optimize the page
prefill the form fields then deploy the web app
optimize this GPU shader in unity
deploy my GPU-accelerated video encoder with docker
set up an LLM chatbot and deploy it on vercel
""".strip().splitlines()
#: Explicit mode: these name agent_sys (also as the head of a module or skill name) ...
NAMED = """
用 agent_sys 优化 sglang
用agentsys优化
run the agent-sys task
use agent_sys.
ask infera-agent-sys first
/infera-agent-sys
/agent-sys-prior-work
/agent-sys-entry:infera-agent-sys
/agent-sys-entry-explicit:agent-sys-prior-work
/agent-sys-skills:agent-sys-task-runner
请用 agent_sys-task-runner 跑一下
run the agent-sys-task-runner skill on this
how does agent_sys.closure work
""".strip().splitlines()
#: ... these do not (an identifier's tail, a path component, the domain alone).
NOT_NAMED = """
git checkout dev.yihou.agentsys.skills
my-agentsys-thing
look at /x/agent_sys/foo.py
优化 sglang
optimize an AKLR schema
resume Hyperloom forge-loop
""".strip().splitlines()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    env = {
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "INFERA_AGENT_SYS_SETTINGS": str(tmp_path / "s.json"),
        "INFERA_AGENT_SYS_CONFIG": str(tmp_path / "none.json"),
        "AGENT_SYS_HOME": str(tmp_path / "prefix"),  # no agent_sys venv for astk to switch to
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return {**os.environ, **env}


def _run(cmd: list, env: dict, stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(cmd, input=stdin, env=env, capture_output=True, text=True)


def _mode(env: dict, prompt: str, *flags: str, python: tuple = (sys.executable,)) -> int:
    return _run([*python, str(ASTK), "mode", *flags, "--prompt-file", "-"], env, prompt).returncode


@pytest.mark.parametrize("prompt", ENGAGE)
def test_engages_in_domain(prompt, isolated):
    assert settings.matches(prompt) and settings.engaged(prompt)


@pytest.mark.parametrize("prompt", QUIET)
def test_quiet_outside_domain(prompt, isolated):
    assert settings.matches(prompt) == [] and not settings.engaged(prompt)


@pytest.mark.parametrize(
    "prompt,named", [(p, True) for p in NAMED] + [(p, False) for p in NOT_NAMED]
)
def test_explicit_mode_needs_agent_sys_named(isolated, prompt, named):
    settings.save(trigger="off")  # alias of explicit
    assert settings.load()["trigger"] == "explicit" and settings.engaged(prompt) == named


def test_prior_work_gate(isolated):
    for prompt in (
        "is there a task or handoff for this",
        "知识库里有没有这个 handoff",
        "prior work?",
    ):
        assert settings.engaged(prompt, prior_work=True), prompt
    assert _mode(isolated, "有没有人做过这个? 之前的结果呢", "--prior-work") == 0
    assert _mode(isolated, "有没有人做过这个? 之前的结果呢") == 1  # the entry gate does not widen
    assert _mode(isolated, "what is the capital of France", "--prior-work") == 1
    settings.save(trigger="explicit")  # explicit mode still needs agent_sys named
    assert _mode(isolated, "is there a task or handoff for this", "--prior-work") == 1
    assert _mode(isolated, "agent_sys 知识库里有没有这个 handoff", "--prior-work") == 0


def test_mode_runs_on_the_standard_library_and_crashes_are_not_step_aside(isolated, tmp_path):
    bare = (sys.executable, "-S")  # no site-packages: no pydantic, yaml, ...
    assert _run([*bare, "-c", "import pydantic"], isolated).returncode != 0
    assert _mode(isolated, "用 agent_sys 优化 sglang", python=bare) == 0
    assert _mode(isolated, "what is the capital of France", python=bare) == 1
    other = _run([*bare, str(ASTK), "remote", "status"], isolated)
    assert other.returncode == 4 and "dependencies" in other.stderr
    (tmp_path / "s.json").write_text("[1, 2]")  # ignored, not a crash
    assert _mode(isolated, "优化 sglang") == 0
    crash = _run(
        [sys.executable, str(ASTK), "mode", "--prompt-file", str(tmp_path / "x")], isolated
    )
    assert crash.returncode == 2 and crash.stderr.startswith("astk: ")


def _description(p: Path) -> str:
    return next(ln for ln in p.read_text().splitlines() if ln.startswith("description:"))


def test_explicit_copies_are_current():
    """The plugin agent-sys-entry-explicit loads committed copies; `astk render` writes them."""
    assert settings.explicit_stale(SKILL) == [], (
        "run: python3 agent_sys/tools/skill/lib/astk.py render"
    )
    for name in settings.GATED:
        copy = SKILL / settings.EXPLICIT_DIR / name / "SKILL.md"
        text = copy.read_text()
        assert "ONLY" in _description(copy) and "ONLY" not in _description(
            SKILL / name / "SKILL.md"
        )
        assert (
            '$(realpath "${CLAUDE_SKILL_DIR}/../../..")' in text
        )  # tools/skill, from modes/explicit/<name>
        assert '$(realpath "${CLAUDE_SKILL_DIR}/..")' not in text


def test_hint_hook(isolated):
    def hook(prompt: str, **env: str) -> str:
        script = SKILL / "hooks" / "prompt_hint.py"
        stdin = json.dumps({"prompt": prompt})
        return _run([sys.executable, str(script)], {**isolated, **env}, stdin).stdout

    out = json.loads(hook("帮我优化 sglang 在 MI300X 上的 decode 吞吐"))["hookSpecificOutput"]
    assert out["hookEventName"] == "UserPromptSubmit"
    assert "infera-agent-sys" in out["additionalContext"]
    assert hook("优化一下我的网页") == ""
    # as the plugin's hook (the marketplace's command) it runs only with the option hint_hook on
    mkt = json.loads((AGENT_SYS / ".claude-plugin" / "marketplace.json").read_text())
    skills = next(p for p in mkt["plugins"] if p["name"] == "agent-sys-skills")
    command = skills["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]

    def plugin_hook(prompt: str, **env: str) -> str:
        env = {**isolated, "CLAUDE_PLUGIN_ROOT": str(SKILL), **env}
        return _run(["sh", "-c", command], env, json.dumps({"prompt": prompt})).stdout

    assert plugin_hook("帮我优化 sglang") == ""
    assert plugin_hook("帮我优化 sglang", CLAUDE_PLUGIN_OPTION_HINT_HOOK="false") == ""
    assert plugin_hook("帮我优化 sglang", CLAUDE_PLUGIN_OPTION_HINT_HOOK="true") != ""
    settings.save(trigger="explicit")
    assert hook("帮我优化 sglang") == "" and hook("用 agent_sys 优化 sglang") != ""


def test_settings_read_an_alias_or_unknown_trigger_safely(isolated):
    for raw, mode in (("off", "explicit"), ("on", "auto"), ("maybe", "auto"), (3, "auto")):
        settings.path().write_text(json.dumps({"trigger": raw}))
        assert settings.load()["trigger"] == mode


def test_explicit_copy_needs_the_explicit_description(tmp_path):
    for name in settings.GATED:
        (tmp_path / name).mkdir()
        (tmp_path / name / "SKILL.md").write_text("---\nname: x\ndescription: d\n---\nbody\n")
    stale = settings.explicit_stale(tmp_path)  # reported, not raised
    assert len(stale) == len(settings.GATED) and "explicit_description" in stale[0]


def test_entry_steps_follow_the_mode_in_every_scope():
    rows = {
        "user": {"agent-sys-entry@agent-sys": {"enabled": True}},
        "local": {"agent-sys-entry-explicit@agent-sys": {"enabled": False}},
    }
    assert settings.entry_steps(rows, "explicit") == [  # in each scope the new one first
        ("enable", "agent-sys-entry-explicit", "local"),
        ("install", "agent-sys-entry-explicit", "user"),
        ("disable", "agent-sys-entry", "user"),
    ]
    assert settings.entry_steps({}, "auto") == []
    assert settings.entry_steps({}, "auto", "local") == [("install", "agent-sys-entry", "local")]


def _git_repo(path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def test_other_repositories_installs_are_not_this_ones(tmp_path):
    """Claude Code lists every repository's local and project installs; only this one's count,
    and a mode switch reaches other repositories' local installs but not their project files."""
    a, b = _git_repo(tmp_path / "a"), _git_repo(tmp_path / "b")
    (a / ".claude").mkdir()
    entry = "agent-sys-entry@agent-sys"
    (a / ".claude" / "settings.json").write_text(json.dumps({"enabledPlugins": {entry: True}}))
    (a / ".claude" / "settings.local.json").write_text(
        json.dumps({"enabledPlugins": {entry: True}})
    )
    rows = [
        {"id": entry, "scope": "project", "enabled": False, "projectPath": str(a)},
        {"id": entry, "scope": "local", "enabled": False, "projectPath": str(a)},
    ]
    assert settings.plugin_rows(rows, b) == {}
    here = settings.plugin_rows(rows, a)
    assert here["project"][entry]["enabled"] and here["local"][entry]["enabled"]
    plan = settings.entry_plan(rows, "explicit", b)
    assert plan == [
        (a, "install", "agent-sys-entry-explicit", "local"),
        (a, "disable", "agent-sys-entry", "local"),
    ]


def test_apply_entry_keeps_the_old_plugin_when_the_new_one_fails(tmp_path):
    plan = [
        (tmp_path, "install", "agent-sys-entry-explicit", "user"),
        (tmp_path, "disable", "agent-sys-entry", "user"),
    ]
    calls = []

    def run(verb, plugin, scope, where):
        calls.append(verb)
        return subprocess.CompletedProcess([], 1 if verb == "install" else 0, "", "no")

    done, ok = settings.apply_entry(plan, run)
    assert not ok and calls == ["install"] and done[1][1] is None


def test_mode_switches_the_entry_plugin(isolated, tmp_path):
    """`astk mode explicit` enables agent-sys-entry-explicit and disables agent-sys-entry."""
    bin_dir, log = tmp_path / "bin", tmp_path / "claude.log"
    bin_dir.mkdir()
    rows = [{"id": "agent-sys-entry@agent-sys", "scope": "user", "enabled": True}]
    (bin_dir / "claude").write_text(
        f'#!/bin/sh\necho "$*" >> {log}\n[ "$2" = list ] && echo \'{json.dumps(rows)}\'\nexit 0\n'
    )
    (bin_dir / "claude").chmod(0o755)
    env = {**isolated, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    out = _run([sys.executable, str(ASTK), "mode", "explicit"], env).stdout
    assert "disable agent-sys-entry (user scope): ok" in out
    assert "install agent-sys-entry-explicit (user scope): ok" in out
    calls = log.read_text().splitlines()
    assert "plugin disable agent-sys-entry@agent-sys --scope user" in calls
    assert "plugin install agent-sys-entry-explicit@agent-sys --scope user" in calls
    # the new plugin fails: the old one stays, the mode is not changed, and the exit code says so
    (bin_dir / "claude").write_text(
        f'#!/bin/sh\necho "$*" >> {log}\n[ "$2" = list ] && echo \'{json.dumps(rows)}\' && exit 0\n'
        '[ "$2" = install ] && exit 1\nexit 0\n'
    )
    settings.save(trigger="auto")
    log.write_text("")
    res = _run([sys.executable, str(ASTK), "mode", "explicit"], env)
    assert res.returncode == 1 and "mode not changed" in res.stdout
    assert not [c for c in log.read_text().splitlines() if " disable " in f" {c} "]
    assert settings.load()["trigger"] == "auto"
    # no claude CLI: the mode is saved and the fix is named
    out = _run([sys.executable, str(ASTK), "mode", "auto"], {**isolated, "PATH": "/nonexistent"})
    assert "install.sh --mode auto" in out.stdout and settings.load()["trigger"] == "auto"
    mode = _run(
        [sys.executable, str(ASTK), "mode", "disabled"],
        {**isolated, "PATH": "/nonexistent", settings.PRIVATE_KNOWLEDGE_ENV: "enabled"},
    )
    assert mode.returncode == 0 and settings.load()["trigger"] == "explicit"
    assert "private_knowledge: enabled" in mode.stdout
    assert f"{settings.PRIVATE_KNOWLEDGE_ENV}=disabled" in mode.stdout
