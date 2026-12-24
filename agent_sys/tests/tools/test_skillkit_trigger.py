"""Only explicit performance requests activate the entry workflow and observability."""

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

#: Former domain triggers must now stay quiet.
DOMAIN = """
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
EXPLICIT = """
请使用 agent_sys 优化性能
使用 agent_sys 帮忙优化一下推理性能
请你用 agent_sys 对这个模型进行性能优化
用 agent_sys 做一下性能调优
用 agent_sys 优化 sglang
用agent_sys优化sglang
能否用agent_sys来帮我提升吞吐？
Could you use agent_sys to optimize throughput?
帮我用agent_sys提升解码吞吐
请用 agent-sys 帮我优化 GLM-5.2 的延迟
使用agent_sys优化性能。
Use agent_sys to optimize performance
please use agent-sys to reduce latency
Use agent_sys to reduce latency without changing accuracy
Use agent_sys to optimize throughput. Can you start with a benchmark?
Use agent_sys to improve model throughput while keeping accuracy constant
Use agent_sys to reduce inference latency by 15% at the same accuracy
Use agent_sys to optimize throughput on vLLM without changing the model
Use agent_sys to optimize this service for throughput
Use agent_sys to speed up inference
Use agent_sys to reduce end to end latency
/agent-sys-entry-explicit:infera-agent-sys reduce end to end latency
请用 agent_sys 优化吞吐，不要改模型，能先跑个基准吗？
Use agent_sys to improve end-to-end latency by 10%
Use agent_sys to optimize inference for throughput
Use agent_sys to optimize throughput, but do not change the model
Use agent_sys to optimize throughput, but don't run the full sweep
用 agent_sys 优化吞吐，每轮跑完确认后再跑下一轮
请用 agent_sys 优化吞吐，不要更换模型
请用 agent_sys 降低首字延迟，保持精度不变
/infera-agent-sys reduce latency without changing accuracy
/agent-sys-entry-explicit:infera-agent-sys 优化吞吐，不要更换模型
Use infera-agent-sys for performance tuning
optimize throughput with agent_sys
/infera-agent-sys optimize latency
/agent-sys-entry:infera-agent-sys 优化性能
/agent-sys-entry-explicit:infera-agent-sys optimize throughput
请用agent_sys帮我把GLM-5.2的吞吐优化到50k tok/s/chip
用agent_sys把GLM-5.2的TPOT降低到20ms以下
agent_sys: optimize throughput of GLM-5.2
""".strip().splitlines()

MENTIONS = """
agent_sys
agent_sys performance optimization
Use agent_sys
请用 agent_sys 搜索知识库
用agent_sys优化
请关闭 agent_sys 和 agent_sys_o11y 的自动触发
修改插件，只有用户要求用 agent_sys 优化性能时才触发
Do not use agent_sys to optimize throughput
Please optimize throughput without agent_sys
Optimize throughput with agent_sys disabled
Optimize throughput with agent_sys off
Use agent_sys to optimize throughput as an example
用 agent_sys 优化性能的功能需要修改
不要用 agent_sys 优化性能
用 agent_sys 优化性能的例子写到文档里
如何用 agent_sys 优化吞吐？
How does agent_sys optimize performance?
git checkout dev.yihou.agentsys.skills
look at /x/agent_sys/foo.py
how does agent_sys.closure work
use agent_sys.o11y to optimize performance
use agent-sys-task-runner to optimize throughput
use agent_sys to deploy sglang
use agent_sys to profile the model
use agent_sys to improve documentation
use agent_sys to improve LLM accuracy
Use agent_sys to improve runtime error messages
Use agent_sys to improve model accuracy while keeping latency constant
Use agent_sys to improve model accuracy without increasing latency
Use agent_sys to improve latency reporting
Use agent_sys to improve reliability under high throughput
Use agent_sys to improve GPU dashboards for latency
Use agent_sys to optimize model throughput monitoring
Use agent_sys to optimize GPU reliability under high throughput
Use agent_sys to optimize inference for cost
Use agent_sys to optimize inference for safety
请用 agent_sys 降低推理成本，吞吐保持不变
请用 agent_sys 优化性能测试的覆盖率
请用 agent_sys 优化性能。先不要启动 agent_sys，等我确认
请用 agent_sys 优化性能，等我确认后再执行
用 agent_sys 优化性能这几个字应该翻译成英文
Use agent_sys to optimize throughput, but do not actually run agent_sys
Use agent_sys to optimize throughput. Do not use agent_sys.
Use agent_sys to optimize throughput. Wait for my confirmation before running anything.
Use agent_sys to optimize throughput, but wait until I confirm
Use agent_sys to optimize throughput. Wait for me to confirm before running anything.
Use agent_sys to optimize throughput; do not start until I say go
Use agent_sys to optimize throughput. Just plan, don't execute.
请用 agent_sys 优化吞吐，先出方案，我确认后再执行
请用 agent_sys 优化吞吐。先给方案，我同意了再动手
请用 agent_sys 优化模型可靠性，保持吞吐不变
Use agent_sys to reduce cost at the same throughput
Use agent_sys to optimize throughput, but do not use agent_sys
Use agent_sys to reduce the number of runtime errors
Use agent_sys to improve the accuracy of throughput estimates
Use agent_sys to optimize model quality, keeping throughput constant
请用 agent_sys 提高模型准确率，同时保持延迟不变
用 agent_sys 优化吞吐统计的准确性
/infera-agent-sys improve runtime error messages
Use agent_sys to optimize throughput?
Optimize accuracy with agent_sys while keeping latency constant
use agent_sys to optimize GPU code readability
use agent_sys to reduce GPU count
使用 agent_sys 提高模型准确率
用 agent_sys 把模型准确率提高到 90%
用agent_sys把这个函数的注释写好
agent_sys: explain the o11y design
请用 agent_sys 优化模型精度
/infera-agent-sys
/agent-sys-entry:infera-agent-sys
/agent-sys-entry-explicit:agent-sys-prior-work
/agent-sys-skills:agent-sys-task-runner
/agent-sys-prior-work
/agent-sys-o11y-writer
[agent_sys automated] use agent_sys to optimize throughput
""".strip().splitlines()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    env = {
        "AGENT_SYS_DISABLED": "0",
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


@pytest.mark.parametrize("prompt", DOMAIN + QUIET + MENTIONS)
def test_no_keyword_or_mention_can_activate(prompt, isolated):
    assert not settings.engaged(prompt)
    assert not settings.engaged(prompt, {"trigger": "auto"}, prior_work=True)


@pytest.mark.parametrize("prompt", EXPLICIT)
def test_direct_performance_request(prompt, isolated, monkeypatch):
    assert settings.engaged(prompt)
    monkeypatch.setenv("AGENT_SYS_DISABLED", "true")
    assert not settings.engaged(prompt, prior_work=True)


def test_prior_work_gate(isolated):
    assert _mode(isolated, "有没有人做过这个? 之前的结果呢", "--prior-work") == 1
    assert _mode(isolated, "agent_sys 知识库里有没有这个 handoff", "--prior-work") == 1
    assert _mode(isolated, "请使用 agent_sys 优化性能", "--prior-work") == 0
    off = {**isolated, "AGENT_SYS_DISABLED": "1"}
    assert _mode(off, "请使用 agent_sys 优化性能") == 1
    assert _mode(off, "Use agent_sys to optimize throughput", "--prior-work") == 1
    denied = _run([sys.executable, str(ASTK), "remote", "search", "sglang"], off)
    assert denied.returncode == 1 and "AGENT_SYS_DISABLED" in denied.stderr


def test_later_lines_can_veto_but_cannot_grant_access(isolated):
    assert not settings.engaged("请用 agent_sys 优化性能\n先不要启动，等我确认")
    assert not settings.engaged("Use agent_sys to optimize throughput.\nDon't run it yet.")
    assert not settings.engaged("Translate the following\nUse agent_sys to optimize throughput")


def test_original_launch_veto_survives_project_override(isolated, tmp_path):
    # A Claude process started with the veto sees an effective value of 0 after
    # applying settings.json. Its child hook must still honor the original 1.
    script = """
import json, os, subprocess, sys
env = dict(os.environ, CLAUDE_PID=str(os.getpid()), AGENT_SYS_DISABLED="0")
event = {"session_id":"overridden","prompt":"/infera-agent-sys optimize throughput"}
subprocess.run([sys.executable, sys.argv[1]], input=json.dumps(event), text=True, env=env, check=True)
"""
    result = _run(
        [sys.executable, "-c", script, str(SKILL / "hooks/activate.py")],
        {**isolated, "AGENT_SYS_DISABLED": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["decision"] == "block"
    assert not (tmp_path / "prefix/state/activation/overridden.json").exists()


def test_claude_pid_of_another_process_is_not_a_launch_veto(isolated):
    # A process that outlived its Claude keeps CLAUDE_PID. Only a live ancestor carries a launch veto.
    gone = _run([sys.executable, "-c", "import os; print(os.getpid())"], isolated).stdout.strip()
    with subprocess.Popen(["sleep", "60"], env={**isolated, "AGENT_SYS_DISABLED": "1"}) as other:
        try:
            for pid in (gone, str(other.pid)):
                prompt = "Use agent_sys to optimize throughput"
                assert _mode({**isolated, "CLAUDE_PID": pid}, prompt) == 0, pid
        finally:
            other.kill()


def test_project_and_local_veto_are_independent(isolated, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    directory = tmp_path / ".claude"
    directory.mkdir()
    (directory / "settings.json").write_text('{"env":{"AGENT_SYS_DISABLED":"1"}}')
    (directory / "settings.local.json").write_text('{"env":{"AGENT_SYS_DISABLED":"0"}}')
    assert not settings.engaged("Use agent_sys to reduce latency")


def test_mode_runs_on_the_standard_library_and_crashes_are_not_step_aside(isolated, tmp_path):
    bare = (sys.executable, "-S")  # no site-packages: no pydantic, yaml, ...
    assert _run([*bare, "-c", "import pydantic"], isolated).returncode != 0
    assert _mode(isolated, "用 agent_sys 优化 sglang", python=bare) == 0
    assert _mode(isolated, "what is the capital of France", python=bare) == 1
    other = _run([*bare, str(ASTK), "remote", "status"], isolated)
    assert other.returncode == 4 and "dependencies" in other.stderr
    (tmp_path / "s.json").write_text("[1, 2]")  # ignored, not a crash
    assert _mode(isolated, "优化 sglang") == 1
    crash = _run(
        [sys.executable, str(ASTK), "mode", "--prompt-file", str(tmp_path / "x")], isolated
    )
    assert crash.returncode == 2 and crash.stderr.startswith("astk: ")


def test_explicit_copies_are_current():
    assert settings.explicit_stale(SKILL) == []
    for name in settings.GATED:
        text = (SKILL / settings.EXPLICIT_DIR / name / "SKILL.md").read_text()
        assert '$(realpath "${CLAUDE_SKILL_DIR}/../../..")' in text
        assert '$(realpath "${CLAUDE_SKILL_DIR}/..")' not in text


def test_every_shipped_skill_is_manual_only():
    import yaml

    files = [
        *SKILL.glob("*/SKILL.md"),
        *SKILL.glob("modes/explicit/*/SKILL.md"),
        *AGENT_SYS.glob("kernel_registry/skills/*/SKILL.md"),
    ]
    assert len(files) >= 11
    for file in files:
        front = yaml.safe_load(file.read_text().split("---", 2)[1])
        assert front["disable-model-invocation"] is True, file
        if front["name"] != "infera-agent-sys":
            assert front["user-invocable"] is False, file


@pytest.mark.parametrize("plugin", settings.ENTRY_PLUGINS)
def test_entry_hook_uses_only_the_users_explicit_request(isolated, plugin):
    mkt = json.loads((AGENT_SYS / ".claude-plugin" / "marketplace.json").read_text())
    entry = next(p for p in mkt["plugins"] if p["name"] == plugin)
    command = entry["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert "hint_hook" not in json.dumps(mkt)

    def hook(prompt, **extra):
        env = {
            **isolated,
            "CLAUDE_PLUGIN_ROOT": str(SKILL),
            "CLAUDE_PID": str(os.getpid()),
            "CLAUDE_PLUGIN_OPTION_HINT_HOOK": "true",
            "AGENT_SYS_O11Y": "true",
            **extra,
        }
        return _run(
            ["sh", "-c", command], env, json.dumps({"prompt": prompt, "session_id": "s-test"})
        ).stdout

    grant = Path(isolated["AGENT_SYS_HOME"]) / "state/activation/s-test.json"
    assert not hook("帮我优化 sglang")
    assert not hook("Use agent_sys to improve runtime error messages")
    assert not hook("Use agent_sys to improve model accuracy while keeping latency constant")
    assert not hook("修改 agent_sys 插件，使其只在使用 agent_sys 优化性能时生效")
    assert not hook("请用 agent_sys 优化性能", AGENT_SYS_DISABLED="yes")
    slash = "/agent-sys-entry-explicit:infera-agent-sys optimize throughput"
    assert json.loads(hook(slash, AGENT_SYS_DISABLED="1"))["decision"] == "block"
    assert json.loads(hook("/infera-agent-sys"))["decision"] == "block"
    assert hook("用 agent_sys 优化性能", AGENT_SYS_O11Y="off")
    assert not grant.exists()
    for prompt in (
        "用 agent_sys 优化性能",
        slash,
        slash + " without changing accuracy",
        "/agent-sys-entry-explicit:infera-agent-sys reduce end to end latency",
    ):
        out = json.loads(hook(prompt))["hookSpecificOutput"]
        assert out["hookEventName"] == "UserPromptSubmit"
        assert "infera-agent-sys/SKILL.md" in out["additionalContext"]
        doc = json.loads(grant.read_text())
        assert doc["session_id"] == "s-test" and doc["proc"].startswith(f"{os.getpid()}:")
        assert set(doc) == {"v", "proc", "session_id"}
        assert grant.stat().st_mode & 0o777 == 0o600
    old = _run(
        [sys.executable, str(SKILL / "hooks/prompt_hint.py")],
        isolated,
        json.dumps({"prompt": "用 agent_sys 优化性能"}),
    )
    assert old.returncode == 0 and not old.stdout


def test_legacy_or_malformed_settings_never_restore_auto(isolated):
    for raw in ("auto", "off", "on", "maybe", 3):
        settings.path().write_text(json.dumps({"trigger": raw, "ask_remote": False}))
        assert settings.load() == {"trigger": "explicit", "ask_remote": False}
        assert not settings.engaged("优化 sglang")
    with pytest.raises(ValueError):
        settings.save(trigger="auto")
    assert _run([sys.executable, str(ASTK), "mode", "auto"], isolated).returncode == 2


def test_entry_steps_follow_the_mode_in_every_scope():
    rows = {
        "user": {"agent-sys-entry@agent-sys": {"enabled": True}},
        "local": {"agent-sys-entry-explicit@agent-sys": {"enabled": False}},
    }
    assert settings.entry_steps(rows, "explicit") == [  # in each scope the new one first
        ("install", "agent-sys-entry-explicit", "user"),
        ("disable", "agent-sys-entry", "user"),
    ]
    assert settings.entry_steps(rows, "explicit", "local") == [
        ("enable", "agent-sys-entry-explicit", "local")
    ]
    assert settings.entry_steps({}, "explicit") == []
    assert settings.entry_steps({}, "explicit", "local") == [
        ("install", "agent-sys-entry-explicit", "local")
    ]


def _git_repo(path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def test_other_repositories_installs_are_not_this_ones(tmp_path):
    """A migration leaves other repositories' local and tracked settings alone."""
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
    assert settings.entry_plan(rows, "explicit", b) == []
    assert settings.entry_plan(rows, "explicit", a, "local") == [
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
    settings.path().write_text('{"trigger":"auto"}')
    log.write_text("")
    res = _run([sys.executable, str(ASTK), "mode", "explicit"], env)
    assert res.returncode == 1 and "mode not changed" in res.stdout
    assert not [c for c in log.read_text().splitlines() if " disable " in f" {c} "]
    assert settings.load()["trigger"] == "explicit"
    # no claude CLI: the mode is saved and the fix is named
    out = _run(
        [sys.executable, str(ASTK), "mode", "explicit"],
        {**isolated, "PATH": "/nonexistent", settings.PRIVATE_KNOWLEDGE_ENV: "enabled"},
    )
    assert "install.sh --mode explicit" in out.stdout and settings.load()["trigger"] == "explicit"
    assert "private_knowledge: enabled" in out.stdout
