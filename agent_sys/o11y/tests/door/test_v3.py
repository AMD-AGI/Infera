"""Design v3 behaviour of the door: writer role, file modes, registration, config, ppid identity, selective
tool listing."""

import json
import os
import stat
import subprocess

import anyio
import pytest
from door_paths import PY, authorize
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from o11y_door import api
from o11y_protocol import fleet, schemas, store


@pytest.mark.parametrize(
    "flag,listed,expect",
    [
        ("true", None, "main"),
        ("child", None, "child"),
        (None, None, "other"),
        ("off", None, "other"),
        (None, "child", "child"),
        ("true", "child", "child"),
        (None, "other", "other"),
    ],
)
def test_writer_role(root, monkeypatch, flag, listed, expect):
    if flag is None:
        monkeypatch.delenv("AGENT_SYS_O11Y", raising=False)
    else:
        monkeypatch.setenv("AGENT_SYS_O11Y", flag)
    if listed:
        store.write_json(
            root / store.SESSIONS,
            {
                "v": 1,
                "generated_at": store.now(),
                "sessions": [
                    {
                        "session_id": "sess-x",
                        "pid": 1,
                        "alive": True,
                        "role": listed,
                        "status": "idle",
                    }
                ],
            },
        )
    assert api.Context(root=root, session_id="sess-x").role == expect


def test_public_identity_and_alias():
    rec = {"kind": "run_end", "run_id": "r1"}
    assert api.identity(rec) == ("run_end", "r1")
    assert api.identity({"kind": "nope"}) is None


def test_file_and_dir_modes(ctx, root):
    assert api.ledger_append(ctx, {"kind": "plan", "next": [{"theme": "x"}]})["ok"]
    store.write_json(root / "facts" / "general.json", {"v": 1})
    for d in (root, root / "ledger", root / "facts"):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700, d
    for f in (root / store.LEDGER, root / "facts" / "general.json"):
        assert stat.S_IMODE(f.stat().st_mode) == 0o600, f


def test_event_dedup_key_filled_and_required(ctx, root):
    assert api.event_report(ctx, "INFO", "o11y.compaction.done", "compacted")["ok"]
    ev = json.loads((root / store.EVENTS).read_text())
    assert ev["attributes"]["o11y.dedup_key"].startswith("auto:")
    ev["attributes"].pop("o11y.dedup_key")
    assert any("o11y.dedup_key" in p for p in schemas.problems("event.v1", ev))


def test_register_not_in_fleet_and_adopted_child(ctx, root):
    d = api.session_register(
        ctx, "not_in_fleet", purpose="someone else's notebook", session_id="s-stray"
    )
    assert d["ok"] and "env" not in d
    c = api.session_register(ctx, "child", name="hand-started", purpose="KF", session_id="s-run")
    assert c["ok"] and "env" not in c  # already running: nothing to launch
    recs = [r for _, r, _ in store.read_jsonl(root / store.LAUNCHES)]
    assert [(r["decision"], r.get("session_id")) for r in recs] == [
        ("not_in_fleet", "s-stray"),
        ("child", "s-run"),
    ]


def test_config_v3_keys(root):
    cfg, probs, _ = api.load_config(root, "analysis")
    assert not probs
    assert cfg["sources"] == {
        "machine_pool_dir": None,
        "e2e_flow_globs": [],
        "campaign_roots": [],
        "otel_dir": None,
    }
    tcfg, _, _ = api.load_config(root, "trigger")
    assert set(tcfg) == {
        "v",
        "task_book",
        "rotate_mb",
        "kick",
        "packup",
        "update",
        "refresh",
        "log",
    }
    assert tcfg["rotate_mb"] == 100
    dcfg, _, _ = api.load_config(root, "display")
    assert set(dcfg) == {"v", "mode", "poll_ms", "recent_runs_n", "log_lines"}


def test_ppid_is_the_launcher(tmp_path):
    """bin/py execs python, so the door's ppid is the process that started it — the claude pid whose
    sessions/<pid>.json names the session (review E10)."""
    out = subprocess.run(
        [str(PY), "-c", "import os; print(os.getppid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(out.stdout) == os.getpid()
    from o11y_door import claude_sessions

    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / f"{os.getpid()}.json").write_text(
        json.dumps({"pid": os.getpid(), "sessionId": "s-me"})
    )
    assert claude_sessions.session_of_pid(os.getpid(), tmp_path) == "s-me"
    (tmp_path / "sessions" / f"{os.getpid()}.json").write_text("")  # observed: empty records exist
    assert claude_sessions.session_of_pid(os.getpid(), tmp_path) is None


@pytest.mark.parametrize("adopted", [False, True], ids=["main-activated", "adopted-child"])
def test_selective_listing_and_list_changed(tmp_path, adopted):
    """Not a member: no tools, calls refused. When the registry lists the parent session as the active main,
    or as an alive child the main adopted (the trigger's child pin, no launch variables), the server publishes
    the change and lists the four tools (spec §10.4, review A3; PR #252 review 4)."""
    fleet_root = tmp_path / "fleet"
    cfg = tmp_path / "cfg"
    (cfg / "sessions").mkdir(parents=True)
    # the server's ppid is this test process (bin/py execs python): make it a Claude session record
    (cfg / "sessions" / f"{os.getpid()}.json").write_text(
        json.dumps({"pid": os.getpid(), "sessionId": "sess-act"})
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGENT_SYS_O11Y")}
    if not adopted:  # an adopted child has no launch variables: its fleet root comes from its pin
        env["AGENT_SYS_O11Y_FLEET_DIR"] = str(fleet_root)
    env.update(
        CLAUDE_CONFIG_DIR=str(cfg),
        AGENT_SYS_O11Y_MEMBERSHIP_POLL_S="0.3",
        AGENT_SYS_HOME=str(tmp_path / "prefix"),
    )
    seen = []

    async def handler(msg):
        seen.append(type(getattr(msg, "root", msg)).__name__)

    async def go():
        params = StdioServerParameters(
            command=str(PY),
            args=["-m", "o11y_door.serve"],
            env={**env, "CLAUDE_CODE_ENTRYPOINT": "cli"},
        )  # plugin.json's entry; an interactive session keeps the full server
        async with (
            stdio_client(params) as (r, w),
            ClientSession(r, w, message_handler=handler) as s,
        ):
            await s.initialize()
            before = [t.name for t in (await s.list_tools()).tools]
            refused = await s.call_tool("fleet_status", {})
            row = {"session_id": "sess-act", "pid": os.getpid(), "alive": True, "status": "busy"}
            if (
                adopted
            ):  # what the trigger writes after a "child" answer: a child pin and a child row
                row.update(role="child", active=False, parent_session_id="main")
                store.write_json(
                    fleet.pin_path("sess-act", {"AGENT_SYS_HOME": str(tmp_path / "prefix")}),
                    {
                        "v": 1,
                        "session_id": "sess-act",
                        "fleet_dir": str(fleet_root),
                        "role": "child",
                        "pinned_at": store.now(),
                    },
                )
            else:
                row.update(role="main", active=True)
            rows = [row]
            if adopted:
                rows.append(
                    {
                        "session_id": "main",
                        "pid": os.getppid(),
                        "alive": True,
                        "role": "main",
                        "active": True,
                        "status": "busy",
                    }
                )
                store.write_json(cfg / "sessions" / f"{os.getppid()}.json", {"sessionId": "main"})
            store.write_json(
                fleet_root / store.SESSIONS,
                {"v": 1, "generated_at": store.now(), "sessions": rows},
            )
            assert not (await s.list_tools()).tools  # the registry alone cannot activate
            if adopted:
                authorize(tmp_path / "prefix", "main", os.getppid())
            else:
                authorize(tmp_path / "prefix", "sess-act", os.getpid())
            with anyio.fail_after(10):
                while not any("ToolListChanged" in n for n in seen):
                    await anyio.sleep(0.1)
            after = sorted(t.name for t in (await s.list_tools()).tools)
            return before, refused, after

    before, refused, after = anyio.run(go)
    assert before == []
    assert refused.is_error and "not part of" in refused.content[0].text
    assert after == ["fleet_status", "ledger_append", "ledger_query", "session_register"]


def test_writer_role_from_pin(tmp_path, monkeypatch):
    """No registry row and no activation variable: the pin's explicit role decides (a child's pin)."""
    from o11y_protocol import fleet, store

    monkeypatch.setenv("AGENT_SYS_HOME", str(tmp_path / "prefix"))
    monkeypatch.delenv("AGENT_SYS_O11Y", raising=False)
    root = tmp_path / "fleet"
    pin = fleet.pin_path("s-kid")
    pin.parent.mkdir(parents=True)
    store.write_json(
        pin,
        {
            "v": 1,
            "session_id": "s-kid",
            "fleet_dir": str(root),
            "role": "child",
            "pinned_at": store.now(),
        },
    )
    assert api.Context(session_id="s-kid").role == "child"
    assert api.Context(session_id="s-other", root=root).role == "other"


def test_a_session_declared_not_in_fleet_is_no_member(root, monkeypatch):
    """The main's not_in_fleet answer outranks an inherited launch flag and a stale child pin (live dsv41:
    a background fork of the KF child)."""
    from o11y_door import mcp_server

    monkeypatch.setenv("AGENT_SYS_O11Y", "child")
    monkeypatch.setattr(mcp_server, "current_session", lambda: "s-fork")
    monkeypatch.setenv("AGENT_SYS_HOME", str(root.parent / "prefix"))
    assert not mcp_server.is_member(root)
    authorize(root.parent / "prefix", "s-fork", os.getppid())
    monkeypatch.setenv("AGENT_SYS_O11Y", "true")
    assert mcp_server.is_member(root)
    store.append(
        root / store.LAUNCHES,
        {"v": 1, "id": "l-1", "ts": store.now(), "decision": "not_in_fleet", "session_id": "s-fork",
         "purpose": "background fork", "parent_session_id": "s-main"},
    )  # fmt: skip
    assert not mcp_server.is_member(root)


@pytest.fixture
def registered_child(root, monkeypatch):
    """Two live pids with distinct roles, using the entry hook's real grant."""
    prefix = root.parent / "prefix"
    pid = os.getpid()
    for key, value in authorize(prefix, "main", pid).items():
        monkeypatch.setenv(key, value)
    store.write_json(fleet.claude_config_dir() / "sessions" / f"{pid}.json", {"sessionId": "main"})
    for sid, role in (("main", "main"), ("kid", "child")):
        pin = {
            "v": 1,
            "session_id": sid,
            "role": role,
            "pinned_at": store.now(),
            "fleet_dir": str(root),
        }
        store.write_json(fleet.pin_path(sid), pin)
    main = {
        "session_id": "main",
        "pid": pid,
        "role": "main",
        "alive": True,
        "active": True,
        "status": "idle",
    }
    child = {
        "session_id": "kid",
        "pid": os.getppid(),
        "role": "child",
        "alive": True,
        "status": "busy",
    }

    def publish(parent="main", alive=True):
        rows = [{**main, "alive": alive}, {**child, "parent_session_id": parent}]
        store.write_json(
            root / store.SESSIONS, {"v": 1, "generated_at": store.now(), "sessions": rows}
        )

    publish()
    return publish


def test_adoption_requires_the_registered_parent_even_with_a_self_grant(registered_child):
    from o11y_door import membership

    pid = os.getppid()
    registered_child(parent="former-main")
    assert not membership.allowed("kid", pid)
    authorize(fleet.prefix(), "kid", pid)
    assert not membership.allowed("kid", pid)
    registered_child()
    assert membership.allowed("kid", pid)
    registered_child(alive=False)
    assert not membership.allowed("kid", pid)
    registered_child()
    store.write_json(fleet.pin_path("main"), {**fleet.pin("main"), "role": "child"})
    assert not membership.allowed("kid", pid)


def test_cli_rejects_overrides_outside_the_authorized_identity(
    root, registered_child, monkeypatch, capsys
):
    from o11y_door import __main__ as cli

    for flag, value in [
        ("--fleet-dir", str(root.parent / "other")),
        ("--session-id", "other"),
        ("--role", "child"),
    ]:
        assert cli.main([flag, value, "tool", "fleet_status"]) == 1
        assert not json.loads(capsys.readouterr().out)["ok"]
    same = ["--fleet-dir", str(root), "--session-id", "main", "--role", "main"]
    assert cli.main([*same, "tool", "fleet_status"]) == 0
    capsys.readouterr()

    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "kid")
    monkeypatch.setenv("CLAUDE_PID", str(os.getppid()))
    append = ["ledger", "append", json.dumps({"kind": "plan", "next": [{"theme": "x"}]})]
    assert cli.main(["--role", "main", *append]) == 1
    assert not (root / store.LEDGER).exists()
    assert cli.main(append) == 0
    assert api.read_ledger(root)[0][0]["writer"]["role"] == "child"
