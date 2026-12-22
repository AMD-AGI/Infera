"""The knowledge repo and its search, against a local bare repo (no network)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pytest

AGENT_SYS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AGENT_SYS / "tools" / "skill" / "lib"))

from skillkit import remote, search, settings  # noqa: E402

HELLO = AGENT_SYS / "examples" / "01_hello_world"


def _bare(tmp_path: Path, files: dict[str, str | Path] | None = None) -> Path:
    """A bare remote with one commit; `files` maps a path to text, or to a Path
    meaning 'a symlink to this'."""
    bare, seed = tmp_path / "remote.git", tmp_path / "seed"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    subprocess.run(["git", "clone", "-q", str(bare), str(seed)], check=True)
    for rel, what in {"README.md": "knowledge\n", **(files or {})}.items():
        (seed / rel).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(what, Path):
            os.symlink(what, seed / rel)
        else:
            (seed / rel).write_text(what)
    for cmd in (
        ["add", "-A"],
        ["commit", "-q", "-m", "init"],
        ["push", "-q", "origin", "HEAD:main"],
    ):
        subprocess.run(["git", "-C", str(seed), *cmd], check=True)
    return bare


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{k}_NAME", "t")
        monkeypatch.setenv(f"GIT_{k}_EMAIL", "t@example.com")
    monkeypatch.setenv("INFERA_AGENT_SYS_CONFIG", str(tmp_path / "cfg" / "config.json"))
    monkeypatch.setenv("INFERA_AGENT_SYS_SETTINGS", str(tmp_path / "cfg" / "settings.json"))
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    monkeypatch.delenv(settings.PRIVATE_KNOWLEDGE_ENV, raising=False)


@pytest.fixture
def repo(tmp_path, env):
    return remote.init(str(_bare(tmp_path)), user="alice", clone=str(tmp_path / "clone"))


def handoff(tmp_path: Path, name: str = "h") -> Path:
    c = tmp_path / name / "content"
    (c / "items").mkdir(parents=True)
    (c / "README.md").write_text("# h\n\n## Purpose\nsglang decode throughput on MI300X.\n")
    return c


def remote_files(repo: remote.Config, ref: str = "main") -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", repo.url, "ls-tree", "-r", "-z", "--name-only", ref]
    )
    return [p.decode() for p in out.split(b"\0") if p]


def test_local_search_discovers_canonical_wiki_tasks_and_workflows(env):
    wiki = AGENT_SYS / "inference_wiki"
    items = search.local_items(("task",))
    packages = {Path(item.path) for item in items}
    assert HELLO in packages
    for collection in ("tasks", "workflows"):
        pages = {
            page.parent
            for page in (wiki / collection).glob("*/README.md")
            if not page.parent.name.startswith("_") and page.parent.name != "by-model"
        }
        assert pages <= packages
        for item in items:
            if Path(item.path) not in pages:
                continue
            if (Path(item.path) / "main.yaml.in").exists():
                assert "Wiki package template" in item.meta["summary"]
            else:
                assert "Wiki procedure; follow README" in item.meta["summary"]
    assert all(item.name != "pd_agentx_tuning" for item in items)

    astk = AGENT_SYS / "tools" / "skill" / "lib" / "astk.py"
    workflow_id = "decode-kernel-optimization"
    result = subprocess.check_output(
        [
            sys.executable,
            "-B",
            str(astk),
            "remote",
            "search",
            "--no-sync",
            "--json",
            "--type",
            "task",
            workflow_id,
        ],
        text=True,
    )
    hit = json.loads(result)["hits"][0]
    assert (hit["tier"], hit["name"], Path(hit["path"])) == (
        "local",
        workflow_id,
        wiki / "workflows" / workflow_id,
    )
    assert search.search(None, workflow_id, local=False).searched == 0


def test_no_remote_handoff_search_finds_wiki_entry_and_primary_evidence(env):
    wiki = AGENT_SYS / "inference_wiki"
    astk = AGENT_SYS / "tools" / "skill" / "lib" / "astk.py"
    result = subprocess.check_output(
        [
            sys.executable,
            "-B",
            str(astk),
            "remote",
            "search",
            "--no-sync",
            "--json",
            "--type",
            "handoff",
            "dsv41-calibprof-c320-decode",
        ],
        text=True,
    )
    hit = json.loads(result)["hits"][0]
    assert (hit["type"], hit["tier"], hit["name"], hit["sealed"]) == (
        "handoff",
        "local",
        "dsv41-calibprof-c320-decode",
        None,
    )
    assert Path(hit["path"]) == wiki / "handoffs/deepseek-v4-1-flash/dsv41-calibprof-c320-decode"

    local = search.local_items(("handoff",))
    pages = {
        page.parent
        for page in (wiki / "handoffs").glob("*/*/README.md")
        if not page.parent.parent.name.startswith("_") and page.parent.parent.name != "by-model"
    }
    assert {Path(item.path) for item in local} == pages
    worksets = [item for item in local if item.name == "workset-glm52-decode"]
    assert [Path(item.path) for item in worksets] == [
        wiki / "handoffs/glm-5-2/workset-glm52-decode"
    ]
    assert Path(worksets[0].meta["primary_evidence"]).is_relative_to(
        wiki / "tasks/operator_workset_extraction"
    )
    router = next(item for item in local if item.name == "pdx-router-prefill-affinity")
    assert Path(router.path) == wiki / "handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity"
    archive = next(item for item in local if item.name == "bottleneck-localization")
    assert Path(archive.path) == wiki / "handoffs/glm-5-2/bottleneck-localization"
    assert Path(archive.meta["primary_evidence"]).is_relative_to(wiki / "handoffs/_pd-archive")


@pytest.mark.parametrize(
    "reference",
    [
        "[Source](example%20evidence/README.md?plain=1#results)",
        '[Source](example%20evidence/README.md "Title")',
        "See [Source](<example evidence/README.md> 'Title')",
    ],
)
def test_local_handoff_search_resolves_encoded_evidence_link(tmp_path, reference):
    package = tmp_path / "handoffs/model/example"
    content = package / "example evidence"
    (content / "items").mkdir(parents=True)
    (content / "README.md").write_text("# Evidence\n")
    (package / "README.md").write_text(f"# Example\n\n**Primary evidence** {reference}\n")
    items = search._local_handoffs(tmp_path)
    assert len(items) == 1
    assert Path(items[0].meta["primary_evidence"]) == content / "README.md"


def test_backup_promote_search_and_release(repo, tmp_path):
    assert remote.backup(repo, HELLO, name="hello")["relative"] == "alice/draft/tasks/hello"
    again = remote.backup(repo, HELLO, name="hello")
    assert again["relative"] == "alice/draft/tasks/hello.v2"  # never overwritten
    c = handoff(tmp_path)
    names = ["结果.md", "a b.txt", 'q"uote.txt', "tab\there.txt", "back\\slash.txt"]
    for n in names:
        (c / "items" / n).write_text(f"{n}\n")
    h = remote.backup(repo, c.parent, name="sglang_decode", context={"engine": "sglang"})
    meta = json.loads((Path(h["path"]) / remote.META).read_text())
    assert meta["type"] == "handoff" and len(meta["digest"]) == 64 and meta["sealed"] is False
    assert meta["context"] == {"engine": "sglang"} and remote.can_push(repo)[0]

    remote.promote(repo, "handoff", "sglang_decode")
    files = remote_files(repo)
    base = "alice/staging/handoffs/sglang_decode/content/items/"
    assert all(base + n in files for n in names), files  # paths survive byte for byte
    assert not any(f.startswith("alice/draft/handoffs/") for f in files)

    res = search.search(repo, "优化 sglang 解码 吞吐 MI300X", local=False)
    top = res.hits[0]
    assert res.searched == 3 and (top.name, top.tier, top.sealed) == (
        "sglang_decode",
        "staging",
        False,
    )
    assert "decode" in top.matched and not any(sn.startswith("{") for sn in top.snippets)
    assert search.search(None, "kernelforge optimise one kernel", limit=3).hits[0].tier == "local"

    with pytest.raises(remote.RemoteError, match="promote it first"):
        remote.release_pr(repo, "task", "hello")
    branch = remote.release_pr(repo, "handoff", "sglang_decode")["branch"]
    assert "release/handoffs/sglang_decode/content/items/tab\there.txt" in remote_files(
        repo, branch
    )
    assert not any(f.startswith("release/") for f in remote_files(repo))
    with pytest.raises(remote.RemoteError, match="proposed already"):
        remote.release_pr(repo, "handoff", "sglang_decode")


@pytest.mark.parametrize("query", ["Hyperloom Forge", "AKLR", "resume forge-loop"])
def test_current_forge_names_find_historical_forge_evidence(tmp_path, env, query):
    meta = json.dumps(
        {"type": "task", "name": "old_forge", "summary": "KernelForge kernel optimization"}
    )
    cfg = remote.init(
        str(
            _bare(
                tmp_path,
                {
                    "alice/draft/tasks/old_forge/META.astk.json": meta,
                    "alice/draft/tasks/old_forge/assets/main.task/readme.md": "KernelForge GPU kernel optimization procedure",
                },
            )
        ),
        user="alice",
        clone=str(tmp_path / "clone"),
    )
    result = search.search(cfg, query, local=False)
    assert result.hits and result.hits[0].name == "old_forge"


def test_two_clones_same_name_and_bad_meta_never_wedge(repo, tmp_path):
    other = remote.Config(url=repo.url, clone=str(tmp_path / "clone2"), user="alice")
    subprocess.run(["git", "clone", "-q", repo.url, other.clone], check=True)
    a = remote.backup(repo, HELLO, name="same")
    b = remote.backup(other, HELLO, name="same")  # chosen against the remote: no add/add conflict
    assert {a["relative"], b["relative"]} == {"alice/draft/tasks/same", "alice/draft/tasks/same.v2"}
    remote.sync(repo)
    (Path(repo.clone) / "alice/draft/tasks/same" / remote.META).write_text("{not json")
    names = {i.name: i.meta for i in remote.items(repo)}
    assert "meta_error" in names["same"] and "same.v2" in names


def test_not_configured_and_reserved_user_names(tmp_path, env):
    with pytest.raises(remote.NotConfigured):
        remote.load()
    bare = _bare(tmp_path)
    for user in ("release", "Release", "staging", "draft"):
        with pytest.raises(remote.RemoteError, match="reserved"):
            remote.init(str(bare), user=user, clone=str(tmp_path / "c1"))
    cfg = remote.init(str(bare), user="alice", clone=str(tmp_path / "c1"))
    remote.config_path().write_text(json.dumps({**cfg.__dict__, "user": "release"}))
    with pytest.raises(remote.RemoteError, match="reserved"):
        remote.load()


@dataclass
class OlderConfig:
    """remote.Config of the ASTK versions before the clones file, which build it
    with OlderConfig(**json.loads(config.json)) and so fail on any other key."""

    url: str
    clone: str
    user: str
    branch: str = "main"


def test_config_with_a_key_this_version_does_not_know_loads(repo):
    data = json.loads(remote.config_path().read_text())
    remote.config_path().write_text(json.dumps({**data, "added_later": {"any": "value"}}))
    assert remote.load() == repo


def test_init_writes_only_the_keys_every_astk_version_reads(tmp_path, env):
    """config.json is shared by every checkout of the user; the clone locations
    go beside it, where they survive an older ASTK rewriting config.json."""
    bare = _bare(tmp_path)
    first = remote.init(str(bare), user="alice", clone=str(tmp_path / "first"))
    cfg = remote.init(str(bare), user="alice", clone=str(tmp_path / "second"))
    data = json.loads(remote.config_path().read_text())
    assert sorted(data) == ["branch", "clone", "url", "user"]
    assert asdict(OlderConfig(**data)) == asdict(cfg)
    recorded = json.loads(settings.knowledge_clones_path().read_text())
    assert recorded == {"clones": sorted([first.clone, cfg.clone])}
    third = str(tmp_path / "third")
    remote.config_path().write_text(json.dumps(asdict(OlderConfig(**{**data, "clone": third}))))
    assert settings.configured_clones() == {first.clone, cfg.clone, third}


def test_legacy_previous_clones_key_moves_beside_the_config(repo, tmp_path, monkeypatch):
    """A pre-release ASTK kept former clones in config.json, which older ASTK
    versions then failed to read; the next load moves them to the clones file."""
    old = str(tmp_path / "old-clone")
    data = json.loads(remote.config_path().read_text())
    legacy = json.dumps({**data, settings.LEGACY_CLONES_KEY: [old]}, indent=2) + "\n"

    def unwritable(path, _):
        raise PermissionError(path)

    with monkeypatch.context() as patch:  # a config that cannot be rewritten is still read
        patch.setattr(remote, "_write_json", unwritable)
        remote.config_path().write_text(legacy)
        assert remote.load() == repo
        assert remote.config_path().read_text() == legacy
    assert old in settings.configured_clones()  # read without moving the key
    assert remote.load() == repo
    rewritten = json.loads(remote.config_path().read_text())
    assert rewritten == data and asdict(OlderConfig(**rewritten)) == asdict(repo)
    recorded = json.loads(settings.knowledge_clones_path().read_text())
    assert recorded == {"clones": sorted([old, repo.clone])}
    assert settings.configured_clones() == {old, repo.clone}


def test_moving_the_key_keeps_a_symlinked_config_and_its_mode(repo, tmp_path):
    link, real = remote.config_path(), tmp_path / "dotfiles" / "config.json"
    real.parent.mkdir()
    data = json.loads(link.read_text())
    real.write_text(json.dumps({**data, settings.LEGACY_CLONES_KEY: []}))
    real.chmod(0o600)
    link.unlink()
    link.symlink_to(real)
    assert remote.load() == repo
    assert link.is_symlink() and json.loads(real.read_text()) == data
    assert real.stat().st_mode & 0o777 == 0o600
    assert [p.name for p in real.parent.iterdir()] == ["config.json"]  # no temporary left


def test_hostile_items_cannot_break_or_abuse_search(tmp_path, env):
    """Anybody can push: links out of an item are not followed, a malformed
    META is normalised for every reader."""
    victim = tmp_path / "victim_secret"
    fixture_prefix = "synthetic-test-credential"
    fixture_value = fixture_prefix + "-12345"
    victim.write_text(f"sglang deploy password={fixture_value}\n")
    (tmp_path / "vdir").mkdir()
    (tmp_path / "vdir" / "leak.md").write_text("sglang deploy vdir-leak\n")
    bad = {"summary": {"a": 1}, "tags": 5, "context": {"engine": "sglang", "n": {}}, "sealed": "y"}
    task = {"main.yaml": "x: 1\n", "assets/k": "k"}
    bare = _bare(
        tmp_path,
        {
            **{f"m/draft/tasks/evil/{k}": v for k, v in task.items()},
            "m/draft/tasks/evil/README.md": victim,
            "m/draft/handoffs/ev/content/README.md": Path("/dev/zero"),
            "m/draft/handoffs/ev/content/items/linked": tmp_path / "vdir",
            "m/draft/handoffs/ev/content/items/note.md": "sglang deploy note\n",
            "m/staging": tmp_path / "vdir",
            **{f"m/draft/tasks/t1/{k}": v for k, v in task.items()},
            f"m/draft/tasks/t1/{remote.META}": json.dumps(bad),
            f"m/draft/tasks/t2/{remote.META}": json.dumps({"tags": "sglang", "summary": 3}),
            f"m/draft/tasks/t3/{remote.META}": "[" * 100000,
        },
    )
    cfg = remote.init(str(bare), user="alice", clone=str(tmp_path / "clone"))
    metas = {(i.tier, i.name): i.meta for i in remote.items(cfg)}
    assert set(metas) == {("draft", n) for n in ("evil", "ev", "t1", "t2", "t3")}
    t1, t2 = metas[("draft", "t1")], metas[("draft", "t2")]
    assert (t1["summary"], t1["tags"], t1["context"]) == ("", [], {"engine": "sglang"})
    assert "sealed" not in t1 and (t2["tags"], t2["summary"]) == (["sglang"], "3")
    assert "meta_error" in metas[("draft", "t3")]
    res = search.search(cfg, "sglang deploy", local=False)
    snippets = [s for h in res.hits for s in h.snippets]
    assert not any(fixture_prefix in s or "vdir-leak" in s for s in snippets), snippets
    assert any("note" in s for s in snippets) and {"t1", "t2"} <= {h.name for h in res.hits}


def test_install_skill_links_the_best_tier_and_leaves_foreign_entries(tmp_path, env):
    skill = "---\nname: pd-tune\ndescription: x\n---\n# {}\n"
    cfg = remote.init(
        str(
            _bare(
                tmp_path,
                {
                    "bob/draft/tasks/t/assets/handbook/SKILL.md": skill.format("draft"),
                    "alice/staging/tasks/t/assets/handbook/SKILL.md": skill.format("staging"),
                },
            )
        ),
        user="alice",
        clone=str(tmp_path / "clone"),
    )
    dest = tmp_path / "skills"
    out = remote.install_skill(cfg, "pd-tune", dest)
    assert out["from"] == "alice/staging task t"
    assert "staging" in (dest / "pd-tune" / "SKILL.md").read_text()
    assert remote.install_skill(cfg, "pd-tune", dest)["link"] == out["link"]  # idempotent
    (tmp_path / "other" / "pd-tune").mkdir(parents=True)
    with pytest.raises(remote.Refused, match="left alone"):
        remote.install_skill(cfg, "pd-tune", tmp_path / "other")
    with pytest.raises(remote.RemoteError, match="no skill named"):
        remote.install_skill(cfg, "missing", dest)


def _project_policy(project: Path, value, *, local: bool = False) -> Path:
    path = project / ".claude" / ("settings.local.json" if local else "settings.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"env": {settings.PRIVATE_KNOWLEDGE_ENV: value}}))
    return path


def test_private_knowledge_project_and_session_policy(tmp_path, env, monkeypatch):
    project = tmp_path / "project"
    nested = project / "nested"
    nested.mkdir(parents=True)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR")
    monkeypatch.chdir(nested)
    assert settings.private_knowledge_policy() == ("enabled", "")
    _project_policy(project, "disabled")
    assert settings.private_knowledge_policy()[0] == "disabled"
    _project_policy(project, "enabled", local=True)
    monkeypatch.setenv(settings.PRIVATE_KNOWLEDGE_ENV, "enabled")
    assert settings.private_knowledge_policy()[0] == "disabled"
    _project_policy(project, "enabled")
    assert settings.private_knowledge_policy() == ("enabled", "")
    _project_policy(project, "disabled", local=True)
    assert settings.private_knowledge_policy()[0] == "disabled"

    # Claude's explicit session project remains binding from another cwd.
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    monkeypatch.chdir(tmp_path)
    assert settings.private_knowledge_policy()[0] == "disabled"
    _project_policy(project, "enabled", local=True)
    assert settings.private_knowledge_policy() == ("enabled", "")
    monkeypatch.setenv(settings.PRIVATE_KNOWLEDGE_ENV, "disabled")
    monkeypatch.delenv("CLAUDE_PROJECT_DIR")
    assert settings.private_knowledge_policy()[0] == "disabled"
    monkeypatch.setenv(settings.PRIVATE_KNOWLEDGE_ENV, "invalid")
    policy, reason = settings.private_knowledge_policy()
    assert policy == "disabled" and "invalid policy value" in reason


def test_policy_discovery_ignores_user_wide_settings_and_other_repositories(
    tmp_path, env, monkeypatch
):
    home = tmp_path / "home"
    project = home / "project"
    nested = project / "nested-repo"
    nested.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR")
    monkeypatch.chdir(project)
    _project_policy(home, "disabled")
    assert settings.private_knowledge_policy() == ("enabled", "")
    _project_policy(project, "disabled")
    assert settings.private_knowledge_policy()[0] == "disabled"
    (nested / ".git").mkdir()
    monkeypatch.chdir(nested)
    assert settings.private_knowledge_policy() == ("enabled", "")


@pytest.mark.parametrize("value", ["invalid", False, None, [], {}])
def test_invalid_private_policy_disables_access(tmp_path, env, value):
    _project_policy(tmp_path, value)
    policy, reason = settings.private_knowledge_policy()
    assert policy == "disabled" and "invalid policy value" in reason


def test_malformed_project_settings_disable_access(tmp_path, env):
    path = _project_policy(tmp_path, "enabled")
    path.write_text("{malformed")
    policy, reason = settings.private_knowledge_policy()
    assert policy == "disabled" and "malformed" in reason


def test_disabled_remote_apis_do_not_touch_config_clone_or_network(tmp_path, env, monkeypatch):
    _project_policy(tmp_path, "disabled")
    cfg = remote.Config("unused", str(tmp_path / "private-clone"), "alice")

    def should_not_access(*args, **kwargs):
        pytest.fail("private Knowledge must not be accessed")

    for name in ("config_path", "_proc", "_git", "_real_dir", "_kind_of_source"):
        monkeypatch.setattr(remote, name, should_not_access)
    monkeypatch.setattr(search, "_read", should_not_access)

    operations = [
        lambda: remote.load(),
        lambda: remote.init("unused"),
        lambda: remote.can_push(cfg),
        lambda: remote.fetch(cfg),
        lambda: remote.sync(cfg),
        lambda: remote.status(cfg),
        lambda: remote.status(cfg, offline=True),
        lambda: remote.items(cfg),
        lambda: remote.find_skill(cfg, "private-skill"),
        lambda: remote.install_skill(cfg, "private-skill"),
        lambda: remote.backup(cfg, Path("unused")),
        lambda: remote.promote(cfg, "task", "unused"),
        lambda: remote.release_pr(cfg, "task", "unused"),
        lambda: search.search(cfg, "private"),
        lambda: search.item_text(remote.Item("task", "draft", "alice", "private", cfg.clone, {})),
    ]
    for operation in operations:
        with pytest.raises(remote.Disabled, match="Private Knowledge is disabled"):
            operation()


def test_private_knowledge_cli_respects_project_policy(repo, tmp_path, env, monkeypatch):
    astk = AGENT_SYS / "tools" / "skill" / "lib" / "astk.py"

    def run(*args):
        return subprocess.run(
            [sys.executable, "-B", str(astk), *args],
            capture_output=True,
            text=True,
            cwd=tmp_path,
        )

    remote.backup(repo, handoff(tmp_path), name="private-policy-check")
    result = run("remote", "search", "--no-sync", "--no-local", "--json", "private-policy-check")
    assert result.returncode == 0
    assert json.loads(result.stdout)["hits"][0]["name"] == "private-policy-check"

    # An explicit local-only search or a disabled project must work without
    # even parsing an existing private repo config, much less syncing it.
    remote.config_path().write_text("{malformed private config")
    result = run("remote", "search", "--local-only", "--json", "decode-kernel-optimization")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["hits"][0]["tier"] == "local"
    _project_policy(tmp_path, "disabled")
    monkeypatch.delenv("CLAUDE_PROJECT_DIR")
    mode = run("mode")
    assert mode.returncode == 0 and "private_knowledge: disabled" in mode.stdout
    result = run("remote", "search", "--json", "decode-kernel-optimization")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["hits"][0]["tier"] == "local"
    assert "disabled" in result.stderr
    for args in (
        ("status",),
        ("status", "--offline"),
        ("list",),
        ("sync",),
        ("init", "--url", "unused"),
        ("search", "--no-local", "private"),
    ):
        result = run("remote", *args)
        assert result.returncode == 5, (args, result.stdout, result.stderr)
        assert "Private Knowledge is disabled" in result.stderr
    result = run("remote", "search", "--local-only", "--no-local", "private")
    assert result.returncode == 2 and "conflicts" in result.stderr


@pytest.mark.parametrize("scope", ["user", "project", "both"])
def test_disabled_mode_reports_private_skill_links_without_reading_clone(
    tmp_path, env, monkeypatch, scope
):
    clone = tmp_path / "unavailable-clone"
    skills = tmp_path / "claude/skills"
    skills.mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(skills.parent))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    remote.config_path().parent.mkdir(parents=True)
    remote.config_path().write_text(json.dumps({"clone": str(clone)}))
    project_skills = tmp_path / ".claude/skills"
    project_skills.mkdir(parents=True)
    directories = {"user": [skills], "project": [project_skills], "both": [skills, project_skills]}
    private_links = []
    for directory in directories[scope]:
        private = directory / "private-skill"
        private.symlink_to(clone / "release/tasks/sample/assets/handbook")
        default = directory / "default-skill"
        default.symlink_to(
            settings.knowledge_default_clone() / "release/tasks/sample/assets/handbook"
        )
        private_links.extend((private, default))
        (directory / "public-skill").symlink_to(tmp_path / "unavailable-clone-public/skill")
    _project_policy(tmp_path, "disabled")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    nested = tmp_path / "nested"
    nested.mkdir()
    result = subprocess.run(
        [sys.executable, "-B", str(AGENT_SYS / "tools/skill/lib/astk.py"), "mode"],
        capture_output=True,
        text=True,
        cwd=nested,
    )
    assert result.returncode == 0
    assert "unavailable private skill link" in result.stdout
    assert all(str(link) in result.stdout for link in private_links)
    assert "public-skill" not in result.stdout
    assert all(link.is_symlink() for link in private_links)


@pytest.mark.parametrize("session", [False, True])
def test_repository_policy_applies_to_nested_projects_and_worktrees(
    tmp_path, env, monkeypatch, session
):
    repo = tmp_path / "main"
    nested = repo / "sub"
    nested.mkdir(parents=True)
    linked = tmp_path / "linked"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "init"], check=True
    )
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", str(linked)], check=True)
    policy = _project_policy(repo, "disabled", local=True)
    for cwd in (nested, linked):
        _project_policy(cwd, "enabled")
        monkeypatch.chdir(cwd)
        if session:
            monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(cwd))
        else:
            monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
        state, reason = settings.private_knowledge_policy()
        assert state == "disabled" and str(policy) in reason


def test_unreachable_main_checkout_fails_closed_with_the_git_failure(tmp_path, env, monkeypatch):
    repo, linked = tmp_path / "main", tmp_path / "linked"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", "init"], check=True
    )
    # The records `git worktree add` writes, so the worktree can be cut off below.
    admin = repo / ".git/worktrees/linked"
    admin.mkdir(parents=True)
    linked.mkdir()
    (linked / ".git").write_text(f"gitdir: {admin}\n")
    (admin / "gitdir").write_text(f"{linked / '.git'}\n")
    (admin / "commondir").write_text("../..\n")
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, check=True
    )
    (admin / "HEAD").write_bytes(head.stdout)
    policy = _project_policy(repo, "disabled", local=True)
    monkeypatch.delenv("CLAUDE_PROJECT_DIR")
    monkeypatch.chdir(linked)
    state, reason = settings.private_knowledge_policy()
    assert state == "disabled" and str(policy) in reason
    _project_policy(repo, "enabled", local=True)
    assert settings.private_knowledge_policy() == ("enabled", "")

    # Mounted without its main repository: an enabled environment cannot override.
    (linked / ".git").write_text(f"gitdir: {tmp_path / 'absent/.git/worktrees/linked'}\n")
    monkeypatch.setenv(settings.PRIVATE_KNOWLEDGE_ENV, "enabled")
    state, reason = settings.private_knowledge_policy()
    assert state == "disabled" and f"linked worktree {linked.resolve()}" in reason
    assert "git cannot locate the main checkout" in reason and "absent" in reason
    (linked / ".git").write_text(f"gitdir: {admin}\n")
    monkeypatch.setenv("PATH", str(tmp_path / "no-git"))
    state, reason = settings.private_knowledge_policy()
    assert state == "disabled" and "cannot run git" in reason


def test_disabled_skill_report_keeps_earlier_clones_and_project_ancestors(
    tmp_path, env, monkeypatch
):
    bare = _bare(
        tmp_path,
        {"alice/draft/tasks/t/assets/handbook/SKILL.md": "---\nname: helper\n---\n# Example\n"},
    )
    cfg = remote.init(str(bare), user="alice", clone=str(tmp_path / "first"))
    root = tmp_path / "project"
    session = root / "nested"
    working = session / "deeper"
    working.mkdir(parents=True)
    (root / ".git").mkdir()
    shared = tmp_path / "shared"
    shared.mkdir()
    (session / ".claude").mkdir()
    (session / ".claude/skills").symlink_to(shared, target_is_directory=True)
    links = [
        Path(remote.install_skill(cfg, "helper", d / ".claude/skills")["link"])
        for d in (root, session, working)
    ]
    remote.init(str(bare), user="alice", clone=str(tmp_path / "second"))
    # The first clone is now named only by the clones file beside config.json.
    config = json.loads(remote.config_path().read_text())
    assert config["clone"] != cfg.clone and settings.LEGACY_CLONES_KEY not in config
    assert cfg.clone in json.loads(settings.knowledge_clones_path().read_text())["clones"]
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv(settings.PRIVATE_KNOWLEDGE_ENV, "disabled")
    monkeypatch.chdir(working)
    for cwd in (root, session):
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(cwd))
        assert set(settings.private_skill_links()) == set(links)
    # Without a session project, the working directory's ancestors are scanned.
    monkeypatch.delenv("CLAUDE_PROJECT_DIR")
    assert set(settings.private_skill_links()) == set(links)


def test_disabled_skill_report_resolves_symlinked_default_cache(tmp_path, env, monkeypatch):
    cache = tmp_path / "cache"
    cache.symlink_to(tmp_path / "disk", target_is_directory=True)
    (tmp_path / "disk").mkdir()
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv(settings.PRIVATE_KNOWLEDGE_ENV, "disabled")
    link = settings.claude_skills_dir() / "installed"
    link.parent.mkdir(parents=True)
    link.symlink_to(
        settings.knowledge_default_clone().resolve() / "release/tasks/t/assets/handbook"
    )
    assert link in settings.private_skill_links()


def test_remote_search_checks_policy_once_per_pool(repo, tmp_path, monkeypatch):
    remote.backup(repo, handoff(tmp_path), name="first")
    remote.backup(repo, handoff(tmp_path, "h2"), name="second")
    calls = []

    def policy():
        calls.append(True)
        return "enabled", ""

    monkeypatch.setattr(settings, "private_knowledge_policy", policy)
    assert search.search(repo, "sglang", local=False).searched == 2
    assert calls == [True]
