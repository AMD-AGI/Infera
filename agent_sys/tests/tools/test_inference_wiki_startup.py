"""Exercise the startup helper used by both Agent System entry modes."""

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
INIT = WIKI / "utils" / "init_optimization.py"
BEGIN = "<!-- INFERA-WIKI:BEGIN -->"
END = "<!-- INFERA-WIKI:END -->"


def run(workspace: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", str(INIT), str(workspace)],
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_initialize_fresh_workspace_is_idempotent(tmp_path):
    result = run(tmp_path)
    assert result.returncode == 0, result.stderr
    records = json.loads(result.stdout)
    assert set(records) == {"claude", "mission"}
    assert {r["status"] for r in records.values()} == {"created"}
    claude = tmp_path / "CLAUDE.md"
    mission = tmp_path / "mission.md"
    assert (WIKI / "prompts" / "CLAUDE.md").read_text().strip() in claude.read_text()
    assert "| Task and workspace |" in mission.read_text()
    assert "## Wiki operating rules" in mission.read_text()
    assert "## Current plan and evidence" in mission.read_text()
    assert claude.read_text().count(BEGIN) == mission.read_text().count(BEGIN) == 1
    before = [file.read_bytes() for file in (claude, mission)]

    repeat = run(tmp_path)
    assert repeat.returncode == 0, repeat.stderr
    assert {r["status"] for r in json.loads(repeat.stdout).values()} == {"unchanged"}
    assert [file.read_bytes() for file in (claude, mission)] == before
    assert not list(tmp_path.glob("*.before-wiki*"))


def test_initialize_existing_files_preserves_and_backs_up(tmp_path):
    claude = tmp_path / "CLAUDE.md"
    mission = tmp_path / "mission.md"
    old_claude = b"# Assigned workspace\r\nUse project-approved controls.\r\n"
    old_mission = b"# Existing project mission\nTarget metric: 420 tokens/s.\n"
    claude.write_bytes(old_claude)
    mission.write_bytes(old_mission)
    mission.chmod(0o600)

    result = run(tmp_path)
    assert result.returncode == 0, result.stderr
    records = json.loads(result.stdout)
    assert {r["status"] for r in records.values()} == {"updated"}
    assert Path(records["claude"]["backup"]).read_bytes() == old_claude
    assert Path(records["mission"]["backup"]).read_bytes() == old_mission
    assert claude.read_bytes().startswith(old_claude)
    assert mission.read_bytes().startswith(old_mission)
    assert "private Knowledge policy" in mission.read_text()
    assert mission.stat().st_mode & 0o777 == 0o600
    assert (Path(records["mission"]["backup"]).stat().st_mode & 0o777) == 0o600

    before = mission.read_bytes()
    modified = mission.read_text().replace("## Wiki operating rules", "## Old rules")
    mission.write_text(modified)
    result = run(tmp_path)
    assert result.returncode == 0, result.stderr
    records = json.loads(result.stdout)
    assert records["claude"]["status"] == "unchanged"
    assert records["mission"]["status"] == "updated"
    assert Path(records["mission"]["backup"]).read_text() == modified
    assert mission.read_bytes() == before
    assert (tmp_path / "mission.md.before-wiki").read_bytes() == old_mission


def test_initialize_malformed_block_leaves_both_files_untouched(tmp_path):
    claude = tmp_path / "CLAUDE.md"
    mission = tmp_path / "mission.md"
    claude.write_text("# Existing instructions\n")
    mission.write_text(f"# Existing mission\n{BEGIN}\n")
    result = run(tmp_path)
    assert result.returncode != 0
    assert "malformed Wiki requirements block" in result.stderr
    assert claude.read_text() == "# Existing instructions\n"
    assert mission.read_text() == f"# Existing mission\n{BEGIN}\n"
    assert not list(tmp_path.glob("*.before-wiki*"))


def test_initialize_existing_exact_templates_adopts_without_duplication(tmp_path):
    claude = tmp_path / "CLAUDE.md"
    mission = tmp_path / "mission.md"
    claude.write_bytes((WIKI / "prompts" / "CLAUDE.md").read_bytes())
    mission.write_text(
        (WIKI / "prompts" / "mission.md")
        .read_text()
        .replace(
            "Metric, direction, unit, exact numerator/denominator",
            "Measured metric: output tokens/s",
        )
    )
    result = run(tmp_path)
    assert result.returncode == 0, result.stderr
    assert claude.read_text().count("# Serving optimization instructions") == 1
    assert mission.read_text().count("## Wiki operating rules") == 1
    assert "## Operating rules" not in mission.read_text()
    assert "Measured metric: output tokens/s" in mission.read_text()
    assert mission.read_text().count("## Goal and acceptance") == 1


def test_documented_mission_trigger_matches_o11y_schema():
    text = (WIKI / "prompts" / "README.md").read_text()
    sample = re.search(r"```json\n(.*?)\n```", text, re.DOTALL)
    assert sample
    config = json.loads(sample.group(1))
    schema = json.loads(
        (
            WIKI.parent / "o11y" / "protocol" / "schemas" / "config.trigger.v1.schema.json"
        ).read_text()
    )
    Draft202012Validator(schema).validate(config)
    assert Path(config["task_book"]).is_absolute()
    assert Path(config["task_book"]).name == "mission.md"
    assert config["kick"]["interval_s"] == 1200
    for kind in ("kick", "packup"):
        assert "{task_book}" in config[kind]["template"]
        assert "{children}" in config[kind]["template"]
        assert "{ledger_tool}" in config[kind]["template"]


@pytest.mark.parametrize("failure", ["stage", "publish"])
def test_initializer_reports_partial_progress_and_cleans_temp_files(tmp_path, monkeypatch, failure):
    spec = importlib.util.spec_from_file_location("init_under_test", INIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    claude = tmp_path / "CLAUDE.md"
    mission = tmp_path / "mission.md"
    claude.write_text("old instructions")
    mission.write_text("old mission")
    original = module.os.replace if failure == "publish" else module.os.chmod

    def fail_on_mission(source, target, **kwargs):
        if Path(source).name.startswith(".mission.md."):
            raise OSError("simulated write failure")
        return original(source, target, **kwargs)

    monkeypatch.setattr(module.os, "replace" if failure == "publish" else "chmod", fail_on_mission)
    with pytest.raises(ValueError, match="mission.md: simulated write failure") as exc:
        module.initialize(tmp_path)
    assert mission.read_text() == "old mission"
    assert not list(tmp_path.glob(".*.md.*"))
    progress = json.loads(str(exc.value).split("Progress: ")[1])
    if failure == "stage":
        assert claude.read_text() == "old instructions"
        assert not list(tmp_path.glob("*.before-wiki*"))
    else:
        assert BEGIN in claude.read_text()
        assert progress["claude"]["status"] == "updated"
        assert Path(progress["claude"]["backup"]).read_text() == "old instructions"
        assert Path(progress["mission"]["backup"]).read_text() == "old mission"


@pytest.mark.parametrize("phase", ["backup", "publish"])
def test_initializer_preserves_concurrent_permission_change(tmp_path, monkeypatch, phase):
    spec = importlib.util.spec_from_file_location("init_under_test", INIT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    claude = tmp_path / "CLAUDE.md"
    claude.write_text("old instructions")
    claude.chmod(0o644)
    read = module._read
    reads = 0

    def change_mode(path):
        nonlocal reads
        if path == claude:
            reads += 1
            if reads == (2 if phase == "backup" else 3):
                claude.chmod(0o600)
        return read(path)

    monkeypatch.setattr(module, "_read", change_mode)
    with pytest.raises(ValueError, match="instruction file changed"):
        module.initialize(tmp_path)
    assert read(claude) == ("old instructions", 0o600)
    assert not (tmp_path / "mission.md").exists()
    assert not list(tmp_path.glob(".*.md.*"))
