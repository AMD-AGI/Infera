"""Enforce the published Wiki entry contract in the Agent Sys test suite."""

import subprocess
import sys
from pathlib import Path


def test_published_wiki_matches_templates_and_indexes_all_task_examples():
    wiki = Path(__file__).resolve().parents[2] / "inference_wiki"
    result = subprocess.run(
        [sys.executable, "-B", str(wiki / "tools/check_wiki.py")],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_wiki_package_export_preserves_native_specs_and_linked_assets(tmp_path):
    wiki = Path(__file__).resolve().parents[2] / "inference_wiki"
    identifier = "operator_workset_extraction"
    source = wiki / "tasks" / identifier
    destination = tmp_path / identifier
    command = [
        sys.executable,
        "-B",
        str(wiki / "tools/export_package.py"),
        identifier,
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == destination.resolve()
    assert (destination / "main.yaml").read_bytes() == (source / "main.yaml.in").read_bytes()
    assert not (source / "main.yaml").exists()
    assert not list(destination.rglob("*.yaml.in"))

    linked = Path("assets/forge-migration.md")
    assert (source / linked).is_symlink()
    assert (destination / linked).read_bytes() == (source / linked).read_bytes()
    assert not (destination / linked).is_symlink()

    retry = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert retry.returncode != 0
    assert (destination / "main.yaml").read_bytes() == (source / "main.yaml.in").read_bytes()
