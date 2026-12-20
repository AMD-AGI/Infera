"""Enforce the published Wiki entry contract in the Agent Sys test suite."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from check_wiki import validate_published_artifacts  # noqa: E402


def test_published_wiki_matches_templates_and_indexes_all_task_examples():
    wiki = Path(__file__).resolve().parents[2] / "inference_wiki"
    result = subprocess.run(
        [sys.executable, "-B", str(wiki / "utils/check_wiki.py")],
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
        str(wiki / "utils/export_package.py"),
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


@pytest.mark.parametrize(
    "declaration", ["public_sha256", "published_sha256", "ledger", "promotion"]
)
def test_published_artifact_checks_detect_missing_corrupt_and_escaping_paths(tmp_path, declaration):
    wiki = tmp_path / "wiki"
    if declaration == "ledger":
        base = wiki
        manifest = wiki / "graph/source-coverage/evidence.json"
    elif declaration == "promotion":
        base = wiki / "handoffs/_pd-archive"
        manifest = base / "PROMOTION.tsv"
    else:
        base = wiki / "handoffs/model/example"
        manifest = base / "SOURCE.json"
    manifest.parent.mkdir(parents=True)

    content = b"qualified artifact\n"
    digest = hashlib.sha256(content).hexdigest()

    def declare(name):
        if declaration == "promotion":
            manifest.write_text(
                "public_path\tsource_path\tpublished_sha256\n"
                f"{name}\t../../source-only.bin\t{digest}\n"
            )
        elif declaration == "ledger":
            manifest.write_text(
                json.dumps(
                    {
                        "records": [
                            {"source": {"path": name}, "provenance": {"public_file_sha256": digest}}
                        ]
                    }
                )
            )
        else:
            manifest.write_text(
                json.dumps(
                    {
                        "source_files": [
                            {"source_path": "../../source-only.bin", "sha256": digest},
                            {
                                "source_path": "../../original.bin",
                                "public_path": name,
                                declaration: digest,
                            },
                        ]
                    }
                )
            )

    artifact = base / "artifact.log"
    declare(artifact.name)
    with pytest.raises(ValueError, match="missing published artifact"):
        validate_published_artifacts(wiki)

    artifact.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="published SHA-256 mismatch"):
        validate_published_artifacts(wiki)

    artifact.write_bytes(content)
    assert validate_published_artifacts(wiki) == 1

    outside = base.parent / "outside.bin"
    outside.write_bytes(content)
    declare("../outside.bin")
    with pytest.raises(ValueError, match="published path escapes"):
        validate_published_artifacts(wiki)

    alias = base / "escaped.bin"
    alias.symlink_to(outside)
    declare(alias.name)
    with pytest.raises(ValueError, match="published path escapes"):
        validate_published_artifacts(wiki)


def test_archive_requires_published_manifest_when_present(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    assert validate_published_artifacts(wiki) == 0

    (wiki / "handoffs/_pd-archive").mkdir(parents=True)
    with pytest.raises(ValueError, match="missing published archive manifest"):
        validate_published_artifacts(wiki)
