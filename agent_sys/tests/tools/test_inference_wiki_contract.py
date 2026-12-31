"""Enforce the published Wiki entry contract in the Agent Sys test suite."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from check_wiki import (  # noqa: E402
    GENERIC_PITFALLS,
    check,
    check_generic_pitfalls,
    check_watch_out_citations,
    related_targets,
    sections,
    validate_published_artifacts,
)

ARCHIVE_ENTRY = "handoffs/_pd-archive/assets/handbook/handoffs/sample"
EXAMPLE_ENTRY = "tasks/sample/assets/examples/run"


def check_wiki_timeout(wiki: Path) -> float:
    """Bound check_wiki by the number of files it reads, not by a fixed wall clock.

    check_wiki opens every Wiki file, so its run time grows with the Wiki and with
    the file system's per-file latency. On a network file system it took about 5 ms
    per file and passed a fixed 20 s once the published artifacts doubled. 60 s plus
    20 ms per file keeps several times that margin and still stops a hang.
    """
    return 60 + 0.02 * sum(len(files) for _, _, files in os.walk(wiki))


def test_published_wiki_matches_templates_and_indexes_all_task_examples():
    wiki = Path(__file__).resolve().parents[2] / "inference_wiki"
    result = subprocess.run(
        [sys.executable, "-B", str(wiki / "utils/check_wiki.py")],
        capture_output=True,
        text=True,
        timeout=check_wiki_timeout(wiki),
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_bad_producing_task_heading_is_reported_with_missing_local_link(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    shutil.copytree(WIKI / "templates", wiki / "templates")
    handoff = wiki / "handoffs/model/example"
    handoff.mkdir(parents=True)
    (handoff / "content.md").write_text("# Evidence\n")
    task = wiki / "tasks/deploy"
    task.mkdir(parents=True)
    (task / "README.md").write_text("# Deploy\n\n## Purpose\n\n## Purpose\n")
    (handoff / "README.md").write_text(
        "# Example\n\n**Tags** `scope:di` `goal:max-tput` `kind:handoff` "
        "`agent_sys_type:handoff` `main_propose:e2e` `model:model`\n\n"
        "**Primary evidence** [Evidence](content.md)\n"
        "**Producing task** [Deploy](../../../tasks/deploy/README.md)\n\n"
        "## Purpose\n\n[Missing file](missing.md)\n\n## Run and environment\n\n"
        "## Results\n\n## Reproduction\n\n## Limitations\n\n## Evidence\n"
    )
    findings = check(wiki)
    assert any("repeated heading" in message for message in findings)
    assert any(
        "unresolved local link" in message and "missing.md" in message for message in findings
    )


@pytest.mark.parametrize(
    ("layer", "kind"),
    [("handoffs", "task"), ("tasks", "handoff"), ("workflows", "tool")],
)
def test_canonical_kind_must_match_its_layer(tmp_path, layer, kind):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    shutil.copytree(WIKI / "templates", wiki / "templates")
    source = next(
        page
        for page in (WIKI / layer).glob("*/*/README.md" if layer == "handoffs" else "*/README.md")
        if not page.relative_to(WIKI / layer).parts[0].startswith("_")
        and page.relative_to(WIKI / layer).parts[0] != "by-model"
    )
    page = wiki / source.relative_to(WIKI)
    page.parent.mkdir(parents=True)
    text = source.read_text()
    for old_kind in ("handoff", "task", "tool", "workflow"):
        text = text.replace(f"`kind:{old_kind}`", f"`kind:{kind}`")
    page.write_text(text)
    assert any(
        str(page.relative_to(wiki)) in finding and "expected one kind" in finding
        for finding in check(wiki)
    )


def test_local_markdown_link_targets_ignore_fenced_examples(tmp_path):
    page = tmp_path / "README.md"
    text = "[Evidence](some%20file.md?plain=1#results)\n```md\n[fake](other.md)\n```\n"
    assert related_targets(page, text) == {tmp_path / "some file.md"}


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


@pytest.mark.parametrize("native", [False, True])
def test_manifest_cannot_drop_a_retained_payload(tmp_path, native):
    wiki = tmp_path / "wiki"
    if native:
        entry = wiki / "tasks/inspect/assets/examples/example"
        items = entry / "items/code/source"
    else:
        entry = wiki / "handoffs/model/example"
        items = entry / "content/items/code/source"
    items.mkdir(parents=True)
    artifact = items / "kernel.py"
    artifact.write_text("original artifact\n")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = entry / "SOURCE.json"
    with pytest.raises(ValueError, match="missing published payload manifest"):
        validate_published_artifacts(wiki)
    row = {
        "public_path": str(artifact.relative_to(entry)),
        "public_sha256": digest,
    }
    manifest.write_text(json.dumps({"source_files": [row]}))
    assert validate_published_artifacts(wiki) == 1
    artifact.write_text("changed artifact\n")
    manifest.write_text(json.dumps({"source_files": []}))
    with pytest.raises(ValueError, match="undeclared published artifact"):
        validate_published_artifacts(wiki)


@pytest.mark.parametrize("link", ["directory", "dangling", "archive"])
def test_payload_inventory_rejects_undeclared_symlinks(tmp_path, link):
    wiki = tmp_path / "wiki"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "payload.txt").write_text("outside payload\n")
    if link == "archive":
        archive = wiki / "handoffs/_pd-archive"
        (archive / "items/code").mkdir(parents=True)
        (archive / "PROMOTION.tsv").write_text("public_path\tpublished_sha256\n")
        alias = archive / "items/code/linked.txt"
        alias.symlink_to(outside / "payload.txt")
    else:
        entry = wiki / "handoffs/model/example"
        (entry / "content").mkdir(parents=True)
        (entry / "SOURCE.json").write_text('{"source_files": []}')
        alias = entry / "content" / ("linked-dir" if link == "directory" else "dangling.patch")
        alias.symlink_to(outside if link == "directory" else "does-not-exist.patch")
    with pytest.raises(ValueError, match=f"undeclared published artifact: .*{alias.name}"):
        validate_published_artifacts(wiki)


def test_archive_manifest_cannot_drop_a_retained_payload(tmp_path):
    wiki = tmp_path / "wiki"
    archive = wiki / "handoffs/_pd-archive"
    archive.mkdir(parents=True)
    (archive / "payload.txt").write_text("retained artifact\n")
    (archive / "PROMOTION.tsv").write_text("public_path\tpublished_sha256\n")
    with pytest.raises(ValueError, match="undeclared published artifact"):
        validate_published_artifacts(wiki)


def test_archived_serving_records_validate_and_match_the_same_experiment():
    identifier = "hicache-backup-quota-c104"
    task = WIKI / "tasks/serving-experiment"
    workflow = WIKI / "workflows/serving-optimization"
    experiment = task / "assets/examples" / identifier
    records = workflow / "assets/examples" / identifier

    def load_checker(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    task_checker = load_checker(
        "serving_experiment_check",
        task / "assets/check_serving_experiment.validator/check.py",
    )
    flow_checker = load_checker(
        "serving_workflow_check",
        workflow / "assets/lib/check_record.py",
    )
    measured = json.loads((experiment / "items/text.json").read_text())
    baseline = json.loads((records / "serving_baseline/items/text.json").read_text())
    tuning = json.loads((records / "serving_tuning_evidence/items/text.json").read_text())
    task_checker.check_record(measured)
    flow_checker.check_baseline(baseline)
    flow_checker.check_optimization(tuning)
    assert measured["measurement"]["acceptance"] == "simulated"
    assert measured["control"]["run_id"] in baseline["run_ids"]
    assert baseline["baseline"] == tuning["baseline"]
    round_record = tuning["rounds"][0]
    assert round_record["candidate"] == tuning["selected"]
    assert round_record["improvement_pct"] == pytest.approx(
        (measured["measurement"]["score"] / baseline["score"] - 1) * 100, abs=0.0001
    )
    for record in (measured, baseline, round_record):
        assert all((WIKI / path).is_file() for path in record["evidence"])


@pytest.mark.parametrize(
    ("native", "kind"), [(False, "task"), (True, "tool"), (True, "task` `kind:tool")]
)
def test_task_kind_matches_package(tmp_path, native, kind):
    wiki = tmp_path / "agent_sys/wiki"
    shutil.copytree(WIKI / "templates", wiki / "templates")
    task = wiki / "tasks/test"
    task.mkdir(parents=True)
    (task / "README.md").write_text(
        (wiki / "templates/task.md").read_text().replace("kind:task", "kind:" + kind)
    )
    if native:
        (task / "main.yaml.in").touch()
    assert any("tasks/test/README.md: expected one kind" in error for error in check(wiki))


def test_documentation_catches_lookup_drift_without_cascading_findings(tmp_path):
    wiki = tmp_path / "agent_sys/wiki"
    shutil.copytree(WIKI / "templates", wiki / "templates")
    page = wiki / "handoffs/by-model/glm52/README.md"
    page.parent.mkdir(parents=True)
    page.write_text("**Tags** `kind:index` `foo:bar`\n~~~\n**Tags** invalid\n~~~\n")
    task = wiki / "tasks/tool/README.md"
    task.parent.mkdir(parents=True)
    task.write_text(
        (wiki / "templates/task.md")
        .read_text()
        .replace("kind:task", "kind:tool")
        .replace("scope:di", "scope:bad")
    )
    findings = check(wiki)
    assert sum("by-model/glm52/README.md" in e and "foo:bar" in e for e in findings) == 1
    assert sum("tasks/tool/README.md" in e and "scope:bad" in e for e in findings) == 1
    assert not any(
        "expected one kind" in e
        or "expected agent_sys_type" in e
        or "missing or invalid main_propose" in e
        for e in findings
    )
    page.write_text("**Tags** invalid")
    assert any("by-model/glm52/README.md: expected one well-formed" in e for e in check(wiki))


def test_documentation_validates_tagged_sections_of_canonical_entries(tmp_path):
    wiki = tmp_path / "agent_sys/wiki"
    shutil.copytree(WIKI / "templates", wiki / "templates")
    task = wiki / "tasks/tool/README.md"
    task.parent.mkdir(parents=True)
    entry = (wiki / "templates/task.md").read_text().replace("kind:task", "kind:tool")
    task.write_text(entry + "\n**Tags** `kind:tool` `stage:decode` `foo:bar`\n")
    findings = check(wiki)
    assert sum("tasks/tool/README.md" in e and "stage:decode" in e for e in findings) == 1
    assert not any("tasks/tool/README.md: expected one" in e for e in findings)
    task.write_text(entry + "\n**Tags** `kind:tool` see-below\n")
    findings = check(wiki)
    assert findings.count("tasks/tool/README.md: expected one well-formed Tags line") == 1


def test_canonical_handoff_whitespace_is_reported_instead_of_rewritten(tmp_path):
    wiki = tmp_path / "agent_sys/wiki"
    shutil.copytree(WIKI / "templates", wiki / "templates")
    page = wiki / "handoffs/model/example/README.md"
    page.parent.mkdir(parents=True)
    label = "handoffs/model/example/README.md"
    page.write_text("# Example \n\nText")
    findings = check(wiki)
    assert f"{label}: trailing whitespace on line 1" in findings
    assert f"{label}: end the file with exactly one newline" in findings
    page.write_text("# Example\n\nText\n\n")
    assert f"{label}: end the file with exactly one newline" in check(wiki)
    page.write_text("# Example\n\nText\n")
    assert not any("whitespace" in e or "one newline" in e for e in check(wiki))


def test_bundled_example_readme_links_are_checked_unlike_payload_items(tmp_path):
    wiki = tmp_path / "agent_sys/wiki"
    shutil.copytree(WIKI / "templates", wiki / "templates")
    example = wiki / EXAMPLE_ENTRY
    (example / "items").mkdir(parents=True)
    (example / "README.md").write_text("[Result](items/missing-result.json)\n")
    (example / "items/notes.md").write_text("[Original](missing-original.md)\n")
    findings = check(wiki)
    assert f"{EXAMPLE_ENTRY}/README.md: unresolved local link items/missing-result.json" in findings
    assert not any("missing-original.md" in e for e in findings)


def test_authored_links_cover_references_images_and_repository_boundary(tmp_path):
    wiki = tmp_path / "agent_sys/wiki"
    shutil.copytree(WIKI / "templates", wiki / "templates")
    (wiki / "README.md").write_text(
        "[evidence][id] ![chart](bad.svg) [escape](../../../x) [abs](/x)\n\n[id]: gone.md\n\n<a href='bad'>html</a>\n"
    )
    findings = "\n".join(check(wiki))
    for target in ("gone.md", "bad.svg", "../../../x", "/x", "instead of HTML"):
        assert target in findings


def test_top_level_content_inventory_is_exhaustive(tmp_path):
    entry = tmp_path / "handoffs/model/example"
    (entry / "content").mkdir(parents=True)
    (entry / "content/README.md").write_text("Context")
    (entry / "SOURCE.json").write_text('{"source_files": []}')
    with pytest.raises(ValueError, match="undeclared published artifact: .*content/README.md"):
        validate_published_artifacts(tmp_path)


def test_archive_command_cannot_reference_an_absent_bundled_file(tmp_path):
    from check_wiki import check_archive_commands

    items = tmp_path / "sample/items"
    (items / "code").mkdir(parents=True)
    (items / "command").write_text(
        "PATCHES=${HANDOFF_DIR:?set to this Handoff directory}/items/code\n"
        'git apply "${PATCHES}/missing.patch"\n'
    )
    with pytest.raises(ValueError, match="missing bundled command input items/code/missing.patch"):
        check_archive_commands(tmp_path)
    (items / "code/missing.patch").touch()
    check_archive_commands(tmp_path)


@pytest.mark.parametrize(
    ("command", "missing"),
    [
        (
            'CODE_DIR="${CODE_DIR:-$(dirname "$0")/code}"\npython3 "${CODE_DIR}/tool.py"\n',
            "code/tool.py",
        ),
        ('CODE=$(dirname "$0")/code\nbash $CODE/tool.py\n', "code/tool.py"),
        (
            'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\npython3 "${HERE}/code/tool.py"\n',
            "code/tool.py",
        ),
        (
            'M="$(cd "$(dirname "$0")/codes/kit" && pwd)"\ncp -a "$M/tool.py" "$WORK/"\n',
            "codes/kit/tool.py",
        ),
        ('bash "$(dirname "$0")/code/tool.py"\n', "code/tool.py"),
        (
            'docker build -f "$HANDOFF_DIR/items/code/fix.patch/../absent.sh" .\n',
            "items/code/fix.patch/../absent.sh",
        ),
        (
            'patch -p1 <"${HANDOFF_DIR:?}/items/code/../../../outside.patch"\n',
            "items/code/../../../outside.patch",
        ),
    ],
)
def test_command_paths_through_local_roots_resolve_in_full(tmp_path, command, missing):
    from check_wiki import check_bundled_inputs

    entry = tmp_path / "sample"
    (entry / "items/code").mkdir(parents=True)
    (entry / "items/code/fix.patch").touch()
    (tmp_path / "outside.patch").touch()
    (entry / "items/command").write_text(command)
    findings = check_bundled_inputs(entry)
    assert len(findings) == 1 and findings[0].endswith(f"missing bundled command input {missing}")
    if "outside" not in missing and "absent" not in missing:
        target = entry / "items" / missing
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        assert check_bundled_inputs(entry) == []


@pytest.mark.parametrize(
    "reference",
    [
        '"${KIT_DIR}/items/code/fix.patch"',
        '"$KIT_DIR/code/fix.patch"',
        '"${PATCHES}/fix.patch"',
        '"${KIT_DIR}/items/code/absent.patch"',
    ],
)
def test_the_external_kit_cannot_reach_the_bundled_payload(tmp_path, reference):
    from check_wiki import check_bundled_inputs

    entry = tmp_path / "sample"
    (entry / "items/code").mkdir(parents=True)
    (entry / "items/code/fix.patch").touch()
    binding = "PATCHES=${KIT_DIR}/sample/items/code\n" if "PATCHES" in reference else ""
    (entry / "items/command").write_text(
        f'KIT_DIR="${{KIT_DIR:-${{WORK}}/kit}}"\n{binding}patch -p1 <{reference}\n'
        'bash "${KIT_DIR}/run.sh" "${KIT_DIR}/mounts/fix.patch"   # the kit\'s own files\n'
        "# patch -p1 <${KIT_DIR}/items/code/fix.patch (comment)\n"
    )
    findings = check_bundled_inputs(entry)
    assert findings and all("reached through KIT_DIR" in finding for finding in findings)
    assert any(finding.split(": ")[1] == f"line {2 + bool(binding)}" for finding in findings)
    (entry / "items/command").write_text(
        f"patch -p1 <{reference.replace('KIT_DIR', 'HANDOFF_DIR').replace('PATCHES', 'HANDOFF_DIR')}\n"
    )
    assert not any("KIT_DIR" in finding for finding in check_bundled_inputs(entry))


@pytest.mark.parametrize(
    ("reference", "accepted"),
    [
        ('"${WORK}/items/code/fix.patch"', True),
        ('"${WORK}/sample/items/code/fix.patch"', True),
        ('"${WORK}/gates/items/code/suite.py"', True),
        ('"${WORK}/nowhere/items/code/fix.patch"', False),
        ('"${WORK}/items/code/absent.patch"', False),
        ('"${WORK}/gates/items/code/fix.patch"', False),
        ('"${WORK}/handbook/sample/items/code/fix.patch"', True),
        ('"${WORK}/sample/nowhere/items/code/fix.patch"', False),
    ],
)
def test_user_copies_mirror_this_or_a_sibling_entry(tmp_path, reference, accepted):
    from check_wiki import check_bundled_inputs

    entry = tmp_path / "sample"
    sibling = tmp_path / "gates"
    for code in (entry / "items/code", sibling / "items/code"):
        code.mkdir(parents=True)
    (entry / "items/code/fix.patch").touch()
    (sibling / "items/code/suite.py").touch()
    (entry / "items/command").write_text(f"patch -p1 <{reference}\n")
    assert (check_bundled_inputs(entry) == []) is accepted


def test_documented_bundled_inputs_name_shipped_files(tmp_path):
    from check_wiki import check_bundled_inputs

    entry = tmp_path / "sample"
    sibling = tmp_path / "gates"
    for code in (entry / "items/code", sibling / "items/code"):
        code.mkdir(parents=True)
    (entry / "items/code/probe.py.txt").touch()
    (sibling / "items/code/suite.py").touch()
    (entry / "items/env").mkdir()
    (entry / "README.md").write_text(
        "Run the probe (`items/code/probe.py`).\n"
        "The suite is in the child `gates` (`items/code/suite.py` there).\n"
        "The suite (`items/code/suite.py`) runs last.\n"
    )
    (entry / "items/env/environment.md").write_text("| tests | `items/code/probe.py.txt` |\n")
    findings = check_bundled_inputs(entry)
    assert [finding.rsplit(": ", 1)[-1] for finding in findings] == [
        "missing bundled input items/code/probe.py",
        "missing bundled input items/code/suite.py",
    ]
    assert ["line 1" in findings[0], "line 3" in findings[1]] == [True, True]


def test_task_example_commands_are_checked(tmp_path):
    wiki = tmp_path / "wiki"
    example = wiki / "tasks/inspect/assets/examples/example"
    (example / "items/code").mkdir(parents=True)
    command = example / "items/command"
    command.write_text('python3 "$(dirname "$0")/code/absent.py"\n')
    row = {
        "public_path": "items/command",
        "public_sha256": hashlib.sha256(command.read_bytes()).hexdigest(),
    }
    (example / "SOURCE.json").write_text(json.dumps({"published_files": [row]}))
    with pytest.raises(ValueError, match="missing bundled command input code/absent.py"):
        validate_published_artifacts(wiki)


@pytest.mark.parametrize(
    ("entry", "source", "citation"),
    [
        (ARCHIVE_ENTRY, "README.md", "1. Gate the run (see Watch out)."),
        (ARCHIVE_ENTRY, "README.md", "   any lever (Watch out), so treat it as a hint."),
        (
            ARCHIVE_ENTRY,
            "README.md",
            "3. Set it on decode only (see Watch out for the prefill side).",
        ),
        (EXAMPLE_ENTRY, "README.md", 'distribution (see "Operating point" in Watch out).'),
        (EXAMPLE_ENTRY, "README.md", "Gate the run (see [Watch out](#watch-out))."),
        (EXAMPLE_ENTRY, "items/command", '# NOT turnkey (README "Watch out"): stage the inputs.'),
    ],
)
def test_watch_out_citation_needs_the_section(tmp_path, entry, source, citation):
    readme = tmp_path / entry / "README.md"
    (readme.parent / "items").mkdir(parents=True)
    body = citation if source == "README.md" else "Run the command."
    readme.write_text(f"# Sample\n\n## Procedure\n\n{body}\n\n## Applicability\n\nScope.\n")
    if source != "README.md":
        (readme.parent / source).write_text(f"#!/bin/bash\n{citation}\n")
    line, owner = (5, "this README") if source == "README.md" else (2, f"{entry}/README.md")
    assert check_watch_out_citations(tmp_path) == [
        f"{entry}/{source}: line {line} cites Watch out, but {owner} has no '## Watch out' section"
    ]
    readme.write_text(readme.read_text().replace("## Applicability", "## Watch out"))
    assert check_watch_out_citations(tmp_path) == []


@pytest.mark.parametrize(
    ("source", "citation", "line"),
    [
        ("README.md", "4. Run the check tool first (Watch out 3).", 3),
        ("items/command", "# The config is the CALIB_STEPS reference (README Watch out 3).", 1),
    ],
)
def test_numbered_watch_out_citation_needs_the_item(tmp_path, source, citation, line):
    example = tmp_path / EXAMPLE_ENTRY
    (example / "items").mkdir(parents=True)
    (example / "items/command").write_text(f"{citation}\n" if source != "README.md" else "true\n")
    readme = example / "README.md"
    lead = f"{citation}\n\n" if source == "README.md" else ""
    traps = "1. First trap.\n   1. A nested detail is not an item.\n2. Second trap.\n"
    readme.write_text(f"# Run\n\n{lead}## Watch out\n\n{traps}")
    owner = "this README" if source == "README.md" else f"{EXAMPLE_ENTRY}/README.md"
    assert check_watch_out_citations(tmp_path) == [
        f"{EXAMPLE_ENTRY}/{source}: line {line} cites Watch out 3, "
        f"but the Watch out section of {owner} has 2 numbered items"
    ]
    readme.write_text(readme.read_text() + "3. Third trap.\n")
    assert check_watch_out_citations(tmp_path) == []


def test_watch_out_prose_headings_and_other_pages_are_not_citations(tmp_path):
    readme = tmp_path / ARCHIVE_ENTRY / "README.md"
    (readme.parent / "items").mkdir(parents=True)
    readme.write_text(
        "# Sample\n\n### Watch out 2: a sub-heading names an item\n\n"
        "Watch out for stale caches; watch out for retries.\n"
        "[See Watch out](../decode/README.md#watch-out) for the decode side.\n"
        "Read its `## Watch out` first; cite an item as `README Watch out 3`.\n"
        "Sections: Purpose / How to run / Result / Environment / Watch out.\n"
        "```text\nsee Watch out 9\n```\n"
    )
    # Only a README-qualified reference in items/command cites the README.
    (readme.parent / "items/command").write_text("# kit defaults (see Watch out)\n")
    assert check_watch_out_citations(tmp_path) == []


def test_shared_placeholder_cannot_stand_in_for_pitfalls(tmp_path):
    placeholder, boilerplate = GENERIC_PITFALLS
    assert hashlib.sha256(f"{placeholder}\n".encode()).hexdigest() == (
        "3956cb0e64fabe48937c7bb8653a794c4ac87cfe4955ea6507538f1fd34a46f8"
    )
    archive = tmp_path / ARCHIVE_ENTRY
    example = tmp_path / EXAMPLE_ENTRY
    for entry in (archive, example):
        (entry / "items").mkdir(parents=True)
    (archive / "items/watchout").write_text(f"{placeholder}\n")
    (archive / "README.md").write_text(f"# Sample\n\n## Applicability\n\n{boilerplate}\n")
    (example / "items/watchout").write_text("1. Duplicate keys fail start-up.\n")
    (example / "README.md").write_text(
        f"# Run\n\n## Watch out\n\n{placeholder}\n\n## Boundary\n\n{boilerplate}\n{placeholder}\n"
    )
    generic = "holds the shared placeholder instead of source-backed pitfalls"
    assert check_generic_pitfalls(tmp_path) == [
        f"{ARCHIVE_ENTRY}/items/watchout: shared placeholder instead of source-backed pitfalls",
        f"{ARCHIVE_ENTRY}/README.md: '## Applicability' {generic}",
        f"{EXAMPLE_ENTRY}/README.md: '## Watch out' {generic}",
        f"{EXAMPLE_ENTRY}/README.md: '## Boundary' {generic}",
    ]
    (archive / "items/watchout").write_text("1. Restart after changing a csv.\n")
    (archive / "README.md").write_text(
        f"# Sample\n\n## Applicability\n\n{boilerplate} Pin the image.\n"
    )
    (example / "README.md").write_text(
        "# Run\n\n## Watch out\n\n1. Keep COMMON on one line.\n\n## Boundary\n\nSingle runs.\n"
    )
    assert check_generic_pitfalls(tmp_path) == []


def test_one_line_backtick_span_does_not_hide_later_headings():
    text = "# T\n\n``` Fatal error ```\n\n## Applicability\n\nBody\n```text\n## Fenced\n```\n"
    assert list(sections(text)) == ["", "Applicability"]


def test_check_reports_watch_out_findings(tmp_path):
    wiki = tmp_path / "wiki"
    shutil.copytree(WIKI / "templates", wiki / "templates")
    entry = wiki / ARCHIVE_ENTRY
    (entry / "items").mkdir(parents=True)
    (entry / "items/watchout").write_text(f"{GENERIC_PITFALLS[0]}\n")
    (entry / "README.md").write_text("# Sample\n\nGate the run (see Watch out).\n")
    findings = check(wiki)
    for message in (
        "items/watchout: shared placeholder instead of source-backed pitfalls",
        "README.md: line 3 cites Watch out, but this README has no '## Watch out' section",
    ):
        assert f"{ARCHIVE_ENTRY}/{message}" in findings


@pytest.mark.parametrize(
    "example",
    [
        "dsv41-calibprof-c320-decode",
        "dsv41-decode-bench-tool-nightly",
        "dsv41-decode-worksets-kfcap",
    ],
)
def test_source_kits_prepare_without_gpu_or_network(tmp_path, example):
    command = next((WIKI / "tasks").glob(f"*/assets/examples/{example}/items/command"))
    work = str(tmp_path / "wiki-artifact")
    env = {"PATH": os.environ["PATH"], "MODE": "prepare", "WORK": work, "OUT": work}
    result = subprocess.run(
        ["bash", str(command)], env=env, text=True, capture_output=True, timeout=20
    )
    assert result.returncode == 0, result.stderr
    assert "Prepared" in result.stdout


def test_nightly_tool_recomputes_unprofiled_step_from_measured_iterations():
    items = (
        WIKI / "tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/items"
    )
    result = subprocess.check_output(
        [
            sys.executable,
            str(items / "codes/regen/step_table.py"),
            str(items / "result/t3g_b32_l128k"),
        ],
        text=True,
    )
    assert "| t3g_b32_l128k | 33.33 | 33.36 | 3.569 | 9.34 | 60 |" in result


def test_published_launch_pins_match_bundled_overrides():
    def verify(obj, parent):
        if isinstance(obj, dict):
            if "relative_path" in obj and "sha256" in obj:
                path = parent / Path(obj["relative_path"]).name
                assert hashlib.sha256(path.read_bytes()).hexdigest() == obj["sha256"], path
            for value in obj.values():
                verify(value, parent)
        elif isinstance(obj, list):
            for item in obj:
                verify(item, parent)

    for launch in (WIKI / "handoffs").rglob("launch.json"):
        verify(json.loads(launch.read_text()), launch.parent)


def test_profiler_build_rejects_unidentified_source_before_configure(tmp_path):
    build = (
        WIKI
        / "tasks/calibprof_server_profile/assets/calibprof_profile.task/kit/node/in_container_build.sh"
    )
    env = {"PATH": os.environ["PATH"], "SRC_SUB": "source", "CALIBPROF_LOCAL_DIR": str(tmp_path)}
    result = subprocess.run(
        ["bash", str(build)], env=env, text=True, capture_output=True, timeout=5
    )
    assert result.returncode != 0 and "SRC_SHA256" in result.stderr
    assert not (tmp_path / "build").exists()
