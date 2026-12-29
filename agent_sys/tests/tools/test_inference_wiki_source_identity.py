"""Pin the Wiki's source-identity contracts.

Knowledge aliases in ledger provenance, route context tags backed by rated experiences,
declared Handoffs in the recovery inventory, redacted original locators without reversible
path digests, result locator line ranges and the pinned original experiment revisions.
"""

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from check_wiki import (  # noqa: E402
    line_spans,
    validate_source_manifests,
    validate_versions,
    verify_original_sources,
)
from route_records import (  # noqa: E402
    MISSING_HANDOFF_TAG,
    load_routes,
    validate_missing_handoffs,
    validate_provenance,
    validate_routes,
)

REVISION = "c" * 40
DIGEST = "d" * 64


def original_record(path="experiments/results.md"):
    return {
        "id": "experiment",
        "description": "Measured component latency",
        "context": "single-rank replay",
        "comparator": "stock path",
        "quality_evidence": "exact output comparison",
        "handoff": "case",
        "provenance": {
            "source_records": [],
            "handoff_status": "canonical",
            "run_ids": ["control", "candidate"],
            "source_files": [
                {
                    "path": path,
                    "lines": "10-15",
                    "path_sha256": hashlib.sha256(path.encode()).hexdigest(),
                    "sha256": DIGEST,
                    "revision": REVISION,
                }
            ],
        },
    }


@pytest.mark.parametrize(
    ("aliases", "valid"),
    [
        ([], True),
        (["pr21-O21"], True),
        (["pr21-M15", "pr21-U16", "pr23-KV37a"], True),
        (["PR21 O21 deployable AMD recipe"], False),
        (["dsv41-host-kv-pool-expansion"], False),
        (["pr21-O18-traffic-class-microbench"], False),
        (["pr21-m17"], False),
        (["pr21-M17", "pr21-M17"], False),
    ],
)
def test_source_records_hold_only_knowledge_aliases(tmp_path, aliases, valid):
    record = original_record()
    record["provenance"]["source_records"] = aliases
    if valid:
        validate_provenance(record, tmp_path, {"case"})
    else:
        with pytest.raises(ValueError, match="Knowledge source aliases"):
            validate_provenance(record, tmp_path, {"case"})


def test_redacted_original_path_publishes_no_path_digest(tmp_path):
    record = original_record()
    item = record["provenance"]["source_files"][0]
    item.update(path="experiments/node-001/results.md", path_redacted=True)
    with pytest.raises(ValueError, match="redacted alias omits path_sha256"):
        validate_provenance(record, tmp_path, {"case"})
    del item["path_sha256"]
    validate_provenance(record, tmp_path, {"case"})
    item["path_redacted"] = False
    with pytest.raises(ValueError, match="digest or redaction flag mismatch"):
        validate_provenance(record, tmp_path, {"case"})


def write_ledger_and_versions(wiki, aliases, revisions, pins, prs=(21,)):
    ledger = wiki / "graph/source-coverage/expert.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": f"row-{index}",
            "provenance": {
                "source_records": aliases,
                "source_files": [{"path": "contributor/run.md", "revision": revision}],
            },
        }
        for index, revision in enumerate(revisions)
    ]
    ledger.write_text(json.dumps({"source_reviews": [{"pr": pr} for pr in prs], "records": rows}))
    entry = {"timestamp": "2026-12-18T10:07:36Z", "knowledge_prs": sorted(prs)}
    if pins is not None:
        entry["original_sources"] = pins
    (wiki / "versions.json").write_text(json.dumps([entry]))


def test_alias_names_an_adopted_knowledge_pr(tmp_path):
    pins = [{"source": "run records", "revision": REVISION}]
    write_ledger_and_versions(tmp_path, ["pr21-O21"], [REVISION], pins)
    validate_versions(tmp_path)
    write_ledger_and_versions(tmp_path, ["pr22-O21"], [REVISION], pins)
    with pytest.raises(ValueError, match=r"absent from current adoption list: \[22\]"):
        validate_versions(tmp_path)


@pytest.mark.parametrize(
    ("pins", "message"),
    [
        (None, "must pin exactly"),
        ([{"source": "run records", "revision": "e" * 40}], "must pin exactly"),
        ([], "unique source and revision pins"),
        ([{"source": "run records", "revision": "main"}], "unique source and revision pins"),
        ([{"branch": "dev/run", "revision": REVISION}], "unique source and revision pins"),
        ([{"source": " ", "revision": REVISION}], "unique source and revision pins"),
        (
            [{"source": "run records", "revision": REVISION, "date": "2026-12-18"}],
            "unique source and revision pins",
        ),
        (
            [
                {"source": "run records", "revision": REVISION},
                {"source": "other records", "revision": REVISION},
            ],
            "unique source and revision pins",
        ),
    ],
)
def test_current_entry_pins_exactly_the_cited_original_revisions(tmp_path, pins, message):
    write_ledger_and_versions(
        tmp_path, [], [REVISION], [{"source": "run records", "revision": REVISION}]
    )
    validate_versions(tmp_path)
    write_ledger_and_versions(tmp_path, [], [REVISION], pins)
    with pytest.raises(ValueError, match=message):
        validate_versions(tmp_path)


def test_published_adoption_ledger_pins_the_ledger_revisions():
    versions = json.loads((WIKI / "versions.json").read_text(encoding="utf-8"))
    pinned = {pin["revision"] for pin in versions[0]["original_sources"]}
    cited = {
        item["revision"]
        for ledger in (WIKI / "graph/source-coverage").glob("*.json")
        for row in json.loads(ledger.read_text(encoding="utf-8"))["records"]
        for item in row.get("provenance", {}).get("source_files", [])
    }
    assert pinned == cited
    validate_versions(WIKI)


def test_route_context_tags_need_a_rated_experience():
    routes = load_routes(WIKI)
    route = copy.deepcopy(routes["decode-tokenizer-worker-scaling"])
    validate_routes({route["id"]: route}, WIKI)
    route["tags"] = sorted(route["tags"] + ["workload:random"])
    with pytest.raises(ValueError, match=r"without a rated experience: \['workload:random'\]"):
        validate_routes({route["id"]: route}, WIKI)
    route["experiences"][0]["tags"].append("workload:random")
    validate_routes({route["id"]: route}, WIKI)


def inventory_case(tmp_path, note=None):
    source = {"path": "graph/source-coverage/source.json", "locator": "entry"}
    item = {"id": "positive", "tags": [MISSING_HANDOFF_TAG], "source": source}
    record = {
        "relationship": "route",
        "experience": "positive",
        "source": source,
        "run": "baseline, candidate",
        "missing": ["raw samples"],
        "checked": ["original repository"],
    }
    if note is not None:
        record["declared_handoff"] = note
    inventory = tmp_path / "graph/missing-handoffs.json"
    inventory.parent.mkdir(exist_ok=True)
    inventory.write_text(json.dumps({"schema_version": 1, "records": [record]}))
    return {"route": {"experiences": [item]}}, (source["path"], source["locator"])


def test_recovery_inventory_reconciles_the_declared_handoff(tmp_path):
    routes, key = inventory_case(tmp_path)
    runs = {key: ["baseline", "candidate"]}
    validate_missing_handoffs(routes, tmp_path, runs, {})
    with pytest.raises(ValueError, match="declares Handoff diagnosis; link it"):
        validate_missing_handoffs(routes, tmp_path, runs, {key: "diagnosis"})
    reason = "It retains only the diagnostic arm; the rated comparison is not in it."
    routes, key = inventory_case(tmp_path, {"handoff": "diagnosis", "reason": reason})
    validate_missing_handoffs(routes, tmp_path, runs, {key: "diagnosis"})
    with pytest.raises(ValueError, match="declares Handoff other"):
        validate_missing_handoffs(routes, tmp_path, runs, {key: "other"})
    with pytest.raises(ValueError, match="names a Handoff its source does not declare"):
        validate_missing_handoffs(routes, tmp_path, runs, {})
    routes, key = inventory_case(tmp_path, {"handoff": "diagnosis", "reason": " "})
    with pytest.raises(ValueError, match="declares Handoff diagnosis"):
        validate_missing_handoffs(routes, tmp_path, runs, {key: "diagnosis"})


def test_published_inventory_states_each_declared_handoff_gap():
    inventory = json.loads((WIKI / "graph/missing-handoffs.json").read_text(encoding="utf-8"))
    ledgers = {
        ledger.relative_to(WIKI).as_posix(): {
            row["id"]: row for row in json.loads(ledger.read_text(encoding="utf-8"))["records"]
        }
        for ledger in (WIKI / "graph/source-coverage").glob("*.json")
    }
    for record in inventory["records"]:
        row = ledgers.get(record["source"]["path"], {}).get(record["source"]["locator"], {})
        declared = row.get("handoff")
        assert record.get("declared_handoff", {}).get("handoff") == declared, record["experience"]


def write_manifest(wiki, rows, locators):
    handoff = wiki / "handoffs/model/run"
    (handoff / "content").mkdir(parents=True, exist_ok=True)
    (handoff / "SOURCE.json").write_text(json.dumps({"source_files": rows}))
    (handoff / "content/result.json").write_text(json.dumps({"source_locators": locators}))


def manifest_row(path, **fields):
    row = {
        "source_revision": REVISION,
        "source_path": path,
        "source_path_sha256": hashlib.sha256(path.encode()).hexdigest(),
        "source_sha256": DIGEST,
        "source_bytes": 10,
    }
    row.update(fields)
    return {key: value for key, value in row.items() if value is not None}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"source_revision": "deadbeef"}, "invalid original source identity"),
        ({"source_sha256": "not-a-sha256-digest"}, "invalid original source identity"),
        ({"source_bytes": -5}, "invalid original source identity"),
        ({"source_path": "../outside.txt"}, "invalid original source identity"),
        ({"source_path_sha256": "e" * 64}, "source path digest mismatch"),
        ({"source_path_redacted": True}, "source path digest mismatch"),
        ({"source_path_redacted": 1, "source_path_sha256": None}, "source path digest mismatch"),
    ],
)
def test_manifest_source_rows_are_checked(tmp_path, change, message):
    write_manifest(tmp_path, [manifest_row("contributor/run/log.txt")], [])
    assert validate_source_manifests(tmp_path) == 1
    write_manifest(tmp_path, [manifest_row("contributor/run/log.txt", **change)], [])
    with pytest.raises(ValueError, match=message):
        validate_source_manifests(tmp_path)


def test_result_locators_mark_the_manifest_aliases(tmp_path):
    alias = "contributor/node-001/log.txt"
    rows = [
        manifest_row(alias, source_path_redacted=True, source_path_sha256=None),
        manifest_row("contributor/run/summary.txt"),
    ]
    locator = {"revision": REVISION, "path": alias, "lines": "1-8"}
    write_manifest(tmp_path, rows, [locator])
    with pytest.raises(ValueError, match="must set path_redacted exactly"):
        validate_source_manifests(tmp_path)
    locator["path_redacted"] = True
    write_manifest(tmp_path, rows, [locator])
    assert validate_source_manifests(tmp_path) == 3
    plain = {"revision": REVISION, "path": "contributor/run/summary.txt", "lines": "1-8"}
    write_manifest(tmp_path, rows, [locator, dict(plain, path_redacted=True)])
    with pytest.raises(ValueError, match="must set path_redacted exactly"):
        validate_source_manifests(tmp_path)
    for lines in ("0-3", "9-2", "L-4"):
        write_manifest(tmp_path, rows, [locator, dict(plain, lines=lines)])
        with pytest.raises(ValueError, match="invalid line selector"):
            validate_source_manifests(tmp_path)


def test_line_selector_forms():
    assert line_spans("L10-L15, 20,30-end") == [(10, 15), (20, 20), (30, None)]
    assert line_spans("total_isl, total_osl, benchmark_duration") is None
    assert line_spans("full report") is None


def test_published_manifests_and_result_locators_validate():
    assert validate_source_manifests(WIKI) > 0


def git(repository, *args):
    return subprocess.run(
        ["git", "-C", str(repository), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def test_source_verification_reports_unmarked_aliases_and_line_overruns(tmp_path):
    repository = tmp_path / "source"
    (repository / "contributor/run-host-a").mkdir(parents=True)
    report = repository / "contributor/run-host-a/report.txt"
    report.write_text("one\ntwo\nthree\n")
    git(repository, "init", "-q")
    git(repository, "add", "-A")
    git(repository, "-c", "user.name=t", "-c", "user.email=t@localhost", "commit", "-qm", "x")
    revision = git(repository, "rev-parse", "HEAD")
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    original = "contributor/run-host-a/report.txt"
    alias = "contributor/run-node-001/report.txt"
    wiki = tmp_path / "wiki"

    def manifest(path, lines, **flags):
        row = {
            "source_revision": revision,
            "source_path": path,
            "source_sha256": digest,
            "source_bytes": report.stat().st_size,
        }
        row.update(flags)
        locator = {"revision": revision, "path": path, "lines": lines}
        if flags:
            locator["path_redacted"] = True
        write_manifest(wiki, [row], [locator])

    manifest(original, "1-3")
    assert verify_original_sources(wiki, repository) == ([], 2, 0)
    manifest(original, "1-4")
    findings, _, _ = verify_original_sources(wiki, repository)
    assert findings == [
        f"handoffs/model/run/content/result.json: lines 1-4 exceed the 3 lines of {original}"
    ]
    manifest(alias, "2-3")
    findings, _, _ = verify_original_sources(wiki, repository)
    assert len(findings) == 2 and all("is absent at" in finding for finding in findings)
    manifest(alias, "2-3", source_path_redacted=True)
    assert verify_original_sources(wiki, repository) == ([], 2, 0)
    manifest(alias, "2-9", source_path_redacted=True)
    findings, _, _ = verify_original_sources(wiki, repository)
    assert findings == [
        f"handoffs/model/run/content/result.json: lines 2-9 exceed the 3 lines of {alias}"
    ]
    findings, verified, skipped = verify_original_sources(wiki, tmp_path / "missing")
    assert (findings, verified, skipped) == ([], 0, 2)


def available(repository, revision):
    return (
        subprocess.run(
            ["git", "-C", str(repository), "cat-file", "-e", f"{revision}^{{commit}}"],
            capture_output=True,
        ).returncode
        == 0
    )


def test_published_original_locators_verify_against_the_pinned_revisions():
    """Runs only where the pinned original revisions are present, e.g. a full clone."""
    repository = os.environ.get("INFERENCE_WIKI_SOURCE_REPOSITORY", str(WIKI))
    versions = json.loads((WIKI / "versions.json").read_text(encoding="utf-8"))
    pins = [pin["revision"] for pin in versions[0]["original_sources"]]
    if not all(available(repository, revision) for revision in pins):
        pytest.skip("the pinned original revisions are not in this checkout")
    findings, verified, _ = verify_original_sources(WIKI, repository)
    assert not findings, "\n".join(findings)
    assert verified
