# SPDX-License-Identifier: Apache-2.0
"""Protect original experiment identities and the recovery inventory."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from route_records import (  # noqa: E402
    MISSING_HANDOFF_TAG,
    validate_missing_handoffs,
    validate_provenance,
)


@pytest.fixture
def record():
    name = "experiments/results.md"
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
                    "path": name,
                    "lines": "10-15",
                    "path_sha256": hashlib.sha256(name.encode()).hexdigest(),
                    "sha256": "a" * 64,
                    "revision": "b" * 40,
                }
            ],
        },
    }


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("path", "/absolute", "repository-relative"),
        ("path", "../other", "repository-relative"),
        ("path", ".", "repository-relative"),
        ("path", "different/valid.md", "digest or redaction"),
        ("path_redacted", True, "digest or redaction"),
        ("path_redacted", 1, "digest or redaction"),
        ("sha256", "not-a-digest", "file digest"),
        ("lines", "", "incomplete original"),
        ("revision", "main", "source revision"),
    ],
)
def test_original_file_identity(record, tmp_path, field, value, error):
    validate_provenance(record, tmp_path, {"case"})
    record["provenance"]["source_files"][0][field] = value
    with pytest.raises(ValueError, match=error):
        validate_provenance(record, tmp_path, {"case"})


def test_redacted_path_omits_reversible_digest(record, tmp_path):
    source = record["provenance"]["source_files"][0]
    # The original path's digest would let a reader recover a host name by enumeration.
    source.update(path="alias/results.md", path_redacted=True)
    with pytest.raises(ValueError, match="redacted alias omits path_sha256"):
        validate_provenance(record, tmp_path, {"case"})
    del source["path_sha256"]
    validate_provenance(record, tmp_path, {"case"})


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("run_ids", [], "run IDs"),
        ("run_ids", ["same", "same"], "run IDs"),
        ("source_records", ["alias", "alias"], "source aliases"),
        ("source_files", [], "original source files"),
        ("handoff_status", "missing", "also declares"),
        ("handoff_status", "unknown", "unknown original"),
    ],
)
def test_experiment_identity(record, tmp_path, field, value, error):
    record["provenance"][field] = value
    with pytest.raises(ValueError, match=error):
        validate_provenance(record, tmp_path, {"case"})


def test_missing_handoff_still_requires_qualification(record, tmp_path):
    with pytest.raises(ValueError, match="unknown experiment Handoff"):
        validate_provenance(record, tmp_path, set())
    del record["handoff"]
    record["provenance"]["handoff_status"] = "missing"
    validate_provenance(record, tmp_path, set())
    del record["quality_evidence"]
    with pytest.raises(ValueError, match="experiment scope"):
        validate_provenance(record, tmp_path, set())


def test_recovery_names_the_original_runs(tmp_path):
    source = {"path": "graph/source-coverage/source.json", "locator": "entry"}
    item = {"id": "positive", "tags": [MISSING_HANDOFF_TAG], "source": source}
    routes = {"route": {"experiences": [item]}}
    row = {
        "relationship": "route",
        "experience": item["id"],
        "source": source,
        "run": "baseline, candidate",
        "missing": ["raw samples"],
        "checked": ["original repository"],
    }
    inventory = tmp_path / "graph/missing-handoffs.json"
    inventory.parent.mkdir()
    inventory.write_text(json.dumps({"schema_version": 1, "records": [row]}))
    key = (source["path"], source["locator"])
    validate_missing_handoffs(routes, tmp_path, {key: ["baseline", "candidate"]})
    with pytest.raises(ValueError, match="recovery run mismatch"):
        validate_missing_handoffs(routes, tmp_path, {key: ["unrelated"]})
