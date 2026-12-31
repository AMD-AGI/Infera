# SPDX-License-Identifier: Apache-2.0
"""Check projected gzip streams independently of their individual member hashes."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_wiki import validate_published_artifacts  # noqa: E402


def publish(entry, name, payload):
    target = entry / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return {"public_path": name, "public_sha256": hashlib.sha256(payload).hexdigest()}


def test_split_gzip_preserves_member_order_and_full_projection(tmp_path):
    entry = tmp_path / "handoffs/model/example"
    parts = ["content/log.part001-of-002.gz", "content/log.part002-of-002.gz"]
    stream = {
        "logical_path": "content/log.gz",
        "gzip_parts": parts,
        "uncompressed_sha256": hashlib.sha256(b"first\nsecond\n").hexdigest(),
    }
    files = [
        publish(entry, name, gzip.compress(data))
        for name, data in zip(parts, (b"first\n", b"second\n"))
    ]

    def verify(records, published=files):
        (entry / "SOURCE.json").write_text(
            json.dumps({"source_files": records, "published_files": published})
        )
        return validate_published_artifacts(tmp_path)

    assert verify([stream]) == 2
    for invalid in (list(reversed(parts)), parts[:1], [parts[0], parts[0]], None):
        with pytest.raises(ValueError, match="unordered gzip_parts"):
            verify([{**stream, "gzip_parts": invalid}])
    with pytest.raises(ValueError, match="undeclared gzip member"):
        verify([stream], files[:1])
    with pytest.raises(ValueError, match="without a logical stream"):
        verify([])
    with pytest.raises(ValueError, match="duplicate logical_path"):
        verify([stream, stream])
    with pytest.raises(ValueError, match="invalid uncompressed_sha256"):
        verify([{**stream, "uncompressed_sha256": None}])
    # A re-hashed but replaced member must still fail the original logical digest.
    files[1] = publish(entry, parts[1], gzip.compress(b"changed\n"))
    with pytest.raises(ValueError, match="uncompressed SHA-256 mismatch"):
        verify([stream])


def test_single_gzip_validates_optional_projection_digest(tmp_path):
    entry = tmp_path / "handoffs/model/example"
    path = "content/summary.json.gz"
    compressed = gzip.compress(b"{}")

    def verify(data, **fields):
        row = publish(entry, path, data)
        (entry / "SOURCE.json").write_text(json.dumps({"source_files": [{**row, **fields}]}))
        return validate_published_artifacts(tmp_path)

    digest = hashlib.sha256(b"{}").hexdigest()
    assert verify(compressed) == 1
    assert verify(compressed, uncompressed_sha256=digest) == 1
    with pytest.raises(ValueError, match="uncompressed SHA-256 mismatch"):
        verify(compressed, uncompressed_sha256="0" * 64)
    with pytest.raises(ValueError, match="invalid gzip member"):
        verify(compressed[:-2], uncompressed_sha256=digest)
