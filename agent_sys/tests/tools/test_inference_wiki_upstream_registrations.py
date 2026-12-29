"""Keep the Wiki's registrations of unchanged upstream files complete.

A Handoff does not ship a file that exists unchanged in a public upstream repository. Its
SOURCE.json source row registers the file instead: the repository, the full commit and the path,
or for an unchanged upstream diff the base commit and the paths of ``git diff <base> <head>``.
The row keeps the original's ``source_sha256`` and ships nothing, and the Handoff README names
the commit so that a reader can fetch the file. Standard library only.
"""

import json
import re
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
REPOSITORY = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+")
COMMIT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def registrations():
    rows = []
    for manifest in sorted(WIKI.glob("handoffs/*/*/SOURCE.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for row in data.get("source_files", []):
            if "upstream_revision" in row:
                rows.append((manifest.parent, row))
    return rows


def label(case):
    handoff, row = case
    return f"{handoff.name}:{row['source_path'].rsplit('/', 1)[-1]}"


def test_the_wiki_has_registrations():
    assert len(registrations()) >= 15


@pytest.mark.parametrize("case", registrations(), ids=label)
def test_registration_is_complete_and_visible(case):
    handoff, row = case
    assert "public_path" not in row and "public_sha256" not in row
    assert REPOSITORY.fullmatch(row["upstream_repository"])
    assert COMMIT.fullmatch(row["upstream_revision"])
    assert DIGEST.fullmatch(row["source_sha256"])
    if "upstream_paths" in row:
        assert COMMIT.fullmatch(row["upstream_base_revision"])
        paths = row["upstream_paths"]
        assert "upstream_path" not in row
    else:
        paths = [row["upstream_path"]]
    assert paths and all(
        isinstance(path, str) and path and not path.startswith("/") and ".." not in path.split("/")
        for path in paths
    )
    readme = (handoff / "README.md").read_text(encoding="utf-8")
    assert row["upstream_revision"] in readme, "README does not name the registered commit"
