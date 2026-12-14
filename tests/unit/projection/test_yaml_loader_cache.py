###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The config loader is fast because it parses with libyaml and remembers what it parsed.

Neither may change what a config means. A sweep reads the same preset files for
every point, so a loader that handed out a shared document, served a stale one,
or resolved a value differently from the pure-Python loader would move every
projection built on it without any of them failing.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

import infera.projection as projection_pkg
from infera.projection.core.config import yaml_loader
from infera.projection.core.config.yaml_loader import _load_yaml, parse_yaml

_PKG = Path(projection_pkg.__file__).resolve().parent


def _reference(path) -> object:
    with open(path) as f:
        return yaml.load(f, Loader=yaml.SafeLoader)


def _same(a, b) -> bool:
    """Equal in value *and* type all the way down: 1 is not 1.0 is not True."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _shipped_yaml() -> list[Path]:
    return sorted(p for p in _PKG.rglob("*.yaml") if "__pycache__" not in p.parts)


def test_every_shipped_config_parses_as_the_reference_loader_does():
    files = _shipped_yaml()
    assert len(files) > 100, "the shipped presets were not found"
    different = [
        str(p.relative_to(_PKG)) for p in files if not _same(_load_yaml(str(p)), _reference(p))
    ]
    assert not different, f"fast loader disagrees with yaml.SafeLoader on: {different[:5]}"


def test_a_caller_cannot_reach_the_cached_document(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("modules:\n  model:\n    layers: [1, 2, 3]\n    name: base\n")
    first = _load_yaml(str(p))
    first["modules"]["model"]["layers"].append(99)
    first["modules"]["injected"] = True
    assert _load_yaml(str(p)) == {"modules": {"model": {"layers": [1, 2, 3], "name": "base"}}}


def test_a_file_rewritten_in_place_is_read_again(tmp_path):
    # Same path, same size, same timestamps: only the content tells them apart.
    p = tmp_path / "c.yaml"
    p.write_text("tp: 1\n")
    st = p.stat()
    assert _load_yaml(str(p)) == {"tp": 1}
    p.write_text("tp: 8\n")
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert p.stat().st_size == st.st_size and p.stat().st_mtime_ns == st.st_mtime_ns
    assert _load_yaml(str(p)) == {"tp": 8}


def test_environment_is_resolved_on_every_parse(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text("tp: ${_YL_TEST_TP:1}\nname: m-${_YL_TEST_TP:1}\n")
    monkeypatch.delenv("_YL_TEST_TP", raising=False)
    assert parse_yaml(str(p)) == {"tp": 1, "name": "m-1"}
    monkeypatch.setenv("_YL_TEST_TP", "8")
    assert parse_yaml(str(p)) == {"tp": 8, "name": "m-8"}
    monkeypatch.delenv("_YL_TEST_TP")
    assert parse_yaml(str(p)) == {"tp": 1, "name": "m-1"}


def test_extends_sees_an_edited_parent(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\nnested:\n  x: 1\n  y: 2\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends:\n  - base.yaml\nnested:\n  y: 20\n")
    assert parse_yaml(str(child)) == {"a": 1, "nested": {"x": 1, "y": 20}}
    (tmp_path / "base.yaml").write_text("a: 2\nnested:\n  x: 1\n  y: 2\n")
    assert parse_yaml(str(child)) == {"a": 2, "nested": {"x": 1, "y": 20}}


def test_scalars_resolve_as_the_reference_loader_resolves_them(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "ints: [1, -2, 0x10, 0o17, 017, 1_000]\n"
        "floats: [1.5, 1e5, 1.0e-5, .5, .inf, -.inf]\n"
        "bools: [yes, No, on, off, true, False]\n"
        "nulls: [~, null, ]\n"
        "strs: ['1', \"yes\", 1e5x, 1.2.3, tp8ep8]\n"
        "date: 2026-01-02\n"
        "anchor: &a {k: [1, 2]}\n"
        "alias: *a\n"
        "block: |\n  line one\n  line two\n"
        "folded: >\n  one\n  two\n"
    )
    assert _same(_load_yaml(str(p)), _reference(p))


def test_malformed_yaml_fails_exactly_as_before(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("a: [1, 2\nb: {unclosed\n")
    with pytest.raises(yaml.YAMLError) as ref:
        _reference(p)
    with pytest.raises(yaml.YAMLError) as got:
        _load_yaml(str(p))
    assert type(got.value) is type(ref.value)
    assert str(got.value) == str(ref.value)
    assert "bad.yaml" in str(got.value)


def test_empty_file_is_still_rejected_by_parse_yaml(tmp_path):
    p = tmp_path / "empty.yaml"
    p.write_text("")
    assert _load_yaml(str(p)) is None
    with pytest.raises(ValueError, match="empty or invalid"):
        parse_yaml(str(p))


def test_the_parse_cache_is_bounded():
    assert yaml_loader._parse_text.cache_info().maxsize == 512
