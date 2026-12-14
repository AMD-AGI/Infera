###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The GEMM backend loads Origami's compiled module, not the package around it.

``import origami`` also imports the package's PyTorch selectors, and torch with
them: about two seconds in every process that prices a GEMM, for classes the
backend never touches. Loading the compiled module on its own must give the
backend the very same model, and any install that is not laid out the way the
shortcut expects must behave exactly as it did with the ordinary import.

Each case runs in an interpreter of its own, since what is being tested is
what a process has imported.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

import infera

from .conftest import requires_origami

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(infera.__file__)))

_PROBE = """
import json, sys
sys.path[:0] = json.loads(sys.argv[1])
from infera.projection.core.projection.simulation_backends import origami_backend as ob
ob._ORIGAMI_EXTENSION_ONLY = json.loads(sys.argv[2])
report = {"available": ob._try_import_origami()}
report["module"] = getattr(ob._origami, "__name__", None)
report["imported"] = sorted(m for m in ("origami", "origami.origami", "torch") if m in sys.modules)
"""

_GEMMS = """
rows = []
for arch in ("mi355x", "mi325x", "mi300x", "gfx950"):
    backend = ob.OrigamiGEMMBackend(gpu_arch=arch)
    for dtype in ("bf16", "fp8", "mxfp4", "fp16", "fp4"):
        for m, n, k in ((1, 4096, 4096), (8, 4096, 16384), (512, 8192, 1024), (32768, 2880, 5120)):
            for extra in ({}, {"batch": 8}, {"trans_a": True}, {"trans_b": True}):
                r = backend.simulate_gemm(m=m, n=n, k=k, dtype=dtype, **extra)
                rows.append([r.forward_time_ms.hex(), r.tflops.hex(), repr(r.metadata)])
report["gemms"] = rows
"""

_REIMPORT = """
import origami
report["same_objects"] = all(getattr(origami, a) is getattr(ob._origami, a) for a in ob._ORIGAMI_API)
report["backend_module_kept"] = ob._origami is sys.modules["origami.origami"]
"""


def _run_probe(*, extension_only=True, before="", extra="", first_on_path=()):
    code = before + _PROBE + extra + "\nprint('REPORT' + json.dumps(report))\n"
    env = {**os.environ, "PYTHONPATH": _REPO}
    for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env[var] = ""  # the model is analytical; nothing here needs a device
    return subprocess.run(
        [sys.executable, "-c", code, json.dumps(list(first_on_path)), json.dumps(extension_only)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )


def _probe(**how):
    proc = _run_probe(**how)
    assert proc.returncode == 0, proc.stderr
    printed, _, report = proc.stdout.rpartition("REPORT")
    return json.loads(report), printed


def _fake_package(tmp_path, init_source):
    pkg = tmp_path / "origami"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent(init_source))
    return [str(tmp_path)]


def test_the_backend_loads_origami_without_torch():
    requires_origami()
    report, _ = _probe()
    assert report["available"] is True
    assert report["module"] == "origami.origami"
    assert report["imported"] == ["origami.origami"]


def test_every_gemm_is_priced_as_through_the_package():
    requires_origami()
    direct, direct_printed = _probe(extra=_GEMMS)
    packaged, packaged_printed = _probe(extra=_GEMMS, extension_only=False)
    assert packaged["module"] == "origami"  # the comparison really is against the ordinary import
    assert len(direct["gemms"]) == 320
    assert direct["gemms"] == packaged["gemms"]
    assert direct_printed == packaged_printed


def test_a_later_import_of_the_package_reuses_the_loaded_module():
    requires_origami()
    pytest.importorskip("torch")
    report, _ = _probe(extra=_REIMPORT)
    assert report["same_objects"] is True
    assert report["backend_module_kept"] is True


def test_the_package_already_imported_is_used_as_is():
    requires_origami()
    report, _ = _probe(before="import origami\n")
    assert report["available"] is True
    assert report["module"] == "origami"


def test_a_package_with_no_compiled_module_is_imported_the_ordinary_way(tmp_path):
    path = _fake_package(
        tmp_path,
        """
        def select_config(*args): ...
        def get_hardware_for_arch(*args): ...
        """,
    )
    report, _ = _probe(first_on_path=path)
    assert report == {"available": True, "module": "origami", "imported": ["origami"]}


def test_a_pure_python_module_of_that_name_is_not_taken_for_the_extension(tmp_path):
    path = _fake_package(
        tmp_path,
        """
        from .origami import select_config, get_hardware_for_arch
        """,
    )
    (tmp_path / "origami" / "origami.py").write_text(
        "def select_config(*args): ...\ndef get_hardware_for_arch(*args): ...\n"
    )
    report, _ = _probe(first_on_path=path)
    assert report["available"] is True
    assert report["module"] == "origami"


def test_an_unrelated_project_of_the_same_name_is_still_turned_down(tmp_path):
    path = _fake_package(tmp_path, "def fold(paper): ...\n")
    for extension_only in (True, False):
        report, _ = _probe(first_on_path=path, extension_only=extension_only)
        assert report == {"available": False, "module": None, "imported": ["origami"]}


def test_a_package_that_fails_to_import_is_reported_missing_as_before(tmp_path):
    path = _fake_package(tmp_path, "raise ImportError('libamdhip64.so.7: cannot open')\n")
    for extension_only in (True, False):
        report, _ = _probe(first_on_path=path, extension_only=extension_only)
        assert report == {"available": False, "module": None, "imported": []}


def test_any_other_import_error_still_propagates(tmp_path):
    # Only ImportError ever meant "not installed"; the shortcut must not widen that.
    path = _fake_package(tmp_path, "raise OSError('a shared library is missing')\n")
    for extension_only in (True, False):
        proc = _run_probe(first_on_path=path, extension_only=extension_only)
        assert proc.returncode == 1
        assert proc.stderr.rstrip().endswith("OSError: a shared library is missing")
