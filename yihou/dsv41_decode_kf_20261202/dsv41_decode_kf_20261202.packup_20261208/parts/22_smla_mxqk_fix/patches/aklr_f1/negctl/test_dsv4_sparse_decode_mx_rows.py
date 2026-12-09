# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""dsv4_sparse_decode@1.0's schemas send no workload row to the scaled-MFMA Q.K path (kernel.py _MX_QK_ROWS): at rows
180, 192, 240 it missed the output's error bound (SQNR ~5 dB of 25), so until it is fixed every row takes the bf16 Q.K."""

import ast
import json
import pathlib

import pytest

OP = pathlib.Path(__file__).parents[4] / "aklr/plugins/sglang/layers/sparse_mla/impls/triton"
SCHEMAS = sorted(OP.glob("dsv4_sparse_decode_*/*.json"))


def mx_rows(kernel_source):
    tree = ast.parse(kernel_source)
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "_MX_QK_ROWS" for t in n.targets))
    return eval(compile(ast.Expression(node.value), "kernel.py", "eval"), {"frozenset": frozenset})  # literal only


def test_schemas_found():
    assert len(SCHEMAS) == 2


@pytest.mark.parametrize("path", SCHEMAS, ids=lambda p: p.parent.name)
def test_no_workload_row_takes_mx_qk(path):
    schema = json.loads(path.read_text())
    kernel = next(s["content"] for s in schema["kernel"]["sources"] if s["path"] == "kernel.py")
    rows = {w["axes"]["n_tokens"] for w in schema["workloads"]}
    assert {180, 192, 240} <= rows
    assert not mx_rows(kernel) & rows
