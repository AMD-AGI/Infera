###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""A named kernel priced at a fraction of what it takes today.

``--ceiling-kernel-target scale`` with ``--ceiling-kernel-scale S`` prices the kernels
``--ceiling-kernel-ops`` names at ``S`` of today's time, never under their floor: what
a technique whose effect was measured on some stack would do to this step. A kernel
can be named down to a field of its calls (``OP@KEY=VALUE``), which is how attention
over a window and over the whole context are told apart.
"""

from __future__ import annotations

import pytest

from infera.projection.core.projection.inference_projection import step_mix as sm
from infera.projection.core.projection.inference_projection.ceiling import check_bound
from infera.projection.core.projection.training_config import InferenceRequestConfig

from .test_directions import ROWS, TODAY


def test_a_technique_s_measured_effect_is_a_fraction_of_today_and_no_less_than_the_floor():
    kernel = ("kernel",)
    gemm = sm.Scope(kernel_ops=("engine:attn_o",), target="scale", scale=0.75)
    assert sm.ceiling_us(ROWS, kernel, scope=gemm) == pytest.approx(TODAY - 40.0 + 30.0)
    # Never under the kernel's floor (10 us a call): a quarter of today is priced at the floor.
    deep = sm.Scope(kernel_ops=("engine:attn_o",), target="scale", scale=0.25)
    assert sm.ceiling_us(ROWS, kernel, scope=deep) == pytest.approx(TODAY - 40.0 + 20.0)
    # A kernel with no floor known can be priced as gone; the rest of the step runs as today.
    gone = sm.Scope(kernel_ops=("engine_fill",), target="scale", scale=0.0)
    assert sm.ceiling_us(ROWS, kernel, scope=gone) == TODAY - 8.0
    assert sm.ceiling_us(ROWS, kernel, scope=sm.Scope(("nothing",), (), "scale", 0.5)) == TODAY

    req = InferenceRequestConfig(
        projection_bound="ceiling",
        ceiling_levers=("kernel",),
        ceiling_kernel_ops=("attn_o",),
        ceiling_kernel_target="scale",
        ceiling_kernel_scale=0.5,
    )
    check_bound(req, benchmark=False)
    assert req.ceiling_scoped("kernel")
    for bad in ({"ceiling_kernel_scale": 1.5}, {"ceiling_kernel_ops": ()}):
        with pytest.raises(ValueError):
            check_bound(
                InferenceRequestConfig(
                    **{
                        "projection_bound": "ceiling",
                        "ceiling_kernel_ops": ("attn_o",),
                        "ceiling_kernel_target": "scale",
                        "ceiling_kernel_scale": 0.5,
                        **bad,
                    }
                ),
                benchmark=False,
            )


def test_a_kernel_can_be_named_by_a_field_of_its_calls():
    full = {"pool": "engine", "kind": "attention", "op": "attn_decode", "window": 0}
    swa = {"pool": "engine", "kind": "attention", "op": "attn_decode", "window": 2048}
    bare = {"pool": "engine", "kind": "attention", "op": "attn_decode"}  # no window: full
    assert sm._named(full, ("attn_decode@window=0",)) and sm._named(bare, ("attn_decode@window=0",))
    assert not sm._named(swa, ("engine:attn_decode@window=0",))
    assert sm._named(swa, ("engine:attn_decode@window=!0",))
    assert not sm._named(full, ("attn_decode@window=!0",))
    assert sm._named(swa, ("attn_decode",)) and sm._named(swa, ("attn_decode@window=2048",))
    rows = [(full, 10.0, 1), (swa, 10.0, 1)]
    one = sm.Scope(kernel_ops=("attn_decode@window=!0",), target="scale", scale=0.5)
    assert sm.ceiling_us(rows, ("kernel",), scope=one) == 15.0
