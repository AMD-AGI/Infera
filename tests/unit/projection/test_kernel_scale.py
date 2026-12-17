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

Two more ways a technique changes named kernels: ``--ceiling-kernel-target bytes``
(they move a fraction of their bytes) and ``--ceiling-overlap-ops`` (they hide behind
the step's compute).
"""

from __future__ import annotations

from types import SimpleNamespace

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


def test_a_kernel_that_moves_fewer_bytes_gives_back_those_bytes_at_the_raw_rate():
    kernel = ("kernel",)
    # The all-reduce moves half its bytes: half of its floor (1 us a call) comes off, the
    # rest of each call (its launch, the protocol) stays.
    half = sm.Scope(kernel_ops=("tp_allreduce",), target="bytes", scale=0.5)
    assert sm.ceiling_us(ROWS, kernel, scope=half) == pytest.approx(TODAY - 2 * 0.5)
    # No bytes at all is the floor off; never more than the call takes today.
    none = sm.Scope(kernel_ops=("tp_allreduce",), target="bytes", scale=0.0)
    assert sm.ceiling_us(ROWS, kernel, scope=none) == pytest.approx(TODAY - 2 * 1.0)
    # A kernel its FLOPs bound, or one with no floor known, is not moved by its bytes.
    flops = {"pool": "engine", "kind": "gemm", "op": "g", "floor_us": 8.0, "floor_bound": "flops"}
    rows = [(flops, 10.0, 1), ({"pool": "engine", "kind": "norm", "op": "n"}, 4.0, 1)]
    assert sm.ceiling_us(rows, kernel, scope=sm.Scope(("g", "n"), (), "bytes", 0.5)) == 14.0

    req = InferenceRequestConfig(
        projection_bound="ceiling",
        ceiling_levers=("kernel",),
        ceiling_kernel_ops=("tp_allreduce",),
        ceiling_kernel_target="bytes",
        ceiling_kernel_scale=0.5,
    )
    check_bound(req, benchmark=False)
    assert req.ceiling_scoped("kernel")
    with pytest.raises(ValueError):
        check_bound(
            InferenceRequestConfig(
                projection_bound="ceiling",
                ceiling_levers=("kernel",),
                ceiling_kernel_target="bytes",
            ),
            benchmark=False,
        )


def test_the_overlap_lever_can_be_held_to_named_kernels():
    overlap = ("overlap",)
    # Unscoped, as before: the collectives hide behind the step's compute.
    assert sm.ceiling_us(ROWS, overlap) == TODAY - 12.0
    assert sm.ceiling_us(ROWS, overlap, scope=sm.Scope(overlap_ops=("tp_allreduce",))) == (
        TODAY - 12.0
    )
    # Held to other kernels, the collectives stay where they are.
    assert sm.ceiling_us(ROWS, overlap, scope=sm.Scope(overlap_ops=("no_such",))) == TODAY
    # Compute kernels on streams of their own: the longest stays on the main stream, each
    # other one down to what cannot hide (its floor here, 10 us a call), the rest of it
    # behind the step's compute.
    side = sm.Scope(overlap_ops=("attn_o",))
    assert sm.ceiling_us(ROWS, overlap, scope=side) == pytest.approx(TODAY - 2 * (20.0 - 10.0))
    # One kernel alone has nothing to run beside.
    assert sm.ceiling_us(ROWS, overlap, scope=sm.Scope(overlap_ops=("*/draft:attn_o",))) == TODAY
    # What hides is no more than the compute left to hide behind.
    rows = [
        ({"pool": "engine", "kind": "gemm", "op": "a", "floor_us": 1.0}, 10.0, 1),
        ({"pool": "engine", "kind": "gemm", "op": "b", "floor_us": 1.0}, 9.0, 4),
    ]
    assert sm.ceiling_us(rows, overlap, scope=sm.Scope(overlap_ops=("a", "b"))) == pytest.approx(
        10.0 + 4 * 1.0 + (4 * 8.0 - 14.0)
    )

    req = InferenceRequestConfig(
        projection_bound="ceiling", ceiling_levers=("overlap",), ceiling_overlap_ops=("attn_o",)
    )
    check_bound(req, benchmark=False)
    assert req.ceiling_scoped("overlap") and not req.ceiling_scoped("kernel")
    assert sm.scope_of(SimpleNamespace(request_config=req)).overlap_ops == ("attn_o",)
