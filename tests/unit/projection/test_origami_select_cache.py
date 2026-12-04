###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Origami's tile selection is remembered across backends; the answer must not move.

A sweep prices the same few hundred GEMM shapes for every point, so the backend
keeps what Origami returned for each. That is only safe if an entry is reused
exactly when the call would have been the same one: same hardware, same
candidate tiles, same problem. Everything here compares against the backend
with the memo switched off.
"""

from __future__ import annotations

import itertools

import pytest

from infera.projection.core.projection.simulation_backends import origami_backend as ob
from infera.projection.core.projection.simulation_backends.origami_backend import (
    OrigamiGEMMBackend,
)

from .conftest import requires_origami

_SHAPES = [
    (1, 4096, 4096),
    (8, 4096, 16384),
    (64, 2048, 2048),
    (512, 8192, 1024),
    (4096, 4096, 4096),
    (32768, 2880, 5120),
]
_DTYPES = ["bf16", "fp8", "mxfp4", "fp16", "fp4"]
_ARCHS = ["mi355x", "mi325x", "mi300x", "gfx950"]


@pytest.fixture(autouse=True)
def _fresh_memo():
    requires_origami()
    ob.clear_select_cache()
    yield
    ob.clear_select_cache()


def _run(calls, *, cached: bool, monkeypatch, backends=None):
    """Replay ``calls`` = [(backend_kwargs, gemm_kwargs), ...]; one backend per distinct kwargs."""
    monkeypatch.setattr(ob, "_SELECT_CACHE_ENABLED", cached)
    backends = {} if backends is None else backends
    out = []
    for bk, gk in calls:
        b = backends.setdefault(tuple(sorted(bk.items())), OrigamiGEMMBackend(**bk))
        r = b.simulate_gemm(**gk)
        out.append((r.forward_time_ms, r.tflops, r.metadata))
    return out


def _calls():
    calls = []
    for arch, dtype, (m, n, k) in itertools.product(_ARCHS, _DTYPES, _SHAPES):
        calls.append((dict(gpu_arch=arch), dict(m=m, n=n, k=k, dtype=dtype)))
    # batched / transposed problems and a second pass over everything
    for m, n, k in _SHAPES[:3]:
        calls.append((dict(gpu_arch="mi355x"), dict(m=m, n=n, k=k, dtype="bf16", batch=8)))
        calls.append((dict(gpu_arch="mi355x"), dict(m=m, n=n, k=k, dtype="fp8", trans_a=True)))
        calls.append((dict(gpu_arch="mi355x"), dict(m=m, n=n, k=k, dtype="fp8", trans_b=True)))
    return calls + calls


def test_memoised_results_are_bit_identical_to_unmemoised(monkeypatch, capsys):
    calls = _calls()
    ref = _run(calls, cached=False, monkeypatch=monkeypatch)
    ref_printed = capsys.readouterr().out
    got = _run(calls, cached=True, monkeypatch=monkeypatch)
    got_printed = capsys.readouterr().out
    assert got == ref
    # The datatype switches are reported exactly as before; only the Origami call is skipped.
    assert got_printed == ref_printed
    assert ob._SELECT_CACHE, "nothing was memoised"


def test_a_second_backend_reuses_the_first_ones_selections(monkeypatch):
    seen = []
    real = ob._origami.select_config
    monkeypatch.setattr(ob._origami, "select_config", lambda *a: (seen.append(1), real(*a))[1])
    first = [
        OrigamiGEMMBackend(gpu_arch="mi355x").simulate_gemm(m, n, k, "fp8") for m, n, k in _SHAPES
    ]
    n_first = len(seen)
    again = [
        OrigamiGEMMBackend(gpu_arch="mi355x").simulate_gemm(m, n, k, "fp8") for m, n, k in _SHAPES
    ]
    assert n_first == len(_SHAPES)
    assert len(seen) == n_first, "an identical call went back to Origami"
    assert [(r.forward_time_ms, r.metadata) for r in again] == [
        (r.forward_time_ms, r.metadata) for r in first
    ]


@pytest.mark.parametrize(
    "other",
    [
        dict(gpu_arch="mi325x"),
        dict(gpu_arch="mi355x", gpu_clock_mhz=1500),
        dict(gpu_arch="mi355x", n_cu_override=1),
    ],
    ids=["arch", "clock", "compute-units"],
)
def test_different_hardware_never_shares_an_entry(monkeypatch, other):
    m, n, k = 512, 8192, 1024
    for dtype in ("bf16", "fp8"):
        monkeypatch.setattr(ob, "_SELECT_CACHE_ENABLED", False)
        ref = OrigamiGEMMBackend(**other).simulate_gemm(m, n, k, dtype)
        monkeypatch.setattr(ob, "_SELECT_CACHE_ENABLED", True)
        OrigamiGEMMBackend(gpu_arch="mi355x").simulate_gemm(m, n, k, dtype)  # warm with the default
        got = OrigamiGEMMBackend(**other).simulate_gemm(m, n, k, dtype)
        assert (got.forward_time_ms, got.tflops, got.metadata) == (
            ref.forward_time_ms,
            ref.tflops,
            ref.metadata,
        )


def test_interleaved_datatypes_on_one_backend_match_unmemoised(monkeypatch):
    # The candidate tiles are rebuilt on every datatype switch; an entry made
    # under one set must not answer for another.
    order = ["bf16", "fp8", "bf16", "mxfp4", "fp8", "fp16", "bf16", "fp8"]
    calls = [(dict(gpu_arch="mi355x"), dict(m=64, n=4096, k=4096, dtype=d)) for d in order * 2]
    assert _run(calls, cached=True, monkeypatch=monkeypatch) == _run(
        calls, cached=False, monkeypatch=monkeypatch
    )


def test_clock_environment_change_is_honoured(monkeypatch):
    def at(clock):
        if clock is None:
            monkeypatch.delenv("INFERASIM_GPU_CLOCK_MHZ", raising=False)
        else:
            monkeypatch.setenv("INFERASIM_GPU_CLOCK_MHZ", str(clock))
        return OrigamiGEMMBackend(gpu_arch="mi355x").simulate_gemm(4096, 4096, 4096, "bf16")

    monkeypatch.setattr(ob, "_SELECT_CACHE_ENABLED", False)
    ref = [at(c).forward_time_ms for c in (None, 1000, 2000, None)]
    monkeypatch.setattr(ob, "_SELECT_CACHE_ENABLED", True)
    got = [at(c).forward_time_ms for c in (None, 1000, 2000, None)]
    assert got == ref
    assert ref[1] > ref[2], "the clock override did not reach the model at all"


def test_sizes_that_are_not_plain_ints_bypass_the_memo(monkeypatch):
    b = OrigamiGEMMBackend(gpu_arch="mi355x")
    b.simulate_gemm(64, 4096, 4096, "bf16")
    n_entries = len(ob._SELECT_CACHE)

    class Size(int):
        pass

    r = b.simulate_gemm(Size(64), 4096, 4096, "bf16")
    assert len(ob._SELECT_CACHE) == n_entries
    assert r.forward_time_ms == b.simulate_gemm(64, 4096, 4096, "bf16").forward_time_ms


def test_the_memo_is_bounded(monkeypatch):
    monkeypatch.setattr(ob, "_SELECT_CACHE_MAX", 4)
    b = OrigamiGEMMBackend(gpu_arch="mi355x")
    for m in range(1, 12):
        b.simulate_gemm(m, 4096, 4096, "bf16")
    assert len(ob._SELECT_CACHE) <= 4
