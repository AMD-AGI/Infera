###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The native ``simulate_gemm`` fast path returns what the Python method does.

It answers only the repeat -- hardware built, tile memoised -- and has to read
everything the method reads at the time of the call, so most of these tests
change something the method depends on and check the answer follows. The same
goes for the one piece of initialisation it does: going back to a datatype
the backend has held before.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from infera.projection import native
from infera.projection.core.projection.simulation_backends import origami_backend as ob
from infera.projection.core.projection.simulation_backends.base import SimulationResult
from infera.projection.core.projection.simulation_backends.origami_backend import (
    OrigamiGEMMBackend,
)

from . import origami_native_fuzz as fuzz
from .conftest import requires_origami

EXT = native.load()
pytestmark = pytest.mark.skipif(EXT is None, reason=f"native extension: {native.status()}")

NATIVE = OrigamiGEMMBackend.simulate_gemm
REFERENCE = getattr(NATIVE, "__wrapped__", None)
KERNEL = getattr(NATIVE, "native_kernel", None)

_SHAPES = [(1, 4096, 4096), (64, 2048, 2048), (512, 8192, 1024), (4096, 4096, 4096)]


@pytest.fixture(autouse=True)
def _fresh():
    requires_origami()
    assert KERNEL is not None, "simulate_gemm was not wrapped"
    ob.clear_select_cache()
    yield
    ob.clear_select_cache()


def _backend(**kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return OrigamiGEMMBackend(**{"gpu_arch": "mi355x", **kwargs})


def _both(args, kwargs=None, **backend_kwargs):
    """``(python outcome, native outcome, answered natively?)`` on a warm backend pair."""
    kwargs = kwargs or {}
    ref_b, nat_b = _backend(**backend_kwargs), _backend(**backend_kwargs)
    for _ in range(2):  # the first call initialises; the second is the repeat
        want = fuzz.outcome(REFERENCE, ref_b, args, kwargs)
        KERNEL.reset_stats()
        got = fuzz.outcome(NATIVE, nat_b, args, kwargs)
    return want, got, KERNEL.stats() == (1, 0)


def test_the_method_is_wrapped_and_keeps_its_reference():
    assert REFERENCE is not None
    assert REFERENCE.__name__ == "simulate_gemm" and REFERENCE is not NATIVE
    assert NATIVE.__qualname__ == REFERENCE.__qualname__


@pytest.mark.parametrize("arch", ["mi355x", "mi350x", "mi325x", "mi300x", "gfx950", "gfx942"])
@pytest.mark.parametrize("dtype", ["bf16", "fp8", "mxfp4", "fp16", "fp32", "int8", "fp8_e4m3"])
def test_repeats_are_native_and_identical(arch, dtype):
    for m, n, k in _SHAPES:
        for batch in (1, 8, 256):
            want, got, was_native = _both(
                (m, n, k), {"dtype": dtype, "batch": batch}, gpu_arch=arch
            )
            assert want == got, (arch, dtype, m, n, k, batch)
            assert was_native, (arch, dtype, m, n, k, batch)


@pytest.mark.parametrize("clock", [1500, 2100, 2400])
@pytest.mark.parametrize("n_cu", [None, 1, 64])
def test_clock_and_cu_overrides(clock, n_cu):
    for dtype in ("bf16", "fp8"):
        want, got, was_native = _both(
            (64, 4096, 4096), {"dtype": dtype, "batch": 8}, gpu_clock_mhz=clock, n_cu_override=n_cu
        )
        assert want == got and was_native


def test_result_is_a_plain_simulation_result():
    b = _backend()
    b.simulate_gemm(64, 4096, 4096, "fp8", batch=8)
    KERNEL.reset_stats()
    r = b.simulate_gemm(64, 4096, 4096, "fp8", batch=8)
    assert KERNEL.stats() == (1, 0)
    assert type(r) is SimulationResult
    assert type(r.forward_time_ms) is float and type(r.tflops) is float
    assert r.bandwidth_gbps is None
    assert list(r.metadata) == [
        "backend",
        "gpu_arch",
        "latency_cycles",
        "clock_ghz",
        "dtype",
        "batch",
        "best_tile",
        "best_occupancy",
    ]
    assert r == REFERENCE(b, 64, 4096, 4096, "fp8", False, False, 8)
    # A fresh dict every call, as from the method: callers may edit it.
    r.metadata["mine"] = 1
    assert "mine" not in b.simulate_gemm(64, 4096, 4096, "fp8", batch=8).metadata


def test_transposes_are_part_of_the_answer():
    for ta in (False, True):
        for tb in (False, True):
            want, got, was_native = _both((512, 4096, 1024, "bf16", ta, tb))
            assert want == got and was_native


def test_first_call_and_dtype_change_go_to_python():
    b = _backend()
    KERNEL.reset_stats()
    with contextlib.redirect_stdout(io.StringIO()):
        b.simulate_gemm(64, 4096, 4096, "bf16")
        assert KERNEL.stats() == (0, 1)  # had to initialise
        b.simulate_gemm(64, 4096, 4096, "bf16")
        assert KERNEL.stats() == (1, 1)
        b.simulate_gemm(64, 4096, 4096, "fp8")
        assert KERNEL.stats() == (1, 2)  # candidate tiles are rebuilt for fp8
        b.simulate_gemm(64, 4096, 4096, "fp8")
        assert KERNEL.stats() == (2, 2)


def test_initialisation_message_is_still_printed():
    def lines(fn):
        b = OrigamiGEMMBackend(gpu_arch="mi355x")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for dtype in ("bf16", "bf16", "fp8", "fp8", "bf16"):
                fn(b, 64, 4096, 4096, dtype)
        return buf.getvalue()

    assert lines(NATIVE) == lines(REFERENCE) != ""


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((np.int64(64), 4096, 4096), {}),
        ((64, 4096, 4096), {"batch": np.int32(8)}),
        ((True, 4096, 4096), {}),
        ((64, 4096, 4096.0), {}),
        ((64, 4096, 4096, "FP8"), {}),
        ((64, 4096, 4096, " fp8"), {}),
        ((64, 4096, 4096, ""), {}),
        ((64, 4096, 4096, None), {}),
        ((64, 4096, 4096, "bogus"), {}),
        ((64, 4096, 4096, "bf16", 1, 0), {}),
        ((64, 4096, 4096), {"trans_a": None}),
    ],
)
def test_unusual_arguments_get_the_python_answer(args, kwargs):
    want, got, _ = _both(args, kwargs)
    assert want == got


def test_int_subclass_goes_to_python():
    class Size(int):
        pass

    b = _backend()
    b.simulate_gemm(64, 4096, 4096, "bf16")
    KERNEL.reset_stats()
    r = b.simulate_gemm(Size(64), 4096, 4096, "bf16")
    assert KERNEL.stats() == (0, 1)
    assert r.forward_time_ms == b.simulate_gemm(64, 4096, 4096, "bf16").forward_time_ms


def test_clock_from_environment_after_construction(monkeypatch):
    ref_b, nat_b = _backend(), _backend()
    args = (64, 4096, 4096, "fp8")
    base = fuzz.outcome(REFERENCE, ref_b, args, {})
    fuzz.outcome(NATIVE, nat_b, args, {})
    for value in ("1800", "", "2250"):
        monkeypatch.setenv("INFERASIM_GPU_CLOCK_MHZ", value)
        for _ in range(2):
            want = fuzz.outcome(REFERENCE, ref_b, args, {})
            KERNEL.reset_stats()
            got = fuzz.outcome(NATIVE, nat_b, args, {})
        assert want == got, value
        # An empty value is "unset" to the method; a number makes it parse.
        assert KERNEL.stats() == ((1, 0) if value == "" else (0, 1)), value
        assert (want == base) == (value == "")
    monkeypatch.delenv("INFERASIM_GPU_CLOCK_MHZ")
    assert fuzz.outcome(NATIVE, nat_b, args, {}) == base


def test_memo_switch_and_clear(monkeypatch):
    b = _backend()
    args = (64, 4096, 4096, "bf16")
    b.simulate_gemm(*args)
    KERNEL.reset_stats()
    b.simulate_gemm(*args)
    assert KERNEL.stats() == (1, 0)
    ob.clear_select_cache()
    b.simulate_gemm(*args)  # Origami has to be asked again
    assert KERNEL.stats() == (1, 1)
    assert len(ob._SELECT_CACHE) == 1
    monkeypatch.setattr(ob, "_SELECT_CACHE_ENABLED", False)
    b.simulate_gemm(*args)
    assert KERNEL.stats() == (1, 2)


@pytest.mark.parametrize(
    "name,value,m",
    [
        ("_ROOFLINE_MEM_EFF", 0.35, 1),  # a decode GEMM: the memory roofline binds
        ("_ROOFLINE_MEM_EFF", 1, 1),
        ("_ROOFLINE_COMPUTE_EFF", 0.9, 4096),  # a prefill GEMM: now the compute one does
        ("_FALLBACK_HBM_BW_GBPS", 1234.5, 1),
    ],
)
def test_module_constants_are_read_at_call_time(monkeypatch, name, value, m):
    args = (m, 4096, 4096, "fp8")
    before, _, _ = _both(args)
    monkeypatch.setattr(ob, name, value)
    want, got, was_native = _both(args)
    assert want == got and was_native
    if name != "_FALLBACK_HBM_BW_GBPS":
        assert want != before  # the change is one the result depends on


def test_tables_are_read_at_call_time(monkeypatch):
    args = (1, 4096, 4096, "mxfp4")
    before, _, _ = _both(args, gpu_arch="mi325x")
    monkeypatch.setitem(ob._OPERAND_BYTES, "mxfp4", 2.0)
    want, got, was_native = _both(args, gpu_arch="mi325x")
    assert want == got and was_native and want != before
    monkeypatch.setitem(ob._PEAK_TFLOPS["mi325x"], "bf16", 12.5)
    want2, got2, was_native = _both(args, gpu_arch="mi325x")
    assert want2 == got2 and was_native and want2 != want
    monkeypatch.setitem(ob._DTYPE_FALLBACK, "mxfp4", "fp8")
    want3, got3, was_native = _both(args, gpu_arch="mi325x")
    assert want3 == got3 and was_native and want3 != want2


def test_profile_without_bandwidth_uses_the_fallback(monkeypatch):
    profile = ob._KNOWN_PROFILES["mi355x"]
    monkeypatch.setattr(profile, "hbm_bandwidth_gbps", 0.0)
    want, got, was_native = _both((1, 4096, 4096, "fp8"))
    assert want == got and was_native


@pytest.mark.parametrize(
    "name",
    ["dtype_peak_tflops", "dtype_clock_mhz", "resolve_clock_mhz", "_dtype_operand_bytes"],
)
def test_replaced_helper_sends_the_call_to_python(monkeypatch, name):
    original = getattr(ob, name)
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    b = _backend()
    b.simulate_gemm(64, 4096, 4096, "fp8")
    want = b.simulate_gemm(64, 4096, 4096, "fp8")
    monkeypatch.setattr(ob, name, spy)
    KERNEL.reset_stats()
    got = b.simulate_gemm(64, 4096, 4096, "fp8")
    assert KERNEL.stats() == (0, 1) and calls
    assert got == want


@pytest.mark.parametrize("name", ["_roofline_ceiling_ms", "_hardware_at", "is_available"])
def test_replaced_method_sends_the_call_to_python(monkeypatch, name):
    original = getattr(OrigamiGEMMBackend, name)
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    b = _backend()
    b.simulate_gemm(64, 4096, 4096, "fp8")
    want = b.simulate_gemm(64, 4096, 4096, "fp8")
    monkeypatch.setattr(OrigamiGEMMBackend, name, spy)
    KERNEL.reset_stats()
    assert b.simulate_gemm(64, 4096, 4096, "fp8") == want
    assert KERNEL.stats() == (0, 1) and calls
    monkeypatch.undo()
    # ... and through the instance.
    b2 = _backend()
    b2.simulate_gemm(64, 4096, 4096, "fp8")
    setattr(b2, name, lambda *a, **k: original(b2, *a, **k))
    KERNEL.reset_stats()
    assert b2.simulate_gemm(64, 4096, 4096, "fp8") == want
    assert KERNEL.stats() == (0, 1)


def test_subclass_goes_to_python():
    class Mine(OrigamiGEMMBackend):
        def _roofline_ceiling_ms(self, *args, **kwargs):
            return 0.5 * super()._roofline_ceiling_ms(*args, **kwargs)

    with contextlib.redirect_stdout(io.StringIO()):
        b = Mine(gpu_arch="mi355x")
        first = b.simulate_gemm(1, 4096, 4096, "fp8")
        KERNEL.reset_stats()
        again = b.simulate_gemm(1, 4096, 4096, "fp8")
    assert KERNEL.stats() == (0, 1)
    assert again == first
    assert first.forward_time_ms < _backend().simulate_gemm(1, 4096, 4096, "fp8").forward_time_ms


def test_backend_without_a_known_profile_goes_to_python():
    b = _backend()
    b.simulate_gemm(64, 4096, 4096, "bf16")
    want = b.simulate_gemm(64, 4096, 4096, "bf16")
    b._gpu_arch = "MI355X"  # not a key of _KNOWN_PROFILES: the device path
    KERNEL.reset_stats()
    got = fuzz.outcome(NATIVE, b, (64, 4096, 4096, "bf16"), {})
    assert KERNEL.stats() == (0, 1)
    assert got == fuzz.outcome(REFERENCE, b, (64, 4096, 4096, "bf16"), {})
    assert want is not None


# --- going back to a datatype the backend has been initialised for ---------


def _alternating_pair(dtypes=("bf16", "fp8"), **backend_kwargs):
    """A reference and a native backend that have each run every datatype once."""
    ref_b, nat_b = _backend(**backend_kwargs), _backend(**backend_kwargs)
    for dtype in dtypes:
        fuzz.outcome(REFERENCE, ref_b, (64, 4096, 4096, dtype), {})
        fuzz.outcome(NATIVE, nat_b, (64, 4096, 4096, dtype), {})
    return ref_b, nat_b


def _step(ref_b, nat_b, dtype, shape=(64, 4096, 4096)):
    """One call on each side: ``(python, native, switched natively?)``."""
    want = fuzz.outcome(REFERENCE, ref_b, (*shape, dtype), {}, {}, True)
    KERNEL.reset_stats()
    got = fuzz.outcome(NATIVE, nat_b, (*shape, dtype), {}, {}, True)
    return want, got, KERNEL.switches() == 1


@pytest.mark.parametrize("arch", ["mi355x", "mi325x", "gfx942"])
def test_alternating_dtypes_switch_natively_and_announce_the_same(arch):
    ref_b, nat_b = _alternating_pair(gpu_arch=arch)
    for dtype in ("bf16", "fp8", "bf16", "fp8"):
        want, got, switched = _step(ref_b, nat_b, dtype)
        assert switched and KERNEL.stats() == (1, 0)
        assert want == got
        assert want[1].startswith("[inferasim:Origami] Initialised: N_CU=")
        assert f"dtype={dtype}, " in want[1] and want[1].endswith(" candidate configs\n")
    # The same datatype again has nothing to announce.
    want, got, switched = _step(ref_b, nat_b, "fp8")
    assert not switched and want == got and want[1] == ""


def test_a_first_initialisation_is_left_to_python():
    ref_b, nat_b = _alternating_pair(dtypes=("bf16",))
    want, got, switched = _step(ref_b, nat_b, "fp8")
    assert not switched and KERNEL.stats() == (0, 1)
    assert want == got and "dtype=fp8" in want[1]


@pytest.mark.parametrize(
    ("rank", "announces", "native"),
    [("0", True, True), ("00", True, True), ("1", False, True), (" 0", True, False)],
)
def test_the_rank_decides_whether_the_switch_is_announced(monkeypatch, rank, announces, native):
    ref_b, nat_b = _alternating_pair()
    monkeypatch.setenv("RANK", rank)
    want, got, switched = _step(ref_b, nat_b, "bf16")
    assert want == got and switched is native
    assert bool(want[1]) is announces


def test_a_rank_that_is_not_a_number_raises_as_in_python(monkeypatch):
    ref_b, nat_b = _alternating_pair()
    monkeypatch.setenv("RANK", "first")
    want, got, switched = _step(ref_b, nat_b, "bf16")
    assert not switched
    assert want == got and want[0] == ("raise", "ValueError")
    # Python had already assigned the new datatype when it raised.
    assert want[2][1] == "bf16"


def test_an_error_from_print_propagates_with_the_same_state(monkeypatch):
    class Closed(io.StringIO):
        def write(self, text):
            raise BrokenPipeError("stdout is gone")

    ref_b, nat_b = _alternating_pair()

    def call(fn, backend):
        with contextlib.redirect_stdout(Closed()), pytest.raises(BrokenPipeError):
            fn(backend, 64, 4096, 4096, "bf16")
        return (backend._initialized, backend._init_dtype, backend._configs_key)

    KERNEL.reset_stats()
    assert call(REFERENCE, ref_b) == call(NATIVE, nat_b)
    assert KERNEL.switches() == 0  # the switch did not complete
    assert nat_b._init_dtype == "bf16"


@pytest.mark.parametrize(
    "change",
    [
        lambda mp: mp.setattr(ob, "_DEFAULT_OCCUPANCIES", [1, 2, 8]),
        lambda mp: mp.setattr(ob, "_MAX_STATIC_TILE_K", 256),
        lambda mp: mp.setitem(ob._DTYPE_MAP, "bf16", "f16"),
        lambda mp: mp.setattr(ob, "_candidate_tile_sizes", lambda k: [(64, 64, 32)]),
        lambda mp: mp.setattr(OrigamiGEMMBackend, "_resolve_fp8_mi", lambda self: None),
    ],
)
def test_a_changed_ingredient_sends_the_switch_to_python(monkeypatch, change):
    ref_b, nat_b = _alternating_pair()
    change(monkeypatch)
    natively = []
    for dtype in ("bf16", "fp8"):
        want, got, switched = _step(ref_b, nat_b, dtype)
        assert want == got
        natively.append(switched)
    # Whichever datatype the change touches is rebuilt by the Python method.
    assert not all(natively)


def test_a_switch_puts_back_what_the_initialisation_built():
    ref_b, nat_b = _alternating_pair()
    first = {}
    for dtype in ("bf16", "fp8"):
        want, got, switched = _step(ref_b, nat_b, dtype)
        assert switched and want == got
        first[dtype] = nat_b._configs
    want, got, switched = _step(ref_b, nat_b, "bf16")
    assert switched and want == got
    assert nat_b._configs is first["bf16"] and nat_b._fp8_origami_str == ref_b._fp8_origami_str


def test_another_hardware_object_invalidates_what_was_remembered():
    ref_b, nat_b = _alternating_pair()
    for b in (ref_b, nat_b):
        hw = b._get_hardware()
        b._hardware_keys[id(hw)] = b._hardware_keys.get(id(b._hardware))
        b._hardware = hw
    want, got, switched = _step(ref_b, nat_b, "bf16")
    assert not switched and want == got


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_random_call_sequences(seed):
    summary = fuzz.run(40000, seed)
    assert not summary["mismatches"], summary["mismatches"][:2]
    assert summary["native"] > 10000, summary
    assert summary["outcomes"]["switched natively"] > 2000, summary
