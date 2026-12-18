###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The native collective model must be indistinguishable from the Python one.

The Rust extension is optional and the Python functions stay the reference, so
the only acceptable difference between the two is speed. These tests compare
them call by call -- value bits, value type and raised exception type -- and
are skipped when the extension has not been built.
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from infera.projection import native
from infera.projection.core.projection.module_profilers import collective_model as cm
from infera.projection.core.projection.module_profilers.collective_args import get_default_args

from . import collective_native_fuzz as fuzz

pytestmark = pytest.mark.skipif(
    cm.NATIVE is None, reason=f"native extension not in use: {native.status()}"
)


@pytest.fixture(scope="module")
def reference():
    return fuzz.load_reference()


def test_reference_copy_is_pure_python(reference):
    """The comparison is only meaningful against un-accelerated functions."""
    assert reference.NATIVE is None
    for name in (*fuzz.SELECTORS, *fuzz.ALGORITHMS, "sendrecv"):
        assert not hasattr(getattr(reference, name), "__wrapped__"), name
        assert hasattr(getattr(cm, name), "__wrapped__"), f"{name} is not accelerated"


@pytest.mark.parametrize("seed", [11, 12, 13, 14])
def test_random_calls_are_bit_identical(reference, seed):
    """Random hardware, topology, sizes, protocols and argument styles.

    A quarter of the cases are deliberately malformed (wrong types, zeros,
    infinities, missing attributes): there the native path must step aside and
    the caller must see exactly what Python alone would have produced,
    exceptions included.
    """
    summary = fuzz.run(12_000, seed, reference=reference)
    assert not summary["mismatches"], summary["mismatches"][0]
    # Guard against a vacuous pass: well-formed calls must actually be answered
    # by the extension rather than all falling back to the reference.
    assert summary["ordinary"] > 5_000
    assert summary["ordinary_native"] >= 0.99 * summary["ordinary"], summary


def test_projector_shaped_calls_are_all_native(reference):
    """The calls the projector really makes never fall back."""
    cm.NATIVE.collective_reset_stats()
    checked = 0
    for nodes, gpn in ((1, 8), (2, 8), (4, 8), (8, 8), (1, 4), (16, 8)):
        for tp, ep in ((1, 1), (8, 1), (8, 8), (1, 8), (4, 16), (16, 1), (1, 64)):
            for topology in ("switch", "mesh"):
                args = get_default_args(
                    num_nodes=nodes,
                    gpus_per_node=gpn,
                    tp=tp,
                    ep=ep,
                    hardware_config={"node_topology": topology},
                )
                for msg in (1, 4096, 7168 * 2 * 64, 1 << 20, 3 * 10**7, 10**10):
                    for name, gpus, groups in (
                        ("allreduce", tp, ["tp"]),
                        ("alltoall", ep, ["ep"]),
                        ("allgather", tp, ["tp"]),
                        ("reduce_scatter", tp, ["tp"]),
                    ):
                        want = fuzz.outcome(
                            getattr(reference, name), args, msg, gpus, groups=groups
                        )
                        got = fuzz.outcome(getattr(cm, name), args, msg, gpus, groups=groups)
                        assert want == got, (name, nodes, gpn, tp, ep, topology, msg)
                        checked += 1
                    want = fuzz.outcome(reference.sendrecv, args, msg)
                    assert want == fuzz.outcome(cm.sendrecv, args, msg)
                    checked += 1
    answered, declined = cm.NATIVE.collective_stats()
    assert declined == 0
    assert answered == checked


def test_result_types_follow_python(reference):
    """Types leak into projection results, so they are part of the contract."""
    args = get_default_args(num_nodes=2, gpus_per_node=8, tp=8, ep=8)
    assert type(cm.allreduce(args, 0, 8)) is int
    assert type(cm.allreduce(args, 1 << 20, 1)) is int
    assert type(cm.allreduce(args, 1 << 20, 8)) is np.float64
    assert type(cm.alltoall(args, 1 << 20, 8)) is float
    assert type(cm.RingAllreduce(args, 1 << 20, 8, protocol="ll")) is float
    assert type(cm.run_allgather(args, 1 << 20, 8, protocol="ll")) is np.float64
    assert type(cm.sendrecv(args, 1 << 20)) is float


@pytest.mark.parametrize(
    "mutate",
    [
        lambda a: setattr(a, "node_bw", 0.0),  # ZeroDivisionError in Python
        lambda a: setattr(a, "vector_flops", 0),
        lambda a: setattr(a, "pod_lat", np.float64(2.0)),  # numpy scalar attribute
        lambda a: setattr(a, "node_lat", float("nan")),
        lambda a: setattr(a, "kernel_launch_latency", None),
        lambda a: delattr(a, "write_resp"),
        lambda a: setattr(a, "node_size", 2**60),
    ],
)
def test_unreproducible_inputs_fall_back(reference, mutate):
    """Whatever Python does with a strange input, the caller still gets it."""
    for name in fuzz.SELECTORS:
        args = get_default_args(num_nodes=2, gpus_per_node=8, tp=8, ep=8)
        mutate(args)
        for gpus in (4, 8, 16):
            want = fuzz.outcome(getattr(reference, name), args, 123_457, gpus)
            got = fuzz.outcome(getattr(cm, name), args, 123_457, gpus)
            assert want == got, (name, gpus)


def test_unknown_protocol_raises_like_python(reference):
    args = get_default_args(num_nodes=1, gpus_per_node=8, tp=8)
    with pytest.raises(ValueError, match="Unknown Protocol"):
        cm.RingAllreduce(args, 1024, 8, protocol="nope")
    with pytest.raises(ValueError, match="Unknown Protocol"):
        cm.RingAllreduce(args, 1024, 8)  # protocol=None
    # ...but only when the protocol is actually consulted.
    assert cm.RingAllreduce(args, 1024, 1) == 0
    assert cm.RingAllreduce(args, 0, 8) == 0


def test_ceil_log2_matches_numpy():
    """ceil(log2(x)) as the extension computes it, against numpy.

    The extension never trusts the last bits of a logarithm (numpy's log2 need
    not be libm's): exact powers of two come from the exponent bits, values
    clearly between two powers round up, and the sliver in between is declined.
    Check numpy agrees on everything the model can feed it -- GPU and node
    counts and their ratios -- and that the sliver really is declined."""
    ceil_log2 = cm.NATIVE.ceil_log2
    for n in range(1, 1 << 16):
        assert ceil_log2(float(n)) == float(np.ceil(np.log2(n))), n
    for den in range(1, 65):
        for num in range(den, 1025):
            x = num / den
            assert ceil_log2(x) == float(np.ceil(np.log2(x))), (num, den)
    for exp in range(0, 1024):
        power = 2.0**exp
        assert ceil_log2(power) == float(np.ceil(np.log2(power))) == float(exp), exp
        assert type(np.log2(power)) is np.float64
        if exp:
            # One ulp either side: numpy's answer depends on how its log2
            # rounds, so the extension must not answer at all.
            assert ceil_log2(float(np.nextafter(power, np.inf))) is None, exp
            assert ceil_log2(float(np.nextafter(power, 0.0))) is None, exp
    assert ceil_log2(0.75) is None  # below 1: left to numpy
    assert ceil_log2(0.0) is None
    assert ceil_log2(float("inf")) is None
    assert ceil_log2(float("nan")) is None


def test_numpy_scalar_conventions_the_port_relies_on():
    """If a numpy upgrade changes any of these, the port must be revisited."""
    assert type(np.ceil(1.5)) is np.float64
    assert type(np.ceil(np.log2(8))) is np.float64
    assert type(2 * np.float64(1.5)) is np.float64
    assert type(1.5 + np.float64(1.5)) is np.float64
    assert type(np.float64(1.5) / 2) is np.float64
    assert type(max(1.5, np.float64(1.5))) is float  # first of equals wins
    assert type(int(np.float64(1.5))) is int
    import math

    assert type(math.ceil(np.float64(1.5))) is int


def test_environment_switch_turns_it_off():
    """INFERASIM_NATIVE=0 leaves the module exactly as written."""
    code = (
        "from infera.projection.core.projection.module_profilers import collective_model as cm\n"
        "from infera.projection import native\n"
        "assert cm.NATIVE is None, native.status()\n"
        "assert not hasattr(cm.allreduce, '__wrapped__')\n"
        "print(native.status())\n"
    )
    env = dict(os.environ, INFERASIM_NATIVE="0")
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "disabled" in done.stdout
