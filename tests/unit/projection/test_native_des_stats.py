###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The native latency statistics return what ``_dist`` and ``_slope`` do.

Not only the same doubles: the same Python types, because ``sum()`` adds
``float`` and ``numpy.float64`` differently and whatever is computed from a
statistic afterwards depends on which one it is.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from infera.projection import native
from infera.projection.core.projection.inference_projection import des

from . import des_stats_native_fuzz as fuzz

EXT = native.load()
pytestmark = pytest.mark.skipif(
    EXT is None or not hasattr(EXT, "des_dist"), reason=f"native extension: {native.status()}"
)

F = np.float64


def _py(name):
    return getattr(des, name).__wrapped__


def test_the_functions_are_wrapped_and_keep_their_references():
    for name in ("_dist", "_slope"):
        fn = getattr(des, name)
        assert fn.__name__ == name and fn.__wrapped__.__name__ == name
        assert fn.__wrapped__ is not fn


@pytest.mark.parametrize(
    "xs",
    [
        [3.0, 1.0, 2.0],
        [F(3.0), F(1.0), F(2.0)],
        [1e16, 1.0, 1.0, -1e16],  # compensated: 2.0
        [F(1e16), F(1.0), F(1.0), F(-1e16)],  # plain: 0.0
        [1e16, 1.0, 1.0, F(-1e16), 1.0, 1e16, 1.0, -1e16],
        [F(0.5)] + [0.1] * 9,
        [0.1] * 9 + [F(0.5)],
        [],
        [F(7.25)],
        [-0.0],
    ],
)
def test_dist_is_answered_natively_and_identically(xs):
    assert EXT.des_dist(xs) is not None
    assert fuzz.outcome(des._dist, xs) == fuzz.outcome(_py("_dist"), xs)


def test_the_summation_rule_shows_in_the_mean():
    floats = [1e16, 1.0, 1.0, -1e16]
    assert des._dist(floats)["mean"] == 0.5
    assert des._dist([F(x) for x in floats])["mean"] == 0.0
    assert type(des._dist([F(x) for x in floats])["mean"]) is F
    assert type(des._dist(floats)["mean"]) is float


def test_a_percentile_that_is_an_element_is_that_object():
    xs = [F(30.0), 10.0, F(20.0), 40.0, 50.0]
    got = des._dist(xs)
    assert got["p50"] is xs[0]
    assert type(got["p90"]) is float and type(got["mean"]) is F
    # Equal values keep their order, so the rank names one particular object.
    ties = [0.0, F(-0.0), 1.0]
    assert des._dist(ties)["p50"] is ties[1]


@pytest.mark.parametrize(
    "xs",
    [
        [1.0, 2, 3.0],
        [1.0, True],
        [1.0, math.inf],
        [1.0, math.nan],
        [np.float32(1.0), 2.0],
        [1e308, 1e308],
        [F(1e308), F(1e308)],
        (1.0, 2.0),
        iter([1.0, 2.0]),
        None,
    ],
)
def test_what_cannot_be_reproduced_is_left_to_python(xs):
    assert EXT.des_dist(xs) is None
    if not hasattr(xs, "__next__"):
        assert fuzz.outcome(des._dist, xs) == fuzz.outcome(_py("_dist"), xs)


def test_slope_matches_for_floats_numpy_and_mixtures():
    ts = [0.5 * i * i for i in range(40)]
    ds = [3.0 * i + (i % 3) for i in range(40)]
    for xs, ys in (
        (ts, ds),
        ([F(t) for t in ts], ds),
        (ts[:10] + [F(t) for t in ts[10:]], ds),
        (ts, [F(d) for d in ds]),
        (ts[:1], ds[:1]),
        ([2.0] * 5, ds[:5]),
    ):
        assert EXT.des_slope(xs, ys) is not None
        assert fuzz.outcome(des._slope, xs, ys) == fuzz.outcome(_py("_slope"), xs, ys)
    assert EXT.des_slope(ts, ds[:-1]) is None
    assert fuzz.outcome(des._slope, ts, ds[:-1]) == ("raise", "IndexError")


def test_a_replaced_percentile_helper_sends_dist_to_python(monkeypatch):
    xs = [1.0, 2.0, 3.0, 4.0]
    monkeypatch.setattr(des, "_pct_sorted", lambda s, p: -1.0)
    assert des._dist(xs) == {"mean": 2.5, "p50": -1.0, "p90": -1.0, "p99": -1.0}


def test_a_kernel_with_another_summation_rule_is_not_installed():
    def plain_sum_dist(xs):
        out = EXT.des_dist(xs)
        if out and xs:
            total = 0.0
            for x in xs:
                total += float(x)
            out["mean"] = type(out["mean"])(total / len(xs))
        return out

    assert des._native_stats_agree(EXT.des_dist, EXT.des_slope)
    assert not des._native_stats_agree(plain_sum_dist, EXT.des_slope)
    assert not des._native_stats_agree(lambda xs: None, EXT.des_slope)
    assert not des._native_stats_agree(EXT.des_dist, lambda xs, ys: 0.0)


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_random_samples(seed):
    summary = fuzz.run(15000, seed)
    assert not summary["mismatches"], summary["mismatches"][:2]
    assert summary["outcomes"]["dist"] > 5000 and summary["outcomes"]["slope"] > 2000
