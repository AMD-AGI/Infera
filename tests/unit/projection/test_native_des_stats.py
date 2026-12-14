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
import sys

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
    for name in ("_dist", "_slope", "_itl_dist"):
        fn = getattr(des, name)
        assert fn.__name__ == name and fn.__wrapped__.__name__ == name
        assert fn.__wrapped__ is not fn


@pytest.mark.parametrize(
    "xs",
    [
        [3.0, 1.0, 2.0],
        [F(3.0), F(1.0), F(2.0)],
        [1e16, 1.0, 1.0, -1e16],  # 2.0 where sum() compensates (3.12 on), else 0.0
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
    # sum() compensates floats from Python 3.12 on and adds them one by one before.
    floats = [1e16, 1.0, 1.0, -1e16]
    assert des._dist(floats)["mean"] == (0.5 if sys.version_info >= (3, 12) else 0.0)
    assert des._dist(floats)["mean"] == sum(floats) / 4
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
    want = {"mean": 2.5, "p50": -1.0, "p75": -1.0, "p90": -1.0, "p90_band": 4.0, "p99": -1.0}
    assert des._dist(xs) == want
    assert des._itl_dist(_requests(xs), 0.0, False)[0]["p50"] == -1.0


def test_a_replaced_band_helper_sends_dist_to_python(monkeypatch):
    xs = [1.0, 2.0, 3.0, 4.0]
    monkeypatch.setattr(des, "_band_sorted", lambda s, lo, hi: -1.0)
    assert des._dist(xs)["p90_band"] == -1.0
    assert des._itl_dist(_requests(xs), 0.0, False)[0]["p90_band"] == -1.0


def test_dist_has_the_reference_keys_in_its_order():
    xs = [F(3.0), 1.0, 2.0, 5.0, 4.0, 0.5, 9.0, 7.0]
    assert EXT.des_dist(xs) is not None
    want = _py("_dist")(xs)
    got = des._dist(xs)
    assert list(got) == list(want) == ["mean", "p50", "p75", "p90", "p90_band", "p99"]
    # The band is a sum over the sorted values, so it is numpy's once one is in it.
    assert type(got["p90_band"]) is type(want["p90_band"])
    assert des._band(xs, 0.85, 0.95) == got["p90_band"]


def _requests(*gaps):
    return [
        des._Req(idx=i, arrival_ms=0.0, prompt_len=8, output_len=8, itls=list(itls))
        for i, itls in enumerate(gaps)
    ]


@pytest.mark.parametrize("keep", [True, False])
@pytest.mark.parametrize("detok_ms", [0.0, 0.0125, 1e16])
def test_gap_distribution_is_answered_natively_and_identically(detok_ms, keep):
    reqs = _requests(
        [3.0, 1.0, 2.0],
        [F(0.5), F(1e16), 0.25, F(-1e16)],
        [],
        [1e16, 1.0, 1.0, -1e16, 7.5],
        [F(2.0)] * 5,
    )
    assert EXT.des_itl_dist(des._Req, reqs, detok_ms, keep) is not None
    args = (reqs, detok_ms, keep)
    assert fuzz.outcome(des._itl_dist, *args) == fuzz.outcome(_py("_itl_dist"), *args)
    dist, kept = des._itl_dist(*args)
    assert (kept is not None) == keep
    if keep:
        assert len(kept) == 17
        # A gap keeps its type with the detokenize cost added to it.
        assert [type(x) for x in kept[:7]] == [float] * 3 + [F, F, float, F]
        assert any(dist["p50"] is x for x in kept)


def test_gap_distribution_of_nothing():
    for reqs in ([], _requests([], [])):
        for keep in (True, False):
            want = _py("_itl_dist")(reqs, 0.5, keep)
            assert des._itl_dist(reqs, 0.5, keep) == want
            assert EXT.des_itl_dist(des._Req, reqs, 0.5, keep) is not None


def test_one_gap_is_every_percentile():
    dist, kept = des._itl_dist(_requests([F(2.0)]), 0.25, False)
    assert kept is None
    assert dist["p50"] is dist["p75"] is dist["p90"] is dist["p99"] and type(dist["p50"]) is F
    assert type(dist["p90_band"]) is F
    assert dist == {
        "mean": 2.25,
        "p50": 2.25,
        "p75": 2.25,
        "p90": 2.25,
        "p90_band": 2.25,
        "p99": 2.25,
    }


@pytest.mark.parametrize(
    "reqs,detok_ms,keep",
    [
        (_requests([1.0, 2]), 0.0, True),
        (_requests([1.0, math.inf]), 0.0, True),
        (_requests([1e308]), 1e308, False),
        (_requests([1.0]), 0, True),
        (_requests([1.0]), F(0.5), True),
        (_requests([1.0]), math.nan, True),
        (_requests([1.0]), 0.5, 1),
        (tuple(_requests([1.0])), 0.5, True),
        ([object()], 0.5, True),
    ],
)
def test_gaps_that_cannot_be_reproduced_are_left_to_python(reqs, detok_ms, keep):
    assert EXT.des_itl_dist(des._Req, reqs, detok_ms, keep) is None
    args = (reqs, detok_ms, keep)
    assert fuzz.outcome(des._itl_dist, *args) == fuzz.outcome(_py("_itl_dist"), *args)


def test_a_replaced_dist_is_used_for_the_gaps(monkeypatch):
    monkeypatch.setattr(des, "_dist", lambda xs: {"n": len(xs)})
    assert des._itl_dist(_requests([1.0, 2.0], [3.0]), 0.5, False) == ({"n": 3}, None)


def test_a_kernel_with_another_summation_rule_is_not_installed():
    def other_sum_dist(xs):
        # The rule this interpreter does not use: one addition per item where
        # sum() compensates (3.12 on), an exact sum where it does not.
        out = EXT.des_dist(xs)
        if out and xs:
            if sys.version_info >= (3, 12):
                total = 0.0
                for x in xs:
                    total += float(x)
            else:
                total = math.fsum(float(x) for x in xs)
            out["mean"] = type(out["mean"])(total / len(xs))
        return out

    assert des._native_stats_agree(EXT.des_dist, EXT.des_slope)
    assert not des._native_stats_agree(other_sum_dist, EXT.des_slope)
    assert not des._native_stats_agree(lambda xs: None, EXT.des_slope)
    assert not des._native_stats_agree(EXT.des_dist, lambda xs, ys: 0.0)

    def gaps_without_the_cost(req_type, sample, detok_ms, keep):
        return EXT.des_itl_dist(req_type, sample, 0.0, keep)

    def gaps_as_floats(req_type, sample, detok_ms, keep):
        dist, kept = EXT.des_itl_dist(req_type, sample, detok_ms, True)
        return dist, ([float(x) for x in kept] if keep else None)

    assert des._native_stats_agree(EXT.des_dist, EXT.des_slope, EXT.des_itl_dist)
    assert not des._native_stats_agree(EXT.des_dist, EXT.des_slope, gaps_without_the_cost)
    assert not des._native_stats_agree(EXT.des_dist, EXT.des_slope, gaps_as_floats)


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_random_samples(seed):
    summary = fuzz.run(15000, seed)
    assert not summary["mismatches"], summary["mismatches"][:2]
    assert summary["outcomes"]["dist"] > 5000 and summary["outcomes"]["slope"] > 2000
    assert summary["outcomes"]["itl"] > 1500
