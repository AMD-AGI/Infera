###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The native rank-load sampler reproduces the numpy one exactly.

It can only do that by regenerating numpy's random stream bit for bit, so the
stream is checked first, on its own, against numpy.
"""

from __future__ import annotations

import numpy as np
import pytest

from infera.projection import native
from infera.projection.core.projection.module_profilers import moe_mlp

from . import rank_load_native_fuzz as fuzz

EXT = native.load()
pytestmark = pytest.mark.skipif(EXT is None, reason=f"native extension: {native.status()}")


def _hex(values):
    return [float(v).hex() for v in values]


@pytest.mark.parametrize(
    "seed",
    [
        0,
        1,
        2,
        1234,
        1234 + 31 * 4096 + 64,
        2**31,
        2**32 - 1,
        2**32,
        2**32 + 1,
        2**47 + 5,
        2**64 - 1,
    ],
)
def test_pcg64_stream_is_numpys(seed):
    want = np.random.default_rng(seed).random(4096)
    assert _hex(EXT.pcg64_random(seed, 4096)) == _hex(want)
    # Jump-ahead (what worker threads use) lands on the same stream.
    for skip in (1, 255, 256, 1000, 4000):
        assert _hex(EXT.pcg64_random(seed, 64, skip)) == _hex(want[skip : skip + 64])


def test_pcg64_stream_many_seeds():
    for seed in range(300):
        want = np.random.default_rng(seed).random(32)
        assert _hex(EXT.pcg64_random(seed, 32)) == _hex(want), seed


def test_generator_fills_matrices_in_row_order():
    """The port assumes ``rng.random((rows, cols))`` is the flat stream."""
    seed = 1234 + 31 * 8 + 4
    matrix = np.random.default_rng(seed).random((8, 16))
    assert _hex(matrix.ravel()) == _hex(EXT.pcg64_random(seed, 8 * 16))
    # ...and that successive calls continue it (one call per trial).
    rng = np.random.default_rng(seed)
    first, second = rng.random((3, 5)), rng.random((3, 5))
    assert _hex(np.concatenate([first.ravel(), second.ravel()])) == _hex(EXT.pcg64_random(seed, 30))


_GRID = [
    (num_experts, topk, ep, tokens, skew)
    for num_experts, topk in ((256, 8), (128, 4), (32, 4), (64, 6), (384, 8), (16, 16), (60, 31))
    for ep in (2, 4, 8)
    if num_experts % ep == 0
    for tokens in (1, 2, 16, 100, 256)
    for skew in (0.0, 0.5)
]


def test_sampler_is_wrapped():
    assert hasattr(moe_mlp._sample_busiest_rank_load, "__wrapped__")


@pytest.mark.parametrize("args", _GRID, ids=lambda a: "-".join(map(str, a)))
def test_sampler_matches_numpy_reference(args):
    reference = moe_mlp._sample_busiest_rank_load.__wrapped__
    want = fuzz.outcome(reference, *args)
    assert want[0] != "raise"
    assert want[0][0] == want[1][0] == "float64"
    assert fuzz.outcome(moe_mlp._sample_busiest_rank_load, *args) == want
    # Answered by the extension itself, not by falling back.
    direct = EXT.rank_load_sample(*args)
    assert direct is not None
    assert tuple((type(v).__name__, float(v).hex()) for v in direct) == want


@pytest.mark.parametrize("tokens", [128, 1024, 4096])
def test_large_batches_match(tokens):
    args = (256, 8, 8, tokens, 0.0)
    reference = moe_mlp._sample_busiest_rank_load.__wrapped__
    assert fuzz.outcome(moe_mlp._sample_busiest_rank_load, *args) == fuzz.outcome(reference, *args)


def test_thread_count_does_not_change_the_answer():
    args = (256, 8, 8, 512, 0.0)
    before = EXT.get_threads()
    try:
        answers = set()
        for threads in (1, 2, 3, 7, 16):
            EXT.set_threads(threads)
            answers.add(tuple(float(v).hex() for v in EXT.rank_load_sample(*args)))
        assert len(answers) == 1
    finally:
        EXT.set_threads(before)


@pytest.mark.parametrize(
    "args",
    [
        (256, 8, 3, 16, 0.0),  # ep does not divide the experts: reshape raises
        (16, 0, 4, 16, 0.0),
        (16, 17, 4, 16, 0.0),
        (np.int64(16), 2, 4, 16, 0.0),
        (16, 2, 4, np.int64(16), 0.0),
        (16, 2, 4, 16, np.float64(0.0)),
        (16.0, 2, 4, 16, 0.0),
        (4096, 2, 4, 2, 0.0),  # more experts than the port packs into a key
    ],
)
def test_unsupported_calls_behave_like_python(args):
    reference = moe_mlp._sample_busiest_rank_load.__wrapped__
    assert EXT.rank_load_sample(*args) is None
    assert fuzz.outcome(moe_mlp._sample_busiest_rank_load, *args) == fuzz.outcome(reference, *args)


def test_random_shapes_match():
    summary = fuzz.run(150, seed=5, max_cells=120_000)
    assert not summary["mismatches"], summary["mismatches"][0]
    assert summary["outcomes"].get("value", 0) > 100
