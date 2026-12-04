###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The sampled busiest-rank load is worked out once, wherever it is needed.

Sampling how unevenly an expert-parallel MoE loads its ranks is the slowest
thing a projection does, and a Pareto sweep used to do it again in every
worker, one worker per point. The samples are seeded from their own arguments,
so they are identical in every process; a sweep now keeps what a worker drew
and the workers forked afterwards start with it. Nothing about a projection may
change because of where a sample came from.
"""

from __future__ import annotations

import pytest

from infera.projection.core.projection.inference_projection import pareto as P
from infera.projection.core.projection.module_profilers import moe_mlp

pytest.importorskip("numpy")

# Small enough to sample in a few milliseconds.
_ARGS = (16, 2, 4, 8, 0.0)


@pytest.fixture(autouse=True)
def _empty_table(monkeypatch):
    monkeypatch.setattr(moe_mlp, "_RANK_LOAD_SAMPLES", {})


def _bits(pair):
    return tuple(float(x).hex() for x in pair)


def test_a_sample_is_drawn_once_and_is_the_samplers_own_value(monkeypatch):
    calls = []
    sample = moe_mlp._sample_busiest_rank_load

    def counted(*a):
        calls.append(a)
        return sample(*a)

    monkeypatch.setattr(moe_mlp, "_sample_busiest_rank_load", counted)
    first = moe_mlp._busiest_rank_load_at(*_ARGS)
    again = moe_mlp._busiest_rank_load_at(*_ARGS)
    assert calls == [_ARGS]
    assert again is first
    assert _bits(first) == _bits(sample(*_ARGS))
    # A different step size is a different sample.
    other = moe_mlp._busiest_rank_load_at(16, 2, 4, 64, 0.0)
    assert len(calls) == 2 and _bits(other) != _bits(first)


def test_the_sampler_does_not_depend_on_what_was_sampled_before():
    alone = _bits(moe_mlp._sample_busiest_rank_load(*_ARGS))
    moe_mlp._sample_busiest_rank_load(16, 2, 4, 64, 0.3)
    assert _bits(moe_mlp._sample_busiest_rank_load(*_ARGS)) == alone


def test_the_table_is_bounded(monkeypatch):
    monkeypatch.setattr(moe_mlp, "_RANK_LOAD_SAMPLES_MAX", 4)
    monkeypatch.setattr(moe_mlp, "_sample_busiest_rank_load", lambda *a: (1.0, 1.0))
    for tokens in range(1, 12):
        moe_mlp._busiest_rank_load_at(16, 2, 4, tokens, 0.0)
        assert len(moe_mlp._RANK_LOAD_SAMPLES) <= 4
    assert moe_mlp._busiest_rank_load_at(16, 2, 4, 11, 0.0) == (1.0, 1.0)


def _task(c):
    pt = P.ParetoPoint(
        model="m",
        checkpoint="M",
        engine="vllm",
        precision="fp8",
        gpu_arch="mi355x",
        scenario="1k/1k",
        isl=1024,
        osl=1024,
        mode="simulate",
        kv_config="hbm",
        parallelism="TP1EP4",
        tp=1,
        ep=4,
        dp_attn=1,
        pp=1,
        gpus=4,
        concurrency=c,
    )
    point = P.asdict(pt)
    for k in ("feasible", "reason", "on_frontier", "interactivity", "total_tput_per_gpu", "e2e_ms"):
        point.pop(k)
    return dict(point=point)


def _samples_on_arrival(task):
    """A stand-in projection: note whether the sample was inherited, then need it."""
    inherited = _ARGS in moe_mlp._RANK_LOAD_SAMPLES
    rows, experts = moe_mlp._busiest_rank_load_at(*_ARGS)
    return P.ParetoPoint(
        **task["point"],
        interactivity=1.0 if inherited else 0.0,
        total_tput_per_gpu=float(rows),
        e2e_ms=float(experts),
    )


def test_later_workers_inherit_what_earlier_ones_sampled(monkeypatch):
    monkeypatch.setattr(P, "project_point", _samples_on_arrival)
    tasks = [_task(c) for c in (1, 2, 4, 8, 16, 32)]
    pts = P.run(tasks, jobs=2, progress=False)
    assert len(pts) == 6
    # The first two start together with nothing; a worker is only forked once
    # an earlier one has reported, so every later one starts with the sample.
    assert sum(p.interactivity for p in pts) == 4.0
    # Inherited or drawn, the value a point used is the sampler's, bit for bit.
    want = _bits(moe_mlp._sample_busiest_rank_load(*_ARGS))
    assert {_bits((p.total_tput_per_gpu, p.e2e_ms)) for p in pts} == {want}
    assert _bits(moe_mlp._RANK_LOAD_SAMPLES[_ARGS]) == want


def test_a_serial_sweep_samples_in_process(monkeypatch):
    monkeypatch.setattr(P, "project_point", _samples_on_arrival)
    pts = P.run([_task(c) for c in (1, 2, 4)], jobs=1, progress=False)
    assert [p.interactivity for p in pts] == [0.0, 1.0, 1.0]


def test_a_full_table_takes_nothing_more(monkeypatch):
    monkeypatch.setattr(moe_mlp, "_RANK_LOAD_SAMPLES_MAX", 2)
    moe_mlp._RANK_LOAD_SAMPLES.update({("a",): (1.0, 1.0), ("b",): (1.0, 1.0)})
    P._keep_rank_load_samples({("c",): (2.0, 2.0)})
    assert set(moe_mlp._RANK_LOAD_SAMPLES) == {("a",), ("b",)}
    # An entry the parent already holds is not replaced by a worker's copy.
    monkeypatch.setattr(moe_mlp, "_RANK_LOAD_SAMPLES_MAX", 8)
    P._keep_rank_load_samples({("a",): (9.0, 9.0), ("c",): (2.0, 2.0)})
    assert moe_mlp._RANK_LOAD_SAMPLES[("a",)] == (1.0, 1.0)
    assert moe_mlp._RANK_LOAD_SAMPLES[("c",)] == (2.0, 2.0)
    # Whatever a worker sends back that is not a table is ignored.
    P._keep_rank_load_samples(None)
    P._keep_rank_load_samples([1, 2])


def test_a_worker_that_dies_still_costs_only_its_point(monkeypatch):
    def _dies_after_sampling(task):
        moe_mlp._busiest_rank_load_at(*_ARGS)
        if task["point"]["concurrency"] == 2:
            import os

            os.kill(os.getpid(), 9)
        return P.ParetoPoint(**task["point"], interactivity=1.0)

    monkeypatch.setattr(P, "project_point", _dies_after_sampling)
    pts = P.run([_task(c) for c in (1, 2, 4)], jobs=2, progress=False)
    by_c = {p.concurrency: p for p in pts}
    assert by_c[1].feasible and by_c[4].feasible
    assert not by_c[2].feasible and by_c[2].reason.startswith("worker failed")
