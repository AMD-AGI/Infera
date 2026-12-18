###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Stepping a decode-only stretch in one go must not change a single number.

Once every resident sequence is decoding and nothing can be admitted, the
scheduler builds the same step over and over until a request arrives or one
finishes. ``simulate_once`` walks such a stretch without rebuilding the schedule
each step. That is a shortcut through the bookkeeping only: the clock, every
inter-token gap, the packing statistics and the random draws of speculative
decoding all have to come out bit-for-bit as the step-at-a-time path gives
them. These run the same workload both ways and compare everything returned.

The cost kernel is a stub whose step time moves with batch *and* context, so a
stretch that advanced the context wrongly, or skipped a step, shows up in the
clock.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass

import pytest

from infera.projection.core.projection.inference_projection import des as des_mod


@dataclass
class _Req:
    input_seq_len: int = 512
    output_seq_len: int = 96
    max_concurrency: int = 8
    max_num_batched_tokens: int = 0
    chunked_prefill_size: int = 0
    speculative_num_tokens: int = 0
    speculative_acceptance_rate: float = 0.0
    tokenize_overhead_us: float = 0.0
    detokenize_overhead_us: float = 0.0
    stream_interval: int = 1
    prefill_decode_interval: int = 0
    min_free_slots_delay: int = 0

    def resolved_max_concurrency(self) -> int:
        return self.max_concurrency

    def resolved_max_context_len(self) -> int:
        return self.input_seq_len + self.output_seq_len + 8

    def resolved_prefix_cache_hit_rate(self) -> float:
        return 0.0


@dataclass
class _Cfg:
    request_config: _Req


class _Kernel:
    """Step cost as a closed form; remembers the order it was asked in."""

    def __init__(self):
        self.asked = []

    def decode_step_latency_ms(self, batch, ctx, q_len):
        self.asked.append(("decode", batch, ctx, q_len))
        return 2.0 + 0.05 * batch + 1e-4 * ctx + 0.3 * q_len

    def mixed_step_latency_ms(self, num_decode, prefill_tokens, ctx, prefill_kv, q_len, **kw):
        self.asked.append(("mixed", num_decode, prefill_tokens, ctx, prefill_kv, q_len, kw))
        return 2.0 + 0.05 * num_decode + 0.002 * prefill_tokens + 1e-4 * ctx + 3e-5 * prefill_kv


class _ScheduledKernel(_Kernel):
    """A drafter whose acceptance falls off with draft position."""

    def speculative_schedule(self):
        return 3, [0.9, 0.6, 0.35]


class _FlatKernel(_Kernel):
    """Every step takes exactly 2 ms, so step boundaries are exact numbers."""

    def decode_step_latency_ms(self, batch, ctx, q_len):
        self.asked.append(("decode", batch, ctx, q_len))
        return 2.0

    def mixed_step_latency_ms(self, num_decode, prefill_tokens, ctx, prefill_kv, q_len, **kw):
        self.asked.append(("mixed", num_decode, prefill_tokens, ctx, prefill_kv, q_len, kw))
        return 2.0


def _exact(v):
    """A structure of the same shape with every float spelled out bit for bit."""
    if isinstance(v, float):
        return v.hex()
    if isinstance(v, dict):
        return {k: _exact(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_exact(x) for x in v]
    return v


def _sessions():
    """Three two-turn conversations, the second turn waiting on the first."""
    reqs = []
    for s in range(3):
        a = des_mod._Req(idx=2 * s, arrival_ms=0.0, prompt_len=300 + 40 * s, output_len=40, sess=s)
        b = des_mod._Req(
            idx=2 * s + 1,
            arrival_ms=0.0,
            prompt_len=420 + 40 * s,
            output_len=30 + 5 * s,
            sess=s,
            dep=2 * s,
            think_ms=12.5,
        )
        reqs += [a, b]
    return reqs


def _tiered():
    """Arrivals whose cache hits sit below HBM and have to be loaded first."""
    return [
        des_mod._Req(
            idx=i,
            arrival_ms=7.0 * i,
            prompt_len=256 + 32 * (i % 5),
            output_len=40 + 6 * (i % 4),
            load_blocks=((i % 4) * 3,),
        )
        for i in range(24)
    ]


# name -> (request-config fields, simulate_once keywords, kernel, environment)
_CLOSED = dict(rate_per_s=0.0, arrival_model="closed")
_CASES = {
    # Every client in step: the whole decode is one stretch.
    "closed-in-step": (dict(), dict(_CLOSED, closed_loop_clients=8, num_requests=48), _Kernel, {}),
    "closed-one-client": (
        dict(max_concurrency=1),
        dict(_CLOSED, closed_loop_clients=1, num_requests=6),
        _Kernel,
        {},
    ),
    # Unequal lengths: completions are staggered, so stretches are short.
    "closed-unequal-lengths": (
        dict(max_concurrency=16, chunked_prefill_size=128),
        dict(_CLOSED, closed_loop_clients=16, num_requests=96, range_ratio=0.3, seed=7),
        _Kernel,
        {},
    ),
    "closed-think-time": (
        dict(chunked_prefill_size=256),
        dict(_CLOSED, closed_loop_clients=8, num_requests=40, closed_loop_think_ms=35.0),
        _Kernel,
        {},
    ),
    # A client that finished early comes back while the others still decode.
    "closed-think-time-unequal": (
        dict(chunked_prefill_size=256),
        dict(
            _CLOSED,
            closed_loop_clients=8,
            num_requests=64,
            closed_loop_think_ms=20.0,
            range_ratio=0.4,
            seed=13,
        ),
        _Kernel,
        {},
    ),
    # More clients than the engine runs: a queue stands behind a full batch.
    "closed-queue-behind-full-batch": (
        dict(max_concurrency=4),
        dict(_CLOSED, closed_loop_clients=12, num_requests=60, range_ratio=0.5, seed=3),
        _Kernel,
        {},
    ),
    "closed-on-the-clock": (
        dict(max_concurrency=8, chunked_prefill_size=128),
        dict(_CLOSED, closed_loop_clients=8, num_requests=400, duration_ms=1500.0),
        _Kernel,
        {},
    ),
    "closed-exclusive-prefill": (
        dict(max_concurrency=8, max_num_batched_tokens=2048),
        dict(
            _CLOSED,
            closed_loop_clients=8,
            num_requests=48,
            prefill_exclusive=True,
            new_seqs_per_step=2,
            range_ratio=0.6,
            seed=11,
        ),
        _Kernel,
        {},
    ),
    # Arrivals land in the middle of a decode and must end the stretch there.
    "poisson-light": (
        dict(max_concurrency=16, chunked_prefill_size=128),
        dict(rate_per_s=6.0, arrival_model="poisson", num_requests=80, seed=1),
        _Kernel,
        {},
    ),
    "poisson-overloaded": (
        dict(max_concurrency=6),
        dict(rate_per_s=60.0, arrival_model="poisson", num_requests=120, seed=2, range_ratio=0.4),
        _Kernel,
        {},
    ),
    "poisson-bursty": (
        dict(max_concurrency=12, chunked_prefill_size=256),
        dict(rate_per_s=12.0, arrival_model="gamma", burstiness=0.3, num_requests=90, seed=5),
        _Kernel,
        {},
    ),
    # The step's token budget: one short of the batch binds, the batch does not.
    "token-budget-binds": (
        dict(max_concurrency=8, max_num_batched_tokens=7, input_seq_len=64),
        dict(_CLOSED, closed_loop_clients=8, num_requests=24),
        _Kernel,
        {},
    ),
    "token-budget-just-fits": (
        dict(max_concurrency=8, max_num_batched_tokens=8, input_seq_len=64),
        dict(_CLOSED, closed_loop_clients=8, num_requests=24),
        _Kernel,
        {},
    ),
    # The KV pool holds admissions back while slots are free.
    "kv-pool-binds": (
        dict(max_concurrency=8),
        dict(_CLOSED, closed_loop_clients=8, num_requests=40, kv_cache_tokens=2000),
        _Kernel,
        {},
    ),
    # Speculative decoding draws per sequence per step; the draws must line up.
    "speculative-flat-rate": (
        dict(speculative_num_tokens=3, speculative_acceptance_rate=0.7),
        dict(_CLOSED, closed_loop_clients=8, num_requests=48, seed=4),
        _Kernel,
        {},
    ),
    "speculative-always-accepted": (
        dict(speculative_num_tokens=2, speculative_acceptance_rate=1.0),
        dict(_CLOSED, closed_loop_clients=8, num_requests=32),
        _Kernel,
        {},
    ),
    "speculative-per-position": (
        dict(max_concurrency=16, chunked_prefill_size=128),
        dict(rate_per_s=10.0, arrival_model="poisson", num_requests=80, seed=9, range_ratio=0.5),
        _ScheduledKernel,
        {},
    ),
    "speculative-token-budget-binds": (
        dict(
            speculative_num_tokens=3,
            speculative_acceptance_rate=0.6,
            max_num_batched_tokens=31,
            input_seq_len=24,
        ),
        dict(_CLOSED, closed_loop_clients=8, num_requests=24, seed=6),
        _Kernel,
        {},
    ),
    # Ranks in lockstep with the prefill delayer holding the queue's head.
    "lockstep-prefill-delayer": (
        dict(max_concurrency=4, chunked_prefill_size=128),
        dict(_CLOSED, closed_loop_clients=10, num_requests=50, range_ratio=0.5, seed=8),
        _Kernel,
        {"INFERASIM_DES_LOCKSTEP": "4", "INFERASIM_PREFILL_DELAY_PASSES": "30"},
    ),
    # The queue is empty when a request arrives behind a full, decoding batch:
    # the delayer's count for it starts at that step, not when a slot frees.
    "lockstep-prefill-delayer-open": (
        dict(max_concurrency=3, chunked_prefill_size=128, output_seq_len=64),
        dict(rate_per_s=9.0, arrival_model="poisson", num_requests=60, seed=12, range_ratio=0.5),
        _Kernel,
        {"INFERASIM_DES_LOCKSTEP": "4", "INFERASIM_PREFILL_DELAY_PASSES": "30"},
    ),
    # Arrivals exactly on a step boundary, and a hair either side of one: a
    # request due at the boundary is seen by the step that starts there.
    "arrival-on-a-step-boundary": (
        dict(max_concurrency=4, input_seq_len=64, output_seq_len=48),
        dict(
            rate_per_s=1.0,
            arrivals=[0.0, 40.0, 60.0 + 5e-10, 80.0 - 5e-10, 100.0 + 2e-9, 300.0, 302.0, 304.0],
        ),
        _FlatKernel,
        {},
    ),
    "host-side-costs": (
        dict(tokenize_overhead_us=3.0, detokenize_overhead_us=40.0),
        dict(_CLOSED, closed_loop_clients=8, num_requests=40),
        _Kernel,
        {"INFERASIM_DES_SERIAL_FRONTEND_US": "2.0"},
    ),
    # A serial front end hands prompts over while the batch is decoding.
    "serial-front-end": (
        dict(max_concurrency=8, chunked_prefill_size=128),
        dict(_CLOSED, closed_loop_clients=8, num_requests=64, seed=14, range_ratio=0.5),
        _Kernel,
        {"INFERASIM_DES_SERIAL_FRONTEND_US": "25.0"},
    ),
    # Blocks arriving from a lower tier release a request in mid-decode.
    "tier-loads": (
        dict(max_concurrency=6),
        dict(rate_per_s=1.0, prebuilt=_tiered, tier_block_ms=(1.75,)),
        _Kernel,
        {},
    ),
    "session-replay": (
        dict(max_concurrency=2),
        dict(_CLOSED, closed_loop_clients=2, prebuilt=_sessions),
        _Kernel,
        {},
    ),
    # The client sees a request's first tokens only at its first stream flush,
    # which falls in the middle of a decode stretch.
    "stream-interval": (
        dict(stream_interval=8, max_concurrency=16, chunked_prefill_size=128),
        dict(_CLOSED, closed_loop_clients=16, num_requests=96, range_ratio=0.3, seed=7),
        _Kernel,
        {},
    ),
    "stream-interval-speculative": (
        dict(stream_interval=6, speculative_num_tokens=3, speculative_acceptance_rate=0.7),
        dict(_CLOSED, closed_loop_clients=8, num_requests=48, seed=4),
        _Kernel,
        {},
    ),
    # A flush longer than some outputs: those are seen when they end.
    "stream-interval-past-the-output": (
        dict(stream_interval=64, max_concurrency=8, output_seq_len=96),
        dict(rate_per_s=8.0, arrival_model="poisson", num_requests=60, seed=2, range_ratio=0.2),
        _Kernel,
        {},
    ),
    # Prefill steps are held apart by decode steps, and counted in steps.
    "prefill-spacing": (
        dict(prefill_decode_interval=4, max_concurrency=8, chunked_prefill_size=128),
        dict(rate_per_s=20.0, arrival_model="poisson", num_requests=80, seed=1, range_ratio=0.5),
        _Kernel,
        {},
    ),
    "prefill-spacing-exclusive": (
        dict(prefill_decode_interval=6, max_concurrency=8, max_num_batched_tokens=2048),
        dict(
            _CLOSED,
            closed_loop_clients=12,
            num_requests=60,
            prefill_exclusive=True,
            range_ratio=0.5,
            seed=11,
        ),
        _Kernel,
        {},
    ),
    # Newcomers wait for a group of free slots behind a batch that decodes on.
    "grouped-admission": (
        dict(min_free_slots_delay=3, max_concurrency=6),
        dict(_CLOSED, closed_loop_clients=12, num_requests=60, range_ratio=0.5, seed=3),
        _Kernel,
        {},
    ),
    "engine-time-per-prefill": (
        dict(chunked_prefill_size=128),
        dict(_CLOSED, closed_loop_clients=8, num_requests=40, range_ratio=0.5, seed=5),
        _Kernel,
        {"INFERASIM_DES_ADMIT_MS": "40"},
    ),
}


def _simulate(case: str, fast: bool, monkeypatch, without=(), **extra):
    """Run ``case``; ``without`` names request fields and variables to leave at their defaults."""
    req_kw, sim_kw, kernel_cls, env = _CASES[case]
    req_kw = {k: v for k, v in req_kw.items() if k not in without}
    for k, v in env.items():
        if k in without:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    monkeypatch.setattr(des_mod, "_FAST_DECODE_RUNS", fast)
    sim_kw = dict(sim_kw)
    if "prebuilt" in sim_kw:
        sim_kw["prebuilt"] = sim_kw["prebuilt"]()
    kernel = kernel_cls()
    res = des_mod.simulate_once(
        _Cfg(_Req(**req_kw)), kernel, return_samples=True, **{**sim_kw, **extra}
    )
    return res, kernel


@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_decode_stretch_changes_nothing(case, monkeypatch):
    slow, slow_kernel = _simulate(case, False, monkeypatch)
    fast, fast_kernel = _simulate(case, True, monkeypatch)
    assert slow.num_requests > 0, "the case must complete requests to compare anything"
    a, b = _exact(dataclasses.asdict(slow)), _exact(dataclasses.asdict(fast))
    for key in a:
        assert a[key] == b[key], (case, key)
    # The same step compositions were priced, first seen in the same order.
    assert fast_kernel.asked == slow_kernel.asked


@pytest.mark.parametrize(
    "case,knob",
    [
        ("stream-interval", "stream_interval"),
        ("stream-interval-speculative", "stream_interval"),
        ("stream-interval-past-the-output", "stream_interval"),
        ("prefill-spacing", "prefill_decode_interval"),
        ("prefill-spacing-exclusive", "prefill_decode_interval"),
        ("grouped-admission", "min_free_slots_delay"),
        ("engine-time-per-prefill", "INFERASIM_DES_ADMIT_MS"),
    ],
)
def test_the_serving_knob_of_a_case_is_in_force(case, knob, monkeypatch):
    """Guards the comparison above against a knob the run never read."""
    with_knob, _ = _simulate(case, True, monkeypatch)
    without, _ = _simulate(case, True, monkeypatch, without=(knob,))
    assert _exact(dataclasses.asdict(with_knob)) != _exact(dataclasses.asdict(without))


@pytest.mark.parametrize("case", ["speculative-flat-rate", "speculative-per-position"])
def test_a_decode_stretch_keeps_each_requests_own_acceptance(case, tmp_path, monkeypatch):
    """A request's acceptance factor applies in a stretch as it does step by step."""
    spread = tmp_path / "spread.json"
    spread.write_text(json.dumps([{"max_prompt": 0, "factors": [0.5, 0.8, 1.0, 1.3, 1.9]}]))
    base, _ = _simulate(case, True, monkeypatch)
    monkeypatch.setenv("INFERASIM_DES_ACCEPT_SPREAD", str(spread))
    slow, slow_kernel = _simulate(case, False, monkeypatch)
    fast, fast_kernel = _simulate(case, True, monkeypatch)
    a, b = _exact(dataclasses.asdict(slow)), _exact(dataclasses.asdict(fast))
    for key in a:
        assert a[key] == b[key], (case, key)
    assert fast_kernel.asked == slow_kernel.asked
    assert a != _exact(dataclasses.asdict(base)), "the spread must change the run"


@pytest.mark.parametrize("case", sorted(_CASES))
def test_a_step_record_run_is_unchanged(case, monkeypatch):
    """Per-step records want every step's composition, so nothing is skipped."""
    slow, _ = _simulate(case, False, monkeypatch, record_steps=True)
    fast, _ = _simulate(case, True, monkeypatch, record_steps=True)
    assert fast.steps and _exact(fast.steps) == _exact(slow.steps)
    plain, _ = _simulate(case, True, monkeypatch)
    # And recording the steps does not change the run they describe.
    assert len(fast.steps) == int(plain.packing["num_steps"])
    assert _exact(dataclasses.asdict(plain))["itl"] == _exact(dataclasses.asdict(fast))["itl"]


def _schedule_entries(case: str, fast: bool, monkeypatch) -> int:
    """How many per-sequence schedule entries the run built."""
    reads = [0]
    kv_len = des_mod._Req.kv_len.fget

    def counted(self):
        reads[0] += 1
        return kv_len(self)

    monkeypatch.setattr(des_mod._Req, "kv_len", property(counted))
    _simulate(case, fast, monkeypatch)
    return reads[0]


@pytest.mark.parametrize(
    "case,least",
    [
        ("closed-in-step", 20.0),
        ("closed-queue-behind-full-batch", 3.0),
        ("poisson-light", 3.0),
        ("speculative-flat-rate", 2.0),
        ("lockstep-prefill-delayer", 2.0),
        ("stream-interval-past-the-output", 5.0),
        ("stream-interval-speculative", 2.0),
        ("grouped-admission", 2.0),
    ],
)
def test_the_stretch_is_actually_taken(case, least, monkeypatch):
    """Guards the comparison above against passing because nothing was skipped."""
    slow = _schedule_entries(case, False, monkeypatch)
    fast = _schedule_entries(case, True, monkeypatch)
    assert slow >= least * fast, (case, slow, fast)
