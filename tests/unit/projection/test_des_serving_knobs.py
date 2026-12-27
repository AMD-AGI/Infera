###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Serving knobs that move the AgentX Pareto curve without changing a kernel.

A stream interval moves decode time from the client's TPOT into its TTFT: the
first token the client sees comes with the first flush, and AgentX divides the
rest of the response by the time after it. Prefill spacing and grouped
admission trade queue time for fewer prefill stalls in the decoding requests.
The cost kernel is the closed-loop stub, so each effect follows from scheduling
alone.
"""

from __future__ import annotations

from dataclasses import dataclass

from infera.projection.core.projection.inference_projection import des as des_mod

from .test_des_closed_loop import _Cfg, _Kernel
from .test_des_closed_loop import _Req as _BaseReq


@dataclass
class _Req(_BaseReq):
    stream_interval: int = 1
    prefill_decode_interval: int = 0
    min_free_slots_delay: int = 0
    max_num_seqs: int = 0


def _run(clients=8, requests_per_client=6, range_ratio=1.0, **kw):
    cfg = _Cfg(_Req(max_concurrency=clients, chunked_prefill_size=256, **kw))
    return des_mod.simulate_once(
        cfg,
        _Kernel(),
        rate_per_s=0.0,
        arrival_model="closed",
        num_requests=clients * requests_per_client,
        warmup_frac=0.5,
        closed_loop_clients=clients,
        range_ratio=range_ratio,
        seed=3,
    )


def test_a_stream_interval_of_one_changes_nothing():
    assert _run().tpot == _run(stream_interval=1).tpot


def test_a_stream_interval_moves_decode_time_from_tpot_into_ttft():
    base, buffered = _run(), _run(stream_interval=32)
    assert buffered.ttft["mean"] > base.ttft["mean"]
    assert buffered.tpot["mean"] < base.tpot["mean"]
    # The server runs the same steps, so the response ends when it did.
    assert abs(buffered.e2e["mean"] - base.e2e["mean"]) < 1e-6
    # About 31 of 255 decode intervals leave the TPOT window.
    assert 0.85 < buffered.tpot["mean"] / base.tpot["mean"] < 0.9


def test_an_interval_longer_than_the_response_shows_it_all_at_the_end():
    res = _run(stream_interval=10_000)
    assert abs(res.ttft_arrival["mean"] - res.e2e["mean"]) < 1e-6


def test_prefill_spacing_queues_newcomers_and_spares_the_decodes():
    # Mixed lengths, so requests finish apart and prefills land among decodes.
    mixed = dict(clients=16, range_ratio=0.2)
    base, spaced = _run(**mixed), _run(prefill_decode_interval=8, **mixed)
    assert spaced.ttft["mean"] > base.ttft["mean"]
    # Fewer steps stall for prefill, each carrying more of it.
    spaced_frac = spaced.packing["prefill_step_fraction"]
    assert spaced_frac < 0.8 * base.packing["prefill_step_fraction"]


def test_grouped_admission_waits_for_free_slots():
    capped = dict(clients=16, max_num_seqs=4, range_ratio=0.2)
    single, grouped = _run(**capped), _run(min_free_slots_delay=4, **capped)
    assert grouped.queue_wait["mean"] > single.queue_wait["mean"]


def test_a_cap_below_the_clients_queues_them_and_counts_the_wait_in_ttft():
    free, capped = _run(clients=16), _run(clients=16, max_num_seqs=2)
    assert capped.queue_wait["mean"] > 0.0
    assert capped.ttft_arrival["mean"] > free.ttft_arrival["mean"]
    assert capped.tpot["mean"] < free.tpot["mean"]
