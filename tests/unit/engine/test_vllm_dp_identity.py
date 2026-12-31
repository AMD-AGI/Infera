###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The DP identity a vLLM worker registers, and INFERA_VLLM_DP_ENGINE_LB.

A DP engine registers dp_size so the router fans it out into one target per
rank and pins each request with a rank header. With INFERA_VLLM_DP_ENGINE_LB=1
a PD decode registers as a single worker instead, and vLLM's own DP balancer
picks the rank (P4D4 decode: the router's input-token booking left one rank
KV-full 60% of the time while another sat at 78%). Any other role ignores the
variable: a prefill's KV is pulled per rank, so it must keep its ranks.
"""

from __future__ import annotations

import pytest

from infera.common.worker_pool import DisaggMode
from infera.engine.vllm.args import _dp_identity


@pytest.mark.parametrize("mode", list(DisaggMode))
def test_dp_engine_registers_its_size_and_rank(mode):
    assert _dp_identity(4, None, mode) == (4, None)
    assert _dp_identity(4, 2, mode) == (4, 2)


@pytest.mark.parametrize("mode", list(DisaggMode))
def test_single_rank_registers_no_dp_identity(mode):
    assert _dp_identity(1, None, mode) == (None, None)
    assert _dp_identity(None, None, mode) == (None, None)


def test_engine_lb_registers_a_decode_dp_engine_as_one_worker(monkeypatch):
    monkeypatch.setenv("INFERA_VLLM_DP_ENGINE_LB", "1")
    assert _dp_identity(4, None, DisaggMode.DECODE) == (None, None)
    assert _dp_identity(4, 3, DisaggMode.DECODE) == (None, None)


@pytest.mark.parametrize("mode", [DisaggMode.PREFILL, DisaggMode.MIXED])
def test_engine_lb_is_ignored_off_the_decode(monkeypatch, caplog, mode):
    # A prefill registered as one worker gets no pinned rank, and the decode then
    # pulls its KV from engine_id instead of engine_id_dp{rank}.
    monkeypatch.setenv("INFERA_VLLM_DP_ENGINE_LB", "1")
    assert _dp_identity(4, None, mode) == (4, None)
    assert _dp_identity(4, 1, mode) == (4, 1)
    assert "INFERA_VLLM_DP_ENGINE_LB=1 ignored" in caplog.text


def test_engine_lb_needs_the_exact_value(monkeypatch):
    monkeypatch.setenv("INFERA_VLLM_DP_ENGINE_LB", "0")
    assert _dp_identity(4, None, DisaggMode.DECODE) == (4, None)
