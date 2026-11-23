from types import SimpleNamespace

import pytest

from infera.projection.core.projection.inference_projection.des import _CostKernel, _Req, simulate_once
from infera.projection.core.projection.inference_projection.step_cost import EagerDispatchQueue, GraphRoundProfile
from infera.projection.core.projection.training_config import InferenceRequestConfig


def test_eager_dispatch_queue_overlaps_next_batch_and_restarts_after_idle():
    queue = EagerDispatchQueue()
    assert queue.step_ms(0, 100, 140, 10) == 150
    assert queue.step_ms(150, 100, 140, 10) == 140
    assert queue.step_ms(290, 100, 20, 10) == 20
    queue.reset()
    assert queue.step_ms(500, 100, 20, 10) == 102
    queue.reset(graph_lead_ms=5)
    assert queue.step_ms(700, 100, 20, 10) == 97


def test_eager_dispatch_waits_for_the_output_two_batches_back():
    queue = EagerDispatchQueue()
    assert queue.step_ms(0, 10, 200, 10) == 201
    assert queue.step_ms(201, 10, 200, 10) == 200
    assert queue.step_ms(401, 10, 20, 10) == 20
    assert queue.host_end_ms == 211


def test_eager_dispatch_charges_the_host_handoff_between_batches():
    queue = EagerDispatchQueue()
    assert queue.step_ms(0, 100, 30, 10, handoff_ms=8) == 103
    assert queue.step_ms(103, 100, 30, 10, handoff_ms=8) == 108
    queue.reset()
    assert queue.step_ms(300, 100, 30, 10, handoff_ms=8) == 103


class _Projector:
    def __init__(self, profile):
        self._graph_round_profile = profile
        self.cfg = SimpleNamespace()

    def decode_step_latency_ms(self, batch, ctx, q_len):
        return 5 + batch

    def mixed_step_latency_ms(self, *args, **kwargs):
        return 100


def test_full_graph_uses_shared_rank_padding_and_charges_reentry_once(monkeypatch):
    monkeypatch.delenv("INFERASIM_DES_DPA_SPREAD", raising=False)
    profile = GraphRoundProfile(
        capture_sizes=(1, 2, 4, 8),
        decode_padding_fraction=0.5,
        decode_ep_ms=0.5,
        post_mixed_ms=2.5,
    )
    projector = _Projector(profile)
    projector.cfg.model_parallel_config = SimpleNamespace(expert_model_parallel_size=8)
    kernel = _CostKernel(projector, q_len=1)
    assert kernel.decode_step_ms(5, 1024, rank_batch=[2, 3]) == 12.5
    assert kernel.decode_step_ms(5, 1024, rank_batch=[2, 3], after_mixed=True) == 15
    assert kernel.decode_step_ms(5, 1024, rank_batch=[2, 3]) == 12.5
    # An uncaptured batch has no graph runtime profile.
    assert kernel.decode_step_ms(10, 1024, rank_batch=[1, 9]) == 15


def test_mixed_runtime_cost_uses_actual_eager_work_and_skips_prefill_only(monkeypatch):
    monkeypatch.delenv("INFERASIM_DES_DPA_SPREAD", raising=False)
    profile = GraphRoundProfile(
        capture_sizes=(1, 2, 4),
        mixed_prefill_token_us=2,
        mixed_remote_token_us=3,
        mixed_extra_prefill_ms=1,
    )
    projector = _Projector(profile)
    projector.cfg.model_parallel_config = SimpleNamespace(attention_data_parallel_size=2)
    kernel = _CostKernel(projector, q_len=1, dpa_spread=True)
    assert kernel.mixed_step_ms(4, 2000, 512, 1000, 3, prefill_ranks=2, max_rank_prefill_tokens=1000) == 106
    assert kernel.mixed_step_ms(0, 2000, 512, 1000, 3, prefill_ranks=2, max_rank_prefill_tokens=1000) == 100


def test_capture_sizes_are_checked():
    with pytest.raises(ValueError, match="strictly increasing"):
        GraphRoundProfile(capture_sizes=(1, 4, 4))


def test_eager_dispatch_floor_is_shared_with_the_mixed_device_path(monkeypatch):
    monkeypatch.delenv("INFERASIM_DES_DPA_SPREAD", raising=False)
    profile = GraphRoundProfile(
        capture_sizes=(1, 2, 4),
        mixed_tp_dp_host_us_per_launch={8: 59.0},
        mixed_prefill_token_us=3,
    )
    projector = _Projector(profile)
    projector.mixed_dispatch_floor_ms = lambda: 108.0
    kernel = _CostKernel(projector, q_len=1)
    assert kernel.mixed_step_ms(4, 1000, 512, 1000, max_rank_prefill_tokens=1000) == 108
    assert kernel.mixed_step_ms(4, 4000, 512, 4000, max_rank_prefill_tokens=4000) == 112
    assert kernel.mixed_step_ms(0, 1000, 512, 1000, max_rank_prefill_tokens=1000) == 100


def test_mixed_cost_uses_analytical_device_service_only_with_dispatch_state():
    profile = GraphRoundProfile(capture_sizes=(1, 2, 4), eager_device_scale=2)
    projector = _Projector(profile)
    projector.cfg.model_parallel_config = SimpleNamespace(attention_data_parallel_size=2)
    projector.eager_host_work = lambda _: (80, 10)
    projector.mixed_step_latency_ms = lambda *a, device_only=False, **kw: 20 if device_only else 100
    kernel = _CostKernel(projector, q_len=1, dpa_spread=True)
    assert kernel.mixed_step_ms(4, 512, 512, 1024) == 100
    assert kernel.mixed_step_ms(4, 512, 512, 1024, eager_dispatch=EagerDispatchQueue()) == 84


def test_colocated_dp_overlaps_eager_dispatch_across_mixed_rounds():
    profile = GraphRoundProfile(
        capture_sizes=(1, 2, 4), eager_device_scale=1,
        eager_after_graph_lead_ms=3, eager_handoff_ms=8,
    )
    projector = _Projector(profile)
    projector.cfg.model_parallel_config = SimpleNamespace(
        attention_data_parallel_size=2, expert_model_parallel_size=2,
    )
    projector.eager_host_work = lambda _: (100, 10)
    projector.mixed_step_latency_ms = (
        lambda _, tokens, *args, device_only=False, **kwargs: 0.6 * tokens if device_only else 100
    )
    config = SimpleNamespace(
        request_config=InferenceRequestConfig(
            input_seq_len=257, output_seq_len=8, max_concurrency=2, max_num_batched_tokens=256,
        ),
        model_parallel_config=projector.cfg.model_parallel_config,
    )
    result = simulate_once(
        config, projector, rate_per_s=0, prebuilt=[_Req(0, 0, 128, 10), _Req(1, 101, 257, 4)],
        record_steps=True, dp_local_queues=True,
    )
    mixed = [s["step_ms"] for s in result.steps if s["num_prefill_reqs"] and s["num_decode_reqs"]]
    assert mixed == pytest.approx([160.6, 48.24])


def test_sparse_dp_graph_cost_keeps_context_independent_work(monkeypatch):
    monkeypatch.delenv("INFERASIM_DES_DPA_SPREAD", raising=False)
    profile = GraphRoundProfile(
        capture_sizes=(1, 2, 4),
        decode_dp_context_floor_tokens=512,
        decode_padding_fraction=0.5,
    )
    projector = _Projector(profile)
    projector.decode_step_latency_ms = lambda batch, ctx, q_len: batch + (4 if ctx == 512 else 2)
    kernel = _CostKernel(projector, q_len=1)
    assert kernel.decode_step_ms(5, 2048, rank_batch=[2, 3]) == 10.5
    assert kernel.decode_step_ms(3, 2048, rank_batch=[3]) == 5


def test_colocated_des_charges_reentry_on_the_first_decode_after_mixed(monkeypatch):
    monkeypatch.delenv("INFERASIM_DES_DPA_SPREAD", raising=False)
    profile = GraphRoundProfile(capture_sizes=(1, 2, 4), post_mixed_ms=3)
    config = SimpleNamespace(
        request_config=InferenceRequestConfig(input_seq_len=128, output_seq_len=5, max_concurrency=2),
        model_parallel_config=SimpleNamespace(attention_data_parallel_size=1),
    )
    requests = [_Req(0, 0, 128, 5), _Req(1, 101, 128, 5), _Req(2, 1000, 128, 3)]
    result = simulate_once(config, _Projector(profile), rate_per_s=0, prebuilt=requests, record_steps=True)
    mixed = next(i for i, step in enumerate(result.steps)
                 if step["num_prefill_reqs"] and step["num_decode_reqs"])
    assert result.steps[mixed + 1]["step_ms"] == 10
    assert result.steps[mixed + 2]["step_ms"] == 7
    # A cold prefill and its first decode after the idle gap are ordinary rounds.
    assert [step["step_ms"] for step in result.steps[-3:]] == [100, 6, 6]


def test_one_token_prefill_append_can_use_decode_graph_without_changing_ttft_events(monkeypatch):
    monkeypatch.delenv("INFERASIM_DES_DPA_SPREAD", raising=False)
    profile = GraphRoundProfile(
        capture_sizes=(1, 2, 4), post_mixed_ms=3, one_token_prefill_decode_graph=True,
    )
    config = SimpleNamespace(
        request_config=InferenceRequestConfig(
            input_seq_len=16, output_seq_len=8, max_concurrency=2, max_num_batched_tokens=16,
        ),
        model_parallel_config=SimpleNamespace(attention_data_parallel_size=1),
    )
    result = simulate_once(
        config, _Projector(profile), rate_per_s=0,
        prebuilt=[_Req(0, 0, 8, 10), _Req(1, 101, 16, 4)],
        record_steps=True, return_samples=True,
    )
    mixed = next(i for i, step in enumerate(result.steps)
                 if step["num_prefill_reqs"] and step["num_decode_reqs"])
    tail = result.steps[mixed + 1]
    assert tail["step_ms"] == 10
    assert tail["num_prefill_reqs"] == 1
    assert result.steps[mixed + 2]["step_ms"] == 7
