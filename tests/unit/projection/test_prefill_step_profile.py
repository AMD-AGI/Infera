import pytest

from infera.projection.core.projection.inference_projection.collectives import (
    InferenceCollectiveModel,
    PrefillTPAllReduceProfile,
)
from infera.projection.core.projection.inference_projection.step_cost import PrefillStepProfile
from infera.projection.core.projection.training_config import (
    InferenceCollectiveConfig,
    ModelConfig,
    ModelParallelConfig,
)


def test_prefill_dispatch_overlaps_device_service():
    profile = PrefillStepProfile(50, 200, 2)
    assert profile.wall_ms(4, compute_ms=10, collective_ms=4) == pytest.approx(46)
    assert profile.wall_ms(4, compute_ms=30, collective_ms=4) == pytest.approx(74)
    assert profile.wall_ms(4, compute_ms=30, collective_ms=4, other_device_ms=8) == pytest.approx(82)


@pytest.mark.parametrize("invalid", [-1, 0, float("inf"), float("nan")])
def test_prefill_profile_rejects_invalid_cadence(invalid):
    with pytest.raises(ValueError, match="host_us_per_launch"):
        PrefillStepProfile(50, invalid, 1)


@pytest.mark.parametrize(
    ("tp", "dp", "expected_size", "expected_ar", "has_agrs"),
    [(4, 1, 4, 2.0, False), (4, 2, 2, 1.0, True), (4, 4, 1, 0.0, True)],
)
def test_vllm_prefill_uses_physical_tp_subgroup(
    monkeypatch, tp, dp, expected_size, expected_ar, has_agrs
):
    mp = ModelParallelConfig(
        tensor_model_parallel_size=tp,
        expert_model_parallel_size=tp,
        attention_data_parallel_size=dp,
    )
    comm = InferenceCollectiveModel(ModelConfig(hidden_size=5120), mp, InferenceCollectiveConfig())
    sizes = []

    def one(batch, tokens, ranks):
        sizes.append((batch, tokens, ranks))
        return float(ranks > 1)

    monkeypatch.setattr(comm, "_one_tp_allreduce_ms", one)
    ar, agrs = comm.vllm_prefill_moe_collectives_ms(4, 1024)
    assert sizes == [(4 // dp, 1024, expected_size)]
    assert ar == expected_ar
    assert bool(agrs > 0) == has_agrs


def test_profiled_prefill_tp_ar_prices_local_payload_once(monkeypatch):
    mp = ModelParallelConfig(
        tensor_model_parallel_size=8,
        expert_model_parallel_size=8,
        attention_data_parallel_size=4,
    )
    cc = InferenceCollectiveConfig(
        vllm_prefill_collectives=True,
        prefill_tp_ar_profile={
            "reductions_per_layer": 2,
            "embedding_reductions": 1,
            "activation_element_bytes": 2,
            "service_ms_by_group": {"2": [[128, 0.1], [256, 0.3]]},
        },
    )
    comm = InferenceCollectiveModel(ModelConfig(hidden_size=8), mp, cc)
    assert comm.uses_prefill_tp_ar_profile
    # The busiest rank has eight prefill and four decode rows, at 16 bytes each.
    assert comm.profiled_prefill_tp_ar_ms(4, 8, 4, 40) == pytest.approx((0.4, 0.2))
    monkeypatch.setattr(comm, "_one_tp_allreduce_ms", lambda b, q, ranks: 0.5)
    assert comm.profiled_prefill_tp_ar_ms(4, 32, 4, 40) == pytest.approx((1.0, 0.5))

    cc.prefill_tp_ar_profile.update(full_layers=20, tail_tokens=4)
    replay = InferenceCollectiveModel(ModelConfig(hidden_size=8), mp, cc)
    # Tail payload is 128 bytes including the unchanged four decode rows.
    assert replay.profiled_prefill_tp_ar_ms(4, 8, 4, 40) == pytest.approx((0.3, 0.2))


def test_tp_ar_profile_requires_ordered_payloads():
    with pytest.raises(ValueError, match="increasing bytes"):
        PrefillTPAllReduceProfile(2, 1, 2, {"2": [[256, 0.1], [128, 0.2]]})
