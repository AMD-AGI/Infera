###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################

"""Serving perf/W and perf/W/$: cap sweep, SLO-aware cap choice, best per objective."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from infera.projection.agents.tuning_agent.cli import best_serving_by_objective
from infera.projection.agents.tuning_agent.config import (
    AgentConfig,
    BenchmarkHost,
    LLMConfig,
    OptimizationConfig,
    TargetCluster,
    load_config,
)
from infera.projection.agents.tuning_agent.evaluator import (
    EvalResult,
    _apply_efficiency,
    _apply_power,
    _power_flags,
)
from infera.projection.agents.tuning_agent.history import History
from infera.projection.agents.tuning_agent.inference_tuning import (
    parse_inference_metrics,
    resolve_objective,
)
from infera.projection.core.projection.power import PowerConfig, project_serving_power
from infera.projection.core.projection.power.specs import POWER_PROFILE_DIR_ENV

COST = {"gpu_capex_usd": 30000.0, "amortization_years": 4, "electricity_usd_per_kwh": 0.12}
CAPS = [600.0, 900.0, 1200.0, 1400.0]


@pytest.fixture(autouse=True)
def _no_private_profiles(monkeypatch):
    monkeypatch.delenv(POWER_PROFILE_DIR_ENV, raising=False)
    monkeypatch.delenv("INFERASIM_POWER_CAP_W", raising=False)


def _config():
    req = SimpleNamespace(input_seq_len=1000, output_seq_len=1000, batch_size=64)
    return SimpleNamespace(request_config=req)


def _perf():
    return SimpleNamespace(
        decode_throughput_tps=8000.0,
        prefill_throughput_tps=80000.0,
        decode_step_latency_ms=10.0,
        ttft_ms=50.0,
        itl_ms=10.0,
        is_disaggregated=False,
        replica_gpus=8,
        extras={"serving_continuous_batching": True},
    )


def _stdout(capsys, cost=None):
    cfg = PowerConfig.from_dict({"cost": cost or {}})
    r = project_serving_power(_perf(), _config(), gpu_arch="mi355x", config=cfg, cap_sweep_w=CAPS)
    capsys.readouterr()
    print("TTFT (prefill): 50.00 ms")
    print("ITL / TPOT: 10.00 ms")
    r.print()
    return capsys.readouterr().out, r


def _agent_cfg(slo=None, objective="perf_per_watt_per_dollar", cost=COST):
    return AgentConfig(
        target_cluster=TargetCluster(name="t", power_cap_candidates_w=CAPS, cost=dict(cost)),
        benchmark_host=BenchmarkHost(),
        optimization=OptimizationConfig(mode="inference", objective=objective, slo=slo or {}),
        llm=LLMConfig(),
    )


def test_sweep_rows_carry_capped_latency_and_parse_back(capsys):
    out, r = _stdout(capsys, COST)
    assert [row["cap_w"] for row in r.cap_sweep] == CAPS
    assert "Output Tokens/$:" in out
    m = parse_inference_metrics(out)
    assert m["ttft_ms"] == pytest.approx(50.0)
    rows = m["cap_sweep"]
    assert [row["cap_w"] for row in rows] == CAPS
    # A lower cap can only stretch the prompt phase.
    ttfts = [row["first_token_ms"] for row in rows]
    assert ttfts == sorted(ttfts, reverse=True)
    assert m["output_tokens_per_joule"] == pytest.approx(1.0 / m["joules_per_output_token"])


def test_power_flags_pass_candidate_caps():
    flags = _power_flags(_agent_cfg())
    i = flags.index("--power-cap-sweep-w")
    assert flags[i + 1 :] == ["600", "900", "1200", "1400"]


def _scored(capsys, slo=None) -> EvalResult:
    out, _ = _stdout(capsys)
    res = EvalResult(legal=True)
    for k, v in parse_inference_metrics(out).items():
        setattr(res, k, v)
    cfg = _agent_cfg(slo=slo)
    _apply_power(res, cfg)
    _apply_efficiency(res, cfg)
    return res


def test_ttft_slo_limits_how_low_the_cap_goes(capsys):
    free = _scored(capsys)
    ttft_at = {row["cap_w"]: row["first_token_ms"] for row in free.cap_sweep}
    assert free.output_tokens_per_joule and free.tokens_per_dollar and free.perf_per_watt_per_dollar
    budget = (ttft_at[900.0] + ttft_at[600.0]) / 2
    if ttft_at[600.0] <= budget:
        pytest.skip("the 600 W cap does not stretch TTFT for this footprint")
    tight = _scored(capsys, slo={"ttft_ms": budget})
    assert 600.0 not in [row["cap_w"] for row in tight.cap_sweep]
    assert all(c != 600.0 for c in tight.power_cap_choice_w.values())


def test_weight_dtypes_restrict_the_search(tmp_path):
    from infera.projection.agents.tuning_agent.inference_tuning import derive_inference_legality

    tc = tmp_path / "tc.yaml"
    tc.write_text("target_cluster:\n  name: c\n  weight_dtypes: [BF16, fp8]\n")
    cluster = load_config(tc, tmp_path / "w.yaml").target_cluster
    assert cluster.weight_dtypes == ["bf16", "fp8"]
    arch = SimpleNamespace(
        num_attention_heads=32,
        hidden_size=4096,
        num_layers=36,
        is_moe=False,
        num_experts=0,
        index_topk=0,
        checkpoint_weight_dtypes=None,
        num_query_groups=8,
        seq_length=4096,
    )
    assert derive_inference_legality(arch, cluster).weight_dtype == ["bf16", "fp8"]
    assert "fp4" in derive_inference_legality(arch, TargetCluster(name="d")).weight_dtype


def test_best_by_objective_and_aliases(tmp_path, capsys):
    h = History(path=tmp_path / "t.jsonl")
    h.add({"tp": 8, "pp": 1, "ep": 1, "batch_size": 64}, _scored(capsys))
    best = best_serving_by_objective(h)
    assert set(best) == {
        "decode_throughput_tps_per_gpu",
        "output_tokens_per_joule",
        "tokens_per_dollar",
        "perf_per_watt_per_dollar",
    }
    assert resolve_objective("perf_per_watt") == "output_tokens_per_joule"
    assert resolve_objective("perf_per_dollar") == "tokens_per_dollar"

    tc = tmp_path / "tc.yaml"
    tc.write_text(
        "target_cluster:\n  name: c\n  power_cap_candidates_w: [800, 1200]\n"
        "optimization:\n  mode: inference\n  objective: perf_per_dollar\n"
    )
    with pytest.raises(ValueError, match="cost"):
        load_config(tc, tmp_path / "w.yaml")
