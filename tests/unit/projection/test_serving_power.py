###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""A power cap costs a serving deployment where its clock-bound work is.

Prefill is wide GEMMs and slows with the clock; decode streams weights and KV
and barely notices it. The same cap therefore stretches TTFT far more than
ITL, and an engine idling under a light offered load pays for its idle power
in every token it does serve. These tests pin that accounting down without
the simulator.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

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
    _apply_power,
    _power_flags,
)
from infera.projection.agents.tuning_agent.inference_tuning import (
    COST_OBJECTIVES,
    POWER_OBJECTIVES,
    parse_inference_metrics,
)
from infera.projection.core.projection.power import (
    ServingFootprintRecorder,
    project_serving_power,
    serving_loads,
)
from infera.projection.core.projection.power.specs import POWER_PROFILE_DIR_ENV


@pytest.fixture(autouse=True)
def _no_private_profiles(monkeypatch):
    monkeypatch.delenv(POWER_PROFILE_DIR_ENV, raising=False)
    monkeypatch.delenv("INFERASIM_POWER_CAP_W", raising=False)


def _config(isl=1000, osl=1000, batch=64):
    req = SimpleNamespace(input_seq_len=isl, output_seq_len=osl, batch_size=batch)
    return SimpleNamespace(request_config=req)


def _perf(**kw):
    base = dict(
        decode_throughput_tps=8000.0,
        prefill_throughput_tps=80000.0,
        decode_step_latency_ms=10.0,
        ttft_ms=50.0,
        itl_ms=10.0,
        is_disaggregated=False,
        replica_gpus=8,
        extras={"serving_continuous_batching": True},
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _disagg_perf():
    return _perf(
        is_disaggregated=True,
        prefill_replica_gpus=4,
        decode_replica_gpus=8,
        extras={"prefill_replicas": 2, "decode_replicas": 1},
    )


# ---------------------------------------------------------------------------
# Duty cycle
# ---------------------------------------------------------------------------


def test_colocated_engine_splits_its_second_by_prompt_demand():
    (pool,) = serving_loads(_perf(), _config())
    # 8000 tok/s generated at ISL == OSL needs 8000 prompt tok/s out of 80000.
    assert pool.name == "engine" and pool.gpus == 8
    assert pool.prefill_ms == pytest.approx(100.0)
    assert pool.decode_ms == pytest.approx(900.0)
    assert pool.idle_ms == pytest.approx(0.0)


def test_offered_load_below_capacity_leaves_the_engine_idle():
    extras = {"offered_request_rate": 2.0, "utilization": 0.25, "saturated": False}
    (pool,) = serving_loads(_perf(extras=extras), _config())
    assert pool.idle_ms == pytest.approx(750.0)
    assert pool.prefill_ms == pytest.approx(25.0)
    assert pool.decode_ms == pytest.approx(225.0)


def test_collective_latency_floor_raises_decode_comm_share():
    extras = {
        "serving_continuous_batching": True,
        "comm_decode_total_ms": 0.5,
        "comm_decode_collectives": 128,
    }
    (off,) = serving_loads(_perf(extras=extras), _config())
    (on,) = serving_loads(_perf(extras=extras), _config(), collective_latency_us=40.0)
    assert off.decode_comm_share == pytest.approx(0.05)
    # 128 collectives x 40 us = 5.12 ms of a 10 ms step.
    assert on.decode_comm_share == pytest.approx(0.512)


def test_collective_latency_floor_never_lowers_or_applies_without_collectives():
    extras = {
        "serving_continuous_batching": True,
        "comm_decode_total_ms": 6.0,
        "comm_decode_collectives": 10,
    }
    (pool,) = serving_loads(_perf(extras=extras), _config(), collective_latency_us=40.0)
    assert pool.decode_comm_share == pytest.approx(0.6)
    (dp,) = serving_loads(_perf(), _config(), collective_latency_us=40.0)
    assert dp.decode_comm_share == 0.0


def test_saturated_load_ignores_utilization():
    extras = {"offered_request_rate": 50.0, "utilization": 0.25, "saturated": True}
    (pool,) = serving_loads(_perf(extras=extras), _config())
    assert pool.idle_ms == pytest.approx(0.0)


def test_disaggregated_pools_size_and_duty_cycle():
    prefill, decode = serving_loads(_disagg_perf(), _config())
    assert (prefill.name, prefill.gpus) == ("prefill", 8)
    assert (decode.name, decode.gpus) == ("decode", 8)
    assert prefill.prefill_ms == pytest.approx(100.0) and prefill.idle_ms == pytest.approx(900.0)
    assert decode.decode_ms == pytest.approx(1000.0) and decode.prefill_ms == 0.0


# ---------------------------------------------------------------------------
# Power under the cap
# ---------------------------------------------------------------------------


def test_cap_costs_ttft_more_than_itl():
    perf, cfg = _perf(), _config()
    free = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=10_000)
    assert free.slowdown == pytest.approx(1.0)
    assert free.capped_ttft_ms == pytest.approx(perf.ttft_ms)
    cap = 0.8 * free.uncapped_avg_power_w
    r = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap)
    assert r.feasible
    assert r.avg_power_w <= cap + 1e-6
    assert r.slowdown > 1.0
    assert r.stretch("prefill") > r.stretch("decode") >= 1.0
    assert r.capped_ttft_ms > perf.ttft_ms
    assert r.capped_decode_tps_per_gpu == pytest.approx(perf.decode_throughput_tps / 8 / r.slowdown)
    assert r.effective_clock_mhz < r.profile.peak_clock_mhz


def test_average_mode_throttles_no_more_than_instantaneous():
    perf, cfg = _perf(), _config()
    cap = 0.85 * project_serving_power(perf, cfg, gpu_arch="mi355x").uncapped_avg_power_w
    inst = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap)
    avg = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap, cap_mode="average")
    assert avg.slowdown <= inst.slowdown + 1e-9


def test_cap_below_idle_is_infeasible():
    r = project_serving_power(_perf(), _config(), gpu_arch="mi355x", cap_w=10.0)
    assert not r.feasible and r.warnings


def test_idle_engine_pays_more_energy_per_token():
    cfg = _config()
    busy = project_serving_power(_perf(), cfg, gpu_arch="mi355x", cap_w=10_000)
    extras = {"offered_request_rate": 2.0, "utilization": 0.25, "saturated": False}
    light = project_serving_power(_perf(extras=extras), cfg, gpu_arch="mi355x", cap_w=10_000)
    assert light.load_fraction == pytest.approx(0.25)
    assert light.delivered_fraction == pytest.approx(0.25)
    assert light.avg_power_w < busy.avg_power_w
    assert light.joules_per_output_token > busy.joules_per_output_token


def test_des_duty_cycle_keeps_offered_load_for_delivered_tokens():
    # 2 req/s of 1000-token prompts; capacity says 25% busy, the DES says 70%.
    extras = {
        "offered_request_rate": 2.0,
        "utilization": 0.25,
        "saturated": False,
        "des_utilization": 0.7,
    }
    (pool,) = serving_loads(_perf(extras=extras), _config())
    assert pool.idle_ms == pytest.approx(300.0)
    assert pool.prefill_ms == pytest.approx(25.0)
    assert pool.decode_ms == pytest.approx(675.0)
    cfg = _config()
    analytic = dict(extras)
    del analytic["des_utilization"]
    light = project_serving_power(_perf(extras=analytic), cfg, gpu_arch="mi355x", cap_w=10_000)
    des = project_serving_power(_perf(extras=extras), cfg, gpu_arch="mi355x", cap_w=10_000)
    assert des.load_fraction == pytest.approx(0.25)
    assert des.delivered_decode_tps == pytest.approx(light.delivered_decode_tps)
    assert des.avg_power_w > light.avg_power_w
    assert des.joules_per_output_token > light.joules_per_output_token


def test_disaggregated_decode_per_gpu_counts_decode_pool_only():
    r = project_serving_power(_disagg_perf(), _config(), gpu_arch="mi355x", cap_w=10_000)
    assert r.num_gpus == 16
    assert r.capped_decode_tps_per_gpu == pytest.approx(8000.0 / 8)
    assert r.capped_total_tps_per_gpu == pytest.approx(16000.0 / 16)


def test_unknown_arch_returns_none():
    assert project_serving_power(_perf(), _config(), gpu_arch="future-gpu") is None


def test_footprint_override_from_config():
    from infera.projection.core.projection.power import PowerConfig

    cfg = PowerConfig(footprint_overrides={"decode": {"matrix_utilization": 0.5}})
    r = project_serving_power(_perf(), _config(), gpu_arch="mi355x", config=cfg)
    assert r.footprints["decode"].matrix_utilization == 0.5
    assert r.footprints["decode"].source == "config"
    assert r.footprints["prefill"].source == "default"


def test_capacity_plan_under_facility_budget():
    from infera.projection.core.projection.power import PowerConfig

    cfg = PowerConfig(capacity={"facility_power_kw": 200})
    r = project_serving_power(_perf(), _config(), gpu_arch="mi355x", config=cfg)
    assert r.capacity
    assert len({o["gpu_cap_w"] for o in r.capacity}) == len(r.capacity)


# ---------------------------------------------------------------------------
# Footprint recording
# ---------------------------------------------------------------------------


class _Gemm:
    def simulate_gemm(self, m, n, k, dtype="bf16", trans_a=False, trans_b=False, batch=1):
        return SimpleNamespace(forward_time_ms=1.0, backward_time_ms=0.0)


class _Projector:
    def __init__(self):
        self._gemm = _Gemm()
        self._sdpa = None

    def _forward_times(self, batch, q_len, phase, kv_len):
        if phase == "prefill":
            return self._gemm.simulate_gemm(8192, 8192, 8192)
        return self._gemm.simulate_gemm(batch, 8192, 8192)


def test_recorder_splits_ops_by_phase_and_unpatches():
    own_fwd = _Projector.__dict__["_forward_times"]
    own_gemm = _Gemm.__dict__["simulate_gemm"]
    projector = _Projector()
    with ServingFootprintRecorder(1000.0, 1000.0, (_Projector, _Gemm, None)) as rec:
        projector._forward_times(1, 8192, "prefill", 8192)
        projector._forward_times(4, 1, "decode", 8192)
        projector._gemm.simulate_gemm(16, 16, 16)  # outside any phase: not recorded
    assert _Projector.__dict__["_forward_times"] is own_fwd
    assert _Gemm.__dict__["simulate_gemm"] is own_gemm
    fps = rec.footprints()
    assert fps["prefill"].num_ops == 1 and fps["decode"].num_ops == 1
    assert fps["prefill"].matrix_clock_sensitivity == pytest.approx(1.0)
    assert fps["decode"].matrix_clock_sensitivity < 0.1
    assert fps["prefill"].matrix_utilization > fps["decode"].matrix_utilization


def test_recorder_without_ops_falls_back_to_defaults():
    with ServingFootprintRecorder(None, None, ()) as rec:
        pass
    assert {fp.source for fp in rec.footprints().values()} == {"default"}


# ---------------------------------------------------------------------------
# Tuning agent
# ---------------------------------------------------------------------------


def _agent_cfg(power_cap_w=None, policy="throttle", objective="max_total_throughput"):
    return AgentConfig(
        target_cluster=TargetCluster(name="t", num_nodes=1, power_cap_w=power_cap_w),
        benchmark_host=BenchmarkHost(),
        optimization=OptimizationConfig(objective=objective, power_policy=policy),
        llm=LLMConfig(),
    )


def test_printed_report_parses_back(capsys):
    from tests.unit.projection.test_tuning_objectives import PROJECTION

    base = parse_inference_metrics(PROJECTION)
    perf = _perf()
    cap = 0.8 * project_serving_power(perf, _config(), gpu_arch="mi355x").uncapped_avg_power_w
    r = project_serving_power(perf, _config(), gpu_arch="mi355x", cap_w=cap)
    r.print()
    m = parse_inference_metrics(PROJECTION + "\n" + capsys.readouterr().out)
    assert m["power_cap_w"] == pytest.approx(round(cap), abs=1)
    assert m["avg_power_w"] == pytest.approx(r.avg_power_w, abs=0.1)
    assert m["uncapped_avg_power_w"] == pytest.approx(r.uncapped_avg_power_w, abs=0.1)
    assert m["power_slowdown"] == pytest.approx(r.slowdown, abs=1e-3)
    assert m["capped_ttft_ms"] == pytest.approx(r.capped_ttft_ms, abs=0.01)
    assert m["joules_per_output_token"] == pytest.approx(r.joules_per_output_token, abs=1e-4)
    assert m["power_feasible"] is True
    # The $ objectives are priced by the tuner from its cost: section.
    for obj in POWER_OBJECTIVES - set(COST_OBJECTIVES):
        assert m.get(obj) is not None, f"{obj} is not populated by the power block"
    # The power block must not shadow the uncapped serving metrics.
    for key in ("ttft_ms", "itl_ms", "decode_throughput_tps_per_gpu"):
        assert m.get(key) == base.get(key)


def test_power_flags_only_when_power_is_in_play():
    assert _power_flags(_agent_cfg()) == []
    assert _power_flags(_agent_cfg(objective="min_energy_per_token")) == ["--power-report"]
    assert _power_flags(_agent_cfg(power_cap_w=900.0)) == [
        "--power-report",
        "--power-cap-w",
        "900.0",
    ]


def _parsed(slowdown=1.25, feasible=True):
    r = EvalResult(
        ttft_ms=50.0,
        itl_ms=10.0,
        decode_throughput_tps=8000.0,
        decode_throughput_tps_per_gpu=1000.0,
        total_throughput_tps=16000.0,
        total_throughput_tps_per_gpu=2000.0,
        power_cap_w=900.0,
        avg_power_w=880.0,
        power_slowdown=slowdown,
        power_feasible=feasible,
    )
    r.capped_ttft_ms = 60.0
    r.capped_itl_ms = 10.5
    r.capped_decode_tps_per_gpu = 1000.0 / slowdown
    r.capped_total_tps_per_gpu = 2000.0 / slowdown
    return r


def test_throttle_scores_the_capped_trial():
    r = _parsed()
    _apply_power(r, _agent_cfg(power_cap_w=900.0))
    assert r.legal
    assert (r.ttft_ms, r.uncapped_ttft_ms) == (60.0, 50.0)
    assert r.itl_ms == 10.5 and r.uncapped_itl_ms == 10.0
    assert r.decode_throughput_tps_per_gpu == pytest.approx(800.0)
    assert r.uncapped_decode_throughput_tps_per_gpu == 1000.0
    assert r.total_throughput_tps == pytest.approx(16000.0 / 1.25)


def test_reject_policy_rejects_throttled_trials_only():
    r = _parsed()
    _apply_power(r, _agent_cfg(power_cap_w=900.0, policy="reject"))
    assert not r.legal and "power_policy=reject" in r.reason
    r = _parsed(slowdown=1.0)
    _apply_power(r, _agent_cfg(power_cap_w=900.0, policy="reject"))
    assert r.legal


def test_infeasible_cap_is_rejected():
    r = _parsed(feasible=False)
    _apply_power(r, _agent_cfg(power_cap_w=900.0))
    assert not r.legal and "900 W/GPU" in r.reason


def test_no_power_output_is_a_no_op():
    r = EvalResult(ttft_ms=50.0)
    _apply_power(r, _agent_cfg(power_cap_w=900.0))
    assert r.legal and r.ttft_ms == 50.0 and r.uncapped_ttft_ms is None


def test_target_cluster_power_fields_load(tmp_path):
    (tmp_path / "power.yaml").write_text("power: {}\n")
    tc = tmp_path / "target.yaml"
    tc.write_text(
        "target_cluster:\n"
        "  gpu_arch: mi355x\n"
        "  power_cap_w: 1000\n"
        "  power_cap_mode: average\n"
        "  power_config: power.yaml\n"
        "optimization:\n"
        "  objective: max_total_throughput\n"
        "  power_policy: Reject\n"
    )
    cfg = load_config(tc, tmp_path / "workload.yaml")
    assert cfg.target_cluster.power_cap_w == 1000.0
    assert cfg.target_cluster.power_enabled
    assert cfg.target_cluster.power_config == str(tmp_path / "power.yaml")
    assert cfg.optimization.power_policy == "reject"
    flags = _power_flags(cfg)
    assert flags[flags.index("--power-cap-mode") + 1] == "average"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_inference_parser_takes_power_flags():
    from infera.projection import cli
    from infera.projection.core.projection.power.cli import power_requested

    parser = cli.build_parser()
    base = ["inference", "--config", "x.yaml"]
    assert not power_requested(parser.parse_args(base))
    args = parser.parse_args(base + ["--power-cap-w", "700", "--power-cap-mode", "average"])
    assert args.power_cap_w == 700.0 and args.power_cap_mode == "average"
    assert power_requested(args)


def test_power_fit_dispatches_from_the_top_level_cli(tmp_path, capsys):
    from infera.projection import cli

    log = tmp_path / "t.csv"
    log.write_text(
        "power_w,busy,hbm\n"
        + "\n".join(f"{200 + 400 * b},{b},{b / 2}" for b in (0.2, 0.5, 0.8, 1.0))
    )
    out = tmp_path / "fit.yaml"
    rc = cli.main(["power-fit", "--telemetry", str(log), "--gpu-arch", "mi300x", "--out", str(out)])
    assert rc == 0
    assert out.is_file() and "Fitted 4 samples" in capsys.readouterr().out
