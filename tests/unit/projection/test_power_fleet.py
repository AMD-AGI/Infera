###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""GPU-to-GPU variation, thermal limits and throttle telemetry in the serving power projection."""

from __future__ import annotations

import json
import math
import struct
from types import SimpleNamespace

import pytest

from infera.projection.core.projection.power import (
    PowerConfig,
    project_serving_power,
)
from infera.projection.core.projection.power.fleet import (
    FleetConfig,
    GPUUnit,
    ThermalPath,
    expected_slowest_clock,
    fit_thermal_path,
    fit_thermal_transient,
    rebase_units,
    solve_group,
    units_from_clocks,
    units_from_spread,
)
from infera.projection.core.projection.power.model import ParametricPowerModel, Phase
from infera.projection.core.projection.power.specs import (
    POWER_PROFILE_DIR_ENV,
    GPUPowerProfile,
    PowerCoefficients,
)
from infera.projection.core.projection.power.throttle import (
    POWER_LIMIT,
    REASONS,
    ThrottleCounters,
    ThrottleWindow,
    counters_from_gpu_metrics,
    parse_firmware_table,
    summarize_shares,
    throttle_shares,
)


@pytest.fixture(autouse=True)
def _no_private_profiles(monkeypatch):
    monkeypatch.delenv(POWER_PROFILE_DIR_ENV, raising=False)
    monkeypatch.delenv("INFERASIM_POWER_CAP_W", raising=False)


def _profile(alpha=2.0):
    return GPUPowerProfile(
        name="test",
        tbp_w=1000.0,
        peak_clock_mhz=2000.0,
        idle_w=200.0,
        alpha=alpha,
        coefficients=PowerCoefficients(busy_w=200.0, matrix_w=800.0, hbm_w=100.0, link_w=50.0),
        min_clock_mhz=400.0,
    )


def _phases():
    return [
        Phase("matrix", 80.0, busy=1.0, matrix=0.9, hbm=0.1, clock_sensitivity=1.0),
        Phase("memory", 20.0, busy=1.0, matrix=0.0, hbm=0.8, clock_sensitivity=0.2),
    ]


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


def _disagg_perf(prefill_gpus=1, decode_gpus=8):
    return _perf(
        is_disaggregated=True,
        prefill_replica_gpus=prefill_gpus,
        decode_replica_gpus=decode_gpus,
        extras={"prefill_replicas": 8, "decode_replicas": 1},
    )


def _fleet(**kw):
    return PowerConfig.from_dict({"power": {"fleet": kw}})


# ---------------------------------------------------------------------------
# Solver: average (thermal) limit, groups
# ---------------------------------------------------------------------------


def test_average_limit_lowers_the_clock_until_the_average_fits():
    model = ParametricPowerModel(_profile())
    plain = model.solve(_phases(), cap_w=1000.0)
    limited = model.solve(_phases(), cap_w=1000.0, average_limit_w=600.0)
    assert limited.average_limited and limited.feasible
    assert limited.avg_power_w == pytest.approx(600.0, rel=2e-3)
    assert limited.iteration_ms > plain.iteration_ms
    loose = model.solve(_phases(), cap_w=900.0, average_limit_w=plain.avg_power_w + 50.0)
    assert not loose.average_limited
    assert not model.solve(_phases(), cap_w=1000.0, average_limit_w=150.0).feasible


def test_synchronous_group_runs_at_its_slowest_gpu():
    units = units_from_spread(0.04, 4)
    assert math.prod(u.clocked_factor for u in units) == pytest.approx(1.0)
    sync = solve_group(_profile(), _phases(), units, cap_w=700.0, coupling="synchronous")
    indep = solve_group(_profile(), _phases(), units, cap_w=700.0, coupling="independent")
    assert sync.iteration_ms == pytest.approx(max(u.solution.iteration_ms for u in sync.units))
    assert sync.iteration_ms > indep.iteration_ms > 0
    assert (
        sync.units[0].wait_ms > 0 and sync.units[0].avg_power_w < sync.units[0].solution.avg_power_w
    )
    assert expected_slowest_clock(0.04, 8, 2.0) < 1.0


def test_units_from_clocks_idle_power_and_reference():
    alpha, budget = 2.0, 600.0
    clocks = {
        "cool": 2000.0,
        "warm": 2000.0 * ((budget - 30.0) / budget) ** (1 / alpha),
        "mid": 2000.0,
    }
    idle = {"cool": 150.0, "warm": 180.0, "mid": 150.0}
    units = {
        u.name: u for u in units_from_clocks(clocks, alpha, idle_w=idle, clocked_budget_w=budget)
    }
    assert units["warm"].idle_offset_w == pytest.approx(30.0)
    assert units["warm"].clocked_factor == pytest.approx(1.0)
    rebased = {u.name: u for u in rebase_units(list(units.values()), "warm")}
    assert rebased["cool"].idle_offset_w == pytest.approx(-30.0)
    with pytest.raises(ValueError):
        FleetConfig.from_dict({"coupling": "ring"})


def test_thermal_fits():
    path = fit_thermal_path([400.0, 700.0, 1000.0], [54.0, 72.0, 90.0], limit_c=100.0)
    assert path.resistance_c_per_w == pytest.approx(0.06) and path.inlet_c == pytest.approx(30.0)
    inlet, r, tau = 35.0, 0.065, 40.0
    t, temp, times, power, temps = 0.0, 45.0, [], [], []
    for i in range(600):
        p = 150.0 if i < 50 else 950.0 if i < 400 else 500.0
        times.append(t)
        power.append(p)
        temps.append(round(temp * 4) / 4)
        temp += (inlet + r * p - temp) / tau * 0.5
        t += 0.5
    fit = fit_thermal_transient(times, power, temps, limit_c=100.0)
    assert fit.resistance_c_per_w == pytest.approx(r, rel=0.05)
    assert fit.time_constant_s == pytest.approx(tau, rel=0.1)


# ---------------------------------------------------------------------------
# Serving projection
# ---------------------------------------------------------------------------


def test_tensor_parallel_replica_runs_at_its_slowest_gpu():
    perf, cfg = _perf(), _config()
    cap = 0.75 * project_serving_power(perf, cfg, gpu_arch="mi355x").uncapped_avg_power_w
    plain = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap)
    spread = project_serving_power(
        perf, cfg, gpu_arch="mi355x", cap_w=cap, config=_fleet(clocked_power_spread=0.04)
    )
    assert spread.capped_itl_ms > plain.capped_itl_ms
    assert spread.capped_ttft_ms > plain.capped_ttft_ms
    assert spread.capped_decode_tps < plain.capped_decode_tps
    # The seven GPUs that wait for the slowest one draw less than they would computing.
    assert spread.avg_power_w < plain.avg_power_w
    json.dumps(spread.as_dict())
    # Without a cap that binds, the spread costs nothing.
    free = project_serving_power(
        perf, cfg, gpu_arch="mi355x", cap_w=10_000, config=_fleet(clocked_power_spread=0.04)
    )
    assert free.slowdown == pytest.approx(1.0)


def test_single_gpu_replicas_lose_less_than_a_spanning_replica():
    cfg = _config()
    kw = dict(gpu_arch="mi355x", config=_fleet(clocked_power_spread=0.05))
    span = _disagg_perf(prefill_gpus=8, decode_gpus=8)
    single = _disagg_perf(prefill_gpus=1, decode_gpus=8)
    cap = (
        0.7
        * project_serving_power(span, cfg, gpu_arch="mi355x")
        .pools[0]
        .solution.uncapped_peak_phase_power_w
    )
    base = project_serving_power(single, cfg, gpu_arch="mi355x", cap_w=cap)
    a = project_serving_power(span, cfg, cap_w=cap, **kw)
    b = project_serving_power(single, cfg, cap_w=cap, **kw)
    assert a.pools[0].load.group_gpus == 8 and b.pools[0].load.group_gpus == 1
    # Prefill stretch: the spanning replica waits for its slowest GPU; independent replicas average out.
    assert a.pools[0].stretch["prefill"] > b.pools[0].stretch["prefill"]
    assert b.pools[0].stretch["prefill"] == pytest.approx(
        base.pools[0].stretch["prefill"], rel=0.01
    )


def test_thermal_limit_holds_a_hot_pool_below_the_cap(capsys):
    perf, cfg = _perf(), _config()
    free = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=10_000)
    sustain = 0.8 * free.avg_power_w
    thermal = {"inlet_c": 40.0, "resistance_c_per_w": 60.0 / sustain, "limit_c": 100.0}
    hot = project_serving_power(
        perf, cfg, gpu_arch="mi355x", cap_w=10_000, config=_fleet(thermal=thermal)
    )
    assert hot.avg_power_w == pytest.approx(sustain, rel=5e-3)
    assert hot.slowdown > 1.0
    assert any("limited by temperature" in w for w in hot.warnings)
    # A cap below the sustainable power takes over from the thermal limit.
    capped = project_serving_power(
        perf, cfg, gpu_arch="mi355x", cap_w=0.6 * free.avg_power_w, config=_fleet(thermal=thermal)
    )
    assert not any("limited by temperature" in w for w in capped.warnings)
    hot.print()
    assert "limited by temperature" in capsys.readouterr().out


def test_measured_units_apply_to_the_replica():
    perf, cfg = _perf(replica_gpus=2), _config()
    cap = 0.75 * project_serving_power(perf, cfg, gpu_arch="mi355x").uncapped_avg_power_w
    plain = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap)
    units = [{"name": "a", "clocked_factor": 1.0}, {"name": "b", "clocked_factor": 1.08}]
    r = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap, config=_fleet(units=units))
    assert r.capped_itl_ms > plain.capped_itl_ms
    same = [{"name": "a"}, {"name": "b"}]
    r0 = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap, config=_fleet(units=same))
    assert r0.capped_itl_ms == pytest.approx(plain.capped_itl_ms)
    assert r0.avg_power_w == pytest.approx(plain.avg_power_w)


# ---------------------------------------------------------------------------
# Throttle telemetry
# ---------------------------------------------------------------------------


def _counters(t, ticks, ppt, thm, **kw):
    res = dict.fromkeys(REASONS, 0)
    res[POWER_LIMIT] = ppt
    res["socket_temperature"] = thm
    return ThrottleCounters(timestamp=t, ticks=ticks, residency=res, **kw)


def test_throttle_shares_states_and_wrap():
    a = _counters(0.0, 1000, 100, 10, energy_j={"socket": 0.0})
    b = _counters(10.0, 11000, 8100, 10, energy_j={"socket": 9000.0}, temperature_c=71.0)
    s = throttle_shares(a, b)
    assert s.power_limited == pytest.approx(0.8) and s.state() == "power"
    assert s.domain_power_w["socket"] == pytest.approx(900.0)
    assert throttle_shares(a, _counters(10.0, 11000, 8100, 5010)).state() == "thermal"
    first, last = _counters(0.0, 0, 0, 0), _counters(10.0, 10000, 0, 0)
    last.residency["regulator_temperature"] = 9000
    assert throttle_shares(first, last).state() == "clamped"
    top = (1 << 32) - 500
    wrap = throttle_shares(_counters(0.0, top, top, 0), _counters(1.0, 500, 250, 0))
    assert wrap.ticks == 1000 and wrap.power_limited == pytest.approx(0.75)
    assert throttle_shares(a, a) is None


def test_counter_sources():
    m = {"accumulation_counter": 5000, "ppt_residency_acc": 1200, "socket_thm_residency_acc": 7}
    c = counters_from_gpu_metrics(m, device="3", timestamp=1.0)
    assert c.ticks == 5000 and c.residency[POWER_LIMIT] == 1200
    assert counters_from_gpu_metrics({"accumulation_counter": "N/A"}) is None
    blob = bytearray(1920)
    struct.pack_into("<HHIII", blob, 0, 1920, 0, 1, 2, 17)
    struct.pack_into("<I", blob, 16, 123456)
    struct.pack_into("<I", blob, 56, 1000 * 1024)
    struct.pack_into("<I", blob, 1368, 6000)
    t = parse_firmware_table(bytes(blob), device="89", timestamp=2.0)
    assert t.ticks == 123456 and t.residency[POWER_LIMIT] == 6000
    assert t.power_limit_w == pytest.approx(1000.0)
    struct.pack_into("<HHIII", blob, 0, 1920, 0, 1, 2, 12)
    assert parse_firmware_table(bytes(blob)) is None


def test_throttle_window_and_power_sample(tmp_path, monkeypatch):
    seq = {
        "0": iter([_counters(0.0, 0, 0, 0), _counters(5.0, 5000, 5000, 0)]),
        "1": iter([_counters(0.0, 0, 0, 0), _counters(5.0, 5000, 1000, 2500)]),
    }
    w = ThrottleWindow({k: (lambda it=it: next(it)) for k, it in seq.items()}).start()
    summ = summarize_shares(w.stop())
    assert summ["states"] == {"power": 1, "thermal": 1}

    from infera.projection.core.projection.power import cli as power_cli
    from infera.projection.core.projection.power import telemetry, throttle
    from infera.projection.core.projection.power.telemetry import TelemetrySample

    class FakeSampler:
        def __init__(self, device):
            self.device, self.samples = device, []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            import time as _t

            now = _t.time()
            self.samples = [
                TelemetrySample(
                    timestamp=now - 0.5 + 0.01 * i, power_w=700.0, device=str(self.device)
                )
                for i in range(60)
            ]

    it = iter([_counters(0.0, 0, 0, 0), _counters(1.0, 1000, 900, 0, temperature_c=70.0)])
    monkeypatch.setattr(
        telemetry, "make_telemetry_sampler", lambda d, interval_s=0.02: FakeSampler(d)
    )
    monkeypatch.setattr(throttle, "make_throttle_readers", lambda devices: {"0": lambda: next(it)})
    out = tmp_path / "t.jsonl"
    args = SimpleNamespace(
        device=[0], command=None, duration_s=0.05, interval_ms=10.0, pre_roll_s=0.02, out=str(out)
    )
    power_cli.run_power_sample(args)
    doc = json.loads((tmp_path / "t.window.json").read_text())
    assert doc["throttle"]["devices"][0]["shares"][POWER_LIMIT] == pytest.approx(0.9)


def test_gpu_unit_profile():
    u = GPUUnit("x", clocked_factor=1.1, idle_offset_w=12.0, thermal=ThermalPath(30.0, 0.07, 100.0))
    p = u.profile(_profile())
    assert p.idle_w == pytest.approx(212.0) and p.coefficients.matrix_w == pytest.approx(880.0)
    assert p.coefficients.hbm_w == pytest.approx(100.0)
    assert u.thermal.sustainable_power_w == pytest.approx(1000.0)


# ---------------------------------------------------------------------------
# Measured clock and bandwidth of the target GPUs
# ---------------------------------------------------------------------------


def _calibration(clocks=(2000.0, 1920.0, 2040.0, 2000.0), bw=(6100.0, 5900.0, 6000.0, 6050.0)):
    return {
        "compute": {"effective_clock_mhz": clocks[0]},
        "memory": {"model_hbm_bandwidth_gbps": bw[0]},
        "per_rank": [
            {"rank": i, "effective_clock_mhz": c, "model_hbm_bandwidth_gbps": b}
            for i, (c, b) in enumerate(zip(clocks, bw))
        ],
    }


def test_calibration_sets_clock_and_bandwidth(tmp_path, monkeypatch, capsys):
    from infera.projection.core.projection import hardware_calibration as hc
    from infera.projection.core.projection.simulation_backends.origami_backend import (
        profile_peaks,
        resolve_hbm_bandwidth_gbps,
    )

    monkeypatch.delenv(hc.CLOCK_ENV, raising=False)
    monkeypatch.delenv(hc.HBM_BANDWIDTH_ENV, raising=False)
    assert resolve_hbm_bandwidth_gbps("mi325x") == pytest.approx(6000.0)
    path = tmp_path / "bench.json"
    path.write_text(json.dumps({"other": 1, hc.PAYLOAD_KEY: _calibration()}))
    args = SimpleNamespace(hw_calibration=str(path), gpu_clock_mhz=None, hbm_bandwidth_gbps=None)
    # setenv first so that monkeypatch restores what apply_hardware_calibration writes.
    monkeypatch.setenv(hc.HBM_BANDWIDTH_ENV, "")
    inputs = hc.apply_hardware_calibration(args)
    assert args.gpu_clock_mhz == 2000 and inputs.gpus == 4
    assert inputs.hbm_bandwidth_gbps == pytest.approx(5900.0)
    assert resolve_hbm_bandwidth_gbps("mi325x") == pytest.approx(5900.0)
    assert profile_peaks("mi325x")[1] == pytest.approx(5900.0)
    assert "slowest 0.960x" in capsys.readouterr().out
    # Explicit values win over the file.
    args = SimpleNamespace(hw_calibration=str(path), gpu_clock_mhz=1300, hbm_bandwidth_gbps=5000.0)
    hc.apply_hardware_calibration(args)
    assert args.gpu_clock_mhz == 1300
    assert resolve_hbm_bandwidth_gbps("mi325x") == pytest.approx(5000.0)
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError):
        hc.load_hardware_calibration(str(bad))
    single = hc.calibration_inputs({"compute": {"effective_clock_mhz": 1400.0}, "memory": {}})
    assert single.clock_mhz == pytest.approx(1400.0) and single.hbm_bandwidth_gbps is None


def test_calibration_clocks_feed_the_fleet():
    perf, cfg = _perf(replica_gpus=4), _config()
    cap = 0.75 * project_serving_power(perf, cfg, gpu_arch="mi355x").uncapped_avg_power_w
    plain = project_serving_power(perf, cfg, gpu_arch="mi355x", cap_w=cap)
    kw = dict(gpu_arch="mi355x", cap_w=cap, hardware_calibration=_calibration())
    off = project_serving_power(perf, cfg, **kw)
    assert off.capped_itl_ms == pytest.approx(plain.capped_itl_ms)
    on = project_serving_power(perf, cfg, config=_fleet(from_calibration=True), **kw)
    # The replica waits for the GPU that held the lowest clock in the calibration.
    assert on.capped_itl_ms > plain.capped_itl_ms
