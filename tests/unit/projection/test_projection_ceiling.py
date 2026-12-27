###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The ceiling bound sits above every expected projection of the same deployment.

A better kernel, a fused one or full overlap can beat the expected projection;
none may beat the ceiling. These are inequalities between the two bounds, so
they keep holding as either gets more accurate.
"""

from __future__ import annotations

import pytest

from infera.projection.core.projection.inference_projection.ceiling import (
    LEVERS,
    check_bound,
    parse_levers,
)
from infera.projection.core.projection.training_config import InferenceRequestConfig

from .conftest import project_spec

_ALL_FUSIONS = "add_rmsnorm,norm_quant,act_quant,rope_kvstore,moe_routing,moe_expert"
_DENSE = {"model": "qwen3_8B", "weight_dtype": "bf16", "tp": 4}
_MOE = {"model": "gpt_oss_120B", "weight_dtype": "mxfp4", "tp": 8, "ep": 8}


def _run(spec: dict, *flags) -> dict:
    return project_spec(**spec, extra_args=list(flags))


def _ceiling(spec: dict, levers: str | None = None) -> dict:
    flags = ["--bound", "ceiling"] + (["--ceiling-levers", levers] if levers else [])
    return _run(spec, *flags)


@pytest.mark.parametrize("spec", [_DENSE, _MOE], ids=["dense", "moe"])
def test_every_lever_only_speeds_the_step_up(spec):
    exp = _run(spec)
    full = _ceiling(spec)
    for lever in LEVERS:
        one = _ceiling(spec, lever)
        assert one["decode_step_ms"] <= exp["decode_step_ms"] + 1e-9, lever
        assert one["decode_step_ms"] >= full["decode_step_ms"] - 1e-9, lever
    assert full["decode_tps"] > exp["decode_tps"]
    assert full["ttft_ms"] <= exp["ttft_ms"]


def test_launch_ceiling_does_not_depend_on_measured_overheads():
    """Per-kernel occupancy is today's stack; the ceiling has none to charge."""
    slow, fast = ({**_DENSE, "decode_kernel_occupancy_us": us} for us in (20.0, 1.0))
    assert _run(slow)["decode_step_ms"] > _run(fast)["decode_step_ms"]
    assert _ceiling(slow, "launch")["decode_step_ms"] == pytest.approx(
        _ceiling(fast, "launch")["decode_step_ms"]
    )


def test_overlap_ceiling_is_full_overlap_for_a_dense_model():
    full = _run(_DENSE, "--decode-comm-overlap", "1", "--prefill-comm-overlap", "1")
    assert _ceiling(_DENSE, "overlap")["decode_step_ms"] == pytest.approx(full["decode_step_ms"])
    assert _ceiling(_DENSE, "overlap")["decode_step_ms"] < _run(_DENSE)["decode_step_ms"]


def test_fusion_ceiling_beats_every_named_fusion():
    """The named fusions keep some passes; the ceiling folds every one away,
    and removes their kernels too. A stack that already ships some fusions
    (named) is never above its own fusion ceiling."""
    named = _run(_MOE, "--fusions", _ALL_FUSIONS)
    assert _ceiling(_MOE, "fusion")["decode_step_ms"] < _run(_MOE)["decode_step_ms"]
    assert _ceiling(_MOE, "fusion,launch")["decode_step_ms"] <= named["decode_step_ms"]
    shipped = ("--fusions", "add_rmsnorm,act_quant")
    assert (
        _run(_MOE, *shipped, "--bound", "ceiling", "--ceiling-levers", "fusion")["decode_step_ms"]
        <= _run(_MOE, *shipped)["decode_step_ms"] + 1e-9
    )


def test_headroom_report_stacks_to_the_ceiling_and_flags_a_measurement_above_it():
    res = _run(_MOE, "--headroom-measured", "1e9")
    rep = res["headroom"]
    assert rep["ceiling"]["output_tput_per_gpu"] >= rep["expected"]["output_tput_per_gpu"]
    assert rep["waterfall"][-1]["output_tput_per_gpu"] == pytest.approx(
        rep["ceiling"]["output_tput_per_gpu"], rel=1e-6
    )
    gains = [row["gain_pct"] for row in rep["levers"]]
    assert gains == sorted(gains, reverse=True)
    assert rep["measured"]["above_ceiling"] is True
    # The report leaves the projection it ran inside at the bound it was asked for.
    assert res["decode_step_ms"] == pytest.approx(_run(_MOE)["decode_step_ms"])


def test_ceiling_refuses_a_measured_anchor():
    req = InferenceRequestConfig(projection_bound="ceiling")
    with pytest.raises(ValueError, match="simulate mode"):
        check_bound(req, benchmark=True)
    check_bound(req, benchmark=False)
    check_bound(InferenceRequestConfig(), benchmark=True)


def test_the_cache_ceiling_drops_the_windowed_pool_limit():
    from types import SimpleNamespace

    from infera.projection.core.projection.inference_projection import des

    req = InferenceRequestConfig(max_concurrency=4, swa_full_tokens_ratio=0.2)
    model = SimpleNamespace(sink_sliding_window=128, sink_window_layer_fraction=0.75)
    cfg = SimpleNamespace(request_config=req, model_config=model)
    assert des._swa_cache(cfg, 1_000_000, 64)
    req.projection_bound = "ceiling"
    assert des._swa_cache(cfg, 1_000_000, 64) == {}
    req.ceiling_levers = ("kernel",)
    assert des._swa_cache(cfg, 1_000_000, 64)


_REACH = ("--ceiling-kernel-efficiency", "0.85", "--ceiling-kernel-occupancy-us", "0.8")


@pytest.mark.parametrize("spec", [_DENSE, _MOE], ids=["dense", "moe"])
def test_a_reachable_ceiling_sits_between_today_and_the_physical_floor(spec):
    """No kernel runs at the datasheet peak and a step is not one kernel: with a
    reachable efficiency and occupancy the ceiling is slower than the physical
    floor, still faster than today, and still under each lever alone."""
    exp, floor = _run(spec), _ceiling(spec)
    reach = _run(spec, "--bound", "ceiling", *_REACH)
    assert floor["decode_step_ms"] < reach["decode_step_ms"] < exp["decode_step_ms"]
    for lever in LEVERS:
        one = _run(spec, "--bound", "ceiling", "--ceiling-levers", lever, *_REACH)
        assert one["decode_step_ms"] <= exp["decode_step_ms"] + 1e-9, lever
        assert one["decode_step_ms"] >= reach["decode_step_ms"] - 1e-9, lever


def test_a_reachable_kernel_ceiling_scales_the_step_s_kernels(monkeypatch):
    """The step model and the kernel trace do not agree on a step's level, so a
    reachable kernel ceiling moves the modelled step by what the trace says its
    kernels can gain: kernels with nothing to gain leave it where it is, and
    what the step pays beside them (occupancy) is not the kernel lever's."""
    from infera.projection.core.projection.inference_projection import performance, step_mix

    made = []
    init = performance.InferencePerformanceProjector.__init__

    def keep(self, *args, **kwargs):
        init(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(performance.InferencePerformanceProjector, "__init__", keep)
    _run({**_MOE, "decode_kernel_occupancy_us": 2.0}, *_REACH)
    p = made[-1]
    exp = p.decode_step_latency_ms(8, 4096)

    def kernel_only(left):
        monkeypatch.setattr(step_mix, "kernel_reach_factor", lambda *a, **k: left)
        with p.bound("ceiling", ["kernel"]):
            return p.decode_step_latency_ms(8, 4096)

    assert kernel_only(1.0) == pytest.approx(exp)
    assert 0.5 * exp < kernel_only(0.5) < exp
    monkeypatch.undo()
    with p.bound("ceiling", ["kernel"]):
        reach = p.decode_step_latency_ms(8, 4096)
        p.cfg.request_config.ceiling_kernel_efficiency = 1.0
        p.cfg.request_config.ceiling_kernel_occupancy_us = 0.0
        assert p.decode_step_latency_ms(8, 4096) < reach < exp  # the physical floor is below


def test_a_replayed_step_never_costs_more_at_the_kernel_ceiling(monkeypatch):
    """The kernels' floors are derived apart from the step the projector prices:
    where they come out above it, the replay keeps the projector's price."""
    from types import SimpleNamespace

    from infera.projection.core.projection.inference_projection import des, step_mix

    kernel = des._CostKernel.__new__(des._CostKernel)
    kernel._p = SimpleNamespace(_at_ceiling=lambda lever: lever == "kernel")
    kernel._pool, kernel._q = "engine", 1
    cost = ("mixed", 4, 8192, 65536, 65536, 1)
    monkeypatch.setattr(step_mix, "cost_step_ms", lambda *a, **k: 30.0)
    assert kernel._sped_up(20.0, cost) == 20.0
    assert kernel._sped_up(40.0, cost) == 30.0


def test_the_launch_ceiling_keeps_occupancy_on_the_kernels_fusion_left():
    spec = {**_MOE, "decode_kernel_occupancy_us": 2.0}

    def step(levers, occ):
        flags = ("--ceiling-levers", levers, "--ceiling-kernel-occupancy-us", str(occ))
        return _run(spec, "--bound", "ceiling", *flags)["decode_step_ms"]

    none, kept = _ceiling(spec, "launch")["decode_step_ms"], step("launch", 0.8)
    assert none < kept < _run(spec)["decode_step_ms"]
    assert step("launch", 50.0) == pytest.approx(step("launch", 2.0))  # never above today's
    assert step("launch,fusion", 0.8) < kept  # a fused kernel takes its occupancy with it


def test_a_preset_s_sparse_window_is_the_default():
    """A model with a lightning indexer attends to the window its preset names;
    left to a flag, its prefill attended to the whole prompt."""
    spec = {"model": "minimax_m3", "weight_dtype": "bf16", "tp": 4, "input_len": 131072}
    default, named = _run(spec), _run({**spec, "sparse_attention_topk": 2048})
    assert default["ttft_ms"] == pytest.approx(named["ttft_ms"])
    assert default["decode_step_ms"] == pytest.approx(named["decode_step_ms"])
    assert default["ttft_ms"] < 0.5 * _run({**spec, "sparse_attention_topk": 0})["ttft_ms"]


def test_bound_and_lever_names_are_checked():
    assert parse_levers("fusion, overlap,fusion") == ("fusion", "overlap")
    assert "cache" in LEVERS and InferenceRequestConfig().ceiling_levers == LEVERS
    with pytest.raises(ValueError):
        parse_levers("overlap,kernels")
    with pytest.raises(ValueError):
        parse_levers("")
    with pytest.raises(ValueError):
        check_bound(InferenceRequestConfig(projection_bound="optimistic"), benchmark=False)
    for bad in ({"ceiling_kernel_efficiency": 1.2}, {"ceiling_kernel_occupancy_us": -1.0}):
        with pytest.raises(ValueError):
            check_bound(InferenceRequestConfig(**bad), benchmark=False)
    req = InferenceRequestConfig(decode_kernel_occupancy_us=2.0, ceiling_kernel_occupancy_us=5.0)
    assert req.resolved_ceiling_occupancy_us() == 2.0 and req.resolved_ceiling_efficiency() == 1.0
