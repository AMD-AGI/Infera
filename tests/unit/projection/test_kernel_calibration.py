###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""One profile of a serving stack corrects the kernel report for its other deployments.

The report times kernels as efficient implementations would run them, so a
stack's slow small kernels rank last and its own kernels (a pad's fill) aren't
listed. A calibration multiplies the slow ones' times and lists the engine's
own kernels as a share of each step; a speedup then buys what the kernel's
real share of the step allows.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from infera.projection.core.projection.inference_projection import kernel_calibration as kc
from infera.projection.core.projection.inference_projection import kernel_speedups as ksp
from infera.projection.core.projection.inference_projection import kernel_tasks as kt
from infera.projection.core.projection.inference_projection import step_mix as sm

from .test_des_step_mix import _cfg, _mix, _replay, _Timed

CAL = {
    "schema": kc.SCHEMA,
    "version": 1,
    "factors": [
        {"op": "moe_topk", "factor": 1000.0},
        {"op": "attn_qkv", "factor": 2.0},
        {"op": "attn_qkv", "dims": {"m": 1}, "factor": 3.0},
    ],
    "extras": [{"op": "engine_fill", "share": 0.5, "kernels": ["FillFunctor"]}],
}


def _by_op(rows):
    out = {}
    for r in rows:
        out.setdefault(r["op"], []).append(r)
    return out


def test_parse_refuses_another_schema_and_non_positive_values():
    with pytest.raises(ValueError):
        kc.Calibration.parse({"schema": ksp.SCHEMA})
    for bad in (
        {"factors": [{"op": "x", "factor": 0}]},
        {"extras": [{"op": "x", "share": -0.1}]},
    ):
        with pytest.raises(ValueError):
            kc.Calibration.parse({"schema": kc.SCHEMA, **bad})
    cal = kc.Calibration.parse(CAL)
    assert cal.factor({"op": "attn_qkv", "m": 1}) == 3.0  # the most specific wins
    assert cal.factor({"op": "attn_qkv", "m": 8}) == 2.0
    assert cal.factor({"op": "mlp_down"}) is None


def test_factors_scale_the_report_and_extras_take_a_share_of_each_pool():
    p = _Timed(_cfg())
    trace, _ = _replay(p)
    plain = _by_op(trace.kernels())
    trace = _replay(_Timed(_cfg()))[0]
    trace.calibration = kc.Calibration.parse(CAL)
    rows = trace.kernels()
    cal = _by_op(rows)
    before = {r["tokens"]: r["est_us"] for r in plain["moe_topk"]}
    for b in cal["moe_topk"]:
        assert b["est_source"] == "roofline+calibrated"
        if before[b["tokens"]] >= 0.01:  # rounded to 3 places
            assert b["est_us"] == pytest.approx(1000.0 * before[b["tokens"]], rel=0.05)
    assert {r["est_source"] for r in cal["rmsnorm"]} == {"roofline"}
    [fill] = cal["engine_fill"]
    kernels_ms = sum(r["est_total_ms"] or 0.0 for r in rows if r["kind"] != "engine")
    assert fill["kind"] == "engine" and fill["calls"] == trace.num_steps
    assert fill["est_total_ms"] == pytest.approx(0.5 * kernels_ms, rel=1e-3)
    assert rows[0]["op"] in ("engine_fill", "moe_topk")  # the slow ones now rank first


def test_a_launch_bound_call_costs_its_min_us_and_a_large_one_its_bytes():
    raw = {"schema": kc.SCHEMA, "factors": [{"op": "rmsnorm", "factor": 1.0, "min_us": 7.0}]}
    with pytest.raises(ValueError):
        kc.Calibration.parse(
            {"schema": kc.SCHEMA, "factors": [{"op": "x", "factor": 1, "min_us": -1}]}
        )
    plain = _by_op(_replay(_Timed(_cfg()))[0].kernels())["rmsnorm"]
    trace = _replay(_Timed(_cfg()))[0]
    trace.calibration = kc.Calibration.parse(raw)
    assert (
        trace.calibration.min_us({"op": "rmsnorm"}) == 7.0
        and trace.calibration.min_us({"op": "x"}) == 0.0
    )
    before = {r["tokens"]: r["est_us"] for r in plain}
    for r in _by_op(trace.kernels())["rmsnorm"]:
        assert r["est_us"] == pytest.approx(max(7.0, before[r["tokens"]]), abs=1e-3)


def test_a_speedup_buys_the_kernel_s_calibrated_share_of_the_step():
    p = _Timed(_cfg())
    trace, base = _replay(p)
    mix = _mix(trace, p, base)
    topk = ksp.Speedups.parse([{"op": "moe_topk", "speedup": 2.0}])

    def ratio(cal):
        t = sm.to_trace(mix, {"engine": p})
        t.calibration = cal
        return sm.reprice(mix, t, {"engine": p}, topk).pools["engine"]["ratio"]

    assert ratio(None) == pytest.approx(1.0, abs=1e-3)  # a roofline top-k is nothing
    calibrated = ratio(kc.Calibration.parse(CAL))
    assert calibrated < 0.9
    no_extra = ratio(kc.Calibration.parse({**CAL, "extras": []}))
    assert no_extra < calibrated  # the engine's fill doesn't get faster


STEPS = {"decode_gap_us": 50.0, "mixed_gap_us": 400.0}


def test_steps_parse_with_per_pool_gaps_and_refuse_negative_ones():
    cal = kc.Calibration.parse(
        {**CAL, "steps": {**STEPS, "pools": {"decode": {"decode_gap_us": 20.0}}}}
    )
    assert cal.prices_steps and not kc.Calibration.parse(CAL).prices_steps
    assert cal.step_gap_us("engine", "mixed") == 400.0
    assert cal.step_gap_us("decode/draft", "decode") == 20.0
    assert cal.step_gap_us("decode", "mixed") == 0.0  # the pool's own block replaces the default
    with pytest.raises(ValueError):
        kc.Calibration.parse({**CAL, "steps": {"decode_gap_us": -1.0}})


def test_without_steps_the_des_keeps_the_projector_s_step_time():
    _, base = _replay(_Timed(_cfg()))
    with kc.pricing(kc.Calibration.parse(CAL)) as active:
        _, same = _replay(_Timed(_cfg()))
    assert active is None
    assert same.makespan_ms == base.makespan_ms


def test_with_steps_a_step_costs_its_calibrated_kernels_and_the_gap():
    plain = kc.Calibration.parse({"schema": kc.SCHEMA, "steps": {}})
    with kc.pricing(plain):
        _, one = _replay(_Timed(_cfg()))
    with kc.pricing(kc.Calibration.parse({"schema": kc.SCHEMA, "steps": {}})):
        _, three = _replay(_Timed(_cfg(), scale=3.0))
    assert kc.active() is None
    assert three.makespan_ms == pytest.approx(one.makespan_ms, rel=1e-9)  # not the projector's

    slow = kc.Calibration.parse(
        {"schema": kc.SCHEMA, "factors": [{"op": "*", "factor": 2.0}], "steps": {}}
    )
    with kc.pricing(slow):
        _, twice = _replay(_Timed(_cfg()))
    assert twice.makespan_ms == pytest.approx(2.0 * one.makespan_ms, rel=1e-6)

    p = _Timed(_cfg())
    gapped = kc.Calibration.parse({**CAL, "steps": STEPS})
    bare = kc.Calibration.parse({**CAL, "steps": {}})
    for cost, gap in ((("decode", 4, 512), 50.0), (("mixed", 2, 256, 512, 256, 1), 400.0)):
        a = sm.cost_step_ms(gapped, p, "engine", 1, cost)
        b = sm.cost_step_ms(bare, p, "engine", 1, cost)
        assert a == pytest.approx(b + gap / 1000.0)
        assert b > sm.cost_step_ms(plain, p, "engine", 1, cost)  # factors and the fill count


def test_a_prefill_scale_moves_what_the_prefill_adds_to_a_step_and_nothing_else():
    """A profile of decode steps says nothing of a 16k-token prefill's kernels;
    a bench of cold prompts does. Decode steps, and a mixed step's decode rows,
    keep the price the profile gave them."""
    p = _Timed(_cfg())
    bare = kc.Calibration.parse({**CAL, "steps": STEPS})
    half = kc.Calibration.parse({**CAL, "steps": {**STEPS, "prefill_scale": 0.5}})
    assert bare.prefill_scale("engine") == 1.0 and half.prefill_scale("engine/draft") == 0.5
    with pytest.raises(ValueError):
        kc.Calibration.parse({**CAL, "steps": {"prefill_scale": -1.0}})

    decode = ("decode", 2, 512)
    assert sm.cost_step_ms(half, p, "engine", 1, decode) == sm.cost_step_ms(
        bare, p, "engine", 1, decode
    )

    gap = STEPS["mixed_gap_us"] / 1000.0
    alone = (
        "mixed",
        0,
        4096,
        0,
        4096,
        1,
    )  # a prefill and no decode rows: all of it is the prefill's
    assert sm.cost_step_ms(half, p, "engine", 1, alone) - gap == pytest.approx(
        0.5 * (sm.cost_step_ms(bare, p, "engine", 1, alone) - gap)
    )

    mixed = ("mixed", 2, 4096, 512, 4096, 1)
    rows = sm.cost_step_ms(bare, p, "engine", 1, decode) - STEPS["decode_gap_us"] / 1000.0
    whole = sm.cost_step_ms(bare, p, "engine", 1, mixed) - gap
    assert whole > rows
    assert sm.cost_step_ms(half, p, "engine", 1, mixed) - gap == pytest.approx(
        rows + 0.5 * (whole - rows)
    )

    # At the kernel ceiling every kernel is at its floor, which no bench of today's stack rescales.
    p._at_ceiling = lambda lever: lever == "kernel"
    assert sm.cost_step_ms(half, p, "engine", 1, alone) == sm.cost_step_ms(
        bare, p, "engine", 1, alone
    )


def test_the_ceiling_s_levers_act_on_a_calibrated_step():
    rows = [
        ({"kind": "gemm", "op": "attn_qkv", "floor_us": 60.0}, 100.0, 1),
        ({"kind": "norm", "op": "rmsnorm", "floor_us": 1.0}, 10.0, 2),
        ({"kind": "collective", "op": "tp_allreduce", "floor_us": 20.0}, 30.0, 1),
        ({"kind": "attention", "op": "attn_prefill", "floor_us": 25.0}, 40.0, 1),
        ({"kind": "engine", "op": "engine_fill"}, 50.0, 1),
    ]
    assert sm.ceiling_us(rows, ()) == 240.0
    assert sm.ceiling_us(rows, ("fusion",)) == 220.0
    assert sm.ceiling_us(rows, ("overlap",)) == 210.0  # hidden behind 210 us of compute
    # Every kernel at its floor; the engine's unmodelled kernels cost nothing.
    assert sm.ceiling_us(rows, ("kernel",)) == 107.0
    assert sm.ceiling_us(rows[2:3], ("overlap",)) == 30.0  # nothing to hide behind
    # A reachable ceiling: the floor over an efficiency plus what issuing the kernel
    # costs, and no kernel slower than it is today.
    assert sm.ceiling_us(rows, ("kernel",), 0.8) == pytest.approx(75.0 + 2.5 + 25.0 + 31.25)
    assert sm.ceiling_us(rows, ("kernel",), 0.5) == pytest.approx(100.0 + 4.0 + 30.0 + 40.0)
    assert sm.ceiling_us(rows, ("kernel",), 1.0, 3.0) == pytest.approx(63.0 + 8.0 + 23.0 + 28.0)
    # What a step's kernels can reach against what they take today: the collective
    # and the engine's own kernel keep their time, the norm is launch-bound.
    assert sm.reach_us(rows, 0.8, 0.0) == pytest.approx((240.0, 75.0 + 2.5 + 30.0 + 31.25 + 50.0))
    assert sm.reach_us(rows, 0.8, 3.0) == pytest.approx((240.0, 78.0 + 8.5 + 30.0 + 34.25 + 50.0))
    assert sm.reach_us(rows, 0.5, 0.0)[1] == pytest.approx(240.0 - 16.0)  # only the norm gains

    p = _Timed(_cfg())
    gapped = kc.Calibration.parse({**CAL, "steps": STEPS})
    cost = ("mixed", 2, 256, 512, 256, 1)
    today = sm.cost_step_ms(gapped, p, "engine", 1, cost)
    p._at_ceiling = lambda lever: lever == "launch"
    assert sm.cost_step_ms(gapped, p, "engine", 1, cost) == pytest.approx(today - 0.4)
    p._at_ceiling = lambda lever: lever in ("launch", "fusion")
    assert sm.cost_step_ms(gapped, p, "engine", 1, cost) < today - 0.4


def test_a_step_s_price_does_not_depend_on_an_earlier_query_length():
    cost = ("decode", 2, 512)
    fresh = sm.cost_step_ms(
        kc.Calibration.parse({**CAL, "steps": STEPS}), _Timed(_cfg()), "engine", 2, cost
    )
    cal, p = kc.Calibration.parse({**CAL, "steps": STEPS}), _Timed(_cfg())
    one = sm.cost_step_ms(cal, p, "engine", 1, cost)
    assert sm.cost_step_ms(cal, p, "engine", 2, cost) == pytest.approx(fresh) != one


def test_no_kernel_beats_its_floor_and_the_ceiling_prices_floors_without_a_profile():
    """The floor is the dtype's datasheet peak or peak HBM bandwidth, so it sits
    under every estimate, and an uncalibrated DES at the kernel ceiling uses it."""
    from infera.projection.core.projection.inference_projection import des

    p = _Timed(_cfg())
    trace, _ = _replay(p)
    rows = [r for r in trace.kernels() if r["kind"] != "engine" and r["est_us"]]
    assert rows and all(r["floor_us"] is not None for r in rows if r["kind"] == "gemm")
    roofline = [r for r in rows if r["est_source"] == "roofline"]
    assert roofline
    for r in roofline:
        assert r["floor_us"] is not None and r["floor_us"] <= r["est_us"] + 1e-3, r["op"]
    p._at_ceiling = lambda lever: False
    assert des._floor_pricing(p) is None
    p._at_ceiling = lambda lever: lever == "kernel"
    floor = des._floor_pricing(p)
    assert floor is des._floor_pricing(p) and floor.prices_steps
    cost = ("mixed", 2, 256, 512, 256, 1)
    priced = sm.cost_step_ms(kc.Calibration.parse({**CAL, "steps": STEPS}), p, "engine", 1, cost)
    assert 0 < sm.cost_step_ms(floor, p, "engine", 1, cost) < priced


def test_engine_kernels_become_tasks():
    p = _Timed(_cfg())
    trace, _ = _replay(p)
    trace.calibration = kc.Calibration.parse(CAL)
    doc = kt.build(trace.kernels(), p.cfg, timer=SimpleNamespace(bw=8000.0, peak=2500.0))
    fill = next(t for t in doc["tasks"] if t["op"] == "engine_fill")
    assert fill["share_pct"] > 0


def test_engine_hints_name_only_kernels_the_deployment_can_dispatch_to():
    from infera.projection.core.projection.inference_projection.kernel_tasks import (
        _FAMILIES,
        _engine_hints,
    )

    attn, gemm = _FAMILIES["attn_decode"]["engines"], _FAMILIES["gemm"]["engines"]
    assert not any("mla" in h for h in _engine_hints(attn, "sglang", "bf16", mla=False))
    assert "aiter mla_decode_fwd (MLA)" in _engine_hints(attn, "sglang", "bf16", mla=True)
    assert _engine_hints(gemm, "sglang", "bf16", mla=False) == [
        "hipBLASLt via torch (bf16)",
        "aiter gemm_a16w16 (bf16)",
    ]
    assert _engine_hints(gemm, "vllm", "fp8", mla=False) == [
        "aiter gemm_a8w8 / gemm_a8w8_blockscale (fp8)"
    ]
    assert _engine_hints(gemm, "trtllm", "mxfp4", mla=False) == [
        "aiter / triton w4a16 or mxfp4 GEMM (fp4)"
    ]
