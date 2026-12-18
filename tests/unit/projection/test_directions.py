###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""A projection of one point says what to change next, and by how much.

A lever held to part of the step prices one change: the kernels it names move,
the rest stay as they run today, and the whole-step bound is untouched. The
directions tool replays the point once per change and ranks them; here the
replays are stubbed, so what is checked is what it asks for and how it reads
the answers.
"""

from __future__ import annotations

import json

import pytest

from infera.projection.core.projection.inference_projection import directions as D
from infera.projection.core.projection.inference_projection import kernel_calibration as kc
from infera.projection.core.projection.inference_projection import pareto as P
from infera.projection.core.projection.inference_projection import step_mix as sm
from infera.projection.core.projection.inference_projection.ceiling import check_bound, parse_ops
from infera.projection.core.projection.training_config import InferenceRequestConfig

from .test_des_step_mix import _cfg, _replay, _Timed

ROWS = [
    (
        {"pool": "engine", "kind": "gemm", "op": "attn_o", "floor_us": 10.0, "model_us": 14.0},
        20.0,
        2,
    ),
    (
        {
            "pool": "engine",
            "kind": "norm",
            "op": "rmsnorm",
            "floor_us": 0.1,
            "model_us": 0.2,
            "min_us": 5.0,
        },
        5.0,
        4,
    ),
    (
        {
            "pool": "engine/draft",
            "kind": "gemm",
            "op": "attn_o",
            "floor_us": 10.0,
            "model_us": 14.0,
        },
        30.0,
        1,
    ),
    (
        {
            "pool": "engine",
            "kind": "collective",
            "op": "tp_allreduce",
            "floor_us": 1.0,
            "model_us": 3.0,
        },
        6.0,
        2,
    ),
    ({"pool": "engine", "kind": "engine", "op": "engine_fill"}, 8.0, 1),
]
TODAY = 40.0 + 20.0 + 30.0 + 12.0 + 8.0


def test_a_scoped_lever_moves_the_kernels_it_names_and_no_others():
    kernel, fusion = ("kernel",), ("fusion",)
    assert sm.ceiling_us(ROWS, ()) == TODAY
    # Unscoped, as before: every kernel at its floor, the engine's own cost nothing.
    assert sm.ceiling_us(ROWS, kernel) == pytest.approx(20.0 + 0.4 + 10.0 + 2.0)
    assert sm.ceiling_us(ROWS, fusion) == TODAY - 20.0

    one_pool = sm.Scope(kernel_ops=("engine:attn_o",))
    assert sm.ceiling_us(ROWS, kernel, scope=one_pool) == TODAY - 20.0
    assert sm.ceiling_us(ROWS, kernel, scope=sm.Scope(kernel_ops=("attn_o",))) == TODAY - 40.0
    assert sm.ceiling_us(ROWS, kernel, scope=sm.Scope(kernel_ops=("*/draft:*",))) == TODAY - 20.0
    # A named kernel with no floor keeps today's time: this prices a change, not a bound.
    assert sm.ceiling_us(ROWS, kernel, scope=sm.Scope(kernel_ops=("engine_fill",))) == TODAY
    # A fraction of peak, plus what issuing the kernel costs, never above today.
    assert sm.ceiling_us(ROWS, kernel, 0.8, 1.0, one_pool) == pytest.approx(TODAY - 40.0 + 27.0)
    assert sm.ceiling_us(ROWS, kernel, 0.4, 0.0, one_pool) == TODAY

    # The fusion lever folds what it is told to, instead of its own list.
    assert (
        sm.ceiling_us(ROWS, fusion, scope=sm.Scope(fused_ops=("engine:engine_fill",)))
        == TODAY - 8.0
    )
    assert sm.ceiling_us(ROWS, fusion, scope=sm.Scope(fused_ops=("attn_o",))) == TODAY - 70.0
    # A scope on the kernel lever leaves the fusion lever its own list.
    assert sm.ceiling_us(ROWS, fusion, scope=one_pool) == TODAY - 20.0


def test_a_fusion_on_named_kernels_takes_their_launches_with_them(monkeypatch):
    from types import SimpleNamespace

    req = InferenceRequestConfig(
        projection_bound="ceiling", ceiling_levers=("fusion",), ceiling_fused_ops=("rmsnorm",)
    )
    proj = SimpleNamespace(cfg=SimpleNamespace(request_config=req))
    monkeypatch.setattr(sm, "_cost_trace", lambda *a, **k: SimpleNamespace(_drafts={}))
    monkeypatch.setattr(sm, "step_of_cost", lambda *a: None)
    monkeypatch.setattr(sm, "_timed", lambda *a: ROWS)
    monkeypatch.setattr(sm.lp, "stage_counts", lambda cfg: None)
    # 4 of the step's 10 calls are folded: their share of the per-kernel occupancy goes.
    assert sm.scoped_folded_share(proj, "engine", 1, ("decode", 1, 1)) == pytest.approx(0.4)
    # On the whole step the lever is the projector's, which takes its fused kernels' occupancy.
    whole = InferenceRequestConfig(projection_bound="ceiling", ceiling_levers=("fusion",))
    proj = SimpleNamespace(cfg=SimpleNamespace(request_config=whole))
    assert sm.scoped_folded_share(proj, "engine", 1, ("decode", 1, 1)) == 0.0


def test_the_estimate_is_the_body_and_the_launch_and_the_body_keeps_the_launch():
    norm = ("rmsnorm",)
    body = sm.Scope(kernel_ops=norm, target="body")
    estimate = sm.Scope(kernel_ops=norm, target="estimate")
    assert sm.ceiling_us(ROWS, ("kernel",), scope=body) == TODAY  # launch-bound: nothing to tune
    assert sm.ceiling_us(ROWS, ("kernel",), scope=estimate) == pytest.approx(TODAY - 20.0 + 0.8)
    gemm = sm.Scope(kernel_ops=("engine:attn_o",), target="body")
    assert sm.ceiling_us(ROWS, ("kernel",), scope=gemm) == pytest.approx(TODAY - 12.0)
    # Every kernel at its estimate, and none priced above today.
    every = sm.ceiling_us(ROWS, ("kernel",), scope=sm.Scope(target="estimate"))
    assert every == pytest.approx(28.0 + 0.8 + 14.0 + 6.0 + 8.0)
    assert sm.ceiling_us(ROWS, ("kernel",)) < every < TODAY
    # A kernel with no launch of its own measured still pays the cheapest one the
    # profile saw on the stack: its body at the estimate, and no call under a launch.
    rows = [({**r, "launch_us": 16.0}, t, n) for r, t, n in ROWS]
    assert sm.ceiling_us(rows, ("kernel",), scope=gemm) == pytest.approx(TODAY - 8.0)
    assert sm.ceiling_us(rows, ("kernel",), scope=sm.Scope(target="estimate")) == every
    rows = [({**r, "launch_us": 25.0}, t, n) for r, t, n in ROWS]
    assert sm.ceiling_us(rows, ("kernel",), scope=gemm) == TODAY  # already at a launch


def test_the_request_says_which_levers_are_scoped():
    req = InferenceRequestConfig(projection_bound="ceiling", ceiling_levers=("kernel", "fusion"))
    assert not req.ceiling_scoped("kernel") and not req.ceiling_scoped("fusion")
    req.ceiling_kernel_ops = ("attn_o",)
    assert req.ceiling_scoped("kernel") and not req.ceiling_scoped("fusion")
    req.ceiling_kernel_ops, req.ceiling_kernel_target = (), "body"
    assert req.ceiling_scoped("kernel")
    req.ceiling_fused_ops = ("rmsnorm",)
    assert req.ceiling_scoped("fusion") and not req.ceiling_scoped("overlap")
    assert sm.scope_of(type("C", (), {"request_config": req})) == sm.Scope((), ("rmsnorm",), "body")
    assert sm.scope_of(type("C", (), {"request_config": InferenceRequestConfig()})) is None
    assert parse_ops("a, engine:b ,a") == ("a", "engine:b")
    with pytest.raises(ValueError):
        parse_ops(" , ")
    with pytest.raises(ValueError):
        check_bound(InferenceRequestConfig(ceiling_kernel_target="peak"), benchmark=False)


CAL = {
    "schema": kc.SCHEMA,
    "version": 1,
    "factors": [{"op": "moe_topk", "factor": 1000.0}, {"op": "attn_qkv", "factor": 2.0}],
    "extras": [{"op": "engine_fill", "share": 0.5, "kernels": ["FillFunctor"]}],
    "steps": {"decode_gap_us": 50.0, "mixed_gap_us": 400.0, "prefill_scale": 0.5},
}


def test_a_scoped_lever_on_a_calibrated_step_keeps_the_rest_of_today():
    p = _Timed(_cfg())
    cal = kc.Calibration.parse(CAL)
    req = p.cfg.request_config
    decode, mixed = ("decode", 4, 512), ("mixed", 2, 4096, 512, 4096, 1)
    today = {c: sm.cost_step_ms(cal, p, "engine", 1, c) for c in (decode, mixed)}
    p._at_ceiling = lambda lever: lever == "kernel"

    # A lever that names no kernel of the step changes nothing, the measured
    # prefill scale included: that is today's stack, and it is still there.
    req.ceiling_kernel_ops = ("no_such_kernel",)
    for c in (decode, mixed):
        assert sm.cost_step_ms(cal, p, "engine", 1, c) == pytest.approx(today[c])

    # The top-k the profile found 1000x over its roofline gives that back at its
    # floor. No kernel model prices it, and it is not left out for that: its estimate
    # is the roofline at the bandwidth and peak a kernel reaches, no lower than the floor.
    req.ceiling_kernel_ops = ("moe_topk",)
    floor = {c: sm.cost_step_ms(cal, p, "engine", 1, c) for c in (decode, mixed)}
    req.ceiling_kernel_target = "estimate"
    for c in (decode, mixed):
        assert floor[c] <= sm.cost_step_ms(cal, p, "engine", 1, c) < today[c]
    # Its body alone pays a launch per call: the cheapest the profile measured on the
    # stack, here far above the top-k's roofline and under what it runs at.
    paid = kc.Calibration.parse(
        {**CAL, "factors": [*CAL["factors"], {"op": "rmsnorm", "factor": 1.0, "min_us": 0.05}]}
    )
    assert cal.launch_us() == 0.0 and paid.launch_us() == 0.05
    req.ceiling_kernel_target = "body"
    for c in (decode, mixed):
        req.ceiling_kernel_ops = ("no_such_kernel",)
        as_is = sm.cost_step_ms(paid, p, "engine", 1, c)
        req.ceiling_kernel_ops = ("moe_topk",)
        free = today[c] - sm.cost_step_ms(cal, p, "engine", 1, c)
        kept = as_is - sm.cost_step_ms(paid, p, "engine", 1, c)
        assert 0.0 < kept < free
    req.ceiling_kernel_target = "estimate"
    # A GEMM, which a kernel model prices and this stack runs 2x over: its estimate
    # is under today. So is its roofline floor, and the two are different models of
    # the kernel: neither is held under the other.
    req.ceiling_kernel_ops = ("attn_qkv",)
    estimate = {c: sm.cost_step_ms(cal, p, "engine", 1, c) for c in (decode, mixed)}
    req.ceiling_kernel_target = "floor"
    for c in (decode, mixed):
        assert estimate[c] < today[c] and sm.cost_step_ms(cal, p, "engine", 1, c) < today[c]
    # Two areas at once take off what each takes off alone.
    other = sm.cost_step_ms(cal, p, "engine", 1, decode)
    req.ceiling_kernel_ops = ("moe_topk", "attn_qkv")
    both = sm.cost_step_ms(cal, p, "engine", 1, decode)
    assert today[decode] - both == pytest.approx(
        (today[decode] - floor[decode]) + (today[decode] - other)
    )

    # Held to the draft's pool, which this deployment has none of.
    req.ceiling_kernel_ops = ("engine/draft:*",)
    assert sm.cost_step_ms(cal, p, "engine", 1, decode) == pytest.approx(today[decode])

    # The body alone: a call that costs its launch keeps it.
    launch = kc.Calibration.parse(
        {**CAL, "factors": [{"op": "attn_qkv", "factor": 1.0, "min_us": 1.0e5}]}
    )
    q = _Timed(_cfg())
    before = sm.cost_step_ms(launch, q, "engine", 1, decode)
    q._at_ceiling = lambda lever: lever == "kernel"
    q.cfg.request_config.ceiling_kernel_ops = ("attn_qkv",)
    q.cfg.request_config.ceiling_kernel_target = "body"
    assert sm.cost_step_ms(launch, q, "engine", 1, decode) == pytest.approx(before)
    q.cfg.request_config.ceiling_kernel_target = "estimate"
    assert sm.cost_step_ms(launch, q, "engine", 1, decode) < before


def test_the_kernel_report_says_what_bounds_a_floor_and_what_a_calibration_moved():
    trace = _replay(_Timed(_cfg()))[0]
    plain = trace.kernels()
    gemms = [r for r in plain if r["kind"] == "gemm"]
    assert gemms and {r["floor_bound"] for r in gemms} <= {"bytes", "flops"}
    assert all("model_us" not in r for r in plain)
    trace = _replay(_Timed(_cfg()))[0]
    trace.calibration = kc.Calibration.parse(
        {**CAL, "factors": [{"op": "moe_topk", "factor": 1000.0, "min_us": 3.0}]}
    )
    topk = [r for r in trace.kernels() if r["op"] == "moe_topk"]
    assert topk and all(r["min_us"] == 3.0 for r in topk)
    assert all(r["est_us"] >= r["model_us"] for r in topk)
    for r in topk:
        if r["model_us"] >= 0.05:  # rounded to 3 places
            assert r["est_us"] == pytest.approx(1000.0 * r["model_us"], rel=0.02)


# -- the tool ---------------------------------------------------------------


_SOURCE = {
    "gemm": "origami",
    "attention": "sdpa",
    "collective": "collectives",
    "engine": "calibrated",
}


def _row(pool, kind, op, calls, est, model=None, floor=None, least=0.0, bound="bytes"):
    r = {"pool": pool, "stage": 0, "kind": kind, "op": op, "calls": calls, "est_us": est}
    r["est_total_ms"] = est * calls / 1000.0
    # What prices the kernel: a model of it, or the roofline where there is none.
    r["est_source"] = _SOURCE.get(kind, "roofline") + ("+calibrated" if model is not None else "")
    if model is not None:
        r["model_us"], r["min_us"] = model, least
    if floor is not None:
        r["floor_us"], r["floor_bound"] = floor, bound
    return r


REPORT = {
    "steps": 100,
    "kernels": [
        _row("engine", "gemm", "moe_gate_up", 800, 60.0, 50.0, 40.0),
        _row("engine", "gemm", "attn_o", 400, 40.0, 20.0, 15.0),
        _row("engine", "gemm", "idx_q", 100, 20.0, 10.0, 7.0),
        _row("engine", "indexer", "indexer_topk", 100, 30.0, 6.0, 4.0, bound="flops"),
        _row("engine", "norm", "rmsnorm", 800, 12.0, 0.1, 0.05, least=12.0),
        _row("engine", "moe", "moe_topk", 400, 9.0, 0.02, 0.01, least=9.0),
        _row("engine", "collective", "tp_allreduce", 800, 5.0, 4.0, 1.0, bound="link"),
        _row("engine", "elementwise", "rope", 400, 0.05, 0.05, 0.03),
        _row("engine/draft", "gemm", "lm_head", 100, 50.0, 45.0, 30.0),
        _row("engine", "engine", "engine_fill", 100, 70.0),
    ],
}


def test_a_step_is_read_by_area():
    assert D.area_of({"pool": "engine/draft", "kind": "gemm", "op": "moe_down"}) == "drafter"
    assert D.area_of({"pool": "engine", "kind": "gemm", "op": "moe_latent_up"}) == "moe_experts"
    assert D.area_of({"pool": "engine", "kind": "gemm", "op": "moe_router"}) == "dense_gemm"
    assert D.area_of({"pool": "engine", "kind": "gemm", "op": "idx_k"}) == "indexer"
    assert D.area_of({"pool": "engine", "kind": "sampling", "op": "sampling"}) == "elementwise"
    assert D.area_of({"pool": "engine", "kind": "new", "op": "x"}) == "other"

    s = D.summarise(REPORT)
    areas = s["areas"]
    assert list(areas)[0] == "moe_experts"  # heaviest first
    assert s["kernels_ms"] == pytest.approx(sum(r["est_total_ms"] for r in REPORT["kernels"]) / 100)
    assert sum(a["share_pct"] for a in areas.values()) == pytest.approx(100.0)
    exp = areas["moe_experts"]
    assert exp["today_ms"] == pytest.approx(0.48) and exp["model_ms"] == pytest.approx(0.40)
    assert exp["floor_ms"] == pytest.approx(0.32) and exp["over_estimate"] == pytest.approx(1.2)
    assert exp["ops"] == ("engine:moe_gate_up",) and exp["fusable_ops"] == ()
    assert exp["modelled_ms"] == exp["today_ms"] and D.priced_by(exp) == "Origami"
    # Every kernel has an estimate to run at: a kernel model's for the indexer's GEMM,
    # the roofline's for its top-k, which no model prices. The area says which is which.
    idx = areas["indexer"]
    assert idx["ops"] == ("engine:idx_q", "engine:indexer_topk")
    assert idx["modelled_ops"] == ("engine:idx_q",) and idx["tune_ms"] == pytest.approx(0.034)
    assert idx["tune_roofline_ms"] == pytest.approx(0.024) and idx["lean_ms"] == idx["tune_ms"]
    assert idx["model_ms"] == pytest.approx(0.016) and idx["over_estimate"] == pytest.approx(2.0)
    assert idx["roofline_ms"] == pytest.approx(0.03) and idx["over_roofline"] == pytest.approx(5.0)
    assert D.priced_by(idx) == "roofline only 60%, Origami 40%"
    assert "no model of the rest of these kernels" in idx["reading"]
    assert "which they run 5.0x over" in idx["reading"]
    # A norm at launch cost: its roofline is a hundredth of a launch, which is no target
    # for its body. Folding it away is the lever; its launch gone is what ``lean`` prices.
    norms = areas["norms"]
    assert norms["launch_ms"] == pytest.approx(norms["today_ms"]) and norms["tune_ms"] == 0.0
    assert norms["lean_ms"] == pytest.approx(0.0952) == norms["lean_roofline_ms"]
    assert norms["modelled_ops"] == () and norms["roofline_ms"] == norms["today_ms"]
    assert norms["fusable_ops"] == ("engine:rmsnorm",) and D.priced_by(norms) == "roofline only"
    assert "lighter launches" in norms["reading"] and "floor" not in norms["reading"]
    assert "over Origami's estimate" in areas["dense_gemm"]["reading"]
    assert "implementation is the limit" in areas["dense_gemm"]["reading"]
    assert "1.25x over the collectives model's estimate" in areas["collectives"]["reading"]
    assert not any("datasheet peak" in a["reading"] for a in areas.values())
    # Datasheet peak is spoken of only when it is asked for.
    bounds = D.summarise(REPORT, peak=True)["areas"]
    assert "over the link" in bounds["collectives"]["reading"]
    assert idx["floor_bound"] == "bytes" and bounds["indexer"]["floor_ms"] == idx["floor_ms"]
    assert areas["engine"]["floor_ms"] == areas["engine"]["today_ms"]  # nothing known to remove
    assert areas["drafter"]["ops"] == ("engine/draft:lm_head",)


def test_the_grid_is_a_lever_per_area_and_leaves_out_what_cannot_move_the_step():
    s = D.summarise(REPORT)
    grid, skipped = D.kernel_variants(s, calibrated=True)
    by = {v.id: v for v in grid}
    # The ceiling's levers: a fold, an overlap, each kernel at its estimate.
    assert {v.lever for v in grid} == {"tune", "lean", "fuse", "overlap", "remove", "launch"}
    assert by["moe_experts.tune"].basis == "estimate" and by["moe_experts.tune"].roofline_pct == 0.0
    assert (
        "moe_experts.fuse" not in by and "moe_experts.lean" not in by
    )  # nothing to fold or lighten
    # A norm no model prices, at launch cost: it folds into a neighbour, its body has
    # nothing to tune, and its launches gone is a bound.
    assert sorted(v.lever for v in grid if v.family == "norms") == ["fuse", "lean"]
    assert by["norms.lean"].basis == "bound" and by["norms.lean"].roofline_pct == 100.0
    assert "no launch paid" in by["norms.lean"].what
    # The same for a top-k nothing can absorb: priced, as a bound, and not left out.
    assert [(v.lever, v.basis) for v in grid if v.family == "moe_small"] == [("lean", "bound")]
    # The indexer's kernels are tuned together, and most of that room is its top-k's
    # roofline: the lever says so, and is not called a kernel model's estimate.
    assert by["indexer.tune"].basis == "roofline"
    assert by["indexer.tune"].roofline_pct == pytest.approx(70.6, abs=0.1)
    assert "29% of the room a kernel model's, 71% the roofline's" in by["indexer.tune"].what
    assert by["norms.fuse"].extra == (
        "--bound", "ceiling", "--ceiling-levers", "fusion", "--ceiling-fused-ops", "engine:rmsnorm",
    )  # fmt: skip
    assert by["indexer.tune"].extra[-4:] == (
        "--ceiling-kernel-ops", "engine:idx_q,engine:indexer_topk", "--ceiling-kernel-target", "body",
    )  # fmt: skip
    assert by["engine.remove"].basis == "bound" and by["collectives.overlap"].basis == "restructure"
    assert by["step_gap.launch"].tier == "framework"
    assert not any(v.family == "elementwise" for v in grid)
    assert {x["lever"] for x in skipped if x["area"] == "elementwise"} == {"fuse", "tune"}
    # Without a calibration the step is the estimate: there is nothing to tune towards.
    plain, _ = D.kernel_variants(s, calibrated=False)
    assert not any(v.lever in ("tune", "lean") for v in plain)

    # The whole step: the ceiling, and every lever of the grid at once.
    refs = D.reference_variants(True, summary=s)
    assert [v.id for v in refs] == ["ceiling.overlap_fusion", "ceiling.model"]
    assert refs[0].extra == ("--bound", "ceiling", "--ceiling-levers", "overlap,fusion")
    # Every plannable lever at once: the folds, the overlap, each body at its estimate
    # with a launch still paid. It says how much of that estimate is the roofline's.
    assert refs[1].basis == "estimate" and refs[1].extra == (
        "--bound", "ceiling", "--ceiling-levers", "overlap,fusion,kernel",
        "--ceiling-kernel-target", "body", "--ceiling-fused-ops", "engine:rmsnorm,engine:rope",
    )  # fmt: skip
    assert refs[1].roofline_pct == pytest.approx(100.0 * 0.024 / 0.207, abs=0.1)
    plain = D.reference_variants(False, summary=s)[1]
    assert plain.basis == "restructure" and "kernel" not in plain.extra[3]

    # Datasheet peak, when asked for: each area at a fraction of it and at it, beside
    # the levers above.
    grid, skipped = D.kernel_variants(D.summarise(REPORT, peak=True), calibrated=True, peak=True)
    by = {v.id: v for v in grid}
    assert {
        "moe_experts.tune",
        "moe_experts.reach",
        "moe_experts.floor",
        "norms.fuse",
        "norms.floor",
    } <= set(by)
    assert by["indexer.reach"].extra[-4:] == (
        "--ceiling-kernel-ops", "engine:idx_q,engine:indexer_topk", "--ceiling-kernel-efficiency", "0.85",
    )  # fmt: skip
    assert by["moe_experts.reach"].basis == "reachable" and by["moe_experts.floor"].basis == "bound"
    assert {x["lever"] for x in skipped if x["area"] == "elementwise"} == {
        "fuse",
        "tune",
        "reach",
        "floor",
    }
    bounds = D.reference_variants(True, summary=s, peak=True)[2:]
    assert [v.id for v in bounds] == ["ceiling.lean", "ceiling.reach", "ceiling.all"]
    assert bounds[0].basis == "bound" and bounds[0].extra[5] == "estimate"  # no launch paid


def _base(**kw):
    spec = dict(
        model=P.ModelSpec("glm5", "GLM"),
        engine="sglang",
        precision="fp8",
        par=P.Parallelism(8, ep=8),
        concurrency=8,
        scenario=P.Scenario("8k/1k", 8192, 1024),
        mode="simulate",
        kv=P.KvConfig("hbm"),
        spec=P.SpecConfig.parse("eagle3:3"),
        knobs={"budget": "16384"},
        hbm_gb=288.0,
        extra=[
            "--max-num-seqs",
            "4",
            "--speculative-acceptance-length",
            "2.5",
            "--max-num-seqs",
            "8",
        ],
    )
    spec.update(kw)
    return D.Base(**spec)


def test_the_settings_are_swept_around_the_point_s_own():
    vs, notes = D.config_variants(_base())
    by = {v.id: v for v in vs}
    assert {"running_cap.4", "running_cap.16", "running_cap.32"} <= set(
        by
    )  # the last value given wins
    assert by["running_cap.16"].knobs == (("maxseqs", "16"),)
    assert {"step_budget.8192", "step_budget.32768", "step_budget.65536"} <= set(by)
    assert {"chunked_prefill.4096", "chunked_prefill.8192"} <= set(by)
    assert by["scheduler.exclusive"].tier == "framework"
    assert {"stream_interval.4", "stream_interval.10"} <= set(by)
    depths = {v.lever: v for v in vs if v.family == "draft_depth"}
    assert set(depths) == {"1", "2", "4", "5"}
    assert depths["4"].spec.k == 4 and depths["4"].extra == ("--speculative-acceptance-depth", "3")
    deep = D.config_variants(_base(spec=P.SpecConfig.parse("eagle3:7")))[
        0
    ]  # around 7, and around half of it
    assert {v.lever for v in deep if v.family == "draft_depth"} == {
        "2",
        "3",
        "4",
        "5",
        "6",
        "8",
        "9",
    }
    up = by["acceptance.up10"]
    assert up.basis == "sensitivity" and up.extra == ("--speculative-acceptance-length", "2.6500")
    assert by["prefix_cache.keep_all"].basis == "bound"
    layouts = {
        v.par + (f"@c{v.concurrency}" if v.concurrency else "") for v in vs if v.family == "layout"
    }
    assert layouts == {"tp8", "tp8ep8dp2", "tp8ep8dp4", "tp8ep8dp8", "tp4ep4@c4"}
    assert len(notes) == 1 and "context parallelism" in notes[0]
    off = [
        v for v in D.config_variants(_base(par=P.Parallelism(8, dcp=2)))[0] if v.family == "layout"
    ]
    assert "tp8" in {v.par for v in off} and any("off" in v.what for v in off)

    vs, notes = D.config_variants(
        _base(
            spec=P.SpecConfig(),
            extra=["--des-exclusive-prefill", "--stream-interval", "10"],
            concurrency=1,
        ),
        layouts=False,
    )
    ids = {v.id for v in vs}
    assert "scheduler.unified" in ids and {"stream_interval.1", "stream_interval.20"} <= ids
    assert not any(v.family in ("layout", "draft_depth", "running_cap", "acceptance") for v in vs)
    assert len(notes) == 2


def test_the_host_s_time_before_the_first_step_is_priced_as_a_bound_where_one_is_stated():
    assert not any(v.family == "host_time" for v in D.config_variants(_base())[0])
    vs, _ = D.config_variants(
        _base(extra=["--tokenize-overhead-us", "0.4", "--tokenize-overhead-us", "2.5"])
    )
    (host,) = [v for v in vs if v.family == "host_time"]
    assert host.id == "host_time.none" and host.basis == "bound" and host.tier == "framework"
    # After the point's own flags, so the projection ends up with it.
    assert host.extra == ("--tokenize-overhead-us", "0")
    assert "2.5 us a prompt token" in host.what  # the last value given is the point's
    zero = D.config_variants(_base(extra=["--tokenize-overhead-us", "0"]))[0]
    assert not any(v.family == "host_time" for v in zero)


def test_a_gain_is_a_rate_s_and_a_time_s_gain_is_its_speed_up():
    assert D.gain_pct("total_tput_per_gpu", 100.0, 110.0) == pytest.approx(10.0)
    assert D.gain_pct("e2e_per_token_p90_ms", 100.0, 80.0) == pytest.approx(25.0)
    assert D.gain_pct("e2e_per_token_p90_ms", 100.0, 0.0) is None


def test_the_replay_s_scatter_is_read_off_levers_that_came_out_of_order():
    def cells(**gains):
        return [{"lever": lv, "gain_pct": {"m": g}} for lv, g in gains.items()]

    assert D.scatter_pct([cells(tune=2.0, lean=3.0, reach=4.0, floor=5.0)], 9.0, "m") == 0.0
    # a lever that slowed the point down; one that beat the lever containing it; one over every lever at once
    assert D.scatter_pct([cells(reach=-1.4, floor=6.7)], 9.0, "m") == pytest.approx(1.4)
    assert D.scatter_pct(
        [cells(tune=2.0, floor=5.0), cells(reach=7.5, floor=5.0)], 9.0, "m"
    ) == pytest.approx(2.5)
    assert D.scatter_pct([cells(fuse=9.5, floor=1.0)], 9.0, "m") == pytest.approx(0.5)
    assert D.scatter_pct([cells(fuse=None, floor=1.0)], None, "m") == 0.0
    # a fold, an overlap or a tuned body over all of them at once; launches gone and a
    # bound are not held to that
    assert D.scatter_pct([cells(tune=3.0, lean=3.5)], None, "m", 2.5) == pytest.approx(0.5)
    assert D.scatter_pct([cells(tune=2.0, lean=3.0)], None, "m", 2.5) == 0.0
    assert D.scatter_pct([cells(fuse=4.0), cells(overlap=1.0, launch=60.0)], None, "m", 5.0) == 0.0

    # The same check failing by another amount is the same reason; another check is not.
    why = "weights+activations need 323 GB/GPU, device has 288 GB"
    assert D.usable(
        {"feasible": False, "reason": "weights+activations need 326.5 GB/GPU, device has 288 GB"},
        why,
    )
    assert not D.usable(
        {"feasible": False, "reason": "weights need 300 GB/GPU, device has 288 GB"}, why
    )
    assert (
        not D.usable({"feasible": False, "reason": why})
        and D.usable({"feasible": True})
        and not D.usable(None)
    )

    # A direction inside the scatter is ranked after the ones that clear it, and an area
    # is ranked by the first lever that clears it.
    variants = [
        D.Variant("a.tune", "kernel", "a", "tune", "estimate", "a tuned"),
        D.Variant("a.reach", "kernel", "a", "reach", "reachable", "a at reach"),
        D.Variant("a.floor", "kernel", "a", "floor", "bound", "a at its floor"),
        D.Variant("b.reach", "kernel", "b", "reach", "reachable", "b at reach"),
        D.Variant("b.floor", "kernel", "b", "floor", "bound", "b at its floor"),
        D.Variant("c.fuse", "kernel", "c", "fuse", "restructure", "c folded"),
        D.Variant("c.tune", "kernel", "c", "tune", "roofline", "c tuned", roofline_pct=80.0),
        D.Variant("d.tune", "kernel", "d", "tune", "roofline", "d tuned", roofline_pct=100.0),
        D.Variant("d.lean", "kernel", "d", "lean", "bound", "d lean", roofline_pct=100.0),
        D.Variant("e.fuse", "kernel", "e", "fuse", "restructure", "e folded"),
        D.Variant("e.tune", "kernel", "e", "tune", "roofline", "e tuned", roofline_pct=90.0),
        D.Variant("cap.2", "config", "cap", "2", "setting", "cap 2", tier="config"),
    ]
    ms = {
        "a.tune": 98.0,
        "a.reach": 103.0,
        "a.floor": 90.0,
        "b.reach": 98.5,
        "b.floor": 98.2,
        "c.fuse": 95.0,
        "c.tune": 80.0,
        "d.tune": 85.0,
        "d.lean": 50.0,
        "e.fuse": 90.0,
        "e.tune": 89.0,
        "cap.2": 97.5,
    }
    got = D.assemble(
        metrics=["e2e_per_token_p90_band_ms"],
        baseline={"e2e_per_token_p90_band_ms": 100.0},
        summary={"areas": {}},
        variants=variants,
        points={k: {"feasible": True, "e2e_per_token_p90_band_ms": v} for k, v in ms.items()},
        unprojected={},
    )
    assert got["scatter_pct"] == pytest.approx(2.91, abs=0.01)  # a.reach, a lever, came out slower
    # A roofline estimate ranks its area before a bound does, and before the area's fold
    # where it is well ahead of it (c: other kernels carry it); where the two are close
    # the fold is the one to plan on (e). Each keeps the other in its levers.
    assert [(e["id"], e["lever"], e.get("within_scatter", False)) for e in got["directions"]] == [
        ("kernel-c", "tune", False),
        ("kernel-d", "tune", False),
        ("kernel-a", "floor", False),
        ("kernel-e", "fuse", False),
        ("config-cap", "2", True),
        ("kernel-b", "floor", True),
    ]
    c, d, _, e = got["directions"][:4]
    assert d["basis"] == "roofline" and d["roofline_pct"] == 100.0 and d["bound_pct"] == 100.0
    assert (
        c["basis"] == "roofline"
        and c["roofline_pct"] == 80.0
        and set(c["levers"]) == {"fuse", "tune"}
    )
    assert e["basis"] == "restructure" and "roofline_pct" not in e
    assert e["levers"]["tune"]["roofline_pct"] == 90.0 and e["bound_pct"] == pytest.approx(12.36)


def _fake_run(e2e, reason=""):
    """A stand-in for the sweep: each change's latency from a table, by the change's name.
    ``reason``: every point replays but is infeasible as modelled, for this reason."""

    def run(tasks, jobs=1, progress=True, sink=None):
        out = []
        for t in tasks:
            argv = t["argv"]
            if "--des-kernel-shapes" in argv:
                with open(argv[argv.index("--des-kernel-shapes") + 1], "w") as fh:
                    json.dump(REPORT, fh)
            p = P.ParetoPoint(**t["point"])
            ms = e2e.get(p.knobs.replace(".report", ""), 100.0)
            if ms is None:
                p.feasible, p.reason = False, "weights need 300 GB/GPU"
            else:
                p.e2e_per_token_p90_band_ms = ms
                p.total_tput_per_gpu = 1000.0 / ms
                p.queue_wait_ms = 5.0 if p.knobs.startswith("running_cap") else 9.0
                if reason:
                    p.feasible, p.reason = False, reason
            out.append(p)
            if sink:
                with open(sink, "a") as fh:
                    fh.write(json.dumps(D._point_dict(p)) + "\n")
        return out

    return run


E2E = {
    "today": 100.0,
    "moe_experts.tune": 95.0,
    "moe_experts.reach": 90.0,
    "moe_experts.floor": 85.0,
    "norms.fuse": 92.0,
    "norms.lean": 91.0,
    "norms.floor": 91.0,
    "indexer.tune": 99.8,
    "indexer.reach": 97.0,
    "indexer.floor": 96.0,
    "dense_gemm.tune": 99.9,
    "dense_gemm.reach": 99.9,
    "dense_gemm.floor": 99.9,
    "step_gap.launch": 60.0,
    "running_cap.16": 80.0,
    "running_cap.32": 79.0,
    "step_budget.32768": 104.0,
    "layout.tp8": None,
    "ceiling.overlap_fusion": 88.0,
    "ceiling.model": 70.0,
    "ceiling.all": 40.0,
}


def test_the_tool_ranks_what_it_projected(tmp_path, monkeypatch):
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(CAL))
    monkeypatch.setattr(P, "run", _fake_run(E2E))
    monkeypatch.setenv("INFERASIM_PARETO_POINT_LOGS", str(tmp_path / "logs"))
    out = tmp_path / "out"
    argv = [
        "--model", "glm5@GLM", "--engine", "sglang", "--parallelism", "tp8ep8", "--concurrency", "8",
        "--scenario", "8k/1k", "--spec", "eagle3:3", "--step-budget", "16384", "--jobs", "1",
        "--out-dir", str(out), "--",
        "--max-num-seqs", "8", "--speculative-acceptance-length", "2.5", "--kernel-calibration", str(cal),
    ]  # fmt: skip
    assert D.main(argv) == 0
    doc = json.loads((out / "directions.json").read_text())
    assert doc["schema"] == D.SCHEMA and doc["label"] == "simulation, not measurement"
    assert (
        doc["rank_metric"] == "e2e_per_token_p90_band_ms"
        and doc["step"]["gap_us"]["decode"] == 50.0
    )
    assert doc["point"]["parallelism"] == "TP8 EP8" and doc["baseline"]["queue_wait_ms"] == 9.0
    ranked = {e["id"]: e for e in doc["directions"]}
    assert [e["rank"] for e in doc["directions"]] == list(range(1, len(ranked) + 1))
    gains = [e["gain_pct"]["e2e_per_token_p90_band_ms"] for e in doc["directions"]]
    assert gains == sorted(gains, reverse=True)

    # The kernel levers are the ceiling's: a fold, an overlap, each kernel at its
    # estimate. Nothing is priced at datasheet peak unless it is asked for.
    assert (
        doc["kernel_levers"] == "ceiling"
        and doc["peak_bounds"] is False
        and doc["scatter_pct"] == 0.0
    )
    exp = ranked["kernel-moe_experts"]
    assert exp["lever"] == "tune" and exp["basis"] == "estimate" and set(exp["levers"]) == {"tune"}
    assert exp["gain_pct"]["e2e_per_token_p90_band_ms"] == pytest.approx(5.26, abs=0.01)
    assert exp["bound_pct"] == pytest.approx(5.26, abs=0.01)
    assert (
        ranked["kernel-norms"]["lever"] == "fuse"
        and ranked["kernel-norms"]["basis"] == "restructure"
    )
    assert (
        ranked["kernel-step_gap"]["basis"] == "bound"
        and doc["directions"][0]["id"] == "kernel-step_gap"
    )
    assert {"kernel-dense_gemm", "kernel-indexer"} <= {e["id"] for e in doc["no_gain"]}
    assert [r["id"] for r in doc["references"]] == ["ceiling.overlap_fusion", "ceiling.model"]
    assert doc["references"][1]["gain_pct"]["e2e_per_token_p90_band_ms"] == pytest.approx(
        42.86, abs=0.01
    )
    indexer = [x for x in doc["step"]["areas"] if x["name"] == "indexer"][0]
    assert indexer["priced_by"] == {"roofline": 0.03, "origami": 0.02}
    # No kernel is left unpriced for want of a model: the roofline prices it, the note
    # says which, and the area carries the lever with the share that rests on it.
    bare = [n for n in doc["notes"] if n.startswith("Kernels the simulators have no model of")]
    assert (
        len(bare) == 1
        and "sparse-attention indexer (0.030 ms a step, 3.1% of its kernel time)" in bare[0]
    )
    assert "MoE small ops" in bare[0] and "norms" in bare[0] and "a bound" in bare[0]
    norms = ranked["kernel-norms"]
    assert norms["levers"]["lean"]["basis"] == "bound"
    assert norms["levers"]["lean"]["roofline_pct"] == 100.0
    assert norms["bound_pct"] == pytest.approx(9.89, abs=0.01)
    idle = {e["id"]: e for e in doc["no_gain"]}
    assert idle["kernel-indexer"]["levers"]["tune"]["basis"] == "roofline"
    assert set(idle["kernel-moe_small"]["levers"]) == {"lean"}

    cap = ranked["config-running_cap"]
    assert (
        cap["lever"] == "32"
        and cap["flags"] == ["maxseqs=32"]
        and cap["moved"] == {"queue_wait_ms": 5.0}
    )
    assert [c["lever"] for c in cap["tried"]] == ["32", "16", "4"]
    idle = {e["id"]: e for e in doc["no_gain"]}
    assert idle["config-step_budget"]["gain_pct"]["e2e_per_token_p90_band_ms"] == 0.0
    worst = [c for c in idle["config-step_budget"]["tried"] if c["lever"] == "32768"][0]
    assert worst["gain_pct"]["total_tput_per_gpu"] == pytest.approx(-3.85, abs=0.01)
    layout = idle["config-layout"]
    assert [c for c in layout["tried"] if c["lever"] == "tp8"][0]["infeasible"].startswith(
        "weights"
    )

    page = (out / "directions.md").read_text()
    assert "not a measurement" in page and "| 1 | framework |" in page
    assert "## Kernel levers by area" in page and "## Settings tried" in page
    assert "| area | fuse | overlap | tune | lean | remove | launch |" in page
    assert (
        "| priced by |" in page
        and "roofline only 60%, Origami 40%" in page
        and "2.00x, 5.0x its roofline" in page
        and "over 100x its roofline" in page
        and "+9.9% (r)" in page
        and "at datasheet peak, ms" not in page
    )
    assert "running-request cap 8 -> 32" in page and "weights need 300 GB/GPU" in page
    points = json.loads((out / "points.json").read_text())
    assert "today" in points and "today.report" in points and "moe_experts.tune" in points
    assert not any(k.endswith((".reach", ".floor")) or k == "ceiling.all" for k in points)

    # A restart projects only what is missing.
    calls = []
    real = _fake_run(E2E)
    monkeypatch.setattr(P, "run", lambda tasks, **kw: calls.append(len(tasks)) or real(tasks, **kw))
    assert D.main([*argv[: argv.index("--")], "--resume", *argv[argv.index("--") :]]) == 0
    assert calls == []

    # Asked for, datasheet peak is priced beside the ceiling's levers: an area is still
    # ranked by a fold or an estimate first, then by the fraction of peak, then by a bound.
    monkeypatch.setattr(P, "run", _fake_run(E2E))
    wide = tmp_path / "peak"
    head = [x if x != str(out) else str(wide) for x in argv[: argv.index("--")]]
    assert D.main([*head, "--peak-bounds", *argv[argv.index("--") :]]) == 0
    doc = json.loads((wide / "directions.json").read_text())
    assert doc["kernel_levers"] == "ceiling+peak" and doc["reach_efficiency"] == 0.85
    ranked = {e["id"]: e for e in doc["directions"]}
    exp = ranked["kernel-moe_experts"]
    assert exp["lever"] == "tune" and exp["bound_pct"] == pytest.approx(17.65, abs=0.01)
    assert exp["levers"]["floor"]["flags"][:4] == [
        "--bound",
        "ceiling",
        "--ceiling-levers",
        "kernel",
    ]
    assert ranked["kernel-norms"]["lever"] == "fuse"
    assert (
        ranked["kernel-indexer"]["lever"] == "reach"
        and ranked["kernel-indexer"]["basis"] == "reachable"
    )
    assert [r["id"] for r in doc["references"]][-1] == "ceiling.all"
    assert "at datasheet peak, ms" in (wide / "directions.md").read_text()


def test_a_point_the_memory_model_rejects_but_that_replays_is_read_as_served(tmp_path, monkeypatch):
    why = "weights+activations need 323 GB/GPU, device has 288 GB"
    monkeypatch.setattr(P, "run", _fake_run(E2E, reason=why))
    monkeypatch.setenv("INFERASIM_PARETO_POINT_LOGS", str(tmp_path / "logs"))
    argv = [
        "--model", "glm5@GLM", "--engine", "sglang", "--parallelism", "tp8ep8", "--concurrency", "8",
        "--scenario", "8k/1k", "--only", "config", "--jobs", "1", "--out-dir", str(tmp_path / "out"),
        "--", "--max-num-seqs", "8",
    ]  # fmt: skip
    assert D.main(argv) == 0
    doc = json.loads((tmp_path / "out" / "directions.json").read_text())
    assert doc["point"]["infeasible_as_modelled"] == why and any(
        "read as served" in n for n in doc["notes"]
    )
    assert doc["directions"][0]["id"] == "config-running_cap"
    layout = [e for e in doc["no_gain"] if e["id"] == "config-layout"][0]
    off = [c for c in layout["tried"] if c["lever"] == "tp8"][0]
    assert (
        off["infeasible"].startswith("weights need 300")
        and off["gain_pct"]["total_tput_per_gpu"] is None
    )
    assert (
        not doc["references"] and doc["step"]["gap_us"] is None
    )  # settings only, and no calibration

    # A point that does not replay at all has nothing to read.
    monkeypatch.setattr(P, "run", _fake_run({"today": None}))
    with pytest.raises(SystemExit, match="cannot be read as given: weights need 300"):
        D.main(
            [
                *argv[: argv.index("--out-dir")],
                "--out-dir",
                str(tmp_path / "none"),
                "--",
                "--max-num-seqs",
                "8",
            ]
        )


def test_the_point_must_be_one_point(tmp_path):
    with pytest.raises(SystemExit, match="--concurrency must name one value"):
        D.main(
            [
                "--model",
                "glm5",
                "--parallelism",
                "tp8",
                "--concurrency",
                "1",
                "2",
                "--out-dir",
                str(tmp_path),
            ]
        )
    areas = tmp_path / "areas.json"
    areas.write_text(json.dumps({"areas": [{"name": "all", "match": [{"kinds": ["*"]}]}]}))
    rules = D.load_areas(str(areas))
    assert set(D.summarise(REPORT, rules)["areas"]) == {"all"}
    areas.write_text(json.dumps({"areas": [{"name": "broken"}]}))
    with pytest.raises(ValueError):
        D.load_areas(str(areas))
