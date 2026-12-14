###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The native event loop leaves ``simulate_disaggregated`` exactly as it was.

``des_split_native_fuzz`` compares whole runs; the tests here pin what makes
that comparison meaningful: the native loop really runs for the ordinary
split-serving modes, really steps aside for the others, and when it gives up
half-way it leaves no trace.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from infera.projection import native
from infera.projection.core.projection.inference_projection import des

from . import des_split_native_fuzz as fuzz

EXT = native.load()
pytestmark = pytest.mark.skipif(
    EXT is None or not hasattr(EXT, "des_split_loop"),
    reason=f"native extension: {native.status()}",
)


def _pool(**overrides):
    pool = {
        "layout": {},
        "numpy_costs": True,
        "mixed_python": False,
        "schedule": None,
        "scale": 1.0,
    }
    pool.update(overrides)
    return pool


def _scenario(**overrides):
    scenario = {
        "req": fuzz.StubSplitRequestConfig(
            input_seq_len=512,
            output_seq_len=48,
            max_concurrency=8,
            max_num_batched_tokens=2048,
            chunked_prefill_size=256,
        ),
        "split": fuzz.StubSplit(decode_replicas=2, prefill_replicas=1),
        "projector": {
            "prefill": _pool(numpy_costs=False),
            "decode": _pool(),
            "schedule": None,
            "handoff": (0.4, 1e-4, "float", 0, "int"),
        },
        "kwargs": {
            "rate_per_s": 40.0,
            "arrival_model": "poisson",
            "num_requests": 60,
            "seed": 7,
            "range_ratio": 0.4,
            "return_samples": True,
        },
        "prebuilt": None,
        "twice": None,
        "env": {},
    }
    for key, value in overrides.items():
        if key in ("req", "split"):
            for name, v in value.items():
                setattr(scenario[key], name, v)
        elif key in ("projector", "kwargs", "env"):
            scenario[key].update(value)
        else:
            scenario[key] = value
    return scenario


def _both(scenario):
    want, _ = fuzz.run_scenario(des, scenario, native=False)
    got, was_native = fuzz.run_scenario(des, scenario, native=True)
    return want, got, was_native


def _entries(n=30, gap=6.0, **fields):
    return [
        {"idx": i, "arrival_ms": gap * i, "prompt_len": 300, "output_len": 24, **fields}
        for i in range(n)
    ]


CLOSED = {"closed_loop_clients": 8, "rate_per_s": 0.0}


def test_the_loop_is_installed():
    assert des._NATIVE_SPLIT_LOOP is EXT.des_split_loop
    assert len(des._NATIVE_SPLIT_GUARDS) == 4
    assert all(guard is not None for guard in des._NATIVE_SPLIT_GUARDS)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"kwargs": CLOSED},
        {"kwargs": {**CLOSED, "closed_loop_think_ms": 30.0}},
        {"split": {"decode_replicas": 1}},
        {"split": {"decode_replicas": 3, "prefill_replicas": 3}},
        {"split": {"prefill_max_running": 2, "decode_max_running": 3}},
        {"kwargs": {"kv_cache_tokens": 1500}},
        {"kwargs": {"pool_kv_tokens": (1024, 1200)}},
        {"kwargs": {"duration_ms": 300.0}},
        {"kwargs": {**CLOSED, "duration_ms": 300}},
        {"req": {"speculative_num_tokens": 3, "speculative_acceptance_rate": 0.6}},
        {
            "req": {"speculative_num_tokens": 3, "speculative_acceptance_rate": 0.6},
            "projector": {"schedule": (2, [0.9, 0.4])},
        },
        {"req": {"prefix_hit": 0.8}},
        {"req": {"max_num_batched_tokens": 0, "chunked_prefill_size": 0}},
        {"projector": {"prefill": _pool(layout={"attention_data_parallel_size": 4})}},
        {"projector": {"prefill": _pool(), "decode": _pool(numpy_costs=False)}},
        {"projector": {"handoff": (0.4, 1e-4, "numpy", 0, "int")}},
        {"projector": {"handoff": (0.0, 0.0, "alternate", 0, "int")}},
        {"env": {"INFERASIM_DES_SPLIT_TTFT": "prefill"}},
        {"env": {"INFERASIM_DES_SPLIT_TTFT": "step"}},
        {"req": {"output_seq_len": 1}, "kwargs": CLOSED},
        {"prebuilt": _entries(pool_inst=0), "split": {"prefill_replicas": 2}},
        {"prebuilt": _entries(think_ms=12.5), "kwargs": CLOSED},
    ],
)
def test_ordinary_modes_run_natively_and_agree(overrides):
    want, got, was_native = _both(_scenario(**overrides))
    assert want[0][0] == "value"
    assert want == got
    assert was_native


def test_times_keep_the_type_python_gives_them():
    # Prefill steps cost plain floats here and decode steps numpy scalars. A
    # request's admit and landing times come off the prefill clock and are
    # floats; it finishes on a decode clock, a numpy.float64. Its first token
    # is stamped by the prefill pool (a float) or, by default, when a decode
    # replica admits it: a float where an idle replica's clock jumped to the
    # landing time, a numpy.float64 where the replica was busy.
    prebuilt = _entries()
    for mode, first_token in (("admit", {"float", "float64"}), ("prefill", {"float"})):
        scenario = _scenario(prebuilt=prebuilt, env={"INFERASIM_DES_SPLIT_TTFT": mode})
        want, got, was_native = _both(scenario)
        assert want == got and was_native
        kinds = set()
        for request in got[1][1]:
            fields = dict(request[1])
            assert fields["admit_ms"][0] == "float"
            assert fields["finish_ms"][0] == "float64"
            assert fields["decode_ready_ms"][0] == "float"
            kinds.add(fields["first_token_ms"][0])
        assert kinds == first_token, mode


def test_equal_clocks_of_different_types():
    # Every step and every handoff takes exactly one millisecond, so prefill
    # clocks (floats), decode clocks (numpy) and arrivals tie over and over;
    # which of two equal times Python's min/max returns decides the type of
    # what is computed from it.
    for kind in ("float", "numpy", "alternate"):
        scenario = _scenario(
            split={"decode_replicas": 2, "prefill_replicas": 2},
            projector={
                "prefill": _pool(numpy_costs=False, flat=1.0),
                "decode": _pool(flat=1.0),
                "handoff": (1.0, 0.0, kind, 0, "int"),
            },
            prebuilt=_entries(40, gap=1.0),
            kwargs=CLOSED,
        )
        want, got, was_native = _both(scenario)
        assert want == got and was_native
        kinds = {dict(request[1])["arrival_ms"][0] for request in got[1][1]}
        assert kinds == {"float", "float64"}


@pytest.mark.parametrize(
    "kwargs,env",
    [
        ({"tier_block_ms": (0.5,)}, {}),
        ({**CLOSED, "closed_loop_idle_cap_ms": 5.0}, {}),
        ({}, {"INFERASIM_DES_SPLIT_STEP_UNCACHED": "1"}),
    ],
)
def test_other_modes_stay_in_python(kwargs, env):
    scenario = _scenario(kwargs=kwargs, env=env, req={"uncached_prompt_latency_us": 2.0})
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


@pytest.mark.parametrize("odd_type", ["int", "float32", "inf", "nan", "raise"])
def test_giving_up_at_a_handoff_leaves_no_trace(odd_type):
    # One prompt length's handoff cost comes back as something the native
    # loop does not reproduce (or not at all). By then it has run prefill
    # and decode steps on its copy of the requests; none of that may show.
    prebuilt = _entries(40)
    prebuilt[25]["prompt_len"] = 299
    scenario = _scenario(
        projector={"handoff": (0.4, 1e-4, "float", 299, odd_type)},
        prebuilt=prebuilt,
    )
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native
    assert want[0][0] == ("raise" if odd_type == "raise" else "value")


@pytest.mark.parametrize("odd_type", ["int", "float32", "inf"])
def test_giving_up_at_a_decode_step_leaves_no_trace(odd_type):
    scenario = _scenario(
        req={"speculative_num_tokens": 3, "speculative_acceptance_rate": 0.6},
        projector={"decode": _pool(odd_batch=3, odd_type=odd_type)},
        split={"decode_replicas": 1},
        prebuilt=_entries(40),
        kwargs=CLOSED,
    )
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


def test_random_generator_is_put_back_when_the_loop_declines(monkeypatch):
    seen = {}

    def declines_after_drawing(req_type, pending, prefill, decode, rand, handoff, proj, params, b):
        seen["draws"] = [rand() for _ in range(17)]
        return None

    monkeypatch.setattr(des, "_NATIVE_SPLIT_LOOP", declines_after_drawing)
    rng = random.Random(5)
    expect = random.Random(5).random()
    projector = fuzz.StubSplitProjector(_pool(), _pool(), None, (0.0, 0.0, "float", 0, "int"))
    kernel = des._CostKernel(projector.pool_projectors()[1], 4)
    assert des._native_split_loop([], kernel, kernel, rng, projector, None, 3, ()) is None
    assert len(seen["draws"]) == 17
    assert rng.random() == expect


def test_replaced_helpers_keep_the_run_in_python(monkeypatch):
    scenario = _scenario(req={"speculative_num_tokens": 2, "speculative_acceptance_rate": 0.5})
    base, _, was_native = _both(scenario)
    assert was_native

    def always_one(rng, k, accept, cap, rates=None):
        return 1

    monkeypatch.setattr(des, "_sample_accepted", always_one)
    want, got, was_native = _both(scenario)
    assert want == got and want != base
    assert not was_native
    monkeypatch.undo()

    monkeypatch.setattr(des._Req, "kv_len", property(lambda self: 7))
    want, got, was_native = _both(scenario)
    assert want == got and want != base
    assert not was_native
    monkeypatch.undo()

    # ``list.remove`` finds a request by ``==``.
    monkeypatch.setattr(des._Req, "__eq__", lambda self, other: self is other)
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


def test_requests_that_compare_equal_are_told_apart():
    entries = _entries(12, gap=0.0)
    for entry in entries:
        entry["idx"] = 0
    want, got, was_native = _both(_scenario(prebuilt=entries, kwargs={"num_requests": 12}))
    assert want == got and was_native
    assert all(dict(request[1])["status"][1] == "FINISHED" for request in got[1][1])


def test_a_request_listed_twice_stays_in_python():
    scenario = _scenario(prebuilt=_entries(12), twice=(3, 8))
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


@pytest.mark.parametrize(
    "field,value",
    [
        ("idx", "seven"),
        ("idx", np.int64(4)),
        ("arrival_ms", 0),
        ("arrival_ms", np.float64(0.0)),
        ("prompt_len", np.int64(64)),
        ("output_len", True),
        ("generated", 2**40),
        ("status", "RUNNING"),
        ("prefill_done", True),
        ("kv_load_ms", 1),
        ("kv_load_ms", float("inf")),
        ("decode_ready_ms", np.float64(-1.0)),
        ("decode_seen", 1),
        ("pool_inst", 0.0),
    ],
)
def test_unusual_request_fields_stay_in_python(field, value):
    entries = _entries(10)
    entries[4][field] = value
    want, got, was_native = _both(_scenario(prebuilt=entries))
    assert want == got
    assert not was_native


def test_request_fields_the_loop_reads_are_honoured():
    base, _, _ = _both(_scenario(prebuilt=_entries(10)))
    for field, value in (("kv_load_ms", 40.0), ("decode_seen", True), ("generated", 3)):
        entries = _entries(10)
        entries[4][field] = value
        scenario = _scenario(prebuilt=entries, env={"INFERASIM_DES_SPLIT_TTFT": "step"})
        want, got, was_native = _both(scenario)
        assert want == got and was_native, field
        assert want != base, field


def test_interrupt_in_the_cost_model_is_not_swallowed():
    class Interrupting(fuzz.StubSplitProjector):
        def kv_handoff_ms(self, decode_proj, context_len):
            raise KeyboardInterrupt

    cfg = fuzz.StubSplitConfig(fuzz.StubSplitRequestConfig(input_seq_len=8, output_seq_len=8))
    projector = Interrupting(_pool(), _pool(), None, (0.0, 0.0, "float", 0, "int"))
    with pytest.raises(KeyboardInterrupt):
        des.simulate_disaggregated(cfg, projector, rate_per_s=0.0, num_requests=4, seed=1)


def test_error_in_the_cost_model_is_raised_by_the_python_loop():
    class Failing(fuzz.StubPool):
        def decode_step_latency_ms(self, batch, ctx, q_len):
            raise ZeroDivisionError("stub")

    projector = fuzz.StubSplitProjector(_pool(), _pool(), None, (0.0, 0.0, "float", 0, "int"))
    projector._pools = (projector._pools[0], Failing(**_pool()))
    cfg = fuzz.StubSplitConfig(fuzz.StubSplitRequestConfig(input_seq_len=8, output_seq_len=8))
    pending = [des._Req(idx=i, arrival_ms=0.0, prompt_len=8, output_len=8) for i in range(4)]
    with pytest.raises(ZeroDivisionError):
        des.simulate_disaggregated(cfg, projector, rate_per_s=0.0, seed=1, prebuilt=pending)
    # The Python loop got as far as it gets on its own: prefill done, no decode.
    assert all(r.prefill_done and r.generated == 1 for r in pending)


def test_costs_are_asked_for_in_the_same_order():
    asked = []

    class Counting(fuzz.StubPool):
        def decode_step_latency_ms(self, batch, ctx, q_len):
            asked.append(("decode", batch, ctx))
            return super().decode_step_latency_ms(batch, ctx, q_len)

        def mixed_step_latency_ms(self, num_decode, prefill_tokens, ctx, prefill_kv, q_len, **kw):
            asked.append(("prefill", prefill_tokens, ctx, prefill_kv, tuple(sorted(kw.items()))))
            return super().mixed_step_latency_ms(
                num_decode, prefill_tokens, ctx, prefill_kv, q_len, **kw
            )

    class CountingSplit(fuzz.StubSplitProjector):
        def kv_handoff_ms(self, decode_proj, context_len):
            asked.append(("handoff", context_len))
            return super().kv_handoff_ms(decode_proj, context_len)

    def run(native):
        saved = des._NATIVE_SPLIT_LOOP
        if not native:
            des._NATIVE_SPLIT_LOOP = None
        try:
            asked.clear()
            projector = CountingSplit(_pool(), _pool(), None, (0.4, 1e-4, "float", 0, "int"))
            layout = {"attention_data_parallel_size": 2}
            projector._pools = (Counting(**_pool(layout=layout)), Counting(**_pool()))
            cfg = fuzz.StubSplitConfig(
                fuzz.StubSplitRequestConfig(
                    input_seq_len=256,
                    output_seq_len=200,
                    max_concurrency=4,
                    max_num_batched_tokens=512,
                ),
                fuzz.StubSplit(decode_replicas=2),
            )
            result = des.simulate_disaggregated(
                cfg, projector, rate_per_s=0.0, num_requests=12, seed=3, closed_loop_clients=4
            )
            return fuzz.describe(result), list(asked)
        finally:
            des._NATIVE_SPLIT_LOOP = saved

    want, python_asked = run(False)
    got, native_asked = run(True)
    assert want == got
    assert native_asked == python_asked
    assert {entry[0] for entry in python_asked} == {"decode", "prefill", "handoff"}
    # A decode step cost is computed once per (batch, context bucket).
    decodes = [entry for entry in python_asked if entry[0] == "decode"]
    assert len(decodes) == len(set(decodes))


def test_the_handoff_table_holds_the_objects_the_projector_returned():
    returned = []

    class Keeping(fuzz.StubSplitProjector):
        def kv_handoff_ms(self, decode_proj, context_len):
            returned.append(super().kv_handoff_ms(decode_proj, context_len))
            return returned[-1]

    seen = {}
    real = des._NATIVE_SPLIT_LOOP

    def spy(*args):
        seen["out"] = real(*args)
        return seen["out"]

    des._NATIVE_SPLIT_LOOP = spy
    try:
        projector = Keeping(_pool(), _pool(), None, (0.4, 1e-4, "alternate", 0, "int"))
        cfg = fuzz.StubSplitConfig(fuzz.StubSplitRequestConfig(input_seq_len=64, output_seq_len=8))
        pending = [
            des._Req(idx=10 + i, arrival_ms=float(i), prompt_len=60 + i, output_len=8)
            for i in range(6)
        ]
        des.simulate_disaggregated(cfg, projector, rate_per_s=0.0, seed=1, prebuilt=pending)
    finally:
        des._NATIVE_SPLIT_LOOP = real
    handoff = seen["out"][1]
    assert list(handoff) == [10, 11, 12, 13, 14, 15]
    assert all(a is b for a, b in zip(handoff.values(), returned))
    assert {type(v) for v in handoff.values()} == {float, np.float64}


@pytest.mark.parametrize("seed", [21, 22, 23, 24])
def test_random_scenarios(seed):
    summary = fuzz.run(500, seed)
    assert not summary["mismatches"], summary["mismatches"][0]["scenario"]
    assert summary["native"] > 350, summary
