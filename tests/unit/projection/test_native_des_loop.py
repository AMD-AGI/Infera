###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The native scheduling loop leaves ``simulate_once`` exactly as it was.

``des_native_fuzz`` compares whole runs; the tests here pin the properties
that make that comparison meaningful: the native loop really runs for the
ordinary modes, really steps aside for the others, and when it gives up
half-way it leaves no trace.
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from infera.projection import native
from infera.projection.core.projection.inference_projection import des

from . import des_native_fuzz as fuzz

EXT = native.load()
pytestmark = pytest.mark.skipif(EXT is None, reason=f"native extension: {native.status()}")


def _scenario(**overrides):
    scenario = {
        "req": fuzz.StubRequestConfig(
            input_seq_len=512,
            output_seq_len=48,
            max_concurrency=8,
            max_num_batched_tokens=2048,
            chunked_prefill_size=256,
        ),
        "projector": {"numpy_costs": True, "mixed_python": False, "schedule": None, "scale": 1.0},
        "kwargs": {
            "rate_per_s": 40.0,
            "arrival_model": "poisson",
            "num_requests": 60,
            "seed": 7,
            "range_ratio": 0.4,
            "return_samples": True,
        },
        "prebuilt": None,
    }
    for key, value in overrides.items():
        if key in ("req", "projector", "kwargs"):
            if key == "req":
                for name, v in value.items():
                    setattr(scenario["req"], name, v)
            else:
                scenario[key].update(value)
        else:
            scenario[key] = value
    return scenario


def _both(scenario):
    want, _ = fuzz.run_scenario(des, scenario, native=False)
    got, was_native = fuzz.run_scenario(des, scenario, native=True)
    return want, got, was_native


def test_the_loop_is_installed():
    assert des._NATIVE_LOOP is EXT.des_loop
    assert len(des._NATIVE_LOOP_GUARDS) == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"kwargs": {"closed_loop_clients": 8, "rate_per_s": 0.0}},
        {"kwargs": {"closed_loop_clients": 8, "rate_per_s": 0.0, "closed_loop_think_ms": 30.0}},
        {"kwargs": {"kv_cache_tokens": 1500}},
        {"kwargs": {"prefill_exclusive": True, "new_seqs_per_step": 2}},
        {"kwargs": {"duration_ms": 300.0}},
        {"kwargs": {"duration_ms": 300, "closed_loop_clients": 4, "rate_per_s": 0.0}},
        {"req": {"speculative_num_tokens": 3, "speculative_acceptance_rate": 0.6}},
        {
            "req": {"speculative_num_tokens": 3, "speculative_acceptance_rate": 0.6},
            "projector": {"schedule": (2, [0.9, 0.4])},
        },
        {"req": {"prefix_hit": 0.8}},
        {"req": {"max_num_batched_tokens": 0, "chunked_prefill_size": 0}},
        {"projector": {"numpy_costs": False}},
        {"projector": {"mixed_python": True}},
        {"kwargs": {"rate_per_s": 0.0}},
        {"kwargs": {"warmup_requests": 10, "whole_context_residency": True}},
    ],
)
def test_ordinary_modes_run_natively_and_agree(overrides):
    want, got, was_native = _both(_scenario(**overrides))
    assert want[0][0] == "value"
    assert want == got
    assert was_native


def test_times_keep_the_type_python_gives_them():
    # numpy step costs make every latency a numpy.float64; plain ones a float.
    # The distinction is not cosmetic: sum() rounds the two differently.
    for numpy_costs, name in ((True, "float64"), (False, "float")):
        want, got, was_native = _both(_scenario(projector={"numpy_costs": numpy_costs}))
        assert want == got and was_native
        result = dict(got[0][1][1])
        samples = dict(result["samples"][1])
        for key in ("ttft", "itl", "e2e", "tpot"):
            kinds = {entry[0] for entry in samples[key][1]}
            assert kinds == {name}, (key, kinds)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"record_steps": True},
        {"tier_block_ms": (0.5,)},
        {"closed_loop_clients": 4, "rate_per_s": 0.0, "closed_loop_idle_cap_ms": 5.0},
    ],
)
def test_other_modes_stay_in_python(kwargs):
    want, got, was_native = _both(_scenario(kwargs=kwargs))
    assert want == got
    assert not was_native


@pytest.mark.parametrize(
    "name,value",
    [
        ("INFERASIM_DES_SERIAL_FRONTEND_US", "2.0"),
        ("INFERASIM_DES_SERIAL_UNCACHED_US", "1.0"),
        ("INFERASIM_DES_STEP_UNCACHED_US", "1.0"),
    ],
)
def test_environment_knobs_stay_in_python(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    scenario = _scenario(kwargs={"closed_loop_clients": 4, "rate_per_s": 0.0})
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


@pytest.mark.parametrize(
    "req",
    [
        {"stream_interval": 4},
        {"prefill_decode_interval": 3},
        {"min_free_slots_delay": 3},
    ],
)
def test_serving_knobs_the_loop_does_not_model_stay_in_python(req):
    scenario = _scenario(req=req, kwargs={"closed_loop_clients": 12, "rate_per_s": 0.0})
    base, _, was_native = _both(_scenario(kwargs={"closed_loop_clients": 12, "rate_per_s": 0.0}))
    assert was_native
    want, got, was_native = _both(scenario)
    assert want == got and want != base
    assert not was_native


@pytest.mark.parametrize("req", [{"stream_interval": 1}, {"min_free_slots_delay": 1}])
def test_serving_knobs_at_their_neutral_value_run_natively(req):
    want, got, was_native = _both(_scenario(req=req))
    assert want == got
    assert was_native


def test_engine_time_per_prefill_stays_in_python(monkeypatch):
    scenario = _scenario(kwargs={"closed_loop_clients": 4, "rate_per_s": 0.0})
    base, _, was_native = _both(scenario)
    assert was_native
    monkeypatch.setenv("INFERASIM_DES_ADMIT_MS", "25")
    want, got, was_native = _both(scenario)
    assert want == got and want != base
    assert not was_native


def test_per_request_acceptance_stays_in_python(tmp_path, monkeypatch):
    scenario = _scenario(req={"speculative_num_tokens": 3, "speculative_acceptance_rate": 0.6})
    base, _, was_native = _both(scenario)
    assert was_native
    spread = tmp_path / "spread.json"
    # Every factor 1.0 leaves every request on the run's own rates.
    spread.write_text(json.dumps([{"max_prompt": 0, "factors": [1.0]}]))
    monkeypatch.setenv("INFERASIM_DES_ACCEPT_SPREAD", str(spread))
    want, got, was_native = _both(scenario)
    assert want == got == base
    assert was_native
    spread.write_text(json.dumps([{"max_prompt": 0, "factors": [0.5, 1.0, 1.8]}]))
    want, got, was_native = _both(scenario)
    assert want == got and want != base
    assert not was_native


def test_the_first_token_is_visible_when_it_is_emitted():
    # With a stream interval of one token the client sees a request's first
    # token as the engine emits it, and the native loop records it so.
    entries = [
        {"idx": i, "arrival_ms": 4.0 * i, "prompt_len": 96, "output_len": 12} for i in range(20)
    ]
    scenario = _scenario(prebuilt=entries)
    want, got, was_native = _both(scenario)
    assert want == got and was_native
    for request in got[1][1]:
        fields = dict(request[1])
        assert fields["visible_ms"] == fields["first_token_ms"]
        assert float.fromhex(fields["visible_ms"][1]) > 0.0


def test_session_replay_stays_in_python():
    entries = [
        {"idx": i, "arrival_ms": 0.0, "prompt_len": 64, "output_len": 8, "sess": i // 3}
        for i in range(12)
    ]
    if "sess" not in {f.name for f in des._Req.__dataclass_fields__.values()}:
        pytest.skip("this tree has no session replay")
    scenario = _scenario(
        prebuilt=entries, kwargs={"closed_loop_clients": 2, "rate_per_s": 0.0, "num_requests": 12}
    )
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


@pytest.mark.parametrize("odd_type", ["int", "float32", "inf"])
def test_giving_up_half_way_leaves_no_trace(odd_type):
    # The cost of a 3-sequence decode step comes back as something the native
    # loop does not reproduce. By then it has consumed random draws and
    # advanced its copy of every request; none of that may show.
    scenario = _scenario(
        req={"speculative_num_tokens": 3, "speculative_acceptance_rate": 0.6},
        projector={"odd_batch": 3, "odd_type": odd_type},
        kwargs={"rate_per_s": 25.0},
        prebuilt=[
            {"idx": i, "arrival_ms": 9.0 * i, "prompt_len": 300, "output_len": 40}
            for i in range(40)
        ],
    )
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


def test_random_generator_is_put_back_when_the_loop_declines(monkeypatch):
    seen = {}

    def declines_after_drawing(req_type, pending, decode, mixed, rand, params, bucket):
        seen["draws"] = [rand() for _ in range(17)]
        return None

    monkeypatch.setattr(des, "_NATIVE_LOOP", declines_after_drawing)
    rng = random.Random(5)
    expect = random.Random(5).random()
    kernel = des._CostKernel(fuzz.StubProjector(True, False, None, 1.0), 4)
    assert des._native_loop([], kernel, rng, 3, ()) is None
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

    monkeypatch.setattr(des._Req, "reserved_kv", property(lambda self: 1))
    scenario = _scenario(kwargs={"kv_cache_tokens": 1500})
    want, got, was_native = _both(scenario)
    assert want == got
    assert not was_native


@pytest.mark.parametrize(
    "field,value",
    [
        ("arrival_ms", 0),
        ("arrival_ms", np.float64(0.0)),
        ("prompt_len", np.int64(64)),
        ("output_len", True),
        ("generated", 2**40),
        ("status", "RUNNING"),
        ("prefill_done", True),
        ("admit_ms", -1),
    ],
)
def test_unusual_request_fields_stay_in_python(field, value):
    entries = [
        {"idx": i, "arrival_ms": 3.0 * i, "prompt_len": 64, "output_len": 8} for i in range(10)
    ]
    entries[4][field] = value
    want, got, was_native = _both(_scenario(prebuilt=entries))
    assert want == got
    assert not was_native


def test_request_subclass_stays_in_python():
    class Mine(des._Req):
        pass

    pending = [Mine(idx=i, arrival_ms=0.0, prompt_len=16, output_len=4) for i in range(3)]
    kernel = des._CostKernel(fuzz.StubProjector(True, False, None, 1.0), 1)
    params = (0, False, 0.0, 4, 0, 0, 64, 0, 0.0, None, 1, 0, 16, float("inf"), 100, False, 0, True)
    assert des._native_loop(pending, kernel, random.Random(0), 0, params) is None
    assert all(r.status == "WAITING" and r.generated == 0 for r in pending)
    plain = [des._Req(idx=i, arrival_ms=0.0, prompt_len=16, output_len=4) for i in range(3)]
    out = des._native_loop(plain, kernel, random.Random(0), 0, params)
    assert out is not None and len(out[15]) == 3
    assert all(r.status == "FINISHED" and r.generated == 4 for r in plain)


def test_interrupt_in_the_cost_model_is_not_swallowed():
    class Interrupting(fuzz.StubProjector):
        def decode_step_latency_ms(self, batch, ctx, q_len):
            raise KeyboardInterrupt

    cfg = fuzz.StubConfig(fuzz.StubRequestConfig(input_seq_len=8, output_seq_len=8))
    with pytest.raises(KeyboardInterrupt):
        des.simulate_once(
            cfg, Interrupting(True, False, None, 1.0), rate_per_s=0.0, num_requests=4, seed=1
        )


def test_error_in_the_cost_model_is_raised_by_the_python_loop():
    class Failing(fuzz.StubProjector):
        def decode_step_latency_ms(self, batch, ctx, q_len):
            raise ZeroDivisionError("stub")

    cfg = fuzz.StubConfig(fuzz.StubRequestConfig(input_seq_len=8, output_seq_len=8))
    pending = [des._Req(idx=i, arrival_ms=0.0, prompt_len=8, output_len=8) for i in range(4)]
    with pytest.raises(ZeroDivisionError):
        des.simulate_once(
            cfg, Failing(True, False, None, 1.0), rate_per_s=0.0, seed=1, prebuilt=pending
        )
    # The Python loop got as far as it gets on its own: prefill done, no decode.
    assert all(r.prefill_done and r.generated == 1 for r in pending)


@pytest.mark.parametrize("seed", [21, 22, 23, 24])
def test_random_scenarios(seed):
    summary = fuzz.run(700, seed)
    assert not summary["mismatches"], summary["mismatches"][0]["scenario"]
    assert summary["native"] > 500, summary


def test_a_replaced_decode_cost_method_is_called_for_every_step(monkeypatch):
    # The native loop remembers decode step costs per (batch, context bucket)
    # only while ``decode_step_ms`` is the stock, memoised method. A
    # replacement that prices the raw context has to be asked every time.
    calls = []

    def raw_context_cost(self, batch, ctx, kvs=None):
        calls.append((batch, ctx))
        return np.float64(1.0 + 0.01 * batch + 1e-4 * ctx)

    scenario = _scenario(kwargs={"closed_loop_clients": 8, "rate_per_s": 0.0})
    stock, _, was_native = _both(scenario)
    assert was_native
    monkeypatch.setattr(des._CostKernel, "decode_step_ms", raw_context_cost)
    want, _ = fuzz.run_scenario(des, scenario, native=False)
    python_calls, calls[:] = list(calls), []
    got, was_native = fuzz.run_scenario(des, scenario, native=True)
    assert was_native
    assert want == got and want != stock
    assert calls == python_calls and len(set(calls)) > 50


def test_decode_costs_are_asked_for_once_per_key():
    asked = []

    class Counting(fuzz.StubProjector):
        def decode_step_latency_ms(self, batch, ctx, q_len):
            asked.append((batch, ctx))
            return super().decode_step_latency_ms(batch, ctx, q_len)

    def run(native):
        saved = des._NATIVE_LOOP
        if not native:
            des._NATIVE_LOOP = None
        try:
            asked.clear()
            cfg = fuzz.StubConfig(
                fuzz.StubRequestConfig(input_seq_len=256, output_seq_len=200, max_concurrency=4)
            )
            result = des.simulate_once(
                cfg, Counting(True, False, None, 1.0), rate_per_s=0.0, num_requests=12, seed=3
            )
            return fuzz.describe(result), list(asked)
        finally:
            des._NATIVE_LOOP = saved

    want, python_asked = run(False)
    got, native_asked = run(True)
    assert want == got
    # The projector sees the same requests in the same order either way.
    assert native_asked == python_asked
    assert len(python_asked) == len(set(python_asked))
