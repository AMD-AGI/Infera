###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Differential check: native disaggregated event loop vs. the Python loop.

``des.simulate_disaggregated`` is run twice on the same random scenario, once
with the native loop and once with it switched off, against stub pool cost
models. The two runs must agree on everything observable: every field of the
``DESResult`` (doubles bit for bit, and ``float`` vs ``numpy.float64``), the
raw samples, and the final state of every request when the caller supplied
the request list.

Scenarios cover what the native loop handles (open and closed arrivals,
several prefill and decode replicas, per-pool KV budgets and concurrency
caps, attention-DP rank budgets, chunked prefill, speculative decoding, a
horizon, the three places the first token can be stamped, requests pinned to
a prefill replica) and what it hands back (storage tiers, the idle cap, the
per-step uncached charge). Costs come in both number types and, in the
``flat`` scenarios, in round values, so that station clocks, handoffs and
arrivals tie exactly while differing in type -- which is where picking the
same object as Python's ``min`` and ``max`` matters.

``test_native_des_split.py`` runs a short batch; for a long soak::

    python -m tests.unit.projection.des_split_native_fuzz --cases 20000 --seed 3
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from .des_native_fuzz import StubProjector, StubRequestConfig, _first_difference, describe

ENV_KEYS = ("INFERASIM_DES_SPLIT_TTFT", "INFERASIM_DES_SPLIT_STEP_UNCACHED")


@dataclass
class StubParallel:
    attention_data_parallel_size: int = 1
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    expert_model_parallel_size: int = 1


@dataclass
class StubPoolConfig:
    model_parallel_config: StubParallel


@dataclass
class StubSplit:
    decode_replicas: int = 1
    prefill_replicas: int = 1
    prefill_max_running: int = 0
    decode_max_running: int = 0


@dataclass
class StubSplitRequestConfig(StubRequestConfig):
    uncached_prompt_latency_us: float = 0.0
    uncached_prompt_latency_max_tokens: int = 0


@dataclass
class StubSplitConfig:
    request_config: StubSplitRequestConfig
    disaggregation_config: StubSplit = field(default_factory=StubSplit)


class StubPool(StubProjector):
    """One pool's cost model: ``StubProjector`` with a parallel layout."""

    def __init__(self, layout, **costs):
        super().__init__(**costs)
        self.cfg = StubPoolConfig(StubParallel(**layout))


class StubSplitProjector:
    """The parent projector: the two pools, the handoff and the drafter."""

    def __init__(self, prefill, decode, schedule, handoff):
        self._pools = (StubPool(**prefill), StubPool(**decode))
        self._handoff = handoff
        self.schedule = schedule
        if schedule is None:
            # ``simulate_disaggregated`` looks for the method with hasattr.
            self.speculative_schedule = None
            del self.speculative_schedule

    def speculative_schedule(self):
        return self.schedule

    def pool_projectors(self):
        return self._pools

    def kv_handoff_ms(self, decode_proj, context_len):
        # A pure function of the prompt length, as the real one is: a run
        # the native loop gives up on is priced again from the start.
        assert decode_proj is self._pools[1]
        base, per_token, kind, odd_len, odd_type = self._handoff
        v = base + per_token * context_len
        if context_len == odd_len:
            if odd_type == "raise":
                raise ValueError("no handoff price")
            return {
                "int": int(v),
                "float32": np.float32(v),
                "inf": float("inf"),
                "nan": float("nan"),
            }[odd_type]
        if kind == "numpy" or (kind == "alternate" and context_len % 2):
            return np.float64(v)
        return v


def _pool_costs(rng, flat):
    costs = {
        "numpy_costs": rng.random() < 0.6,
        "mixed_python": False,
        "schedule": None,
        "scale": rng.choice([1.0, 1.0, 0.01, 37.0]),
    }
    if flat is not None:
        costs["flat"] = flat
        costs["scale"] = 1.0
    if rng.random() < 0.04:
        costs["odd_batch"] = rng.choice([1, 2, 3, 4, 8])
        costs["odd_type"] = rng.choice(["int", "float32", "inf"])
    return costs


def make_scenario(rng):
    """Random arguments for one ``simulate_disaggregated`` call."""
    closed = rng.random() < 0.5
    n = rng.choice([1, 2, 5, 12, 30, 60, 120])
    input_len = rng.choice([1, 7, 64, 300, 1024, 2048])
    output_len = rng.choice([1, 2, 9, 40, 128])
    concurrency = rng.choice([1, 2, 4, 8, 16, 64])
    spec = rng.random() < 0.3
    if rng.random() < 0.04:
        # More decode steps than the loop's iteration bound (4000 per
        # request) allows: the run is cut off there, mid-generation.
        n = rng.choice([1, 1, 2])
        output_len = rng.choice([4100, 5000])
        concurrency = rng.choice([1, 2])
        spec = False
    # Round costs: every clock is a multiple of a quarter millisecond.
    flat = rng.choice([1.0, 0.5, 2.0, 0.25]) if rng.random() < 0.3 else None
    req = StubSplitRequestConfig(
        input_seq_len=input_len,
        output_seq_len=output_len,
        max_concurrency=concurrency,
        max_num_batched_tokens=rng.choice([0, 0, 1, 16, 256, 2048, 8192]),
        chunked_prefill_size=rng.choice([0, 0, 1, 32, 256, 1024]),
        speculative_num_tokens=rng.choice([1, 2, 3, 5]) if spec else 0,
        speculative_acceptance_rate=rng.choice([0.0, 0.3, 0.75, 1.0, 1.5]) if spec else 0.0,
        tokenize_overhead_us=rng.choice([0.0, 0.0, 3.5]),
        detokenize_overhead_us=rng.choice([0.0, 0.0, 12.0]),
        request_overhead_ms=rng.choice([0.0, 0.0, 1.25]),
        max_num_seqs=rng.choice([0, 0, 0, 3, 32]),
        prefix_hit=rng.choice([0.0, 0.0, 0.0, 0.5, 0.97, 1.0]),
        max_context=rng.choice([0, 0, 0, input_len + 1, max(2, input_len // 2)]),
        uncached_prompt_latency_us=rng.choice([0.0, 0.0, 2.0]),
        uncached_prompt_latency_max_tokens=rng.choice([0, 0, 100]),
    )
    split = StubSplit(
        decode_replicas=rng.choice([1, 1, 2, 3, 5]),
        prefill_replicas=rng.choice([1, 1, 2, 3]),
        prefill_max_running=rng.choice([0, 0, 1, 4, 32]),
        decode_max_running=rng.choice([0, 0, 1, 2, 64]),
    )
    schedule = None
    if spec and rng.random() < 0.3:
        k = rng.choice([1, 2, 4])
        rates = [round(rng.random(), 3) for _ in range(rng.choice([k, k, k + 1, max(0, k - 1)]))]
        schedule = (k, rng.choice([rates, tuple(rates)]))
    handoff = (
        rng.choice([0.0, 0.0, 0.3, 4.0]) if flat is None else rng.choice([0.0, flat, 3 * flat]),
        rng.choice([0.0, 1e-4, 2.5e-3]) if flat is None else 0.0,
        rng.choice(["float", "numpy", "alternate"]),
        rng.choice([input_len, max(1, input_len // 2)]) if rng.random() < 0.05 else 0,
        rng.choice(["int", "float32", "inf", "nan", "raise"]),
    )
    projector = {
        "prefill": {
            "layout": {
                "attention_data_parallel_size": rng.choice([1, 1, 2, 4]),
                "tensor_model_parallel_size": rng.choice([1, 2, 4]),
            },
            **_pool_costs(rng, flat),
        },
        "decode": {
            "layout": {
                "tensor_model_parallel_size": rng.choice([1, 2]),
                "expert_model_parallel_size": rng.choice([1, 8]),
            },
            **_pool_costs(rng, flat),
        },
        "schedule": schedule,
        "handoff": handoff,
    }
    budget = input_len + output_len
    kwargs = {
        "rate_per_s": 0.0 if closed else rng.choice([0.0, 0.5, 5.0, 50.0, 400.0, float("inf")]),
        "arrival_model": rng.choice(["poisson", "poisson", "deterministic"]),
        "num_requests": n,
        "warmup_frac": rng.choice([0.0, 0.1, 0.5]),
        "warmup_requests": rng.choice([0, 0, 0, 2, 10]),
        "seed": rng.randrange(1 << 30),
        "burstiness": rng.choice([1.0, 1.0, 0.4, 3.0]),
        "range_ratio": rng.choice([1.0, 1.0, 0.3, 0.0]),
        "kv_cache_tokens": rng.choice([0, 0, 0, budget, 3 * budget, 100000, 5]),
        "return_samples": rng.random() < 0.6,
        "duration_ms": rng.choice([0.0, 0.0, 0.0, 0, 40.0, 900.0, 2500]),
    }
    if rng.random() < 0.3:
        kwargs["pool_kv_tokens"] = (
            rng.choice([0, input_len, 2 * input_len, 4 * budget, 5]),
            rng.choice([0, budget, 3 * budget, 100000, 5]),
        )
    if closed:
        kwargs["closed_loop_clients"] = rng.choice([1, 2, 4, 8, 16, 64, n + 3])
        kwargs["closed_loop_think_ms"] = rng.choice([0.0, 0.0, 3.0, 250.0])
    prebuilt = None
    twice = None
    if rng.random() < 0.35:
        # A caller-built request list: the prefix-cache router's path.
        prebuilt = []
        t = 0.0
        step = flat if flat is not None else 1.5
        for i in range(n):
            t += rng.choice([0.0, 0.0, step, 20.0 * step, 400.0])
            prompt = max(1, int(input_len * rng.choice([1.0, 0.5, 0.1, 1.0])))
            entry = {
                "idx": i,
                "arrival_ms": t,
                "prompt_len": prompt,
                "output_len": max(1, int(output_len * rng.choice([1.0, 0.5, 1.0]))),
            }
            if rng.random() < 0.25:
                cached = rng.randrange(0, prompt + 1)
                entry["cached_prefix"] = cached
                entry["num_computed"] = cached
            if closed and rng.random() < 0.3:
                entry["think_ms"] = rng.choice([0.0, 2.5, 80.0, 7, step])
            if rng.random() < 0.05:
                entry["shared_prefix_credit"] = False
            if rng.random() < 0.3:
                entry["pool_inst"] = rng.choice([-1, 0, 1, 2, 7])
            if rng.random() < 0.04:
                entry["kv_load_ms"] = rng.choice([0.5, step, 30.0])
            if rng.random() < 0.03:
                entry["decode_seen"] = True
            prebuilt.append(entry)
        if rng.random() < 0.06:
            # A request that is never issued: nothing to jump to once the
            # rest have drained.
            if closed:
                rng.choice(prebuilt)["think_ms"] = float("inf")
            else:
                prebuilt[-1]["arrival_ms"] = float("inf")
        roll = rng.random()
        if roll < 0.08 and n > 1:
            # Requests that compare equal field for field (``list.remove``
            # finds the first equal one).
            src = rng.randrange(n)
            for _ in range(rng.choice([1, 2])):
                prebuilt[rng.randrange(n)] = dict(prebuilt[src])
            prebuilt.sort(key=lambda e: e["arrival_ms"])
        elif roll < 0.11 and n > 1:
            # The same request object listed twice.
            twice = (rng.randrange(n), rng.randrange(n))
    env = {}
    roll = rng.random()
    if roll < 0.45:
        env["INFERASIM_DES_SPLIT_TTFT"] = rng.choice(["prefill", "step", "admit", "other"])
    # Modes the native loop hands back to Python.
    roll = rng.random()
    if roll < 0.03:
        kwargs["tier_block_ms"] = (0.5,)
    elif roll < 0.07 and closed:
        kwargs["closed_loop_idle_cap_ms"] = 5.0
    elif roll < 0.10:
        env["INFERASIM_DES_SPLIT_STEP_UNCACHED"] = "1"
    # Unusual inputs: the native loop must decline, not guess.
    wild = rng.random()
    if wild < 0.02:
        req.max_concurrency = np.int64(concurrency)
    elif wild < 0.04 and prebuilt:
        rng.choice(prebuilt)["arrival_ms"] = rng.choice([0, np.float64(1.0)])
    elif wild < 0.06 and prebuilt:
        rng.choice(prebuilt)["prompt_len"] = np.int64(64)
    elif wild < 0.07 and prebuilt:
        rng.choice(prebuilt)["generated"] = 3
    elif wild < 0.08 and prebuilt:
        rng.choice(prebuilt)["idx"] = rng.choice([np.int64(3), "seven", 2.0])
    elif wild < 0.09 and prebuilt:
        rng.choice(prebuilt)["kv_load_ms"] = rng.choice([1, float("inf"), np.float64(0.5)])
    elif wild < 0.10 and prebuilt:
        rng.choice(prebuilt)["decode_ready_ms"] = rng.choice([np.float64(-1.0), 5.0])
    elif wild < 0.105 and prebuilt:
        rng.choice(prebuilt).update(rng.choice([{"prefill_done": True}, {"status": "RUNNING"}]))
    elif wild < 0.11:
        split.decode_replicas = rng.choice([0, -2, np.int64(2)])
    return {
        "req": req,
        "split": split,
        "projector": projector,
        "kwargs": kwargs,
        "prebuilt": prebuilt,
        "twice": twice,
        "env": env,
    }


def run_scenario(des, scenario, native):
    """One run of ``simulate_disaggregated``; ``native`` picks the loop and the statistics."""
    saved = des._NATIVE_SPLIT_LOOP
    saved_stats = des._dist, des._slope, des._itl_dist
    saved_env = {key: os.environ.pop(key, None) for key in ENV_KEYS}
    if not native:
        des._dist = getattr(des._dist, "__wrapped__", des._dist)
        des._slope = getattr(des._slope, "__wrapped__", des._slope)
        des._itl_dist = getattr(des._itl_dist, "__wrapped__", des._itl_dist)
    calls = []
    if native and saved is not None:

        def spy(*args):
            out = saved(*args)
            calls.append(out is not None)
            return out

        des._NATIVE_SPLIT_LOOP = spy
    else:
        des._NATIVE_SPLIT_LOOP = None
    try:
        os.environ.update(scenario["env"])
        kwargs = dict(scenario["kwargs"])
        prebuilt = None
        if scenario["prebuilt"] is not None:
            prebuilt = [des._Req(**entry) for entry in copy.deepcopy(scenario["prebuilt"])]
            if scenario["twice"] is not None:
                a, b = scenario["twice"]
                prebuilt[a] = prebuilt[b]
            kwargs["prebuilt"] = prebuilt
        cfg = StubSplitConfig(copy.deepcopy(scenario["req"]), copy.deepcopy(scenario["split"]))
        projector = StubSplitProjector(**copy.deepcopy(scenario["projector"]))
        try:
            result = des.simulate_disaggregated(cfg, projector, **kwargs)
        except Exception as exc:  # noqa: BLE001 - the exception type is the outcome
            outcome = ("raise", type(exc).__name__)
        else:
            outcome = ("value", describe(result))
        state = describe(prebuilt) if prebuilt is not None else None
        return (outcome, state), (calls == [True])
    finally:
        des._NATIVE_SPLIT_LOOP = saved
        des._dist, des._slope, des._itl_dist = saved_stats
        for key, value in saved_env.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value


def run(cases, seed, stop_after=3):
    from infera.projection.core.projection.inference_projection import des

    rng = random.Random(seed)
    mismatches = []
    seen = {"value": 0, "raise": 0}
    answered = 0
    for _ in range(cases):
        scenario = make_scenario(rng)
        want, _ = run_scenario(des, scenario, native=False)
        got, was_native = run_scenario(des, scenario, native=True)
        seen[want[0][0]] += 1
        answered += was_native
        if want != got:
            mismatches.append({"scenario": scenario, "python": want, "native": got})
            if len(mismatches) >= stop_after:
                break
    return {
        "cases": cases,
        "seed": seed,
        "mismatches": mismatches,
        "outcomes": seen,
        "native": answered,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-gb", type=int, default=8, help="address-space cap")
    opts = parser.parse_args(argv)

    import resource

    limit = opts.memory_gb * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    from infera.projection import native

    print(f"native: {native.status()}", flush=True)
    started = time.time()
    summary = run(opts.cases, opts.seed)
    print(
        f"cases={summary['cases']} seed={summary['seed']} outcomes={summary['outcomes']} "
        f"native={summary['native']} ({time.time() - started:.1f}s)"
    )
    if summary["mismatches"]:
        for item in summary["mismatches"]:
            print("MISMATCH", item["scenario"])
            print("   first difference:", _first_difference(item["python"], item["native"]))
        print("VERDICT: FAIL")
        return 1
    print("VERDICT: IDENTICAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
