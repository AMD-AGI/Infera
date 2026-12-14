###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Differential check: native scheduling loop vs. the Python loop.

``des.simulate_once`` is run twice on the same random scenario, once with the
native loop and once with it switched off, against a stub cost model. The two
runs must agree on everything observable: every field of the ``DESResult``
(doubles bit for bit, and ``float`` vs ``numpy.float64`` -- the type decides
how Python sums a list later), the raw samples, and the final state of every
request when the caller supplied the request list.

Scenarios cover the modes the native loop handles (open and closed arrivals,
KV pool, chunked and exclusive prefill, admission caps, speculative decoding,
a horizon, think times, prefix-cache seeding) and the ones it hands back
(per-step records, storage tiers, the idle cap, a stream interval, prefill
spacing, grouped admission), where both runs take the Python loop and must
trivially agree.

``test_native_des_loop.py`` runs a short batch; for a long soak::

    python -m tests.unit.projection.des_native_fuzz --cases 20000 --seed 3
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import random
import sys
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class StubRequestConfig:
    input_seq_len: int = 1024
    output_seq_len: int = 128
    max_concurrency: int = 8
    max_num_batched_tokens: int = 0
    chunked_prefill_size: int = 0
    speculative_num_tokens: int = 0
    speculative_acceptance_rate: float = 0.0
    tokenize_overhead_us: float = 0.0
    detokenize_overhead_us: float = 0.0
    request_overhead_ms: float = 0.0
    max_num_seqs: int = 0
    prefix_hit: float = 0.0
    max_context: int = 0
    stream_interval: int = 1
    prefill_decode_interval: int = 0
    min_free_slots_delay: int = 0

    def resolved_max_concurrency(self) -> int:
        return self.max_concurrency

    def resolved_max_context_len(self) -> int:
        return self.max_context or (self.input_seq_len + self.output_seq_len)

    def resolved_prefix_cache_hit_rate(self) -> float:
        return self.prefix_hit


@dataclass
class StubConfig:
    request_config: StubRequestConfig


class StubProjector:
    """Step cost as a closed form of the step's composition.

    ``numpy_costs`` makes it return ``numpy.float64`` (what the real projector
    returns); ``mixed_python`` makes the two kinds of step disagree on the
    type, so a run's clock changes type as it goes. ``odd_batch`` is a decode
    batch size whose cost comes back as some other number type: the native
    loop has to give up there, mid-run, and leave no trace of having started.
    """

    def __init__(
        self,
        numpy_costs,
        mixed_python,
        schedule,
        scale,
        odd_batch=None,
        odd_type=None,
        flat=None,
    ):
        # ``flat``: every step costs exactly this, so step ends land on round
        # times and arrivals can be placed a hair either side of them.
        self.flat = flat
        self.numpy_costs = numpy_costs
        self.mixed_python = mixed_python
        self.schedule = schedule
        self.scale = scale
        self.odd_batch = odd_batch
        self.odd_type = odd_type
        if schedule is None:
            # ``simulate_once`` looks for the method with hasattr.
            self.speculative_schedule = None
            del self.speculative_schedule

    def speculative_schedule(self):
        return self.schedule

    def decode_step_latency_ms(self, batch, ctx, q_len):
        v = self.scale * (1.5 + 0.043 * batch + 1.7e-5 * ctx * batch + 0.11 * q_len)
        if self.flat is not None:
            v = self.flat
        if batch == self.odd_batch:
            return {"int": int(v) + 1, "float32": np.float32(v), "inf": float("inf")}[self.odd_type]
        return np.float64(v) if self.numpy_costs else v

    def mixed_step_latency_ms(self, num_decode, prefill_tokens, ctx, prefill_kv, q_len, **kw):
        v = self.scale * (
            2.1 + 0.047 * num_decode + 0.0019 * prefill_tokens + 2.3e-6 * prefill_kv + 1e-5 * ctx
        )
        if self.flat is not None:
            v = self.flat
        return np.float64(v) if (self.numpy_costs and not self.mixed_python) else v


def describe(value):
    """A value with its types spelled out and its doubles in hex."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return (type(value).__name__, value)
    if isinstance(value, float):
        return (type(value).__name__, float(value).hex())
    if isinstance(value, dict):
        return ("dict", tuple((k, describe(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(describe(v) for v in value))
    if dataclasses.is_dataclass(value):
        return (
            type(value).__name__,
            tuple((f.name, describe(getattr(value, f.name))) for f in dataclasses.fields(value)),
        )
    return (type(value).__name__, repr(value))


def make_scenario(rng):
    """Random arguments for one ``simulate_once`` call."""
    closed = rng.random() < 0.45
    n = rng.choice([1, 2, 5, 12, 30, 60, 120])
    input_len = rng.choice([1, 7, 64, 300, 1024, 2048])
    output_len = rng.choice([1, 2, 9, 40, 128])
    concurrency = rng.choice([1, 2, 4, 8, 16, 64])
    spec = rng.random() < 0.3
    req = StubRequestConfig(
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
    )
    schedule = None
    if spec and rng.random() < 0.3:
        k = rng.choice([1, 2, 4])
        rates = [round(rng.random(), 3) for _ in range(rng.choice([k, k, k + 1, max(0, k - 1)]))]
        schedule = (k, rng.choice([rates, tuple(rates)]))
    projector = {
        "numpy_costs": rng.random() < 0.7,
        "mixed_python": rng.random() < 0.2,
        "schedule": schedule,
        "scale": rng.choice([1.0, 1.0, 0.01, 37.0]),
    }
    if rng.random() < 0.06:
        projector["odd_batch"] = rng.choice([1, 2, 3, 4, 8])
        projector["odd_type"] = rng.choice(["int", "float32", "inf"])
    kwargs = {
        "rate_per_s": 0.0 if closed else rng.choice([0.0, 0.5, 5.0, 50.0, 400.0, float("inf")]),
        "arrival_model": rng.choice(["poisson", "poisson", "deterministic"]),
        "num_requests": n,
        "warmup_frac": rng.choice([0.0, 0.1, 0.5]),
        "warmup_requests": rng.choice([0, 0, 0, 2, 10]),
        "seed": rng.randrange(1 << 30),
        "burstiness": rng.choice([1.0, 1.0, 0.4, 3.0]),
        "range_ratio": rng.choice([1.0, 1.0, 0.3, 0.0]),
        "kv_cache_tokens": rng.choice(
            [0, 0, 0, input_len + output_len, 3 * (input_len + output_len), 100000, 5]
        ),
        "return_samples": rng.random() < 0.6,
        "whole_context_residency": rng.random() < 0.15,
        "prefill_exclusive": rng.random() < 0.25,
        "new_seqs_per_step": rng.choice([0, 0, 0, 1, 2, 5]),
        "duration_ms": rng.choice([0.0, 0.0, 0.0, 0, 40.0, 900.0, 2500]),
    }
    if closed:
        kwargs["closed_loop_clients"] = rng.choice([1, 2, 4, 8, 16, 64, n + 3])
        kwargs["closed_loop_think_ms"] = rng.choice([0.0, 0.0, 3.0, 250.0])
    prebuilt = None
    if rng.random() < 0.3:
        # A caller-built request list: the multi-instance router's path.
        prebuilt = []
        t = 0.0
        for i in range(n):
            t += rng.choice([0.0, 0.0, 1.5, 20.0, 400.0])
            prompt = max(1, int(input_len * rng.choice([1.0, 0.5, 0.1, 1.0])))
            entry = {
                "idx": i,
                "arrival_ms": t,
                "prompt_len": prompt,
                "output_len": max(1, int(output_len * rng.choice([1.0, 0.5, 1.0]))),
            }
            roll = rng.random()
            if roll < 0.25:
                cached = rng.randrange(0, prompt + 1)
                entry["cached_prefix"] = cached
                entry["num_computed"] = cached
            if closed and rng.random() < 0.3:
                entry["think_ms"] = rng.choice([0.0, 2.5, 80.0, 7])
            if rng.random() < 0.05:
                entry["shared_prefix_credit"] = False
            prebuilt.append(entry)
    if not closed and rng.random() < 0.08:
        # Arrivals a hair either side of a step boundary: the loop takes in
        # whatever is due within 1e-9 ms of the clock, and no further.
        projector["flat"] = rng.choice([1.0, 0.5, 2.0])
        projector["scale"] = 1.0
        prebuilt = []
        for i in range(n):
            base = projector["flat"] * rng.randrange(0, 3 * n + 2)
            prebuilt.append(
                {
                    "idx": i,
                    "arrival_ms": base
                    + rng.choice([0.0, 5e-10, 9.9e-10, 1e-9, 1.01e-9, 1.5e-9, 2e-9, -5e-10, 1e-7]),
                    "prompt_len": rng.choice([1, 8, input_len]),
                    "output_len": rng.choice([1, 3, output_len]),
                }
            )
        prebuilt.sort(key=lambda e: e["arrival_ms"])
        for i, entry in enumerate(prebuilt):
            entry["idx"] = i
    # Modes the native loop hands back to Python.
    roll = rng.random()
    if roll < 0.04:
        kwargs["record_steps"] = True
    elif roll < 0.07:
        kwargs["tier_block_ms"] = (0.5,)
    elif roll < 0.10 and closed:
        kwargs["closed_loop_idle_cap_ms"] = 5.0
    elif roll < 0.13:
        knob = rng.choice(["stream_interval", "prefill_decode_interval", "min_free_slots_delay"])
        setattr(req, knob, rng.choice([2, 3, 8]))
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
    return {"req": req, "projector": projector, "kwargs": kwargs, "prebuilt": prebuilt}


def run_scenario(des, scenario, native):
    """One run of ``simulate_once``; ``native`` picks the loop and the statistics."""
    saved = des._NATIVE_LOOP
    saved_stats = des._dist, des._slope, des._itl_dist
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

        des._NATIVE_LOOP = spy
    else:
        des._NATIVE_LOOP = None
    try:
        kwargs = dict(scenario["kwargs"])
        prebuilt = None
        if scenario["prebuilt"] is not None:
            prebuilt = [des._Req(**entry) for entry in copy.deepcopy(scenario["prebuilt"])]
            kwargs["prebuilt"] = prebuilt
        cfg = StubConfig(copy.deepcopy(scenario["req"]))
        projector = StubProjector(**scenario["projector"])
        try:
            result = des.simulate_once(cfg, projector, **kwargs)
        except Exception as exc:  # noqa: BLE001 - the exception type is the outcome
            outcome = ("raise", type(exc).__name__)
        else:
            outcome = ("value", describe(result))
        state = describe(prebuilt) if prebuilt is not None else None
        return (outcome, state), (calls == [True])
    finally:
        des._NATIVE_LOOP = saved
        des._dist, des._slope, des._itl_dist = saved_stats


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


def _first_difference(a, b, path="result"):
    if type(a) is not type(b) or not isinstance(a, tuple):
        return f"{path}: {a!r} != {b!r}"[:400] if a != b else None
    if len(a) != len(b):
        return f"{path}: length {len(a)} != {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        diff = _first_difference(x, y, f"{path}[{i}]")
        if diff:
            return diff
    return None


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
