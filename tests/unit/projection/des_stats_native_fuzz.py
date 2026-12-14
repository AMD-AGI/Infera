###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Differential check: native ``_dist`` / ``_slope`` vs. the Python functions.

Both are called on the same random sample and must return the same thing: the
same doubles bit for bit, in the same Python types, and -- where a percentile
is an element of the sample -- the very same object. Samples mix ``float`` and
``numpy.float64`` the way the simulator's latencies do, repeat values, cancel
catastrophically, and now and then hold something the native side has to hand
back to Python (an int, an infinity, a value that overflows the sum).

``test_native_des_stats.py`` runs a short batch; for a long soak::

    python -m tests.unit.projection.des_stats_native_fuzz --cases 2000000 --seed 3
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time

import numpy as np

_BIG = [1e16, -1e16, 3e15, -3e15, 1e22, -1e22, 2.0**53, -(2.0**53)]


def _value(rng, style):
    roll = rng.random()
    if style == "latency":
        if roll < 0.2:
            return round(rng.uniform(0.0, 50.0), 1)  # repeats
        return rng.uniform(0.0, 10.0) * 10 ** rng.randint(-3, 5)
    if style == "cancel":
        if roll < 0.35:
            return rng.choice(_BIG)
        if roll < 0.5:
            return rng.choice([0.0, -0.0, 1.0, -1.0, 0.1, 5e-324, 1e-300])
        return rng.uniform(-1.0, 1.0) * 10 ** rng.randint(-8, 8)
    if style == "times":
        return rng.uniform(0.0, 1e6)
    return float(rng.randint(0, 40))  # "counts": many ties


def _typed(rng, values, typing):
    """``values`` as floats, numpy scalars or a mixture, as the simulator hands them over."""
    if typing == "float":
        return list(values)
    if typing == "numpy":
        return [np.float64(v) for v in values]
    if typing == "prefix":  # floats until the clock turns numpy, or the other way round
        cut = rng.randint(0, len(values))
        head, tail = (float, np.float64) if rng.random() < 0.5 else (np.float64, float)
        return [head(v) for v in values[:cut]] + [tail(v) for v in values[cut:]]
    return [np.float64(v) if rng.random() < 0.5 else v for v in values]


def make_sample(rng, n=None):
    if n is None:
        roll = rng.random()
        n = (
            rng.randint(0, 3)
            if roll < 0.08
            else rng.randint(4, 40)
            if roll < 0.6
            else rng.randint(41, 400)
            if roll < 0.97
            else 5000
        )
    style = rng.choice(["latency", "latency", "cancel", "times", "counts"])
    values = [_value(rng, style) for _ in range(n)]
    if rng.random() < 0.3:
        values.sort()
    xs = _typed(rng, values, rng.choice(["float", "numpy", "numpy", "prefix", "mixed"]))
    wild = rng.random()
    if xs and wild < 0.05:
        i = rng.randrange(len(xs))
        xs[i] = rng.choice(
            [
                3,
                True,
                math.inf,
                -math.inf,
                math.nan,
                np.float32(1.5),
                np.inf,
                1e308,
                np.float64(1e308),
            ]
        )
        if rng.random() < 0.5:  # enough to overflow a sum
            xs.append(type(xs[i])(xs[i]) if isinstance(xs[i], float) else xs[i])
    elif wild < 0.06:
        xs = tuple(xs)
    return xs


def _number(value, xs=None):
    where = -1
    if xs is not None:
        where = next((i for i, x in enumerate(xs) if x is value), -1)
    kind = type(value).__name__
    if isinstance(value, (float, np.floating)):
        return (kind, float(value).hex(), where)
    return (kind, repr(value), where)


def outcome(fn, *args):
    try:
        with np.errstate(all="ignore"):
            result = fn(*args)
    except Exception as exc:  # noqa: BLE001 - the exception type is the outcome
        return ("raise", type(exc).__name__)
    if isinstance(result, dict):
        return ("dict", tuple((k, _number(v, args[0])) for k, v in result.items()))
    if isinstance(result, tuple):
        # ``_itl_dist``: the distribution, its elements located in the list
        # that came with it (or told apart from each other when none did),
        # and that list.
        dist, kept = result
        where = kept if kept is not None else list(dist.values())
        shown = None if kept is None else tuple(_number(v) for v in kept)
        return (
            "itl",
            tuple((k, _number(v, where)) for k, v in dist.items()),
            type(kept).__name__,
            shown,
        )
    return ("value", _number(result))


def make_requests(rng, des):
    """Scored requests with their inter-token gaps, and a detokenize cost."""
    count = rng.choice([0, 1, 1, 2, 3, 8, 30])
    reqs = []
    for i in range(count):
        itls = make_sample(rng, rng.choice([0, 1, 2, 5, 17, 60]))
        reqs.append(des._Req(idx=i, arrival_ms=0.0, prompt_len=8, output_len=8, itls=itls))
    detok_ms = rng.choice([0.0, 0.0, 0.012, 0.5, 1e-9, 1e16, -0.25])
    keep = rng.random() < 0.5
    wild = rng.random()
    if wild < 0.02:
        detok_ms = rng.choice([0, np.float64(0.012), math.inf, math.nan, 1e308])
    elif wild < 0.04:
        keep = rng.choice([0, 1, None])
    elif wild < 0.06 and reqs:

        class Other(des._Req):
            pass

        reqs[rng.randrange(count)] = Other(idx=0, arrival_ms=0.0, prompt_len=8, output_len=8)
    elif wild < 0.07:
        reqs = tuple(reqs)
    elif wild < 0.08 and reqs:
        reqs.append(reqs[0])  # the same request scored twice
    return reqs, detok_ms, keep


def run(cases, seed, stop_after=5):
    from infera.projection.core.projection.inference_projection import des

    native_dist, native_slope, native_itl = des._dist, des._slope, des._itl_dist
    py_dist, py_slope = native_dist.__wrapped__, native_slope.__wrapped__
    py_itl = native_itl.__wrapped__
    rng = random.Random(seed)
    mismatches = []
    seen = {"dist": 0, "slope": 0, "itl": 0, "raise": 0}
    for _ in range(cases):
        xs = make_sample(rng)
        roll = rng.random()
        if roll < 0.15:
            shown = make_requests(rng, des)
            call, want, got = "itl", outcome(py_itl, *shown), outcome(native_itl, *shown)
        elif roll < 0.75:
            call, want, got = "dist", outcome(py_dist, xs), outcome(native_dist, xs)
            shown = xs
        else:
            ys = make_sample(rng, len(xs) if rng.random() < 0.95 else None)
            call, want, got = "slope", outcome(py_slope, xs, ys), outcome(native_slope, xs, ys)
            shown = (xs, ys)
        seen["raise" if want[0] == "raise" else call] += 1
        if want != got:
            mismatches.append({"call": call, "args": shown, "python": want, "native": got})
            if len(mismatches) >= stop_after:
                break
    return {"cases": cases, "seed": seed, "mismatches": mismatches, "outcomes": seen}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-gb", type=int, default=8, help="address-space cap")
    opts = parser.parse_args(argv)

    import resource

    limit = opts.memory_gb * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    from infera.projection import native
    from infera.projection.core.projection.inference_projection import des

    print(f"native: {native.status()}", flush=True)
    if not hasattr(des._dist, "__wrapped__") or not hasattr(des._itl_dist, "__wrapped__"):
        print("the native statistics are not installed")
        print("VERDICT: FAIL")
        return 1
    started = time.time()
    summary = run(opts.cases, opts.seed)
    print(
        f"cases={summary['cases']} seed={summary['seed']} outcomes={summary['outcomes']} "
        f"({time.time() - started:.1f}s)"
    )
    if summary["mismatches"]:
        for item in summary["mismatches"]:
            print("MISMATCH", str(item)[:3000])
        print("VERDICT: FAIL")
        return 1
    print("VERDICT: IDENTICAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
