###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Differential check: native ``simulate_gemm`` fast path vs. the Python method.

Two sets of backends are driven through the same random sequence of calls, one
through ``OrigamiGEMMBackend.simulate_gemm`` (native first) and one through the
Python method it wraps. Every result must be the same ``SimulationResult``:
the same doubles bit for bit, the same metadata with the same types, or the
same exception type. Along the way the sequence changes what the method reads
-- the clock environment variable, the memo, the roofline constants, the peak
tables -- because the native path has to follow all of it.

A backend is asked for several datatypes in turn, as a projection's profilers
ask theirs, so the comparison also covers what a call leaves behind: the line
``_ensure_initialized`` prints when the datatype changes, and the candidate
configs, their key and the datatype the backend holds afterwards.

``test_native_origami.py`` runs a short sequence; for a long soak::

    python -m tests.unit.projection.origami_native_fuzz --cases 200000 --seed 3
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import random
import sys
import time

import numpy as np

ARCHS = ["mi355x", "mi350x", "mi325x", "mi300x", "gfx950", "gfx942"]
DTYPES = [
    "bf16",
    "fp8",
    "fp8",
    "mxfp4",
    "fp16",
    "fp32",
    "fp4",
    "fp6",
    "mxfp6",
    "mxfp8",
    "int8",
    "int4",
    "fp8_e4m3",
    "fp8_e5m2",
]
ODD_DTYPES = ["FP8", " fp8", "bf16 ", "", "bogus", "Bf16", "fp8\t"]
DIMS = [1, 2, 3, 8, 16, 32, 64, 96, 128, 256, 512, 768, 1024, 2048, 2880, 4096, 5120, 7168, 8192]
CLOCKS = [None, None, None, 0, 1500, 2100, 2400]
ENV = "INFERASIM_GPU_CLOCK_MHZ"


def describe(result):
    """Everything observable about a ``SimulationResult``, types included."""
    meta = tuple((k, type(v).__name__, repr(v)) for k, v in result.metadata.items())
    return (
        type(result).__name__,
        type(result.forward_time_ms).__name__,
        float(result.forward_time_ms).hex(),
        type(result.tflops).__name__,
        float(result.tflops).hex(),
        repr(result.bandwidth_gbps),
        meta,
    )


def _configs_summary(backend, seen, recheck):
    """The candidate configs by value. ``seen`` remembers lists already read."""
    configs = backend._configs
    if configs is None:
        return None
    if recheck or id(configs) not in seen:
        seen.clear()
        seen[id(configs)] = (
            configs,  # kept alive so the id is not reused
            tuple((c.mt.m, c.mt.n, c.mt.k, c.mi.m, c.mi.n, c.mi.k, c.occupancy) for c in configs),
        )
    return seen[id(configs)][1]


def outcome(fn, backend, args, kwargs, seen=None, recheck=False):
    """What a call returned or raised, what it printed and what it left behind."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            result = fn(backend, *args, **kwargs)
        what = describe(result)
    except Exception as exc:  # noqa: BLE001 - the exception type is the outcome
        what = ("raise", type(exc).__name__)
    if seen is None:
        return what
    state = (
        backend._initialized,
        backend._init_dtype,
        backend._fp8_origami_str,
        backend._configs_key,
        _configs_summary(backend, seen, recheck),
    )
    return what, out.getvalue(), state


def make_shape(rng):
    def dim():
        return rng.choice(DIMS) if rng.random() < 0.85 else rng.randint(1, 20000)

    return dim(), dim(), dim()


def make_call(rng, shapes, history):
    """``(backend key, args, kwargs)`` for one ``simulate_gemm`` call.

    ``history`` maps a backend to the few datatypes it has been running and
    the calls it made at each. Most calls repeat one of those -- a projection
    is repeats, at two or three datatypes in turn, and the repeat is what the
    native path answers.
    """
    if history and rng.random() < 0.8:
        backend = rng.choice(list(history)[-6:])
        known = history[backend]
        if known and rng.random() < 0.9:
            dtype = rng.choice(list(known))
            calls = known[dtype]
            if calls and rng.random() < 0.85:
                args, kwargs = rng.choice(calls)
                return backend, args, kwargs
        else:
            dtype = rng.choice(DTYPES)
    else:
        backend = (rng.choice(ARCHS), rng.choice(CLOCKS), rng.choice([None, None, None, 1, 64]))
        dtype = rng.choice(DTYPES)
    asked = dtype
    if shapes and rng.random() < 0.8:
        m, n, k = rng.choice(shapes)
    else:
        m, n, k = make_shape(rng)
        shapes.append((m, n, k))
    batch = rng.choice([1, 1, 1, 2, 8, 32, 128, 256])
    kwargs = {}
    roll = rng.random()
    if roll < 0.15:
        kwargs["trans_a"] = rng.choice([True, False])
        kwargs["trans_b"] = rng.choice([True, False])
    elif roll < 0.17:
        kwargs["trans_a"] = rng.choice([0, 1, None])
    wild = rng.random()
    if wild < 0.01:
        m = np.int64(m)
    elif wild < 0.02:
        batch = np.int32(batch)
    elif wild < 0.03:
        k = float(k)
    elif wild < 0.04:
        n = True
    elif wild < 0.07:
        dtype = rng.choice(ODD_DTYPES)
    elif wild < 0.075:
        dtype = None
    if rng.random() < 0.5:
        args, kwargs = (m, n, k), {"dtype": dtype, "batch": batch, **kwargs}
    else:
        args, kwargs = (m, n, k, dtype), {"batch": batch, **kwargs}
    known = history.pop(backend, {})
    history[backend] = known  # most recently used last
    while len(history) > 24:
        history.pop(next(iter(history)))
    if dtype is asked:  # not replaced by an odd one above
        calls = known.setdefault(dtype, [])
        calls.append((args, kwargs))
        del calls[:-40]
        while len(known) > 3:
            known.pop(next(iter(known)))
    return backend, args, kwargs


class _World:
    """Global state both sides read, and the random changes made to it."""

    def __init__(self, ob):
        self.ob = ob
        self.saved_env = os.environ.get(ENV)
        self.saved = {
            name: getattr(ob, name)
            for name in ("_SELECT_CACHE_ENABLED", "_ROOFLINE_MEM_EFF", "_ROOFLINE_COMPUTE_EFF")
        }
        self.saved_peak = dict(ob._PEAK_TFLOPS["mi325x"])
        self.saved_bytes = dict(ob._OPERAND_BYTES)
        self.saved_rank = os.environ.get("RANK")
        self.saved_occupancies = list(ob._DEFAULT_OCCUPANCIES)
        self.saved_tile_k = ob._MAX_STATIC_TILE_K
        self.saved_tile = ob._DEFAULT_TILE_SIZES[0]
        self.saved_map = dict(ob._DTYPE_MAP)

    def perturb(self, rng):
        ob = self.ob
        if rng.random() < 0.3:
            # What an initialisation is built from, and whether it says so.
            roll = rng.random()
            if roll < 0.4:
                choice = rng.choice([None, None, None, "0", "0", "00", "1", "3", " 0", "x", ""])
                if choice is None:
                    os.environ.pop("RANK", None)
                else:
                    os.environ["RANK"] = choice
            elif roll < 0.6:
                ob._DEFAULT_OCCUPANCIES[:] = rng.choice(
                    [self.saved_occupancies, self.saved_occupancies, [1, 2], [1, 2, 4, 8]]
                    + [[4, 2, 1], [1, 2, 8]]  # same length, so only the values tell
                )
                m, n, k = self.saved_tile
                ob._DEFAULT_TILE_SIZES[0] = rng.choice([self.saved_tile, (m, n, k * 2)])
            elif roll < 0.8:
                ob._MAX_STATIC_TILE_K = rng.choice([self.saved_tile_k, self.saved_tile_k, 16, 256])
            else:
                ob._DTYPE_MAP.clear()
                ob._DTYPE_MAP.update(self.saved_map)
                if rng.random() < 0.6:
                    ob._DTYPE_MAP["fp16"] = rng.choice(["bf16", "f32"])
                    ob._DTYPE_MAP.pop("fp32", None)
            return
        roll = rng.random()
        if roll < 0.25:
            choice = rng.choice([None, None, None, None, "", "1800", "2250"])
            if choice is None:
                os.environ.pop(ENV, None)
            else:
                os.environ[ENV] = choice
        elif roll < 0.4:
            ob.clear_select_cache()
        elif roll < 0.5:
            ob._SELECT_CACHE_ENABLED = rng.random() < 0.8
        elif roll < 0.65:
            ob._ROOFLINE_MEM_EFF = rng.choice([0.70, 0.70, 0.55, 1, 0.9])
        elif roll < 0.8:
            ob._ROOFLINE_COMPUTE_EFF = rng.choice([0.40, 0.40, 0.25, 1.0])
        elif roll < 0.9:
            peaks = ob._PEAK_TFLOPS["mi325x"]
            peaks.clear()
            peaks.update(self.saved_peak)
            if rng.random() < 0.6:
                peaks["bf16"] = rng.choice([827, 900.5, 640])
                if rng.random() < 0.5:
                    peaks.pop("fp8", None)
        else:
            ob._OPERAND_BYTES.clear()
            ob._OPERAND_BYTES.update(self.saved_bytes)
            if rng.random() < 0.6:
                ob._OPERAND_BYTES["mxfp4"] = rng.choice([0.53125, 0.5, 1])
                ob._OPERAND_BYTES.pop("int4", None)

    def restore(self):
        ob = self.ob
        if self.saved_env is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = self.saved_env
        for name, value in self.saved.items():
            setattr(ob, name, value)
        ob._PEAK_TFLOPS["mi325x"].clear()
        ob._PEAK_TFLOPS["mi325x"].update(self.saved_peak)
        ob._OPERAND_BYTES.clear()
        ob._OPERAND_BYTES.update(self.saved_bytes)
        if self.saved_rank is None:
            os.environ.pop("RANK", None)
        else:
            os.environ["RANK"] = self.saved_rank
        ob._DEFAULT_OCCUPANCIES[:] = self.saved_occupancies
        ob._DEFAULT_TILE_SIZES[0] = self.saved_tile
        ob._MAX_STATIC_TILE_K = self.saved_tile_k
        ob._DTYPE_MAP.clear()
        ob._DTYPE_MAP.update(self.saved_map)
        ob.clear_select_cache()


def run(cases, seed, stop_after=5, perturb_every=400):
    from infera.projection.core.projection.simulation_backends import origami_backend as ob

    native = ob.OrigamiGEMMBackend.simulate_gemm
    reference = native.__wrapped__
    kernel = native.native_kernel
    rng = random.Random(seed)
    world = _World(ob)
    os.environ.pop(ENV, None)
    os.environ.pop("RANK", None)
    ob.clear_select_cache()
    kernel.reset_stats()
    backends: dict[tuple, tuple] = {}
    shapes: list[tuple] = []
    history: dict[tuple, dict] = {}
    mismatches = []
    seen: dict[str, int] = {}
    try:
        for index in range(cases):
            if index and rng.random() < 1.0 / perturb_every:
                world.perturb(rng)
            if index and rng.random() < 1.0 / 5000:
                backends.clear()  # new backends over a warm memo
            key, args, kwargs = make_call(rng, shapes, history)
            if len(shapes) > 600:
                del shapes[: len(shapes) - 400]
            if key not in backends:
                arch, clock, n_cu = key
                with contextlib.redirect_stdout(io.StringIO()):
                    backends[key] = tuple(
                        ob.OrigamiGEMMBackend(
                            gpu_arch=arch, gpu_clock_mhz=clock, n_cu_override=n_cu
                        )
                        for _ in range(2)
                    ) + ({}, {})
            ref_backend, nat_backend, ref_seen, nat_seen = backends[key]
            recheck = rng.random() < 0.02
            # Reference first, so the memo holds the shape when the native side asks.
            want = outcome(reference, ref_backend, args, kwargs, ref_seen, recheck)
            got = outcome(native, nat_backend, args, kwargs, nat_seen, recheck)
            kind = "raise" if want[0][0] == "raise" else "value"
            if want[1]:
                seen["announced"] = seen.get("announced", 0) + 1
            seen[kind] = seen.get(kind, 0) + 1
            if want != got:
                mismatches.append(
                    {"backend": key, "args": args, "kwargs": kwargs, "python": want, "native": got}
                )
                if len(mismatches) >= stop_after:
                    break
    finally:
        world.restore()
    answered, declined = kernel.stats()
    seen["switched natively"] = kernel.switches()
    return {
        "cases": cases,
        "seed": seed,
        "mismatches": mismatches,
        "outcomes": seen,
        "native": answered,
        "declined": declined,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=50000)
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
        f"native={summary['native']} declined={summary['declined']} "
        f"({time.time() - started:.1f}s)"
    )
    if summary["mismatches"]:
        for item in summary["mismatches"]:
            print("MISMATCH", item)
        print("VERDICT: FAIL")
        return 1
    print("VERDICT: IDENTICAL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
