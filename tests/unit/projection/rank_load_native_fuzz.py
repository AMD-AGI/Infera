###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Differential check: native rank-load sampler vs. the numpy reference.

The native sampler regenerates numpy's random stream and must return the very
same pair of ``numpy.float64`` values, or raise the same exception type.
``test_native_rank_load.py`` runs a small grid; for a long soak::

    python -m tests.unit.projection.rank_load_native_fuzz --cases 20000 --seed 3
"""

from __future__ import annotations

import argparse
import random
import sys
import time

import numpy as np


def outcome(fn, *args):
    try:
        with np.errstate(all="ignore"):
            value = fn(*args)
    except Exception as exc:  # noqa: BLE001 - the exception type is the outcome
        return ("raise", type(exc).__name__)
    return tuple((type(v).__name__, float(v).hex()) for v in value)


def make_case(rng, max_cells):
    """Random ``(num_experts, topk, ep, tokens, skew)``, mostly well-formed."""
    roll = rng.random()
    if roll < 0.75:
        ep = rng.choice([1, 2, 2, 4, 4, 8, 8, 8, 16, 32, 64])
        local = rng.choice([1, 2, 3, 4, 8, 12, 16, 32, 48, 64])
        num_experts = ep * local
    else:
        num_experts = rng.randint(1, 512)
        divisors = [d for d in range(1, num_experts + 1) if num_experts % d == 0]
        ep = rng.choice(divisors)
    num_experts = min(num_experts, 2048)
    topk = rng.choice([1, 2, 4, 6, 8, 8, rng.randint(1, max(1, num_experts))])
    topk = min(topk, num_experts)
    tokens = rng.choice(
        [1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, rng.randint(1, 5000)]
    )
    # Keep a case affordable for the numpy reference.
    trials = max(8, min(256, 32768 // max(1, tokens)))
    while trials * tokens * num_experts > max_cells and tokens > 1:
        tokens //= 2
        trials = max(8, min(256, 32768 // max(1, tokens)))
    skew = rng.choice([0.0, 0.0, 0.0, 0.0, 0.3, 0.5, 1.0, round(rng.random() * 1.5, 3)])
    wild = rng.random()
    if wild < 0.02:
        ep = rng.choice([3, 5, 7])  # usually does not divide: reshape raises
    elif wild < 0.03:
        topk = rng.choice([0, num_experts + 1])
    elif wild < 0.04:
        tokens = np.int64(tokens)
    elif wild < 0.05:
        skew = rng.choice([0, 1, np.float64(0.25), -0.5])
    elif wild < 0.055:
        num_experts, ep = np.int64(num_experts), ep
    return num_experts, topk, ep, tokens, skew


def run(cases, seed, max_cells=600_000, stop_after=5):
    from infera.projection.core.projection.module_profilers import moe_mlp

    native = moe_mlp._sample_busiest_rank_load
    reference = native.__wrapped__
    rng = random.Random(seed)
    mismatches = []
    seen = {}
    for _ in range(cases):
        args = make_case(rng, max_cells)
        want = outcome(reference, *args)
        got = outcome(native, *args)
        kind = "raise" if want[0] == "raise" else "value"
        seen[kind] = seen.get(kind, 0) + 1
        if want != got:
            mismatches.append({"args": args, "python": want, "native": got})
            if len(mismatches) >= stop_after:
                break
    return {"cases": cases, "seed": seed, "mismatches": mismatches, "outcomes": seen}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-cells", type=int, default=600_000)
    parser.add_argument("--memory-gb", type=int, default=8, help="address-space cap")
    opts = parser.parse_args(argv)

    import resource

    limit = opts.memory_gb * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    from infera.projection import native

    print(f"native: {native.status()}", flush=True)
    started = time.time()
    summary = run(opts.cases, opts.seed, opts.max_cells)
    print(
        f"cases={summary['cases']} seed={summary['seed']} outcomes={summary['outcomes']} "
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
