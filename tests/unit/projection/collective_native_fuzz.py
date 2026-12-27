###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Differential fuzzer: native collective model vs. the Python reference.

For every generated call the two must agree *exactly*:

* same outcome kind -- a value, or an exception of the same type;
* same Python type of the value (``int`` / ``float`` / ``numpy.float64``);
* same double, compared through ``float.hex`` so that not even the last bit
  or the sign of a zero may differ.

``test_collective_native.py`` runs a few tens of thousands of cases. For a long
soak, run this file directly::

    python -m tests.unit.projection.collective_native_fuzz --cases 5000000 --seed 7
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
from types import SimpleNamespace

import numpy as np

PROTOCOLS = ("simple", "ll", "ll64", "ll128")
SELECTORS = ("allreduce", "alltoall", "allgather", "reduce_scatter")
ALGORITHMS = (
    "run_alltoall",
    "run_allgather",
    "run_reduce_scatter",
    "RingAllreduce",
    "RingAllgather",
    "RingRS",
    "oneshotHCallreduce",
    "single_shot_alltoall",
    "hierarchical_alltoall",
    "single_shot_allgather",
    "single_shot_reduce_scatter",
    "single_shot_allreduce",
    "hierarchical_allreduce",
)

_FLOAT_FIELDS = (
    "node_bw",
    "pod_bw",
    "cluster_bw",
    "bw_eff",
    "p2p_bw_eff",
    "node_lat",
    "pod_lat",
    "cluster_lat",
    "hbm_latency",
    "write_latency",
    "write_resp",
    "kernel_launch_latency",
    "vector_flops",
    "rccl_overhead_us",
    "ar_overlap_factor",
    "nic_rdma_setup_us",
    "a2a_peer_lat",
    "a2a_intra_sync_overhead",
    "a2a_intra_node_peer_lat",
    "a2a_mesh_contention",
    "a2a_rccl_overhead_us",
    "a2a_remote_contention",
)
_OPTIONAL_FIELDS = (
    "a2a_mesh_contention",
    "a2a_remote_contention",
    "pp",
    "num_nodes",
    "_raw_pod_bw",
    "_raw_node_bw",
    "p2p_bw_eff",
    "ar_overlap_factor",
    "ar_warmup_chunk_bytes",
    "rccl_overhead_us",
    "nic_warmup_bytes",
    "nic_rdma_setup_us",
    "a2a_intra_sync_overhead",
    "a2a_intra_node_peer_lat",
    "a2a_peer_lat",
    "a2a_rccl_overhead_us",
)


def load_reference():
    """A private copy of ``collective_model`` with the native hook disabled.

    The installed module's public names are native-first wrappers, and its
    Python functions call one another through those names, so it cannot serve
    as its own reference. This executes the same source file again under
    another name while ``native.load`` reports "no extension".
    """
    from infera.projection import native
    from infera.projection.core.projection.module_profilers import collective_model

    spec = importlib.util.spec_from_file_location(
        "infera.projection.core.projection.module_profilers._collective_model_reference",
        collective_model.__file__,
    )
    module = importlib.util.module_from_spec(spec)
    original = native.load
    native.load = lambda: None
    try:
        spec.loader.exec_module(module)
    finally:
        native.load = original
    assert module.NATIVE is None
    return module


def outcome(fn, *args, **kwargs):
    """Canonical, comparable form of what a call did."""
    try:
        with np.errstate(all="ignore"):
            value = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the exception type is the outcome
        return ("raise", type(exc).__name__)
    kind = type(value)
    if kind is int:
        return ("int", value)
    if kind is float or kind is np.float64:
        return (kind.__name__, float(value).hex())
    return (kind.__name__, repr(value))


def _log_uniform(rng, lo, hi):
    return lo * (hi / lo) ** rng.random()


def _float_value(rng, name):
    """A plausible-to-wild value for a float hardware field."""
    roll = rng.random()
    if name in ("bw_eff", "p2p_bw_eff", "ar_overlap_factor"):
        base = rng.choice([0.5, 0.7, 0.8, 0.9, 0.92, 1.0, rng.random()])
    elif name in ("a2a_mesh_contention", "a2a_remote_contention"):
        base = rng.choice([0.0, 0.04, 0.12, 0.5, rng.random() * 2])
    elif name == "vector_flops":
        base = _log_uniform(rng, 1e9, 1e14)
    elif name.endswith("_bw"):
        base = _log_uniform(rng, 1.0, 5000.0)
    else:
        base = _log_uniform(rng, 1e-3, 500.0)
    if roll < 0.08:
        return int(base) if rng.random() < 0.7 else int(base) + 1  # YAML ints
    if roll < 0.10:
        return 0.0
    if roll < 0.11:
        return -base
    return base


def make_args(rng, wild):
    """A CollectiveArgs (usually) built the way the projector builds it."""
    from infera.projection.core.projection.module_profilers.collective_args import (
        CollectiveArgs,
        get_default_args,
    )

    gpn = rng.choice([1, 2, 4, 8, 8, 8, 16, 3, 6, rng.randint(1, 64)])
    nodes = rng.choice([1, 1, 2, 2, 4, 8, 16, 3, 26, rng.randint(1, 128)])
    tp = rng.choice([1, 1, 2, 4, 8, 16, 3, rng.randint(1, 64)])
    pp = rng.choice([1, 1, 1, 2, 4, rng.randint(1, 8)])
    ep = rng.choice([1, 1, 2, 4, 8, 16, rng.randint(1, 64)])
    cp = rng.choice([1, 1, 1, 2, 4])
    hw = {}
    for name in _FLOAT_FIELDS:
        if rng.random() < 0.35:
            hw[name] = _float_value(rng, name)
    if rng.random() < 0.5:
        hw["node_topology"] = rng.choice(["mesh", "mesh", "switch", "ring"])
    if rng.random() < 0.3:
        hw["switch_topology"] = rng.choice([True, False, False, "false", 0, 1])
    if rng.random() < 0.4:
        hw["nics_per_node"] = rng.choice([None, 0, 1, 2, 4, 8, 16, gpn])
    if rng.random() < 0.2:
        hw["ar_warmup_chunk_bytes"] = rng.choice([0, 1, 1 << 20, 32 << 20, "1e6", 1 << 30])
    if rng.random() < 0.2:
        hw["nic_warmup_bytes"] = rng.choice([0, 1, 1 << 20, 32 << 20, 1 << 30])

    if rng.random() < 0.9:
        args = get_default_args(
            num_nodes=nodes, gpus_per_node=gpn, tp=tp, pp=pp, ep=ep, cp=cp, hardware_config=hw
        )
    else:
        # Hand-built, as some tests and callers do: no _raw_* attributes.
        args = CollectiveArgs(node_size=gpn, pod_size=gpn * nodes, num_nodes=nodes, hp=tp, ep=ep)
    if rng.random() < 0.15:
        # Decouple the pod from the node count so the cluster branches run.
        args.pod_size = rng.choice([gpn, gpn * 2, 64, rng.randint(1, 256)])

    if wild:
        roll = rng.random()
        if roll < 0.25:
            # Duck-typed args with some optional attributes absent.
            fields = dict(vars(args))
            for name in _OPTIONAL_FIELDS:
                if rng.random() < 0.3:
                    fields.pop(name, None)
            if rng.random() < 0.1:
                fields.pop(rng.choice(list(fields)), None)  # a required one too
            args = SimpleNamespace(**fields)
        elif roll < 0.6:
            name = rng.choice(list(vars(args)))
            value = getattr(args, name)
            poke = rng.choice(
                [
                    None,
                    True,
                    False,
                    0,
                    0.0,
                    -1,
                    float("inf"),
                    float("nan"),
                    "8",
                    np.float64(1.5),
                    np.int64(4),
                    np.float32(0.5),
                    2**60,
                    1e300,
                    1e-300,
                    -0.0,
                ]
            )
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                setattr(args, name, poke)
            else:
                setattr(args, name, rng.choice([None, "mesh", "switch", 1, 0, True, False, 2.5]))
    return args


def make_msg(rng, wild):
    roll = rng.random()
    if roll < 0.04:
        return 0
    if roll < 0.10:
        return rng.randint(1, 500)
    if roll < 0.70:
        return int(_log_uniform(rng, 1, 1e12))
    if roll < 0.80:
        return 1 << rng.randint(0, 40)
    if roll < 0.90:
        return float(int(_log_uniform(rng, 1, 1e12)))
    if roll < 0.97 or not wild:
        return _log_uniform(rng, 0.1, 1e12)
    return rng.choice(
        [
            -5,
            -1.5,
            0.0,
            -0.0,
            2**53,
            2**53 - 1,
            2**70,
            1e300,
            float("inf"),
            float("nan"),
            True,
            np.float64(4096.0),
            np.int64(4096),
            "4096",
            None,
        ]
    )


def make_gpus(rng, args, wild):
    node = getattr(args, "node_size", 8)
    node = node if isinstance(node, int) and not isinstance(node, bool) and node > 0 else 8
    roll = rng.random()
    if roll < 0.05:
        return 1
    if roll < 0.45:
        return rng.randint(2, max(2, node))
    if roll < 0.80:
        return node * rng.choice([2, 2, 3, 4, 8, 16, 26, 32])
    if roll < 0.97 or not wild:
        return rng.randint(2, 1024)
    # No huge counts here: a str attribute times a 2**40 GPU count is a
    # terabyte string in the *Python* model, which Linux will happily start
    # to hand out. 2**20 keeps the worst product at a megabyte.
    return rng.choice([0, -2, 8.0, True, np.int64(8), None, "8", 2**20])


def make_groups(rng, wild):
    roll = rng.random()
    if roll < 0.55:
        return rng.choice([["tp"], ["ep"], ("dp",), ("hp",)])
    if roll < 0.75:
        return rng.choice([("cp",), ["cp"], ["tp", "cp"]])
    if roll < 0.95 or not wild:
        return ["tp"]
    return rng.choice([None, "cp", "tp", 5, {"cp"}, {"cp": 1}])


def make_case(rng, wild):
    """``(function name, positional args, keyword args)``."""
    args = make_args(rng, wild)
    msg = make_msg(rng, wild)
    roll = rng.random()
    if roll < 0.08:
        return "sendrecv", (args, msg), {}
    gpus = make_gpus(rng, args, wild)
    if roll < 0.45:
        name = rng.choice(SELECTORS)
        style = rng.random()
        if style < 0.2:
            return name, (args, msg, gpus), {}
        if style < 0.6:
            return name, (args, msg, gpus), {"groups": make_groups(rng, wild)}
        return name, (args, msg, gpus, make_groups(rng, wild)), {}
    name = rng.choice(ALGORITHMS)
    protocol = rng.choice(PROTOCOLS)
    if wild and rng.random() < 0.03:
        protocol = rng.choice([None, "LL", "", 5, "ll256"])
    style = rng.random()
    if style < 0.4:
        return name, (args, msg, gpus), {"protocol": protocol}
    if style < 0.7:
        return name, (args, msg, gpus, make_groups(rng, wild), protocol), {}
    if style < 0.95 or not wild:
        return name, (args, msg, gpus), {"groups": make_groups(rng, wild), "protocol": protocol}
    return name, (args, msg, gpus), {}  # protocol=None: ValueError unless trivial


def describe(name, args, kwargs):
    head, rest = args[0], args[1:]
    return f"{name}(args={vars(head)!r}, *{rest!r}, **{kwargs!r})"


def run(cases, seed, wild_fraction=0.25, reference=None, native=None, stop_after=5):
    """Compare ``cases`` random calls. Returns a summary dict.

    ``summary["mismatches"]`` lists up to ``stop_after`` differing calls.
    """
    from infera.projection.core.projection.module_profilers import collective_model as cm

    native = native or cm
    reference = reference or load_reference()
    ext = cm.NATIVE
    rng = random.Random(seed)
    mismatches = []
    by_kind = {}
    ordinary = ordinary_native = 0
    for _ in range(cases):
        wild = rng.random() < wild_fraction
        name, args, kwargs = make_case(rng, wild)
        want = outcome(getattr(reference, name), *args, **kwargs)
        if ext is not None:
            ext.collective_reset_stats()
        got = outcome(getattr(native, name), *args, **kwargs)
        if ext is not None and not wild and want[0] != "raise":
            ordinary += 1
            answered, declined = ext.collective_stats()
            # Counted on the outermost call only: a declined selector re-enters
            # the wrappers of the algorithms it tries.
            ordinary_native += 1 if declined == 0 and answered >= 1 else 0
        by_kind[want[0]] = by_kind.get(want[0], 0) + 1
        if want != got:
            mismatches.append({"call": describe(name, args, kwargs), "python": want, "native": got})
            if len(mismatches) >= stop_after:
                break
    return {
        "cases": cases,
        "seed": seed,
        "mismatches": mismatches,
        "outcomes": by_kind,
        "ordinary": ordinary,
        "ordinary_native": ordinary_native,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wild-fraction", type=float, default=0.25)
    parser.add_argument("--memory-gb", type=int, default=8, help="address-space cap")
    opts = parser.parse_args(argv)

    # Belt and braces for long unattended runs: a malformed case must never
    # be able to take memory from the rest of the machine.
    import resource

    limit = opts.memory_gb * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    from infera.projection import native

    print(f"native: {native.status()}", flush=True)
    started = time.time()
    summary = run(opts.cases, opts.seed, opts.wild_fraction)
    took = time.time() - started
    print(
        f"cases={summary['cases']} seed={summary['seed']} outcomes={summary['outcomes']} "
        f"ordinary answered natively: {summary['ordinary_native']}/{summary['ordinary']} "
        f"({took:.1f}s)"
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
