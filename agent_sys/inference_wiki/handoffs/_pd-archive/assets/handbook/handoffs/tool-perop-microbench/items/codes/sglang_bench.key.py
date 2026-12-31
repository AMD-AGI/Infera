# Modified for the Infera Knowledge release: selected excerpts and publication projection.
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################
# EXCERPT (verbatim functions) of aklr/benchmarks/models/sglang_bench.py @ 33689332
# (byte-identical in AMD-AGI/AKLR @ 9a296161). Omitted: publish_once, moe_parallel, versions, table,
# trace_step and other report helpers. Not runnable alone.

"""Shared bench plumbing: sglang forward setup, batch prep, graph/eager timing, MoE layouts, versions and tables."""

import contextlib
import time
from collections.abc import Callable

import torch

# Repeating an op inside one graph amortises the ~10us host launch that would otherwise inflate small kernels.
GRAPH_REPS = 20

# Cap on tokens one graph pushes through; each repeat allocates its own activations in the graph pool.
GRAPH_TOKEN_BUDGET = 16384

# Any constant; it only has to be the same every run.
MOE_ROUTING_SEED = 1234


def require_aiter() -> None:
    """Fail loudly if aiter resolved to an empty namespace package."""
    import aiter

    if getattr(aiter, "__file__", None) is None:
        raise RuntimeError(
            "aiter is an empty namespace package -- PYTHONPATH is missing its "
            "directory (/aiter or /sgl-workspace/aiter, depending on the image)."
        )


def assert_lockstep(saved: dict) -> None:
    """Raise if the ranks recorded different op lists."""
    from sglang.srt.distributed import get_world_group

    names = list(saved)
    seen = get_world_group().all_gather_object(names)
    for rank, other in enumerate(seen):
        if other == names:
            continue
        at = next(
            (i for i, (a, b) in enumerate(zip(names, other)) if a != b),
            min(len(names), len(other)),
        )
        raise RuntimeError(
            f"world rank {rank} and this rank recorded different op lists ({len(other)}"
            f" vs {len(names)} ops), first difference at {at}: {other[at : at + 1]}"
            f" vs {names[at : at + 1]}; timing them would hang"
        )


def agreed(ok: bool) -> bool:
    """``ok`` on every rank, or False on all of them."""
    from sglang.srt.distributed import get_world_group

    try:
        group = get_world_group()
    except Exception:  # noqa: BLE001 -- single-rank runs have no world
        return ok
    return all(group.all_gather_object(bool(ok)))


@contextlib.contextmanager
def forward_ctx(model_runner):
    """Publish the ForwardContext that layers read via get_forward_context()."""
    from sglang.srt.model_executor.forward_context import (
        ForwardContext,
        forward_context,
    )

    with forward_context(ForwardContext(attn_backend=model_runner.attn_backend)):
        yield


def forward_batch_of(schedule_batch, model_runner):
    """Rebuild the ForwardBatch that extend()/decode() throw away."""
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    return ForwardBatch.init_new(
        schedule_batch, model_runner, return_hidden_states_before_norm=False
    )


def prepare_decode(batch, model_runner, input_ids=None) -> None:
    """Advance the batch to its next decode step, on ``input_ids`` or random tokens."""
    from sglang.benchmark.one_batch import _maybe_prepare_mlp_sync_batch

    if input_ids is None:
        vocab = model_runner.model_config.vocab_size
        input_ids = torch.randint(0, vocab, (len(batch.reqs),), device=batch.device)
    batch.input_ids = input_ids
    batch.prepare_for_decode()
    _maybe_prepare_mlp_sync_batch(batch, model_runner)


def graph_reps_for(extend_tokens: int) -> int:
    """How many times one op repeats inside a captured graph, by chunk size."""
    return max(1, min(GRAPH_REPS, GRAPH_TOKEN_BUDGET // max(extend_tokens, 1)))


def bench(fns, reps: int, inner: int = GRAPH_REPS, rounds: int = 1) -> float:
    """GPU-busy ms per call of `fns`, the fastest of `rounds` timing passes."""
    if not isinstance(fns, (list, tuple)):
        fns = [fns]

    def body():
        for i in range(inner):
            fns[i % len(fns)]()

    g = _capture(body)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()

    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / reps * 1000.0 / inner)

    # Hand the graph's private pool back before the next op captures its own.
    del g
    torch.cuda.empty_cache()
    return best


def bench_eager(fn: Callable, reps: int, rounds: int = 1) -> float:
    """ms per call with the launches left in, the way an eager forward pays them."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / reps * 1000.0)
    return best


def _capture(fn: Callable) -> torch.cuda.CUDAGraph:
    """Record fn into a CUDA graph."""
    from sglang.srt.distributed.parallel_state import graph_capture

    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    with graph_capture() as ctx:
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=getattr(ctx, "stream", None)):
            fn()
    torch.cuda.synchronize()
    return g


def _balanced_forward(experts) -> Callable:
    real, cache = experts.forward, {}

    def forward(*args, **kwargs):
        key = "topk_output"
        out = kwargs[key] if key in kwargs else args[1]
        ids = out.topk_ids
        if cache.get("shape") != ids.shape:
            n_shared = getattr(experts, "num_fused_shared_experts", 0)
            n_pick = ids.shape[1] - n_shared
            # Seeded: the draw sets how many distinct experts are read, which moves the byte count.
            gen = torch.Generator(device=ids.device)
            gen.manual_seed(MOE_ROUTING_SEED)
            pick = torch.rand(
                ids.shape[0],
                experts.num_experts - n_shared,
                device=ids.device,
                generator=gen,
            ).argsort(1)
            new = ids.clone()
            new[:, :n_pick] = pick[:, :n_pick].to(ids.dtype)
            cache["shape"], cache["ids"] = ids.shape, new
        out = out._replace(topk_ids=cache["ids"])
        if key in kwargs:
            return real(*args, **{**kwargs, key: out})
        return real(args[0], out, *args[2:], **kwargs)

    return forward


def _partitions(times: dict, kind: str, name: str) -> bool:
    """Whether ``kind|name`` can be summed without double-counting."""
    parent = name.rpartition(".")[0]
    return not parent or f"{kind}|{parent}" in times
