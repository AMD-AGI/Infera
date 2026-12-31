# Modified for the Infera Knowledge release: selected excerpts and publication projection.
# Portions derived from SGLang (https://github.com/sgl-project/sglang),
# Copyright 2023-2024 SGLang Team; modified by the AKLR team.
# The derived portions are licensed under Apache-2.0.
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
###############################################################################
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################
# EXCERPT (verbatim functions) of aklr/benchmarks/models/glm52/model_bench.py @ 33689332
# (byte-identical in AMD-AGI/AKLR @ 9a296161). These are the PER-MODEL parts a port rewrites:
# op capture, cold-weight ring, layer kinds, op tree, roll-up. Omitted: setup/run,
# MTP spec worker, batch and fake-KV builders, memory and report sections.
# Not runnable alone (imports sibling sglang_bench).

import contextlib
from collections.abc import Callable
from typing import NamedTuple

import torch
from sglang_bench import GRAPH_REPS, _balanced_forward, _partitions, agreed

MLP_FLAGS = ("fuse_mlp_allreduce", "mlp_reduce_scatter")


class Recorded(NamedTuple):
    """One op's captured call site: arguments plus the ambient state it reads."""

    args: tuple
    kwargs: dict
    attn_inputs: object
    mlp_flags: dict[str, bool]


@contextlib.contextmanager
def record_inputs(ops: dict, into: dict):
    """Record each op's real inputs from one real forward."""
    from sglang.srt.runtime_context import get_forward

    handles = []
    for name, mod in ops.items():

        def hook(_m, args, kwargs, _n=name):
            if _n not in into:
                fwd = get_forward()
                into[_n] = Recorded(
                    args,
                    kwargs,
                    getattr(fwd, "attn_inputs", None),
                    {f: getattr(fwd, f) for f in MLP_FLAGS},
                )

        handles.append(mod.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        yield into
    finally:
        for h in handles:
            h.remove()


def make_call(mod, entry) -> Callable:
    """A callable that runs `mod` on its recorded inputs, ambient state included."""
    from sglang.srt.layers.communicator import ATTN_TP_CONTEXT, AttentionInputs
    from sglang.srt.runtime_context import get_forward

    src = entry.attn_inputs

    def call():
        if src is not None:
            ATTN_TP_CONTEXT.set_attn_inputs(
                AttentionInputs(src.hidden_states_local, src.forward_batch, src.qkv_latent_func)
            )
        with get_forward().scoped(**entry.mlp_flags):
            return mod(*entry.args, **entry.kwargs)

    return call


# MI355X's last-level cache.
MALL_BYTES = 256 << 20
# Twice the cache, so a slot is evicted before its next read.
ROTATION_BYTES = 2 * MALL_BYTES
MAX_ROTATION_SLOTS = 256


@contextlib.contextmanager
def rotated_calls(mod, entry):
    """Yield ``(fns, inner)`` reading a different copy of the weight each call."""
    call = make_call(mod, entry)
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2:
        yield [call], GRAPH_REPS
        return

    nbytes = w.numel() * w.element_size()
    slots = min(ROTATION_BYTES // max(nbytes, 1), MAX_ROTATION_SLOTS)
    if nbytes >= MALL_BYTES or slots < 2 or slots * nbytes <= MALL_BYTES:
        yield [call], GRAPH_REPS
        return

    try:
        ring = torch.empty((slots, *w.shape), dtype=w.dtype, device=w.device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        ring = None
    # Agreed across ranks: a rank that fell back alone would issue mismatched collectives and wedge the world.
    if not agreed(ring is not None):
        if ring is not None:
            del ring
            torch.cuda.empty_cache()
        yield [call], GRAPH_REPS
        return
    ring.copy_(w)

    def rotate_to(slot):
        def fn():
            mod.weight = slot
            return call()

        return fn

    params = [torch.nn.Parameter(ring[i], requires_grad=False) for i in range(slots)]
    try:
        # The assignment runs during capture, so each launch records its own slot's pointer.
        yield [rotate_to(p) for p in params], max(GRAPH_REPS, slots)
    finally:
        mod.weight = w
        del params, ring
        torch.cuda.empty_cache()


def balance_moe_routing(layers) -> None:
    """Make every MoE layer spread its tokens over experts, as a trained router does."""
    balance_modules(layers.layers)


def balance_modules(modules) -> None:
    """Install the balanced router on any module list, not just the target stack."""
    for layer in modules:
        experts = getattr(layer.mlp, "experts", None)
        if experts is not None:
            experts.forward = _balanced_forward(experts)


class Layers:
    """Which layers pay for what, so the roll-up multiplies by the right counts."""

    def __init__(self, model_runner):
        self.layers = model_runner.model.model.layers
        # Excludes the nextn draft layer, which sits past the end of the stack.
        self.n_all = model_runner.model_config.hf_config.num_hidden_layers

        # skip_topk layers reuse the previous result but still have an Indexer module, so `is not None` would overcount.
        self.kinds: dict[str, list[int]] = {}
        for i in range(self.n_all):
            layer = self.layers[i]
            kind = "moe" if hasattr(layer.mlp, "experts") else "dense"
            if not getattr(layer.self_attn, "skip_topk", True):
                kind += "+indexer"
            self.kinds.setdefault(kind, []).append(i)

    @property
    def counts(self) -> dict[str, int]:
        """How many layers of each kind."""
        return {k: len(v) for k, v in self.kinds.items()}

    def describe(self) -> str:
        kinds = ", ".join(f"{k} {len(v)}" for k, v in self.kinds.items())
        return f"{self.n_all} layers -- {kinds}"


TREE = [
    ("layer", 0),
    ("input_layernorm", 1),
    ("attn", 1),
    ("attn.fused_qkv_a_proj_with_mqa", 2),
    ("attn.q_b_proj", 2),
    # Only dense-MHA chunks reach this; the absorbed MLA path never calls the module.
    ("attn.kv_b_proj", 2),
    ("attn.o_proj", 2),
    ("attn.indexer", 2),
    ("attn.<rest>", 2),
    ("post_attention_layernorm", 1),
    ("mlp", 1),
    ("mlp.gate", 2),
    ("mlp.topk", 2),
    ("mlp.experts", 2),
    ("mlp.shared_experts", 2),
    ("mlp.gate_up_proj", 2),
    ("mlp.down_proj", 2),
    ("mlp.<rest>", 2),
    ("layer.<rest>", 1),
]

# parent -> children subtracted from it to get its `<rest>` row.
RESIDUALS = {
    parent: [
        n for n, d in TREE if d == 2 and n.startswith(f"{parent}.") and not n.endswith("<rest>")
    ]
    for parent in ("attn", "mlp")
}
RESIDUALS["layer"] = ["input_layernorm", "attn", "post_attention_layernorm", "mlp"]

# Rows that partition a layer without overlap; their sum is the roll-up exactly.
LEAVES = [n for n, d in TREE if d == 2] + [n for n, d in TREE if d == 1 and n not in RESIDUALS]

# TREE names are attribute paths, except `attn`, which is `self_attn`.
_ATTR = {"attn": "self_attn"}


def layer_ops(layer) -> dict[str, torch.nn.Module]:
    """The hookable modules of one decoder layer, keyed by TREE name."""
    owners = {"": layer, "attn": layer.self_attn, "mlp": layer.mlp}
    ops = {"layer": layer}
    for name, _ in TREE:
        if name in ops or name.endswith("<rest>"):
            continue
        parent, _, attr = name.rpartition(".")
        mod = getattr(owners[parent], _ATTR.get(name, attr), None)
        if mod is not None:
            ops[name] = mod
    return ops


GLOBAL_OPS = ("embed_tokens", "norm", "logits")


def collect_ops(layers: "Layers", model) -> dict:
    """Everything to time: `kind|op` per layer kind, plus the global ops."""
    ops = {}
    for kind, ids in layers.kinds.items():
        for name, mod in layer_ops(layers.layers[ids[0]]).items():
            ops[f"{kind}|{name}"] = mod
    ops["embed_tokens"] = model.model.embed_tokens
    ops["norm"] = model.model.norm
    # LogitsProcessor, not lm_head: it matmuls the head's weight directly, so lm_head hooks never fire.
    ops["logits"] = model.logits_processor
    return ops


def add_residuals(times: dict, counts: dict) -> None:
    """Give every parent a `<rest>` row: itself minus its measurable children."""
    for kind in counts:
        for parent, kids in RESIDUALS.items():
            if f"{kind}|{parent}" in times:
                got = sum(times[f"{kind}|{k}"] for k in kids if f"{kind}|{k}" in times)
                times[f"{kind}|{parent}.<rest>"] = times[f"{kind}|{parent}"] - got


def leaf_totals(times: dict, counts: dict) -> dict:
    """ms per forward for the rows that partition a layer without overlapping."""
    totals = {}
    for name in LEAVES:
        ms = sum(
            times[f"{k}|{name}"] * n
            for k, n in counts.items()
            if f"{k}|{name}" in times and _partitions(times, k, name)
        )
        if ms:
            totals[name] = ms
    totals.update({n: times[n] for n in GLOBAL_OPS if n in times})
    return totals
