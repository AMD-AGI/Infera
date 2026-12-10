# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route: DeepSeek-V4.1's sparse decode as one launch where that is faster.

sglang's aiter_sparse_decode_fwd runs aiter's gluon pa_decode_sparse with skip_reduce and then, for split-K, its
own reduce with the inverse RoPE folded in, or, with one split, a standalone inverse-RoPE launch. aiter's driver
applies the inverse RoPE in its own epilogue. Measured on MI355X at DSv4.1's decode shapes (work_r7/attn):

  - at most two key tiles (the SWA layers and the SWA + c128 layers at 8k): one split with aiter's epilogue,
    bitwise sglang's result, 1.2-1.3x;
  - the SWA + c4 top-k layers and the DSpark draft: the split count that measured fastest at the row count, or
    sglang's own path where that was fastest (bf16-rounding-level differences from sglang's fp32 partials).

With 64 heads (DP attention) and a compressed list (the SWA + ratio-4 top-k layers), the call is first offered
to dsv4_sparse_decode@1.0, whose kernel serves the decode row counts its schemas list (a per-row-count split,
heads-per-program and combine plan); a call it does not serve continues as above.

AKLR_DSV4_SPARSE_DECODE=0 turns it off; =bitwise keeps only the bitwise case."""

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers import switch

ENV_SPARSE_DECODE = "AKLR_DSV4_SPARSE_DECODE"
# the model's inverse-RoPE frequencies, a buffer that outlives every step, by the address it keeps
_COS_SIN: dict[int, object] = {}
_BLOCK_K = 64


def _splits_topk(heads: int, n: int) -> int | None:
    """Split count for the layers with 512 extra keys (SWA + ratio-4 top-k, and SWA + ratio-128, whose list
    is as wide and mostly -1), None for sglang's own path. Past 256 rows sglang's own split count changes
    and its path slows by a third: one launch stays ahead to 384 rows, the widest verify batch measured."""
    if heads == 32:
        if 13 <= n <= 64:
            return 4
        if 65 <= n <= 128:
            return 2
        if 129 <= n <= 384:
            return 1
    elif heads == 16:
        if 80 <= n <= 128:
            return 4
        if 129 <= n <= 384:
            return 2
    return None


def _cos_sin(freqs_real):
    import torch

    key = freqs_real.data_ptr()
    table = _COS_SIN.get(key)
    if table is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        f = freqs_real.view(freqs_real.shape[0], -1, 2).float()
        table = _COS_SIN[key] = torch.cat([f[..., 0], f[..., 1]], dim=-1).contiguous()
    return table


def _sparse_decode_op(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache, extra_indices, inv_rope):
    """The call as one dsv4_sparse_decode@1.0 call, [n, heads, 512]; a FallbackReason where the op does not
    take it (the op's dispatch then names Points it has no schema for)."""
    import torch

    from aklr.plugins.sglang.layers.sparse_mla.api import dsv4_sparse_decode

    b, s, heads, d = q.shape
    n = b * s
    _probe(q, k_cache, indices, extra_k_cache, extra_indices, inv_rope)
    if (
        q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or extra_k_cache.dim() != 4
        or extra_k_cache.shape[2] != 1
        or extra_k_cache.shape[-1] != 584
        or k_cache.dtype != torch.uint8
        or extra_k_cache.dtype != torch.uint8
        or not indices.is_contiguous()
        or not extra_indices.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rope = {}
    if inv_rope is not None:
        rope = {"freqs": inv_rope[0], "positions": inv_rope[1].reshape(-1)[:n]}
    return dsv4_sparse_decode(
        q=q.view(n, heads, d),
        kv_cache=k_cache,
        indices=indices.view(n, -1),
        extra_kv_cache=extra_k_cache,
        extra_indices=extra_indices.view(n, -1),
        attn_sink=attn_sink,
        sm_scale=softmax_scale,
        **rope,
        kv_cache_layout="padded_pages",
    )


@sglang_route("sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd", versions=("0.5.23",))
def _aiter_sparse_decode_fwd(
    q,
    k_cache,
    indices,
    attn_sink,
    softmax_scale,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    inv_rope=None,
    topk_length=None,
    extra_topk_length=None,
    **_,
):
    import torch
    from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
    from sglang.srt.layers.attention import hip_flash_mla as hfm

    mode = switch(ENV_SPARSE_DECODE, "0", "1", "bitwise")
    _probe_entry(mode, q, k_cache, extra_k_cache, extra_indices_in_kvcache, inv_rope, hfm)
    if mode == "0" or k_cache.dim() != 4 or k_cache.shape[2] != 1 or k_cache.shape[-1] != 584:
        return FallbackReason.OUT_OF_CONTRACT
    b, s, heads, d = q.shape
    n = b * s
    if n >= hfm._AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS or hfm.hip_attn_kv_splits() > 0:
        return FallbackReason.OUT_OF_CONTRACT
    if mode == "1" and extra_k_cache is not None:
        out = _sparse_decode_op(
            q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache, extra_indices_in_kvcache, inv_rope
        )
        if not isinstance(out, FallbackReason):
            return out.view(b, s, heads, d), None
    if q.dtype != torch.bfloat16 or indices.dtype != torch.int32 or not indices.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    main_keys = indices.shape[-1]
    extra_keys = extra_indices_in_kvcache.shape[-1] if extra_k_cache is not None else 0
    tiles = max(-(-main_keys // _BLOCK_K), -(-extra_keys // _BLOCK_K))
    if inv_rope is not None and tiles <= 2:
        splits = 1
    elif mode == "bitwise":
        return FallbackReason.OUT_OF_CONTRACT
    elif inv_rope is not None and extra_keys == 512:
        splits = _splits_topk(heads, n)
    elif inv_rope is None and extra_k_cache is None and heads == 64 and 17 <= n <= 64:
        splits = 1
    else:
        splits = None
    if splits is None:
        return FallbackReason.NO_WORKLOAD
    kwargs = {}
    if extra_k_cache is not None:
        if (
            extra_k_cache.dim() != 4
            or extra_k_cache.shape[2] != 1
            or extra_indices_in_kvcache.dtype != torch.int32
        ):
            return FallbackReason.OUT_OF_CONTRACT
        kwargs.update(
            extra_cache=extra_k_cache.view(torch.uint8).squeeze(2),
            extra_indices=extra_indices_in_kvcache.reshape(-1),
            extra_indptr=hfm._uniform_indptr(n, extra_keys, str(q.device)),
        )
    if inv_rope is not None:
        table = _cos_sin(inv_rope[0])
        if table is None:
            return FallbackReason.NOT_WARMED
        kwargs.update(inv_rope_positions=inv_rope[1].reshape(-1)[:n], inv_rope_cos_sin_cache=table)
    out = pa_decode_sparse(
        q.reshape(n, heads, d),
        k_cache.view(torch.uint8).squeeze(2),
        indices.reshape(-1),
        hfm._uniform_indptr(n, main_keys, str(q.device)),
        attn_sink,
        softmax_scale,
        kv_splits=splits,
        **kwargs,
    )
    return out.view(b, s, heads, d), None


# ---- kit-local DEBUG PROBE (yihou AKLR node kit, 2026-12-05). NOT for the PR. Mounted read-only over this file on the
# D engine only (PROBE_SMLA=1): logs, once per process and per distinct (failing-guard set, heads), which of
# _sparse_decode_op's guards reject the call and the tensors' shape/dtype/stride/contiguity. Behaviour is unchanged.
_PROBE_SEEN: set = set()


def _probe(q, k_cache, indices, extra_k_cache, extra_indices, inv_rope):
    import logging
    import os

    import torch

    def desc(t):
        if t is None:
            return "None"
        return f"{tuple(t.shape)}/{t.dtype}/stride{tuple(t.stride())}/contig={t.is_contiguous()}"

    fails = []
    if q.dtype != torch.bfloat16:
        fails.append("q.dtype")
    if not q.is_contiguous():
        fails.append("q.contiguous")
    if extra_k_cache is None:
        fails.append("extra_k_cache=None")
    else:
        if extra_k_cache.dim() != 4:
            fails.append("extra.dim")
        elif extra_k_cache.shape[2] != 1:
            fails.append("extra.shape[2]")
        if extra_k_cache.shape[-1] != 584:
            fails.append("extra.shape[-1]")
        if extra_k_cache.dtype != torch.uint8:
            fails.append("extra.dtype")
    if k_cache.dtype != torch.uint8:
        fails.append("k_cache.dtype")
    if not indices.is_contiguous():
        fails.append("indices.contiguous")
    if extra_indices is not None and not extra_indices.is_contiguous():
        fails.append("extra_indices.contiguous")
    key = (tuple(fails), q.shape[2])
    if key in _PROBE_SEEN:
        return
    _PROBE_SEEN.add(key)
    logging.getLogger("aklr.probe").warning(
        "[aklr probe smla] pid=%d fails=%s n=%d heads=%d q=%s k_cache=%s indices=%s extra_k_cache=%s "
        "extra_indices=%s inv_rope=%s",
        os.getpid(), ",".join(fails) or "none", q.shape[0] * q.shape[1], q.shape[2], desc(q), desc(k_cache),
        desc(indices), desc(extra_k_cache), desc(extra_indices), "yes" if inv_rope is not None else "no",
    )


def _probe_entry(mode, q, k_cache, extra_k_cache, extra_indices, inv_rope, hfm):
    """Route entry: once per process and distinct decision inputs (heads, cache widths, extra list width, n bucket)."""
    import logging
    import os

    b, s, heads, _ = q.shape
    n = b * s
    key = ("entry", mode, heads, k_cache.dim(), k_cache.shape[-1], None if extra_k_cache is None else
           (extra_k_cache.dim(), extra_k_cache.shape[-1], extra_indices.shape[-1] if extra_indices is not None else -1),
           inv_rope is not None, n >= hfm._AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS, hfm.hip_attn_kv_splits())
    if key in _PROBE_SEEN:
        return
    _PROBE_SEEN.add(key)
    logging.getLogger("aklr.probe").warning(
        "[aklr probe smla entry] pid=%d mode=%s n=%d heads=%d k_cache=%s/%s extra=%s inv_rope=%s n>=single_split_min=%s "
        "kv_splits=%s", os.getpid(), mode, n, heads, tuple(k_cache.shape), k_cache.dtype,
        None if extra_k_cache is None else f"{tuple(extra_k_cache.shape)}/{extra_k_cache.dtype} idx{tuple(extra_indices.shape)}",
        inv_rope is not None, key[7], key[8],
    )
