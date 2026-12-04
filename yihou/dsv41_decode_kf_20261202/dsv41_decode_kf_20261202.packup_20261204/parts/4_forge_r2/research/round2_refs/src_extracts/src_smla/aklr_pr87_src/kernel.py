"""DeepSeek-V4 sparse MLA decode with the inverse RoPE in its epilogue, one Gluon launch
on gfx950.

Each program takes one query row and a block of 16, 32 or 64 heads, walks the SWA
pool's slots and then the top-k pool's (fp8 NoPE values dequantized with their UE8M0
exponents, bf16 RoPE values, -1 slots skipped) with one online softmax, folds the sink
into the normalisation, rounds the output to bf16, inverse-rotates its last 64 lanes
with the position's (cos, sin) pairs and stores it. aiter's gfx950 pa_decode_sparse
without split-K, followed by sglang's flat-row inverse RoPE, computes the same bits in
two launches.

The launch configuration (heads per program, prefetch depth, XCD remapping, buffer or
64-bit gathers per pool) follows aiter's pa_decode_sparse driver for a single split
(aiter/ops/triton/attention/pa_decode_sparse.py, MIT, Copyright (C) 2024-2026,
Advanced Micro Devices, Inc.).
"""

import functools

import torch

from .sparse_mla import sparse_mla_inv_rope_kernel

_BLOCK_K = 64
_NOPE_DIM, _ROPE_DIM = 448, 64
_PREFILL_MIN_ROWS = 2048
_MAX_BUFFER_BYTES = 2**31 - 1
_NUM_XCDS = 8


@functools.cache
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _addressable_bytes(t):
    span = 1
    for size, stride in zip(t.shape, t.stride()):
        if size > 1:
            span += (size - 1) * stride
    return span * t.element_size()


def _last_round_fills(programs, num_sms):
    """The grid's last round of programs is full or more than half full."""
    left = programs % num_sms
    return left == 0 or 2 * left > num_sms


def _block_m(num_heads, num_queries, row_tiles, has_extra, num_sms):
    """Heads per program at 32 or 64 heads: 64 for top-k launches from one full round of
    rows (up to four rounds, the last more than half full); else 32 past one tile per
    program when the 32-head grid ends on a well-filled round; else 16."""
    if num_heads not in (32, 64):
        return 16
    rows_fill = num_queries >= num_sms and (
        _last_round_fills(num_queries, num_sms) or num_queries > 4 * num_sms
    )
    if num_heads == 64 and has_extra and rows_fill:
        return 64
    if row_tiles > 1:
        programs = num_queries * (num_heads // 32)
        suits = _last_round_fills(programs, num_sms) if programs <= 4 * num_sms else row_tiles >= 4
        if suits:
            return 32
    return 16


def run(
    *,
    q,
    kv_cache,
    causal,
    kv_cache_format,
    return_lse,
    kv_cache_layout,
    sparse_indices,
    sparse_lens,
    extra_kv_cache,
    extra_sparse_indices,
    extra_sparse_lens,
    block_table,
    cache_seqlens,
    cu_seqlens_k,
    head_dim_v,
    sm_scale,
    sinks,
    kv_scale,
    rope_freqs,
    positions,
    output,
    lse,
):
    # The schemas pin a sparse DeepSeek-V4 decode with the inverse RoPE: one query per row,
    # no lengths (folded into the indices), no block table, sinks, and no lse (empty). The
    # page pitch is read from the strides: padded or packed pools alike.
    del causal, kv_cache_format, return_lse, kv_cache_layout, lse
    del sparse_lens, extra_sparse_lens, block_table, cache_seqlens, cu_seqlens_k, head_dim_v
    batch, _, num_heads, head_dim = q.shape
    num_queries = batch
    q = q.view(batch, num_heads, head_dim)
    output = output.view(batch, num_heads, head_dim)
    sparse_indices = sparse_indices.view(batch, -1)
    cache = kv_cache.view(torch.uint8).squeeze(2)
    main_width = sparse_indices.shape[-1]
    has_extra = extra_kv_cache is not None
    if has_extra:
        extra_cache = extra_kv_cache.view(torch.uint8).squeeze(2)
        extra_indices = extra_sparse_indices.view(batch, -1)
        extra_width = extra_indices.shape[-1]
    else:
        # unread placeholders
        extra_cache, extra_indices, extra_width = cache, sparse_indices, 0
    num_sms = _num_sms(q.device.index)

    s0, s1 = cache.stride(0), extra_cache.stride(0)
    cs0_align = next((a for a in (16, 8, 4, 2) if s0 % a == 0 and s1 % a == 0), 1)
    main_buffer = _addressable_bytes(cache) < _MAX_BUFFER_BYTES
    extra_buffer = _addressable_bytes(extra_cache) < _MAX_BUFFER_BYTES
    idx_buffer = (
        _addressable_bytes(sparse_indices) < _MAX_BUFFER_BYTES
        and _addressable_bytes(extra_indices) < _MAX_BUFFER_BYTES
    )
    prefill = num_queries >= _PREFILL_MIN_ROWS
    row_tiles = max(main_width, extra_width) / _BLOCK_K
    block_m = _block_m(num_heads, num_queries, row_tiles, has_extra, num_sms)
    num_warps = 8 if block_m > 16 else 4
    heads_blocks = (num_heads + block_m - 1) // block_m
    # 16 rows per dequant piece, at least 4 per warp for the 16-lane row gather
    nope_chunk = max(_BLOCK_K // (8 if prefill else 4), 4 * num_warps)
    waves_per_eu = 1 if main_buffer and extra_buffer and num_queries * heads_blocks <= num_sms else 2
    # one XCD (and L2) for the head blocks of a row, which read the same KV rows
    xcd_remap = _NUM_XCDS if heads_blocks > 1 and (has_extra or not prefill) else 0

    sparse_mla_inv_rope_kernel[(num_queries, heads_blocks)](
        q,
        cache,
        cache.view(torch.bfloat16),
        sparse_indices,
        extra_cache,
        extra_cache.view(torch.bfloat16),
        extra_indices,
        sinks,
        output,
        positions,
        rope_freqs,
        sm_scale * kv_scale,
        q.stride(0),
        q.stride(1),
        output.stride(0),
        output.stride(1),
        rope_freqs.stride(0),
        s0,
        s1,
        main_width,
        extra_width,
        num_heads,
        HAS_EXTRA=has_extra,
        MAIN_BLOCK_SIZE=cache.shape[1],
        EXTRA_BLOCK_SIZE=extra_cache.shape[1],
        CS0_ALIGN=cs0_align,
        NOPE_DIM=_NOPE_DIM,
        ROPE_DIM=_ROPE_DIM,
        HEAD_SIZE=head_dim,
        BLOCK_M=block_m,
        BLOCK_K=_BLOCK_K,
        HEAD_ALIGNED=num_heads % block_m == 0,
        NOPE_CHUNK=nope_chunk,
        MAIN_USE_BUFFER_LOAD=main_buffer,
        EXTRA_USE_BUFFER_LOAD=extra_buffer,
        IDX_BUFFER_LOAD=idx_buffer,
        SLOT_U32=prefill and max(s0, s1) < (1 << 24),
        XCD_REMAP=xcd_remap,
        # gather a tile ahead only for 32-head programs below prefill size
        DSV4_PREFETCH=block_m == 32 and not prefill,
        V_SCALE=kv_scale,
        num_warps=num_warps,
        waves_per_eu=waves_per_eu,
    )
