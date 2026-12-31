# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# maintainer vendor note (dsv41 SGLang PD P4, 2026-11-30): host driver of gfx950's per-tensor fp8 sparse MLA kernel
# (_sparse_mla_fp8), copied verbatim from amd-aiter 0.1.29 as installed in the vLLM image
# infera-vllm-dsv41:0007cd8087f1-nightly-9c1d45c2:
#   aiter/ops/triton/attention/sparse_mla.py (md5 2aef733241547338fe073d83e6ae2e5a): _check_out, _mla_num_splits,
#     _fp8_paged_map, _fp8_plan, _sparse_mla_fwd_gfx950_fp8
#   aiter/ops/triton/attention/pa_decode_sparse.py: _launch_splits, _check_epilogue
# Imports re-pointed at the vendored gluon kernels; sparse_mla_fp8_fwd() at the bottom is new (maintainer): the
# fp8_scalar + fp8-dots + no-invalid branch of aiter 0.1.29's sparse_mla_fwd, without its generic fallback.
# The SGLang image's aiter (0.1.26.dev144+g285579b62) does not have _sparse_mla_fp8.
# maintainer P5 (2026-11-30): sparse_mla_fp8_fwd() also forwards out_mxfp8 (vendored code unchanged).
# maintainer P6 (2026-11-30): span_alloc=True lets two caches in DIFFERENT allocations (SGLang's per-layer SWA and
# compressed pool buffers) be read as one list in one loop, like vLLM's one-allocation SWA + compressed cache:
# a uint8 view spanning both (from the lower base) is made over the raw device range (__cuda_array_interface__,
# no copy, no access by torch; the kernel only reads rows the index lists name). Falls back to the two-loop
# kernel when the bases are not whole rows apart or the span exceeds int32 rows.
# maintainer P7 (2026-11-30): sparse_mla_fp8_fwd() also takes e4m3 q + per-tensor q_scale (DSpark draft q on uniform pools).

import math

import torch
import triton

from aiter.ops.triton.utils.common_utils import max_addressable_bytes
from aiter.ops.triton.utils.device_info import get_num_sms, get_num_xcds

from .sparse_mla_fp8_gluon import _sparse_mla_fp8
from .sparse_mla_gluon import _sparse_mla_reduce as _sparse_mla_reduce_gfx950


def _check_out(out, q, kv_lora_rank):
    """Caller-supplied output buffer, or a fresh one. A buffer wider than
    kv_lora_rank is accepted and written in its leading columns."""
    C, H = q.shape[0], q.shape[1]
    if out is None:
        return torch.empty((C, H, kv_lora_rank), dtype=torch.bfloat16, device=q.device)
    assert (
        out.shape[0] == C and out.shape[1] == H
    ), f"out shape {tuple(out.shape)} != [{C}, {H}, >= {kv_lora_rank}]"
    assert out.shape[2] >= kv_lora_rank and out.stride(2) == 1
    assert out.dtype == torch.bfloat16 and out.device == q.device
    return out


def _mla_num_splits(
    num_queries: int, heads_blocks: int, avg_topk: float, block_k: int = 64
) -> int:
    """Split-K count for the sparse-MLA decode.

    Below one workgroup per CU, split to fill the machine but never past 8.
    """
    num_sms = get_num_sms()
    base_wg = max(1, num_queries * heads_blocks)
    cta_cap = max(1, (2 * num_sms) // base_wg)
    tiles = max(1, math.ceil(avg_topk / block_k))
    if base_wg >= num_sms:
        return max(1, min(cta_cap, tiles // 16))
    return max(1, min(cta_cap, tiles, 8))


def _launch_splits(num_splits):
    """Split programs to launch: past 2, rounded up to a multiple of 4, so the
    reduce (unrolled over the launched count) compiles for few counts. The extra
    programs exit early with empty partials."""
    return num_splits if num_splits <= 2 else -(-num_splits // 4) * 4


def _check_epilogue(
    q, out, inv_rope_positions, inv_rope_cos_sin_cache, out_mxfp8, skip_reduce=False
):
    """The output epilogue's arguments, for both gfx950 gluon drivers (this one
    and sparse_mla's fp8 kernel)."""
    num_queries, num_heads, head_dim = q.shape
    inv_rope = inv_rope_positions is not None
    assert inv_rope == (
        inv_rope_cos_sin_cache is not None
    ), "inv_rope_positions and inv_rope_cos_sin_cache go together"
    assert not (
        skip_reduce and (inv_rope or out_mxfp8 is not None)
    ), "the output epilogue runs in the reduce, so skip_reduce cannot be set"
    if inv_rope:
        assert inv_rope_positions.shape == (num_queries,)
        assert inv_rope_positions.stride(0) == 1
        assert inv_rope_cos_sin_cache.dtype == torch.float32
        # [P, 64]: the kernel steps rows by stride(0)
        assert inv_rope_cos_sin_cache.ndim == 2
        assert inv_rope_cos_sin_cache.shape[1] == 64
        assert inv_rope_cos_sin_cache.stride(1) == 1
        assert inv_rope_positions.device == q.device
        assert inv_rope_cos_sin_cache.device == q.device
    if out_mxfp8 is not None:
        assert out is None, "out and out_mxfp8 are mutually exclusive"
        out_data, out_scale = out_mxfp8
        assert out_data.dtype == torch.float8_e4m3fn and out_scale.dtype == torch.uint8
        assert out_data.shape == (num_queries, num_heads * head_dim)
        assert out_scale.shape == (num_queries, num_heads * head_dim // 32)
        assert out_data.stride(-1) == 1 and out_scale.stride(-1) == 1
        assert out_data.device == q.device and out_scale.device == q.device


class _RawSpan:
    """maintainer P6: a [nbytes] uint8 device range for torch.as_tensor (no copy)."""

    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


_SPAN_CACHE = {}


def _span_view(main_u8, x_u8, row):
    """maintainer P6: uint8 tensor covering [min base, max end) of two caches, or None."""
    lo = min(main_u8.data_ptr(), x_u8.data_ptr())
    end = max(t.data_ptr() + max_addressable_bytes(t) for t in (main_u8, x_u8))
    if (main_u8.data_ptr() - lo) % row or (x_u8.data_ptr() - lo) % row or (end - lo) // row >= 2**31 - 1:
        return None
    key = (lo, end, main_u8.device)
    t = _SPAN_CACHE.get(key)
    if t is None:
        if len(_SPAN_CACHE) > 256:
            _SPAN_CACHE.clear()
        t = _SPAN_CACHE[key] = torch.as_tensor(_RawSpan(lo, end - lo), device=main_u8.device)
        assert t.data_ptr() == lo and t.dtype == torch.uint8
    return t


def _fp8_paged_map(cache, base_ptr, row):
    """(row offset, block stride in rows, log2 block size) of a [nb, block, row]
    fp8 cache read from base_ptr, slot s being row offset + (s // block) * stride
    + s % block. None if _sparse_mla_fp8 cannot address it: an offset or page
    pitch that is not whole rows, or a block size that is not a power of two."""
    off = cache.data_ptr() - base_ptr
    block = cache.shape[1]
    if off % row or cache.stride(0) % row or block & (block - 1):
        return None
    return off // row, cache.stride(0) // row, block.bit_length() - 1


def _fp8_plan(num_queries, num_heads, avg_topk, two_loops):
    """(heads per program, split count) for _sparse_mla_fp8."""
    num_cus = get_num_sms()
    # 64 heads once that alone fills the CUs. Not for the two-loop kernel at 64
    # heads: it spills there and 32 is faster.
    if (
        num_heads % 64 == 0
        and num_queries * (num_heads // 64) >= num_cus
        and not (two_loops and num_heads == 64)
    ):
        return 64, 1
    # Short rows: fewer heads per program beats splitting, whose partials cost
    # more than the extra gathers.
    if math.ceil(avg_topk / 64) < 16:
        for g in (32, 16, 8):
            if num_heads % g == 0 and num_queries * (num_heads // g) >= num_cus // 2:
                return g, 1
    g = min(32, num_heads)
    return g, _mla_num_splits(num_queries, num_heads // g, avg_topk)


def _sparse_mla_fwd_gfx950_fp8(
    q,
    q_scale,
    kv_buffer,
    cache,
    block_size,
    kv_scale,
    kv_indptr,
    kv_indices,
    softmax_scale,
    out,
    *,
    kv_splits,
    attn_sink,
    return_lse,
    extra_kv,
    extra_kv_scale,
    extra_indptr,
    extra_indices,
    inv_rope_positions,
    inv_rope_cos_sin_cache,
    out_mxfp8,
    span_alloc=False,
):
    """gfx950's kernel for a per-tensor fp8 cache with fp8 dots
    (_gluon_kernels/gfx950/attention/sparse_mla_fp8.py) and, when split, the
    generic merge. Returns (out, lse or None), or None if the kernel cannot
    address the caches. cache and block_size come from _cache_pointers.

    A flat pool is one list of row ids, a paged one maps slot ids to rows. With
    extra_kv (SWA cache as kv_buffer, the compressed top-k cache as
    extra_kv), both caches in one allocation under one scale are read as one list
    in one loop, from the lower of the two; otherwise in two loops, each from its
    own cache. Host metadata only (storage pointers, strides, scale identity):
    safe under graph capture."""
    C, H, row = q.shape
    if cache.numel() == 0 or (extra_kv is not None and extra_kv.numel() == 0):
        return None  # an empty key list still gathers row 0
    kv, x_kv, x_ks = cache, None, None
    main = extra = (None, None, 0)
    if extra_kv is not None:
        main_u8 = kv_buffer.view(torch.uint8)
        x_u8 = extra_kv.view(torch.uint8)
        one_alloc = (
            main_u8.untyped_storage().data_ptr() == x_u8.untyped_storage().data_ptr()
        )
        one_scale = extra_kv_scale.data_ptr() == kv_scale.data_ptr()
        # mapping tricks so both indices can read from the same kv pool, if it is shared
        span = None
        if span_alloc and one_scale and not one_alloc:
            span = _span_view(main_u8, x_u8, row)
        if span is not None:
            kv = span
            main = _fp8_paged_map(main_u8, kv.data_ptr(), row)
            extra = _fp8_paged_map(x_u8, kv.data_ptr(), row)
        elif one_alloc and one_scale:
            # one u8 view over both caches, from the lower one: the base of both
            lo = min(main_u8, x_u8, key=torch.Tensor.data_ptr)
            end = max(t.data_ptr() + max_addressable_bytes(t) for t in (main_u8, x_u8))
            kv = lo.new_empty(0).set_(
                lo.untyped_storage(),
                lo.data_ptr() - lo.untyped_storage().data_ptr(),
                (end - lo.data_ptr(),),
            )
            main = _fp8_paged_map(main_u8, kv.data_ptr(), row)
            extra = _fp8_paged_map(x_u8, kv.data_ptr(), row)
        else:
            kv, x_kv = main_u8, x_u8
            main = _fp8_paged_map(main_u8, main_u8.data_ptr(), row)
            extra = _fp8_paged_map(x_u8, x_u8.data_ptr(), row)
            if not one_scale:
                x_ks = extra_kv_scale
    elif block_size > 1:
        main = _fp8_paged_map(cache, cache.data_ptr(), row)
    elif cache.stride(0) != row or cache.stride(1) != 1:
        return None
    if main is None or extra is None:
        return None

    _check_epilogue(q, out, inv_rope_positions, inv_rope_cos_sin_cache, out_mxfp8)
    inv_rope = inv_rope_positions is not None
    mxfp8 = out_mxfp8 is not None
    # the output epilogue's arguments, shared with the merge
    epilogue = {
        "pos_ptr": inv_rope_positions,
        "cos_sin_ptr": inv_rope_cos_sin_cache,
        "cs_stride": inv_rope_cos_sin_cache.stride(0) if inv_rope else 0,
        "out_scale_ptr": out_mxfp8[1] if mxfp8 else None,
        "os_stride0": out_mxfp8[1].stride(0) if mxfp8 else 0,
    }
    if mxfp8:
        out = out_mxfp8[0].view(C, H, 512)
    else:
        out = _check_out(out, q, 512)
    lse = (
        torch.empty((C, H), dtype=torch.float32, device=q.device)
        if return_lse
        else None
    )

    avg_topk = kv_indices.numel() / max(1, C)
    if extra_kv is not None:
        avg_topk += extra_indices.numel() / max(1, C)
    block_h, num_splits = _fp8_plan(C, H, avg_topk, x_kv is not None)
    if kv_splits is not None:
        num_splits = max(1, int(kv_splits))
    split = num_splits > 1
    P = _launch_splits(num_splits)
    if split:
        part_m = torch.empty((C, P, H), dtype=torch.float32, device=q.device)
        part_l = torch.empty_like(part_m)
        part_acc = torch.empty((C, P, H, 512), dtype=torch.bfloat16, device=q.device)
    else:
        part_m = part_l = part_acc = None
    # A row's head blocks run back to back on one XCD (Program.initialize), so
    # the later blocks' gathers hit its L2.
    head_blocks = H // block_h
    xcds = get_num_xcds()
    if head_blocks > 1:
        grid = (triton.cdiv(C, xcds) * xcds * head_blocks, 1, P)
    else:
        grid = (C, 1, P)
    # buffer loads take signed 32-bit offsets; a cache past them gathers in 64 bit
    addr64 = any(
        max_addressable_bytes(t) >= 2**31 - 1 for t in (kv, x_kv) if t is not None
    )
    q_bf16 = q.dtype == torch.bfloat16
    rope = row - 512
    _sparse_mla_fp8[grid](
        q_ptr=q if q_bf16 else q.view(torch.uint8),
        kv_ptr=kv,
        out_ptr=None if split else out,
        indptr_ptr=kv_indptr,
        idx_ptr=kv_indices,
        sink_ptr=attn_sink,
        q_scale_ptr=None if q_bf16 else q_scale,
        ks_ptr=kv_scale,
        lse_ptr=None if split else lse,
        part_m_ptr=part_m,
        part_l_ptr=part_l,
        part_acc_ptr=part_acc,
        x_indptr_ptr=extra_indptr,
        x_idx_ptr=extra_indices,
        main_row0=main[0],
        main_stride=main[1],
        extra_row0=extra[0],
        extra_stride=extra[1],
        x_kv_ptr=x_kv,
        x_ks_ptr=x_ks,
        num_queries=C,
        num_heads=H,
        sm_scale=softmax_scale,
        num_splits=num_splits,
        q_stride0=q.stride(0),
        q_stride1=q.stride(1),
        out_stride0=out.stride(0),
        out_stride1=out.stride(1),
        BLOCK_H=block_h,
        ROPE_TAIL=rope,
        # how far (log2) a score may beat the running max before the max moves;
        # most tiles then skip the accumulator rescale. 0 is the exact max.
        LAZY_LOG2=8,
        ADDR64=addr64,
        MAIN_BLOCK_LOG2=main[2],
        EXTRA_BLOCK_LOG2=extra[2],
        HEAD_BLOCKS=head_blocks,
        NUM_XCDS=xcds,
        **epilogue,
        # the RoPE tile needs key waves: 64 heads take 8 waves there
        num_warps=8 if (rope and block_h == 64) else 4,
        waves_per_eu=2,
        # no AGPRs: Triton 3.9's LLVM infers it, 3.8's splits the budget in two
        llvm_fn_attrs="amdgpu-agpr-alloc=0",
        enable_fp_fusion=True,
    )
    if split:
        _sparse_mla_reduce_gfx950[(C, H)](
            part_m,
            part_l,
            part_acc,
            attn_sink,
            out,
            out.stride(0),
            out.stride(1),
            part_m.stride(0),
            part_m.stride(1),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            H,
            HAS_SINK=attn_sink is not None,
            HEAD_SIZE=512,
            BLOCK_M=1,
            NUM_SPLITS=P,
            HEAD_ALIGNED=True,
            ADAPTIVE_SPLITS=True,
            lse_ptr=lse,
            HAS_LSE=lse is not None,
            **epilogue,
            ROPE_DIM=64,
            INV_ROPE=inv_rope,
            OUT_MXFP8=mxfp8,
            # a 2-split tile spans two warps; more would hold duplicate lanes
            num_warps=min(4, P),
            enable_fp_fusion=True,
        )
    return out, lse


def _i32(x):
    return x.reshape(-1).to(torch.int32).contiguous()


def sparse_mla_fp8_fwd(
    q,
    kv,
    kv_indptr,
    kv_indices,
    softmax_scale,
    *,
    kv_scale,
    attn_sink=None,
    extra_kv=None,
    extra_indptr=None,
    extra_indices=None,
    extra_kv_scale=None,
    kv_splits=None,
    out=None,
    return_lse=False,
    inv_rope_positions=None,
    inv_rope_cos_sin_cache=None,
    out_mxfp8=None,
    span_alloc=False,
    q_scale=None,
):
    """maintainer (new): aiter 0.1.29 sparse_mla_fwd's gfx950 fp8 branch for a flat or paged per-tensor e4m3 cache of
    512-wide rows (kv_lora_rank 512, qk_rope_head_dim 0), fp8 dots, no -1 in the index lists. q is [C, H, 512]
    bf16 (quantized per head in the kernel) or e4m3 (not supported here). kv / extra_kv are [N, 1, 512] or
    [nb, block, 512] float8_e4m3fn. Returns (out [C, H, 512] bf16, lse or None), or None when the kernel cannot
    address the caches (the caller then falls back).
    maintainer P5 (2026-11-30): out_mxfp8=(e4m3 [C, H*512], uint8 E8M0 [C, H*16]) replaces out; with inv_rope_positions
    ([C] int) + inv_rope_cos_sin_cache (fp32 [P, 64] = cos 32 | sin 32) the store epilogue applies the inverse GPT-J
    RoPE to the last 64 lanes of every head and quantizes per 32 lanes (vLLM's prefill epilogue). Returns
    (out_mxfp8[0] viewed [C, H, 512], lse or None) then."""
    # maintainer P7 (2026-11-30): e4m3 q with a per-tensor fp32 q_scale [1] (vLLM's decode q; the kernel's fp8-q branch,
    # no per-head re-quantization) is accepted too; bf16 q is quantized per head in the kernel.
    assert q.ndim == 3 and q.shape[2] == 512, (q.dtype, q.shape)
    if q.dtype == torch.float8_e4m3fn:
        assert q_scale is not None and q_scale.dtype == torch.float32 and q_scale.numel() == 1
        q_scale = q_scale.reshape(1)
    else:
        assert q.dtype == torch.bfloat16, q.dtype
        q_scale = None
    C, H, row = q.shape
    if H not in (8, 16, 32, 64, 128):
        return None

    def _u8_cache(t):
        assert t.dtype == torch.float8_e4m3fn and t.ndim == 3 and t.shape[2] == 512
        assert t.stride(2) == 1 and t.stride(1) == t.shape[2]
        if t.stride(0) != t.shape[1] * t.shape[2]:
            return t.view(torch.uint8), t.shape[1]
        return t.view(torch.uint8).reshape(-1, 512), 1

    cache, block_size = _u8_cache(kv)
    kv_scale = kv_scale.reshape(1)
    if extra_kv is not None:
        _u8_cache(extra_kv)
        extra_indptr = _i32(extra_indptr)
        extra_indices = _i32(extra_indices)
        if extra_kv_scale is None:
            extra_kv_scale = kv_scale
        extra_kv_scale = extra_kv_scale.reshape(1)
    if attn_sink is not None:
        attn_sink = attn_sink.reshape(-1).to(torch.float32).contiguous()
    return _sparse_mla_fwd_gfx950_fp8(
        q,
        q_scale,
        kv,
        cache,
        block_size,
        kv_scale,
        _i32(kv_indptr),
        _i32(kv_indices),
        softmax_scale,
        out,
        kv_splits=kv_splits,
        attn_sink=attn_sink,
        return_lse=return_lse,
        extra_kv=extra_kv,
        extra_kv_scale=extra_kv_scale,
        extra_indptr=extra_indptr,
        extra_indices=extra_indices,
        inv_rope_positions=inv_rope_positions,
        inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
        out_mxfp8=out_mxfp8,
        span_alloc=span_alloc,
    )
