# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/ops/attention/gqa_verify_splitkv.py
# Historical source snapshot; exact original upstream commit was not recorded.
# Modified for the Infera Knowledge release; retained experiment and publication edits.
"""GQA-folded split-KV attention for target verify (8 query tokens, GQA 8, HD64, FP8 KV, page 16).

One program owns every query row of a request for one KV head (8 tokens x 8 heads = 64 rows), so each
KV tile is read once per (request, KV head). AITER's unified 3D path uses 16-row tiles here and reads the
same KV four times plus an empty tile, which dominates full-attention layers at long context.
Handles full layers (WINDOW == 0) and sliding layers (WINDOW > 0) with the causal and left-window masks
of AITER unified attention; BF16 Q, FP8 KV upcast to BF16, exp2 online softmax, FP32 partials.
"""

import torch
import triton
import triton.language as tl

QL = 8  # verify tokens per request
GQA = 8  # query heads per KV head
HD = 64


@triton.jit
def _verify_partials(
    Q,
    K,
    V,
    CU,
    SEQ,
    TABLE,
    PARTIAL,
    MAXIMUM,
    DENOM,
    K_SCALE,
    q_stride_0: tl.constexpr,
    q_stride_1: tl.constexpr,
    k_stride_0: tl.constexpr,
    k_stride_1: tl.constexpr,
    k_stride_2: tl.constexpr,
    k_stride_3: tl.constexpr,
    v_stride_0: tl.constexpr,
    v_stride_1: tl.constexpr,
    v_stride_2: tl.constexpr,
    v_stride_3: tl.constexpr,
    table_stride: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
    BN: tl.constexpr,
):
    kvhead, slot = tl.program_id(0), tl.program_id(1)
    seq, split = slot // SPLITS, slot % SPLITS
    qstart = tl.load(CU + seq)
    qlen = tl.load(CU + seq + 1) - qstart
    kvlen = tl.load(SEQ + seq)
    context = kvlen - qlen
    BM: tl.constexpr = 64
    mr = tl.arange(0, BM)
    d = tl.arange(0, 64)
    nr = tl.arange(0, BN)
    qrel = mr // 8
    qhead = kvhead * 8 + mr % 8
    qvalid = qrel < qlen
    qrow = qstart + qrel
    q = tl.load(
        Q + qrow[:, None] * q_stride_0 + qhead[:, None] * q_stride_1 + d[None, :],
        mask=qvalid[:, None],
        other=0,
    )
    if WINDOW > 0:
        low = tl.maximum(0, context - WINDOW + 1)
    else:
        low = 0
    high = tl.maximum(0, kvlen)
    tile_start = low // BN
    tile_stop = tl.cdiv(high, BN)
    tiles_per_split = tl.cdiv(tl.maximum(tile_stop - tile_start, 0), SPLITS)
    begin = tile_start + split * tiles_per_split
    end = tl.minimum(tile_stop, begin + tiles_per_split)
    scale = SCALE * 1.4426950408889634
    if K_SCALE is not None:
        scale *= tl.load(K_SCALE)
    maximum = tl.full((BM,), float("-inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    accum = tl.zeros((BM, 64), tl.float32)
    absolute_query = context + qrel
    for tile in range(begin, end):
        positions = tile * BN + nr
        valid = (positions >= low) & (positions < high)
        blocks = tl.load(
            TABLE + seq * table_stride + positions // PAGE, mask=valid, other=0
        ).to(tl.int64)
        in_page = positions % PAGE
        k = tl.load(
            K
            + blocks[None, :] * k_stride_0
            + in_page[None, :] * k_stride_1
            + kvhead * k_stride_2
            + d[:, None] * k_stride_3,
            mask=valid[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        v = tl.load(
            V
            + blocks[:, None] * v_stride_0
            + in_page[:, None] * v_stride_1
            + kvhead * v_stride_2
            + d[None, :] * v_stride_3,
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        scores = tl.dot(q, k) * scale
        mask = (
            qvalid[:, None]
            & valid[None, :]
            & (positions[None, :] <= absolute_query[:, None])
        )
        if WINDOW > 0:
            mask = mask & (absolute_query[:, None] - positions[None, :] < WINDOW)
        scores = tl.where(mask, scores, float("-inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        new_maximum = tl.where(new_maximum > float("-inf"), new_maximum, 0.0)
        probabilities = tl.exp2(scores - new_maximum[:, None])
        rescale = tl.exp2(maximum - new_maximum)
        denom = denom * rescale + tl.sum(probabilities, axis=1)
        accum = tl.dot(probabilities.to(tl.bfloat16), v, acc=accum * rescale[:, None])
        maximum = new_maximum
    state_index = (qrow * HEADS + qhead) * SPLITS + split
    tl.store(MAXIMUM + state_index, maximum, mask=qvalid)
    tl.store(DENOM + state_index, denom, mask=qvalid)
    tl.store(
        PARTIAL + state_index[:, None] * 64 + d[None, :], accum, mask=qvalid[:, None]
    )


@triton.jit
def _verify_reduce(
    PARTIAL,
    MAXIMUM,
    DENOM,
    OUT,
    V_SCALE,
    HEADS: tl.constexpr,
    SPLITS: tl.constexpr,
    o_stride_0: tl.constexpr,
    o_stride_1: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    segments = tl.arange(0, SPLITS)
    d = tl.arange(0, 64)
    index = (token * HEADS + head) * SPLITS + segments
    maximum = tl.load(MAXIMUM + index)
    denom = tl.load(DENOM + index)
    global_max = tl.max(tl.where(denom > 0, maximum, float("-inf")), axis=0)
    global_max = tl.where(global_max > float("-inf"), global_max, 0.0)
    weights = tl.where(denom > 0, tl.exp2(maximum - global_max), 0.0)
    total = tl.sum(denom * weights, axis=0)
    partial = tl.load(PARTIAL + index[:, None] * 64 + d[None, :])
    accum = tl.sum(partial * weights[:, None], axis=0)
    inverse = tl.where(total > 0, 1.0 / total, 0.0)
    if V_SCALE is not None:
        inverse *= tl.load(V_SCALE)
    tl.store(OUT + token * o_stride_0 + head * o_stride_1 + d, accum * inverse)


def pick_splits(num_seqs: int, window: int) -> int:
    # Aim for >= ~256 workgroups over 2 KV heads; a sliding window holds at most 2055 keys.
    target = 256 // max(1, num_seqs * 2)
    cap = 16 if window > 0 else 128
    splits = 1
    while splits * 2 <= min(cap, max(1, target)):
        splits *= 2
    return max(splits, 4 if window <= 0 else 2)


def _gqa_verify_splitkv_incumbent(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    block_table,
    softmax_scale,
    window,
    k_descale,
    v_descale,
    *,
    splits=None,
    bn=64,
    num_warps=4,
    num_stages=2,
):
    """Verify attention, 8 tokens x GQA 8 per (request, KV head) program; ``window`` 0 = full attention."""
    num_seqs = seqused_k.numel()
    heads = q.shape[1]
    assert q.dtype == torch.bfloat16 and k.dtype == v.dtype
    assert q.shape[-1] == k.shape[-1] == v.shape[-1] == HD and heads == k.shape[2] * GQA
    assert q.shape[0] == num_seqs * QL and k.shape[1] == v.shape[1]
    splits = splits or pick_splits(num_seqs, window)
    state_shape = (q.shape[0], heads, splits)
    partial = torch.empty((*state_shape, HD), dtype=torch.float32, device=q.device)
    maximum = torch.empty(state_shape, dtype=torch.float32, device=q.device)
    denom = torch.empty(state_shape, dtype=torch.float32, device=q.device)
    _verify_partials[(k.shape[2], num_seqs * splits)](
        q,
        k,
        v,
        cu_seqlens_q,
        seqused_k,
        block_table,
        partial,
        maximum,
        denom,
        k_descale,
        q.stride(0),
        q.stride(1),
        *k.stride(),
        *v.stride(),
        block_table.stride(0),
        heads,
        k.shape[1],
        int(window),
        splits,
        float(softmax_scale),
        bn,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _verify_reduce[(q.shape[0], heads)](
        partial,
        maximum,
        denom,
        out,
        v_descale,
        heads,
        splits,
        out.stride(0),
        out.stride(1),
        num_warps=2,
    )
    return out


# ---------------------------------------------------------------------------------------------------------------
# KF2 candidate (SGLANG_MAINTAINER_KF2_SWA_VERIFY=1): sliding-window verify (window > 0), both KV heads per program and
# the step's window tiles split evenly over NPROG persistent programs.
#
# The incumbent above runs one program per (KV head, request, split): each program reads only its head's 64 B of
# every 128 B KV line (the other half is read by another program), and every split writes a [64 rows, 64] fp32
# partial for 8 splits. Here one program owns both KV heads (8 tokens x 16 Q heads; the structure of
# gqa_verify_splitkv_2kv), and the window tiles of all requests, request after request, are cut into NPROG equal
# contiguous ranges (the exact-split plan of KF1's kf-v2wl-r2 `_wle_partials`, AKLR@9a296161 attention/decode_split_kv 4);
# program i writes one partial per request segment into slot i + request, `_swa2_reduce` merges a request's slots.
# Per tile: BF16 QK on the upcast FP8 K, exp2 online softmax, BF16 PV - the incumbent's precision; only the split
# boundaries and the merge order change (not bitwise). Only tiles inside [low, kvlen) are loaded; interior tiles
# (no causal / window / length mask for any of the 8 queries) skip the masks. The plan is derived on the device from
# seqused_k by every program: fixed grid per captured batch size, no host sync, graph-capturable.
# ---------------------------------------------------------------------------------------------------------------

import logging
import os

_logger = logging.getLogger(__name__)
_KF2_SWA = os.environ.get("SGLANG_MAINTAINER_KF2_SWA_VERIFY", "0") == "1"
# (NPROG, BN, num_warps, num_stages, matrix_instr_nonkdim, PF, KT, PROBE). 2 warps: 4-warp builds with
# num_stages 2 gave run-to-run different outputs at bs 24/32 in this image's Triton (runs/swa-debug2-*); every
# 2-warp config was deterministic over 30 repeats on bs 16-128 (runs/swa-det-*).
_KF2_SWA_CONFIG = (512, 64, 2, 2, 32, 1, 0, 0)
# below this many requests a call stays on the incumbent (host decision on the captured batch size, graph-safe):
# the candidate is slower there (bs 16-32) or equal (bs 48)
_KF2_SWA_MIN_SEQS = int(os.environ.get("SGLANG_MAINTAINER_KF2_SWA_MIN_SEQS", "64"))
_KF2_SWA_POISON = os.environ.get("SGLANG_MAINTAINER_KF2_SWA_POISON", "0") == "1"
_kf2_swa_logged: set = set()
_kf2_swa_failed = False


@triton.jit
def _swa2_tile(acc0, acc1, m0, m1, l0, l1, q0, q1, c, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context, low,
               kvlen, qrel, BN: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr, MASKED: tl.constexpr):
    positions = tile * BN + nr
    kb = blocks.to(tl.int64) * kv_s0 + (nr % PAGE) * kv_s1
    if MASKED:
        valid = (positions >= low) & (positions < kvlen)
        k0 = tl.load(K + kb[None, :] + d[:, None], mask=valid[None, :], other=0.0)
        k1 = tl.load(K + kb[None, :] + 64 + d[:, None], mask=valid[None, :], other=0.0)
        v0 = tl.load(V + kb[:, None] + d[None, :], mask=valid[:, None], other=0.0)
        v1 = tl.load(V + kb[:, None] + 64 + d[None, :], mask=valid[:, None], other=0.0)
    else:
        k0 = tl.load(K + kb[None, :] + d[:, None])
        k1 = tl.load(K + kb[None, :] + 64 + d[:, None])
        v0 = tl.load(V + kb[:, None] + d[None, :])
        v1 = tl.load(V + kb[:, None] + 64 + d[None, :])
    s0 = tl.dot(q0, k0.to(tl.bfloat16))
    s1 = tl.dot(q1, k1.to(tl.bfloat16))
    if MASKED:
        absq = (context + qrel)[:, None]
        vis = valid[None, :] & (positions[None, :] <= absq) & (absq - positions[None, :] < WINDOW)
        s0 = tl.where(vis, s0, float("-inf"))
        s1 = tl.where(vis, s1, float("-inf"))
    n0 = tl.maximum(m0, tl.max(s0, axis=1) * c)
    n1 = tl.maximum(m1, tl.max(s1, axis=1) * c)
    if MASKED:
        n0 = tl.where(n0 > float("-inf"), n0, 0.0)
        n1 = tl.where(n1 > float("-inf"), n1, 0.0)
    p0 = tl.exp2(s0 * c - n0[:, None])
    p1 = tl.exp2(s1 * c - n1[:, None])
    r0 = tl.exp2(m0 - n0)
    r1 = tl.exp2(m1 - n1)
    l0 = l0 * r0 + tl.sum(p0, axis=1)
    l1 = l1 * r1 + tl.sum(p1, axis=1)
    acc0 = tl.dot(p0.to(tl.bfloat16), v0.to(tl.bfloat16), acc=acc0 * r0[:, None])
    acc1 = tl.dot(p1.to(tl.bfloat16), v1.to(tl.bfloat16), acc=acc1 * r1[:, None])
    return acc0, acc1, n0, n1, l0, l1


@triton.jit
def _swa2_load(K, V, blocks, kv_s0, kv_s1, nr, d, PAGE: tl.constexpr, KT: tl.constexpr = 0):
    kb = blocks.to(tl.int64) * kv_s0 + (nr % PAGE) * kv_s1
    if KT == 2:
        k0 = tl.load(K + kb[None, :] + d[:, None])
        k1 = tl.load(K + kb[None, :] + 64 + d[:, None])
    elif KT:
        # K rows loaded key-major (64 contiguous bytes per key, like V), transposed in registers
        k0 = tl.trans(tl.load(K + kb[:, None] + d[None, :]))
        k1 = tl.trans(tl.load(K + kb[:, None] + 64 + d[None, :]))
    else:
        k0 = tl.load(K + kb[None, :] + d[:, None])
        k1 = tl.load(K + kb[None, :] + 64 + d[:, None])
    v0 = tl.load(V + kb[:, None] + d[None, :])
    v1 = tl.load(V + kb[:, None] + 64 + d[None, :])
    return k0, k1, v0, v1


@triton.jit
def _swa2_compute(acc0, acc1, m0, m1, l0, l1, q0, q1, c, k0, k1, v0, v1, PROBE: tl.constexpr = 0, ks=1.0,
                  KT: tl.constexpr = 0):
    if KT == 2:
        k0 = (k0.to(tl.float32) * ks).to(tl.bfloat16)
        k1 = (k1.to(tl.float32) * ks).to(tl.bfloat16)
    if PROBE == 1:
        # subtractive probe: no MFMA / softmax, loads still consumed
        acc0 += tl.sum(k0.to(tl.float32), axis=1)[None, :] + tl.sum(v0.to(tl.float32), axis=0)[None, :]
        acc1 += tl.sum(k1.to(tl.float32), axis=1)[None, :] + tl.sum(v1.to(tl.float32), axis=0)[None, :]
        return acc0, acc1, m0, m1, l0, l1
    s0 = tl.dot(q0, k0.to(tl.bfloat16))
    s1 = tl.dot(q1, k1.to(tl.bfloat16))
    n0 = tl.maximum(m0, tl.max(s0, axis=1) * c)
    n1 = tl.maximum(m1, tl.max(s1, axis=1) * c)
    p0 = tl.exp2(s0 * c - n0[:, None])
    p1 = tl.exp2(s1 * c - n1[:, None])
    r0 = tl.exp2(m0 - n0)
    r1 = tl.exp2(m1 - n1)
    l0 = l0 * r0 + tl.sum(p0, axis=1)
    l1 = l1 * r1 + tl.sum(p1, axis=1)
    acc0 = tl.dot(p0.to(tl.bfloat16), v0.to(tl.bfloat16), acc=acc0 * r0[:, None])
    acc1 = tl.dot(p1.to(tl.bfloat16), v1.to(tl.bfloat16), acc=acc1 * r1[:, None])
    return acc0, acc1, n0, n1, l0, l1


@triton.jit
def _swa2_partials(
    Q,
    K,
    V,
    SEQ,
    TABLE,
    PARTIAL,
    MAXIMUM,
    DENOM,
    K_SCALE,
    META,
    num_seqs,
    q_stride_0,
    q_stride_1,
    kv_s0: tl.constexpr,
    kv_s1: tl.constexpr,
    table_stride,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    BS_P2: tl.constexpr,
    BN: tl.constexpr,
    NPROG: tl.constexpr,
    PF: tl.constexpr,
    KT: tl.constexpr = 0,
    PROBE: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    r = tl.arange(0, BS_P2)
    lens = tl.load(SEQ + r, mask=r < num_seqs, other=0).to(tl.int32)
    lows = tl.maximum(lens - 8 - WINDOW + 1, 0)
    t_first = lows // BN
    tiles = tl.where(lens > 0, tl.cdiv(lens, BN) - t_first, 0)
    cend = tl.cumsum(tiles, axis=0)
    cstart = cend - tiles
    total = tl.sum(tiles, axis=0).to(tl.int64)
    lo = ((pid * total) // NPROG).to(tl.int32)
    hi = (((pid + 1) * total) // NPROG).to(tl.int32)
    own = (cstart >= lo) & (cstart < hi) & (r < num_seqs)
    last_prog = (tl.cdiv(cend.to(tl.int64) * NPROG, tl.maximum(total, 1)) - 1).to(tl.int32)
    count = tl.where(tiles > 0, last_prog - pid + 1, 0)
    tl.store(META + 2 * r, pid + r, mask=own)
    tl.store(META + 2 * r + 1, count, mask=own)
    if pid == NPROG - 1:
        tail = (cstart >= hi) & (r < num_seqs)
        tl.store(META + 2 * r, r, mask=tail)
        tl.store(META + 2 * r + 1, tl.zeros((BS_P2,), tl.int32), mask=tail)
    mr = tl.arange(0, 64)
    d = tl.arange(0, 64)
    nr = tl.arange(0, BN)
    qrel = mr // 8
    head0 = mr % 8
    head1 = 8 + head0
    c = SCALE * 1.4426950408889634
    if K_SCALE is not None:
        c *= tl.load(K_SCALE)
    # KT == 2: the K descale multiplies K in the interior loop instead of the score multiplier
    ks = 1.0
    cc = c
    if KT == 2:
        cc = SCALE * 1.4426950408889634
        if K_SCALE is not None:
            ks = tl.load(K_SCALE)
    seq = tl.sum((cend <= lo).to(tl.int32), axis=0)
    if (lo == hi) & (lo < total):
        e0 = (((pid + seq) * 16 + head0) * 8 + qrel).to(tl.int64)
        e1 = (((pid + seq) * 16 + head1) * 8 + qrel).to(tl.int64)
        tl.store(MAXIMUM + e0, tl.full((64,), float("-inf"), tl.float32))
        tl.store(MAXIMUM + e1, tl.full((64,), float("-inf"), tl.float32))
        tl.store(DENOM + e0, tl.zeros((64,), tl.float32))
        tl.store(DENOM + e1, tl.zeros((64,), tl.float32))
        tl.store(PARTIAL + e0[:, None] * 64 + d[None, :], tl.zeros((64, 64), tl.float32))
        tl.store(PARTIAL + e1[:, None] * 64 + d[None, :], tl.zeros((64, 64), tl.float32))
    t = lo
    while t < hi:
        sel = r == seq
        kvlen = tl.sum(tl.where(sel, lens, 0), axis=0)
        low = tl.sum(tl.where(sel, lows, 0), axis=0)
        tf = tl.sum(tl.where(sel, t_first, 0), axis=0)
        s0t = tl.sum(tl.where(sel, cstart, 0), axis=0)
        s1t = tl.sum(tl.where(sel, cend, 0), axis=0)
        seg_end = tl.minimum(hi, s1t)
        begin = tf + t - s0t
        end = tf + seg_end - s0t
        context = kvlen - 8
        qrow = seq * 8 + qrel
        q0 = tl.load(Q + qrow[:, None] * q_stride_0 + head0[:, None] * q_stride_1 + d[None, :])
        q1 = tl.load(Q + qrow[:, None] * q_stride_0 + head1[:, None] * q_stride_1 + d[None, :])
        # interior tiles: [ctx + 7 - WINDOW + 1, ctx + 1) is visible to all 8 queries and inside [low, kvlen)
        int_lo = tl.cdiv(tl.maximum(context + 8 - WINDOW, 0), BN)
        int_hi = (context + 1) // BN
        a = tl.minimum(tl.maximum(begin, int_lo), end)
        b = tl.maximum(tl.minimum(end, int_hi), a)
        m0 = tl.full((64,), float("-inf"), tl.float32)
        m1 = tl.full((64,), float("-inf"), tl.float32)
        l0 = tl.zeros((64,), tl.float32)
        l1 = tl.zeros((64,), tl.float32)
        acc0 = tl.zeros((64, 64), tl.float32)
        acc1 = tl.zeros((64, 64), tl.float32)
        table_row = TABLE + seq.to(tl.int64) * table_stride
        for tile in range(begin, a):
            pos = tile * BN + nr
            blocks = tl.load(table_row + pos // PAGE, mask=(pos >= low) & (pos < kvlen), other=0)
            acc0, acc1, m0, m1, l0, l1 = _swa2_tile(
                acc0, acc1, m0, m1, l0, l1, q0, q1, c, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context, low,
                kvlen, qrel, BN, PAGE, WINDOW, True,
            )  # fmt: skip
        if PF == 0:
            for tile in range(a, b):
                blocks = tl.load(table_row + (tile * BN + nr) // PAGE)
                acc0, acc1, m0, m1, l0, l1 = _swa2_tile(
                    acc0, acc1, m0, m1, l0, l1, q0, q1, c, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context, low,
                    kvlen, qrel, BN, PAGE, WINDOW, False,
                )  # fmt: skip
        elif PF == 1:
            # page ids one tile ahead (index clamped to the last interior tile: a harmless re-load)
            nxt = tl.load(table_row + (a * BN + nr) // PAGE, mask=a < b, other=0)
            for tile in range(a, b):
                blocks = nxt
                nxt = tl.load(table_row + (tl.minimum(tile + 1, b - 1) * BN + nr) // PAGE)
                if PROBE == 2:
                    # subtractive probe: no KV loads (constant tiles), compute unchanged
                    k0 = tl.zeros((64, BN), tl.float32).to(tl.float8e4nv)
                    k1 = k0
                    v0 = tl.zeros((BN, 64), tl.float32).to(tl.float8e4nv)
                    v1 = v0
                else:
                    k0, k1, v0, v1 = _swa2_load(K, V, blocks, kv_s0, kv_s1, nr, d, PAGE, KT)
                acc0, acc1, m0, m1, l0, l1 = _swa2_compute(
                    acc0, acc1, m0, m1, l0, l1, q0, q1, cc, k0, k1, v0, v1, PROBE, ks, KT)
        else:
            # page ids two tiles ahead, K / V one tile ahead (register double buffer)
            if a < b:
                blk = tl.load(table_row + (a * BN + nr) // PAGE)
                nxt = tl.load(table_row + (tl.minimum(a + 1, b - 1) * BN + nr) // PAGE)
                k0, k1, v0, v1 = _swa2_load(K, V, blk, kv_s0, kv_s1, nr, d, PAGE)
                for tile in range(a, b):
                    blk2 = tl.load(table_row + (tl.minimum(tile + 2, b - 1) * BN + nr) // PAGE)
                    kn0, kn1, vn0, vn1 = _swa2_load(K, V, nxt, kv_s0, kv_s1, nr, d, PAGE)
                    acc0, acc1, m0, m1, l0, l1 = _swa2_compute(
                        acc0, acc1, m0, m1, l0, l1, q0, q1, c, k0, k1, v0, v1)
                    k0, k1, v0, v1 = kn0, kn1, vn0, vn1
                    nxt = blk2
        for tile in range(b, end):
            pos = tile * BN + nr
            blocks = tl.load(table_row + pos // PAGE, mask=(pos >= low) & (pos < kvlen), other=0)
            acc0, acc1, m0, m1, l0, l1 = _swa2_tile(
                acc0, acc1, m0, m1, l0, l1, q0, q1, c, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context, low,
                kvlen, qrel, BN, PAGE, WINDOW, True,
            )  # fmt: skip
        slot = pid + seq
        i0 = ((slot * 16 + head0) * 8 + qrel).to(tl.int64)
        i1 = ((slot * 16 + head1) * 8 + qrel).to(tl.int64)
        tl.store(MAXIMUM + i0, m0)
        tl.store(MAXIMUM + i1, m1)
        tl.store(DENOM + i0, l0)
        tl.store(DENOM + i1, l1)
        tl.store(PARTIAL + i0[:, None] * 64 + d[None, :], acc0)
        tl.store(PARTIAL + i1[:, None] * 64 + d[None, :], acc1)
        t = seg_end
        seq += 1


@triton.jit
def _swa2_reduce(META, PARTIAL, MAXIMUM, DENOM, OUT, V_SCALE, o_stride_0, o_stride_1, RB: tl.constexpr):
    # _verify_reduce's math over a request's variable slot count; one program per (request, Q head), 8 rows
    seq, head = tl.program_id(0), tl.program_id(1)
    start = tl.load(META + 2 * seq)
    n = tl.load(META + 2 * seq + 1)
    segments = tl.arange(0, RB)
    t = tl.arange(0, 8)
    d = tl.arange(0, 64)
    global_max = tl.full((8,), float("-inf"), tl.float32)
    for b in range(0, n, RB):
        ok = b + segments < n
        index = ((start + b + segments) * 16 + head)[:, None] * 8 + t[None, :]
        maximum = tl.load(MAXIMUM + index, mask=ok[:, None], other=float("-inf"))
        denom = tl.load(DENOM + index, mask=ok[:, None], other=0.0)
        global_max = tl.maximum(global_max, tl.max(tl.where(denom > 0, maximum, float("-inf")), axis=0))
    global_max = tl.where(global_max > float("-inf"), global_max, 0.0)
    total = tl.zeros((8,), tl.float32)
    accum = tl.zeros((8, 64), tl.float32)
    for b in range(0, n, RB):
        ok = b + segments < n
        index = ((start + b + segments) * 16 + head)[:, None] * 8 + t[None, :]
        maximum = tl.load(MAXIMUM + index, mask=ok[:, None], other=float("-inf"))
        denom = tl.load(DENOM + index, mask=ok[:, None], other=0.0)
        weights = tl.where(denom > 0, tl.exp2(maximum - global_max[None, :]), 0.0)
        total += tl.sum(denom * weights, axis=0)
        partial = tl.load(PARTIAL + index.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=ok[:, None, None],
                          other=0.0)
        accum += tl.sum(partial * weights[:, :, None], axis=0)
    inverse = tl.where(total > 0, 1.0 / total, 0.0)
    if V_SCALE is not None:
        inverse *= tl.load(V_SCALE)
    rows = seq * 8 + t
    tl.store(OUT + rows[:, None] * o_stride_0 + head * o_stride_1 + d[None, :], accum * inverse[:, None])


def _kf2_swa_eligible(q, k, v, seqused_k, window):
    return (
        window > 0
        and q.dtype == torch.bfloat16
        and q.shape[1] == 16
        and q.shape[-1] == HD
        and k.dim() == 4
        and k.shape[1] == 16
        and k.shape[2] == 2
        and k.stride() == v.stride()
        and k.stride(2) == 64
        and k.stride(3) == 1
        and 0 < seqused_k.numel() <= 128
        and q.shape[0] == seqused_k.numel() * QL
    )


def kf2_swa_verify(q, k, v, out, seqused_k, block_table, softmax_scale, window, k_descale, v_descale, *,
                   nprog=None, bn=None, num_warps=None, num_stages=None, nonk=None, pf=None, kt=None, probe=None, rb=16):
    """Sliding-window verify, both KV heads per program, exact equal split of the window tiles over NPROG programs."""
    cfg = _KF2_SWA_CONFIG
    nprog = nprog or cfg[0]
    bn = bn or cfg[1]
    num_warps = num_warps or cfg[2]
    num_stages = num_stages or cfg[3]
    nonk = nonk or cfg[4]
    pf = cfg[5] if pf is None else pf
    kt = cfg[6] if kt is None else kt
    probe = cfg[7] if probe is None else probe
    num_seqs = seqused_k.numel()
    heads = q.shape[1]
    slots = nprog + num_seqs
    bs_p2 = max(16, triton.next_power_of_2(num_seqs))
    scratch = (lambda shape: torch.full(shape, float("nan"), dtype=torch.float32, device=q.device)) \
        if _KF2_SWA_POISON else (lambda shape: torch.empty(shape, dtype=torch.float32, device=q.device))
    partial = scratch((slots, heads, QL, HD))
    maximum = scratch((slots, heads, QL))
    denom = scratch((slots, heads, QL))
    # every request's (first slot, count) is written by the program owning its first tile (or the last program)
    meta = torch.empty((2 * num_seqs,), dtype=torch.int32, device=q.device)
    _swa2_partials[(nprog,)](
        q, k, v, seqused_k, block_table, partial, maximum, denom, k_descale, meta, num_seqs,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), block_table.stride(0), k.shape[1], int(window),
        float(softmax_scale), bs_p2, bn, nprog, pf, kt, probe,
        num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=nonk,
    )  # fmt: skip
    _swa2_reduce[(num_seqs, heads)](
        meta, partial, maximum, denom, out, v_descale, out.stride(0), out.stride(1), rb, num_warps=4,
    )  # fmt: skip
    return out


def gqa_verify_splitkv(q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale, window, k_descale,
                       v_descale, **kwargs):
    """Verify attention, 8 tokens x GQA 8 per (request, KV head) program; ``window`` 0 = full attention.
    KF2: with SGLANG_MAINTAINER_KF2_SWA_VERIFY=1, sliding-window calls go to kf2_swa_verify."""
    global _kf2_swa_failed
    if not _KF2_SWA or _kf2_swa_failed or int(window) <= 0:
        return _gqa_verify_splitkv_incumbent(
            q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale, window, k_descale, v_descale, **kwargs
        )
    num_seqs = seqused_k.numel()
    eligible = _kf2_swa_eligible(q, k, v, seqused_k, int(window)) and num_seqs >= _KF2_SWA_MIN_SEQS
    if num_seqs not in _kf2_swa_logged:
        _kf2_swa_logged.add(num_seqs)
        _logger.info(
            "[kf2-swa-verify] num_seqs=%d window=%d path=%s config=%s min_seqs=%d",
            num_seqs, int(window), "kf2" if eligible else "incumbent", _KF2_SWA_CONFIG, _KF2_SWA_MIN_SEQS,
        )  # fmt: skip
    if not eligible:
        return _gqa_verify_splitkv_incumbent(
            q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale, window, k_descale, v_descale, **kwargs
        )
    try:
        return kf2_swa_verify(q, k, v, out, seqused_k, block_table, softmax_scale, window, k_descale, v_descale)
    except Exception:
        _kf2_swa_failed = True
        _logger.exception("[kf2-swa-verify] RAISED: incumbent for the rest of the process (num_seqs=%d)", num_seqs)
        return _gqa_verify_splitkv_incumbent(
            q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale, window, k_descale, v_descale, **kwargs
        )
