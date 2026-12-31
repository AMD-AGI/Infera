# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/ops/attention/gqa_verify_splitkv_2kv.py
# Historical source snapshot; exact original upstream commit was not recorded.
# Modified for the Infera Knowledge release; retained experiment and publication edits.
"""Target-verify attention, both KV heads per program: full layers, 8 verify tokens, 16 Q heads / 2 KV heads per rank, HD64, FP8 KV, page 16.

One program per (request, split) owns BOTH KV heads (2 x 64 rows = 8 tokens x 16 heads), so every 128-byte KV
line (head0 64 B | head1 64 B) and every page-table entry is fetched once by one CU.
QK on FP8 MFMA: Q is quantized per row (token x head, amax/448) in the prologue, K stays FP8 straight from the
cache; the row scale, the K descale, softmax scale and log2(e) fold into one per-row multiplier used by the exp2 fma.
PV in BF16 (V upcast) by default, FP8 PV (P biased by 2^8) as a variant.
Interior tiles run without any mask (causal/verify mask and kv length only matter on the last 1-2 tiles).
Partials use the layout [T, H, S, 64] fp32 + max/denom [T, H, S] of gqa_verify_splitkv; the reduce is the same
math. Only the exact mode (BF16 QK and PV, QF8 = PVF8 = False) is served: bitwise equal to the GQA-folded and
unified 3D paths.
"""

import torch
import triton
import triton.language as tl

QL = 8
HD = 64
HKV = 2
GQA = 8


@triton.jit
def _vv2_tile(
    acc0,
    acc1,
    m0,
    m1,
    l0,
    l1,
    q0,
    q1,
    q0l,
    q1l,
    c0,
    c1,
    K,
    V,
    blocks,
    tile,
    kv_s0,
    kv_s1,
    nr,
    d,
    context,
    kvlen,
    qrel,
    BN: tl.constexpr,
    PAGE: tl.constexpr,
    MASKED: tl.constexpr,
    QF8: tl.constexpr,
    PVF8: tl.constexpr,
    QSPLIT: tl.constexpr,
):
    positions = tile * BN + nr
    if MASKED:
        valid = positions < kvlen
    kb = blocks * kv_s0 + (nr % PAGE) * kv_s1
    if MASKED:
        k0 = tl.load(K + kb[None, :] + d[:, None], mask=valid[None, :], other=0.0)
        k1 = tl.load(K + kb[None, :] + 64 + d[:, None], mask=valid[None, :], other=0.0)
        v0 = tl.load(V + kb[:, None] + d[None, :], mask=valid[:, None], other=0.0)
        v1 = tl.load(V + kb[:, None] + 64 + d[None, :], mask=valid[:, None], other=0.0)
    else:
        k0 = tl.load(K + kb[None, :] + d[:, None])
        k1 = tl.load(K + kb[None, :] + 64 + d[:, None])
        v0 = tl.load(V + kb[:, None] + d[None, :])
        v1 = tl.load(V + kb[:, None] + 64 + d[None, :])
    if QSPLIT:
        # Q = hi + lo, both FP8 (about bf16 precision for Q); K stays FP8 from the cache
        s0 = tl.dot(q0l, k0, acc=tl.dot(q0, k0))
        s1 = tl.dot(q1l, k1, acc=tl.dot(q1, k1))
    elif QF8:
        s0 = tl.dot(q0, k0)
        s1 = tl.dot(q1, k1)
    else:
        s0 = tl.dot(q0, k0.to(tl.bfloat16))
        s1 = tl.dot(q1, k1.to(tl.bfloat16))
    if MASKED:
        vis = (positions[None, :] <= (context + qrel)[:, None]) & valid[None, :]
        s0 = tl.where(vis, s0, float("-inf"))
        s1 = tl.where(vis, s1, float("-inf"))
    n0 = tl.maximum(m0, tl.max(s0, axis=1) * c0)
    n1 = tl.maximum(m1, tl.max(s1, axis=1) * c1)
    if MASKED:
        n0 = tl.where(n0 > float("-inf"), n0, 0.0)
        n1 = tl.where(n1 > float("-inf"), n1, 0.0)
    if PVF8:
        # bias 2^8 keeps P inside e4m3's normal range; it rides through acc and denom and cancels in the reduce
        p0 = tl.exp2(tl.fma(s0, c0[:, None], (8.0 - n0)[:, None]))
        p1 = tl.exp2(tl.fma(s1, c1[:, None], (8.0 - n1)[:, None]))
    else:
        p0 = tl.exp2(tl.fma(s0, c0[:, None], -n0[:, None]))
        p1 = tl.exp2(tl.fma(s1, c1[:, None], -n1[:, None]))
    r0 = tl.exp2(m0 - n0)
    r1 = tl.exp2(m1 - n1)
    l0 = l0 * r0 + tl.sum(p0, axis=1)
    l1 = l1 * r1 + tl.sum(p1, axis=1)
    if PVF8:
        acc0 = tl.dot(p0.to(tl.float8e4nv), v0, acc=acc0 * r0[:, None])
        acc1 = tl.dot(p1.to(tl.float8e4nv), v1, acc=acc1 * r1[:, None])
    else:
        acc0 = tl.dot(p0.to(tl.bfloat16), v0.to(tl.bfloat16), acc=acc0 * r0[:, None])
        acc1 = tl.dot(p1.to(tl.bfloat16), v1.to(tl.bfloat16), acc=acc1 * r1[:, None])
    return acc0, acc1, n0, n1, l0, l1


@triton.jit
def _vv2_partials(
    Q,
    K,
    V,
    SEQ,
    TABLE,
    PARTIAL,
    MAXIMUM,
    DENOM,
    K_SCALE,
    q_stride_0,
    q_stride_1,
    kv_s0: tl.constexpr,
    kv_s1: tl.constexpr,
    table_stride,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
    BN: tl.constexpr,
    QF8: tl.constexpr,
    PVF8: tl.constexpr,
    PVBIAS_LOG2: tl.constexpr,
    QSPLIT: tl.constexpr,
    TPF: tl.constexpr,
):
    slot = tl.program_id(0)
    seq = slot // SPLITS
    split = slot % SPLITS
    kvlen = tl.load(SEQ + seq)
    context = kvlen - 8
    mr = tl.arange(0, 64)
    d = tl.arange(0, 64)
    nr = tl.arange(0, BN)
    qrel = mr // 8
    qrow = seq * 8 + qrel
    head0 = mr % 8
    head1 = 8 + head0
    q0 = tl.load(
        Q + qrow[:, None] * q_stride_0 + head0[:, None] * q_stride_1 + d[None, :]
    ).to(tl.float32)
    q1 = tl.load(
        Q + qrow[:, None] * q_stride_0 + head1[:, None] * q_stride_1 + d[None, :]
    ).to(tl.float32)
    scale = SCALE * 1.4426950408889634
    if K_SCALE is not None:
        scale *= tl.load(K_SCALE)
    if QF8:
        qs0 = tl.maximum(tl.max(tl.abs(q0), axis=1), 1e-20) / 448.0
        qs1 = tl.maximum(tl.max(tl.abs(q1), axis=1), 1e-20) / 448.0
        q0s = q0 / qs0[:, None]
        q1s = q1 / qs1[:, None]
        q0c = q0s.to(tl.float8e4nv)
        q1c = q1s.to(tl.float8e4nv)
        if QSPLIT:
            q0l = (q0s - q0c.to(tl.float32)).to(tl.float8e4nv)
            q1l = (q1s - q1c.to(tl.float32)).to(tl.float8e4nv)
        else:
            q0l = q0c
            q1l = q1c
        c0 = qs0 * scale
        c1 = qs1 * scale
    else:
        q0c = q0.to(tl.bfloat16)
        q1c = q1.to(tl.bfloat16)
        q0l = q0c
        q1l = q1c
        c0 = tl.full((64,), 1.0, tl.float32) * scale
        c1 = tl.full((64,), 1.0, tl.float32) * scale
    tiles = tl.cdiv(kvlen, BN)
    tps = tl.cdiv(tiles, SPLITS)
    begin = split * tps
    end = tl.minimum(tiles, begin + tps)
    interior_end = tl.minimum(end, (context + 1) // BN)
    m0 = tl.full((64,), float("-inf"), tl.float32)
    m1 = tl.full((64,), float("-inf"), tl.float32)
    l0 = tl.zeros((64,), tl.float32)
    l1 = tl.zeros((64,), tl.float32)
    acc0 = tl.zeros((64, 64), tl.float32)
    acc1 = tl.zeros((64, 64), tl.float32)
    table_row = TABLE + seq * table_stride
    # page ids are software-pipelined one tile ahead of the KV loads (the table load latency is otherwise exposed
    # every iteration: table -> wait -> KV address)
    pos0 = begin * BN + nr
    nxt_blocks = tl.load(table_row + pos0 // PAGE, mask=pos0 < kvlen, other=0)
    for tile in range(begin, interior_end):
        blocks = nxt_blocks
        if TPF:
            pos1 = (tile + 1) * BN + nr
            nxt_blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
        else:
            blocks = tl.load(table_row + (tile * BN + nr) // PAGE)
        acc0, acc1, m0, m1, l0, l1 = _vv2_tile(
            acc0,
            acc1,
            m0,
            m1,
            l0,
            l1,
            q0c,
            q1c,
            q0l,
            q1l,
            c0,
            c1,
            K,
            V,
            blocks,
            tile,
            kv_s0,
            kv_s1,
            nr,
            d,
            context,
            kvlen,
            qrel,
            BN,
            PAGE,
            False,
            QF8,
            PVF8,
            QSPLIT,
        )
    for tile in range(tl.maximum(begin, interior_end), end):
        pos1 = tile * BN + nr
        blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
        acc0, acc1, m0, m1, l0, l1 = _vv2_tile(
            acc0,
            acc1,
            m0,
            m1,
            l0,
            l1,
            q0c,
            q1c,
            q0l,
            q1l,
            c0,
            c1,
            K,
            V,
            blocks,
            tile,
            kv_s0,
            kv_s1,
            nr,
            d,
            context,
            kvlen,
            qrel,
            BN,
            PAGE,
            True,
            QF8,
            PVF8,
            QSPLIT,
        )
    i0 = (qrow * HEADS + head0) * SPLITS + split
    i1 = (qrow * HEADS + head1) * SPLITS + split
    tl.store(MAXIMUM + i0, m0)
    tl.store(MAXIMUM + i1, m1)
    tl.store(DENOM + i0, l0)
    tl.store(DENOM + i1, l1)
    tl.store(PARTIAL + i0[:, None] * 64 + d[None, :], acc0)
    tl.store(PARTIAL + i1[:, None] * 64 + d[None, :], acc1)


@triton.jit
def _vv2_reduce(
    PARTIAL,
    MAXIMUM,
    DENOM,
    OUT,
    V_SCALE,
    HEADS: tl.constexpr,
    SPLITS: tl.constexpr,
    o_stride_0,
    o_stride_1,
):
    # identical math to production _verify_reduce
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


def pick_splits_v2(num_seqs: int, max_kv: int = 0) -> int:
    # >= 512 CTAs (2 per CU) when the batch allows it: bs 1 -> 256 ... bs 8 -> 64, bs 16..64 -> 32
    s = 32
    while s < 256 and s * num_seqs < 512:
        s *= 2
    return s


def _gqa_verify_splitkv_2kv_incumbent(
    q,
    k,
    v,
    out,
    seqused_k,
    block_table,
    softmax_scale,
    k_descale,
    v_descale,
    *,
    splits=None,
    bn=64,
    num_warps=4,
    num_stages=2,
):
    """Full-attention verify, 8 tokens x 16 Q heads x 2 KV heads per (request, split) program, BF16 QK / PV."""
    num_seqs = seqused_k.numel()
    heads = q.shape[1]
    assert q.dtype == torch.bfloat16 and k.dtype == v.dtype
    assert q.shape[-1] == HD and heads == 16 and k.shape[2] == HKV and k.shape[1] == 16
    assert (
        q.shape[0] == num_seqs * QL
        and k.stride() == v.stride()
        and k.stride(2) == 64
        and k.stride(3) == 1
    )
    splits = splits or pick_splits_v2(num_seqs)
    state_shape = (q.shape[0], heads, splits)
    partial = torch.empty((*state_shape, HD), dtype=torch.float32, device=q.device)
    maximum = torch.empty(state_shape, dtype=torch.float32, device=q.device)
    denom = torch.empty(state_shape, dtype=torch.float32, device=q.device)
    _vv2_partials[(num_seqs * splits,)](
        q,
        k,
        v,
        seqused_k,
        block_table,
        partial,
        maximum,
        denom,
        k_descale,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        block_table.stride(0),
        heads,
        k.shape[1],
        splits,
        float(softmax_scale),
        bn,
        False,
        False,
        8,
        False,
        False,
        num_warps=num_warps,
        num_stages=num_stages,
        matrix_instr_nonkdim=16,
    )
    _vv2_reduce[(q.shape[0], heads)](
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
# KF candidate (SGLANG_MAINTAINER_KF_V2WL=1): length-aware work list, planned on the device.
#
# The incumbent gives every request the same number of splits (pick_splits_v2: 32 from bs 16), so with skewed
# lengths the CTAs of the longest request run alone at the end of the call, and its 4-warp programs convert every
# K / V tile once per warp. Served path (EXACT, `_wle_partials`): the step's 64-token tiles, request after request,
# are split evenly over 1024 persistent 1-warp programs; program i walks [i B / 1024, (i + 1) B / 1024) one request
# segment at a time and writes one partial per segment into slot i + request (a request's slots are contiguous).
# Every program derives the plan from seqused_k (<= 128 lengths, one vector): no planning kernel, no host sync, a
# fixed grid per captured batch size, graph-capturable. `_wl_reduce` folds a request's slots (global max, weighted
# sums). Math per tile is the incumbent's exact mode (BF16 QK / PV, K / V upcast, online exp2 softmax); only split
# boundaries and the merge order change. Page offsets are int64 (v2-int64).
# The chunk plan (`_wl_partials`, EXACT off) is kept for the LEGACY plumbing test: LEGACY=True reproduces the
# incumbent's plan (SPLITS chunks a request, cdiv(tiles, SPLITS) tiles each) through the same tile code.
# ---------------------------------------------------------------------------------------------------------------

import logging
import os

_logger = logging.getLogger(__name__)
_KF_V2WL = os.environ.get("SGLANG_MAINTAINER_KF_V2WL", "0") == "1"
# (TARGET programs, MIN_CHUNK tiles [chunk plan only], BN, num_warps, num_stages, TPF, LSUM [chunk plan only],
#  waves_per_eu, matrix_instr_nonkdim, EXACT). Served: EXACT = the step's tiles split evenly over 1024 persistent
#  1-warp programs (AKLR@9a296161 decode_split_kv 4), BN 64, 32x32 MFMA, page-id prefetch; measured best of sweeps 7-15.
_KF_V2WL_CONFIG = (1024, 16, 64, 1, 2, True, False, 0, 32, True)
# below this many requests a call stays on the incumbent (host decision on the captured batch size, graph-safe)
_KF_V2WL_MIN_SEQS = int(os.environ.get("SGLANG_MAINTAINER_KF_V2WL_MIN_SEQS", "24"))
# test hook: partial / max / denom scratch filled with NaN instead of left uninitialised (finds unwritten slots)
_KF_V2WL_POISON = os.environ.get("SGLANG_MAINTAINER_KF_V2WL_POISON", "0") == "1"
_kf_v2wl_logged: set = set()
_kf_v2wl_failed = False


@triton.jit
def _wl_plan(SEQ, num_seqs, BS_P2: tl.constexpr, BN: tl.constexpr, TARGET: tl.constexpr,
             MIN_CHUNK: tl.constexpr, LEGACY: tl.constexpr, SPLITS: tl.constexpr):
    """Per request: tiles, chunk length (tiles), chunk count, first global chunk index."""
    r = tl.arange(0, BS_P2)
    lens = tl.load(SEQ + r, mask=r < num_seqs, other=0).to(tl.int32)
    tiles = tl.cdiv(lens, BN)
    if LEGACY:
        clen = tl.cdiv(tiles, SPLITS)
        nch = tl.where(r < num_seqs, SPLITS, 0)
    else:
        # sum(cdiv(tiles, c)) <= total / c + num_seqs <= TARGET: at most TARGET chunks, i.e. never a partial extra
        # wave beyond TARGET CTAs (TARGET a multiple of the CU count)
        total = tl.sum(tiles, axis=0)
        c = tl.maximum(tl.cdiv(total, TARGET - num_seqs), MIN_CHUNK)
        clen = tl.zeros((BS_P2,), tl.int32) + c
        nch = tl.cdiv(tiles, c)
    first = tl.cumsum(nch, axis=0) - nch
    return lens, tiles, clen, nch, first


@triton.jit
def _wl_tile(acc0, acc1, m0, m1, l0, l1, q0, q1, c0, c1, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context, kvlen,
             qrel, BN: tl.constexpr, PAGE: tl.constexpr, MASKED: tl.constexpr, LSUM: tl.constexpr = False):
    """_vv2_tile in exact mode (QF8 = PVF8 = QSPLIT = False) with int64 page offsets. LSUM: the row sums l are
    [64, 16] accumulators fed by an MFMA of the BF16 P with ones (no cross-lane sum; l then sums BF16-rounded P)."""
    positions = tile * BN + nr
    if MASKED:
        valid = positions < kvlen
    kb = blocks.to(tl.int64) * kv_s0 + (nr % PAGE) * kv_s1
    if MASKED:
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
        vis = (positions[None, :] <= (context + qrel)[:, None]) & valid[None, :]
        s0 = tl.where(vis, s0, float("-inf"))
        s1 = tl.where(vis, s1, float("-inf"))
    n0 = tl.maximum(m0, tl.max(s0, axis=1) * c0)
    n1 = tl.maximum(m1, tl.max(s1, axis=1) * c1)
    if MASKED:
        n0 = tl.where(n0 > float("-inf"), n0, 0.0)
        n1 = tl.where(n1 > float("-inf"), n1, 0.0)
    p0 = tl.exp2(tl.fma(s0, c0[:, None], -n0[:, None]))
    p1 = tl.exp2(tl.fma(s1, c1[:, None], -n1[:, None]))
    r0 = tl.exp2(m0 - n0)
    r1 = tl.exp2(m1 - n1)
    if LSUM:
        pb0 = p0.to(tl.bfloat16)
        pb1 = p1.to(tl.bfloat16)
        ones = tl.full((BN, 16), 1.0, tl.float32).to(tl.bfloat16)
        l0 = tl.dot(pb0, ones, acc=l0 * r0[:, None])
        l1 = tl.dot(pb1, ones, acc=l1 * r1[:, None])
        acc0 = tl.dot(pb0, v0.to(tl.bfloat16), acc=acc0 * r0[:, None])
        acc1 = tl.dot(pb1, v1.to(tl.bfloat16), acc=acc1 * r1[:, None])
    else:
        l0 = l0 * r0 + tl.sum(p0, axis=1)
        l1 = l1 * r1 + tl.sum(p1, axis=1)
        acc0 = tl.dot(p0.to(tl.bfloat16), v0.to(tl.bfloat16), acc=acc0 * r0[:, None])
        acc1 = tl.dot(p1.to(tl.bfloat16), v1.to(tl.bfloat16), acc=acc1 * r1[:, None])
    return acc0, acc1, n0, n1, l0, l1


@triton.jit
def _wl_partials(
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
    SCALE: tl.constexpr,
    BS_P2: tl.constexpr,
    BN: tl.constexpr,
    TARGET: tl.constexpr,
    MIN_CHUNK: tl.constexpr,
    LEGACY: tl.constexpr,
    SPLITS: tl.constexpr,
    TPF: tl.constexpr,
    LSUM: tl.constexpr,
):
    w = tl.program_id(0)
    lens, tiles, clen, nch, first = _wl_plan(SEQ, num_seqs, BS_P2, BN, TARGET, MIN_CHUNK, LEGACY, SPLITS)
    if w >= tl.sum(nch, axis=0):
        return
    r = tl.arange(0, BS_P2)
    seq = tl.sum((first + nch <= w).to(tl.int32), axis=0)
    sel = r == seq
    kvlen = tl.sum(tl.where(sel, lens, 0), axis=0)
    seq_tiles = tl.sum(tl.where(sel, tiles, 0), axis=0)
    c = tl.sum(tl.where(sel, clen, 0), axis=0)
    chunk = w - tl.sum(tl.where(sel, first, 0), axis=0)
    if chunk == 0:  # the request's first chunk publishes (first chunk, chunk count) for the reduce
        tl.store(META + 2 * seq, w)
        tl.store(META + 2 * seq + 1, tl.sum(tl.where(sel, nch, 0), axis=0))
    context = kvlen - 8
    mr = tl.arange(0, 64)
    d = tl.arange(0, 64)
    nr = tl.arange(0, BN)
    qrel = mr // 8
    qrow = seq * 8 + qrel
    head0 = mr % 8
    head1 = 8 + head0
    q0 = tl.load(Q + qrow[:, None] * q_stride_0 + head0[:, None] * q_stride_1 + d[None, :]).to(tl.float32)
    q1 = tl.load(Q + qrow[:, None] * q_stride_0 + head1[:, None] * q_stride_1 + d[None, :]).to(tl.float32)
    scale = SCALE * 1.4426950408889634
    if K_SCALE is not None:
        scale *= tl.load(K_SCALE)
    q0c = q0.to(tl.bfloat16)
    q1c = q1.to(tl.bfloat16)
    c0 = tl.full((64,), 1.0, tl.float32) * scale
    c1 = tl.full((64,), 1.0, tl.float32) * scale
    begin = chunk * c
    end = tl.minimum(seq_tiles, begin + c)
    interior_end = tl.minimum(end, (context + 1) // BN)
    m0 = tl.full((64,), float("-inf"), tl.float32)
    m1 = tl.full((64,), float("-inf"), tl.float32)
    if LSUM:
        l0 = tl.zeros((64, 16), tl.float32)
        l1 = tl.zeros((64, 16), tl.float32)
    else:
        l0 = tl.zeros((64,), tl.float32)
        l1 = tl.zeros((64,), tl.float32)
    acc0 = tl.zeros((64, 64), tl.float32)
    acc1 = tl.zeros((64, 64), tl.float32)
    table_row = TABLE + seq.to(tl.int64) * table_stride
    pos0 = begin * BN + nr
    nxt_blocks = tl.load(table_row + pos0 // PAGE, mask=pos0 < kvlen, other=0)
    for tile in range(begin, interior_end):
        if TPF:
            blocks = nxt_blocks
            pos1 = (tile + 1) * BN + nr
            nxt_blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
        else:
            blocks = tl.load(table_row + (tile * BN + nr) // PAGE)
        acc0, acc1, m0, m1, l0, l1 = _wl_tile(
            acc0, acc1, m0, m1, l0, l1, q0c, q1c, c0, c1, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context, kvlen,
            qrel, BN, PAGE, False, LSUM,
        )  # fmt: skip
    for tile in range(tl.maximum(begin, interior_end), end):
        pos1 = tile * BN + nr
        blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
        acc0, acc1, m0, m1, l0, l1 = _wl_tile(
            acc0, acc1, m0, m1, l0, l1, q0c, q1c, c0, c1, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context, kvlen,
            qrel, BN, PAGE, True, LSUM,
        )  # fmt: skip
    # state of global chunk w: [w, 16 heads, 8 tokens] (+ 64 dims): a (chunk, head) is one contiguous 2 KB block
    i0 = (w * 16 + head0) * 8 + qrel
    i1 = (w * 16 + head1) * 8 + qrel
    tl.store(MAXIMUM + i0, m0)
    tl.store(MAXIMUM + i1, m1)
    if LSUM:
        tl.store(DENOM + i0, tl.sum(l0, axis=1) * 0.0625)
        tl.store(DENOM + i1, tl.sum(l1, axis=1) * 0.0625)
    else:
        tl.store(DENOM + i0, l0)
        tl.store(DENOM + i1, l1)
    tl.store(PARTIAL + i0.to(tl.int64)[:, None] * 64 + d[None, :], acc0)
    tl.store(PARTIAL + i1.to(tl.int64)[:, None] * 64 + d[None, :], acc1)


@triton.jit
def _wle_partials(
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
    SCALE: tl.constexpr,
    BS_P2: tl.constexpr,
    BN: tl.constexpr,
    NPROG: tl.constexpr,
    TPF: tl.constexpr,
):
    """Exact equal split: the step's tiles, request after request, are cut into NPROG equal contiguous ranges
    [i B / NPROG, (i + 1) B / NPROG); program i walks its range one request segment at a time and writes one partial
    per segment into slot i + request (unique, and a request's slots are contiguous). The program holding a request's
    first tile publishes (first slot, slot count) for the reduce."""
    pid = tl.program_id(0)
    r = tl.arange(0, BS_P2)
    lens = tl.load(SEQ + r, mask=r < num_seqs, other=0).to(tl.int32)
    tiles = tl.cdiv(lens, BN)
    cend = tl.cumsum(tiles, axis=0)
    cstart = cend - tiles
    total = tl.sum(tiles, axis=0).to(tl.int64)
    lo = ((pid * total) // NPROG).to(tl.int32)
    hi = (((pid + 1) * total) // NPROG).to(tl.int32)
    # publish: requests whose first tile lies in [lo, hi) (empty requests: their start lies in some range too)
    own = (cstart >= lo) & (cstart < hi) & (r < num_seqs)
    first_prog = pid
    last_prog = (tl.cdiv(cend.to(tl.int64) * NPROG, total) - 1).to(tl.int32)  # program of the last tile
    count = tl.where(tiles > 0, last_prog - first_prog + 1, 0)
    tl.store(META + 2 * r, first_prog + r, mask=own)
    tl.store(META + 2 * r + 1, count, mask=own)
    if pid == NPROG - 1:  # empty requests starting at the very end (cstart == total) belong to nobody above
        tail = (cstart >= hi) & (r < num_seqs)
        tl.store(META + 2 * r, r, mask=tail)
        tl.store(META + 2 * r + 1, tl.zeros((BS_P2,), tl.int32), mask=tail)
    mr = tl.arange(0, 64)
    d = tl.arange(0, 64)
    nr = tl.arange(0, BN)
    qrel = mr // 8
    head0 = mr % 8
    head1 = 8 + head0
    scale = SCALE * 1.4426950408889634
    if K_SCALE is not None:
        scale *= tl.load(K_SCALE)
    c0 = tl.full((64,), 1.0, tl.float32) * scale
    c1 = tl.full((64,), 1.0, tl.float32) * scale
    seq = tl.sum((cend <= lo).to(tl.int32), axis=0)
    if (lo == hi) & (lo < total):
        # an empty range (fewer tiles than programs) inside request seq's slot range: neutral partial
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
        s0t = tl.sum(tl.where(sel, cstart, 0), axis=0)
        s1t = tl.sum(tl.where(sel, cend, 0), axis=0)
        seg_end = tl.minimum(hi, s1t)
        begin = t - s0t
        end = seg_end - s0t
        context = kvlen - 8
        qrow = seq * 8 + qrel
        q0c = tl.load(Q + qrow[:, None] * q_stride_0 + head0[:, None] * q_stride_1 + d[None, :])
        q1c = tl.load(Q + qrow[:, None] * q_stride_0 + head1[:, None] * q_stride_1 + d[None, :])
        q0c = q0c.to(tl.float32).to(tl.bfloat16)
        q1c = q1c.to(tl.float32).to(tl.bfloat16)
        interior_end = tl.minimum(end, (context + 1) // BN)
        m0 = tl.full((64,), float("-inf"), tl.float32)
        m1 = tl.full((64,), float("-inf"), tl.float32)
        l0 = tl.zeros((64,), tl.float32)
        l1 = tl.zeros((64,), tl.float32)
        acc0 = tl.zeros((64, 64), tl.float32)
        acc1 = tl.zeros((64, 64), tl.float32)
        table_row = TABLE + seq.to(tl.int64) * table_stride
        pos0 = begin * BN + nr
        nxt_blocks = tl.load(table_row + pos0 // PAGE, mask=pos0 < kvlen, other=0)
        for tile in range(begin, interior_end):
            if TPF:
                blocks = nxt_blocks
                pos1 = (tile + 1) * BN + nr
                nxt_blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
            else:
                blocks = tl.load(table_row + (tile * BN + nr) // PAGE)
            acc0, acc1, m0, m1, l0, l1 = _wl_tile(
                acc0, acc1, m0, m1, l0, l1, q0c, q1c, c0, c1, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context,
                kvlen, qrel, BN, PAGE, False,
            )  # fmt: skip
        for tile in range(tl.maximum(begin, interior_end), end):
            pos1 = tile * BN + nr
            blocks = tl.load(table_row + pos1 // PAGE, mask=pos1 < kvlen, other=0)
            acc0, acc1, m0, m1, l0, l1 = _wl_tile(
                acc0, acc1, m0, m1, l0, l1, q0c, q1c, c0, c1, K, V, blocks, tile, kv_s0, kv_s1, nr, d, context,
                kvlen, qrel, BN, PAGE, True,
            )  # fmt: skip
        slot = pid + seq
        i0 = (slot * 16 + head0) * 8 + qrel
        i1 = (slot * 16 + head1) * 8 + qrel
        tl.store(MAXIMUM + i0, m0)
        tl.store(MAXIMUM + i1, m1)
        tl.store(DENOM + i0, l0)
        tl.store(DENOM + i1, l1)
        tl.store(PARTIAL + i0.to(tl.int64)[:, None] * 64 + d[None, :], acc0)
        tl.store(PARTIAL + i1.to(tl.int64)[:, None] * 64 + d[None, :], acc1)
        t = seg_end
        seq += 1


@triton.jit
def _wl_reduce(
    META,
    PARTIAL,
    MAXIMUM,
    DENOM,
    OUT,
    V_SCALE,
    o_stride_0,
    o_stride_1,
    RB: tl.constexpr,
):
    # _vv2_reduce's math, one program per (request, Q head) for its 8 rows, over the request's variable chunk count
    # (global max first, then the weighted sums); a chunk's (head, 8 rows, 64) state is one contiguous 2 KB block
    seq, head = tl.program_id(0), tl.program_id(1)
    start = tl.load(META + 2 * seq)
    n = tl.load(META + 2 * seq + 1)
    segments = tl.arange(0, RB)
    t = tl.arange(0, 8)
    d = tl.arange(0, 64)
    global_max = tl.full((8,), float("-inf"), tl.float32)
    for b in range(0, n, RB):
        ok = b + segments < n
        index = ((start + b + segments) * 16 + head)[:, None] * 8 + t[None, :]  # [RB, 8]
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


def _gqa_verify_splitkv_2kv_worklist(
    q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale, *,
    target=None, min_chunk=None, bn=None, num_warps=None, num_stages=None, tpf=None, lsum=None, wpe=None, nonk=None, exact=None, legacy_splits=0,
    rb=16,
):  # fmt: skip
    """Work-list variant of gqa_verify_splitkv_2kv (same inputs and output)."""
    cfg = _KF_V2WL_CONFIG
    target = target or cfg[0]
    min_chunk = min_chunk or cfg[1]
    bn = bn or cfg[2]
    num_warps = num_warps or cfg[3]
    num_stages = num_stages or cfg[4]
    tpf = cfg[5] if tpf is None else tpf
    lsum = cfg[6] if lsum is None else lsum
    wpe = cfg[7] if wpe is None else wpe
    nonk = cfg[8] if nonk is None else nonk
    exact = cfg[9] if exact is None else exact
    num_seqs = seqused_k.numel()
    heads = q.shape[1]
    assert q.dtype == torch.bfloat16 and k.dtype == v.dtype
    assert q.shape[-1] == HD and heads == 16 and k.shape[2] == HKV and k.shape[1] == 16
    assert (
        q.shape[0] == num_seqs * QL
        and k.stride() == v.stride()
        and k.stride(2) == 64
        and k.stride(3) == 1
        and 0 < num_seqs <= 128
    )
    legacy = legacy_splits > 0
    assert legacy or target > num_seqs
    chunks = num_seqs * legacy_splits if legacy else target
    exact = exact and not legacy
    slots = target + num_seqs if exact else chunks
    bs_p2 = max(16, triton.next_power_of_2(num_seqs))
    scratch = (lambda shape: torch.full(shape, float("nan"), dtype=torch.float32, device=q.device)) if _KF_V2WL_POISON \
        else (lambda shape: torch.empty(shape, dtype=torch.float32, device=q.device))
    partial = scratch((slots, heads, QL, HD))
    maximum = scratch((slots, heads, QL))
    denom = scratch((slots, heads, QL))
    meta = torch.zeros((2 * num_seqs,), dtype=torch.int32, device=q.device)
    if exact:
        _wle_partials[(target,)](
            q, k, v, seqused_k, block_table, partial, maximum, denom, k_descale, meta, num_seqs,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), block_table.stride(0), k.shape[1],
            float(softmax_scale), bs_p2, bn, target, tpf,
            num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=nonk, waves_per_eu=wpe,
        )  # fmt: skip
    else:
        _wl_partials[(chunks,)](
            q, k, v, seqused_k, block_table, partial, maximum, denom, k_descale, meta, num_seqs,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), block_table.stride(0), k.shape[1],
            float(softmax_scale), bs_p2, bn, target, min_chunk, legacy, max(legacy_splits, 1), tpf, lsum,
            num_warps=num_warps, num_stages=num_stages, matrix_instr_nonkdim=nonk, waves_per_eu=wpe,
        )  # fmt: skip
    _wl_reduce[(num_seqs, heads)](
        meta, partial, maximum, denom, out, v_descale, out.stride(0), out.stride(1), rb,
        num_warps=4,
    )  # fmt: skip
    return out


def gqa_verify_splitkv_2kv(q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale, **kwargs):
    """Full-attention verify; the incumbent unless SGLANG_MAINTAINER_KF_V2WL=1 (then the device-planned work list)."""
    global _kf_v2wl_failed
    if not _KF_V2WL or _kf_v2wl_failed:
        return _gqa_verify_splitkv_2kv_incumbent(
            q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale, **kwargs
        )
    num_seqs = seqused_k.numel()
    path = "worklist" if num_seqs >= _KF_V2WL_MIN_SEQS else "incumbent"
    if num_seqs not in _kf_v2wl_logged:
        _kf_v2wl_logged.add(num_seqs)
        _logger.info(
            "KF v2wl full verify: num_seqs=%d path=%s config=%s min_seqs=%d seqlen_dtype=%s",
            num_seqs, path, _KF_V2WL_CONFIG, _KF_V2WL_MIN_SEQS, seqused_k.dtype,
        )  # fmt: skip
    if path == "incumbent":
        return _gqa_verify_splitkv_2kv_incumbent(
            q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale, **kwargs
        )
    try:
        return _gqa_verify_splitkv_2kv_worklist(
            q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale
        )
    except Exception:
        _kf_v2wl_failed = True
        _logger.exception("KF v2wl RAISED: incumbent for the rest of the process (num_seqs=%d)", num_seqs)
        return _gqa_verify_splitkv_2kv_incumbent(
            q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale, **kwargs
        )
