# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/ops/moe/mxfp4_compact_a4_moe.py
# Historical source snapshot; exact original upstream commit was not recorded.
# Modified for the Infera Knowledge release; retained experiment and publication edits.
"""Compact A4W4 MoE experts for small target-verify batches (MXFP4 weights and activations, gfx950).

TP8 / EP8 Muse Spark layout: 32 local experts, top-8 routing, hidden 4096, intermediate 4096, Quark MXFP4
checkpoint weights (per-32 E8M0 scales) used as stored. For M (a multiple of 8, up to MAX_ROWS) rows:

1. ``_prepare_a4``: per-expert route counts -> 16-row block map, and per-row MXFP4 quantization of the input;
2. ``_scatter_a4``: per local expert, rank its routes in token order into its blocks;
3. ``_expert_a4`` (ACT): gate/up ``dot_scaled`` GEMMs, SiLU-and-mul rounded to BF16, MXFP4 re-quantization;
4. ``_expert_a4``: down GEMM into unweighted per-(token, slot) BF16 rows.

``compact_a4_experts`` returns those per-slot rows ``[M * 8, 4096]``; the caller's finalize applies the
per-expert norm and the route-weighted sum. Quark MXFP4 declares dynamic MXFP4 activations, so A4 is the
checkpoint numerics.
"""

import torch
import triton
import triton.language as tl
from aiter.ops.triton._triton_kernels.quant.quant import _mxfp4_quant_op

MAX_ROWS = 1024
BLOCK_M = 16  # BM 32 / 64 give wrong rows and are no faster


@triton.jit
def _prepare_a4(
    X,
    Q,
    QS,
    IDS,
    EXPERT,
    POST,
    FIRST,
    M: tl.constexpr,
    START: tl.constexpr,
    NB: tl.constexpr,
    NBB: tl.constexpr,
    S: tl.constexpr,
    PER_E: tl.constexpr,
    BM: tl.constexpr,
):
    # Program 0: per-expert route counts -> block offsets and the block->expert map; the rank scan and
    # scatter run per expert in _scatter_a4. Programs 1..4M quantize activation rows.
    pid = tl.program_id(0)
    if pid == 0:
        r = tl.arange(0, S)
        e = tl.arange(0, 32)
        ids = tl.load(IDS + r, r < M * 8, other=-1)
        hits = (ids[None, :] == START + e[:, None]) & (r[None, :] < M * 8)
        blocks = tl.cdiv(tl.sum(hits.to(tl.int32), axis=1), BM)
        first = tl.cumsum(blocks, axis=0) - blocks
        b = tl.arange(0, NBB)
        tl.store(EXPERT + b, -1, b < NB)
        tl.store(FIRST + e, first)
        # The later block-map writes may be owned by a different lane than initialization.
        tl.debug_barrier()
        eb = tl.arange(0, PER_E)
        tl.store(
            EXPERT + first[:, None] + eb[None, :],
            e[:, None],
            eb[None, :] < blocks[:, None],
        )
        tl.store(POST, tl.sum(blocks, axis=0) * BM)
    else:
        row = (pid - 1) // 4
        tile = (pid - 1) % 4
        col = tile * 1024 + tl.arange(0, 1024)
        x = tl.load(X + row * 4096 + col).to(tl.float32)
        q, qscale = _mxfp4_quant_op(x[None, :], 1024, 1, 32)
        packed_col = tile * 512 + tl.arange(0, 512)
        scale_col = tile * 32 + tl.arange(0, 32)
        tl.store(Q + row * 2048 + packed_col, tl.reshape(q, (512,)))
        tl.store(QS + row * 128 + scale_col, tl.reshape(qscale, (32,)))


@triton.jit
def _scatter_a4(
    IDS,
    SORTED,
    FIRST,
    M: tl.constexpr,
    START: tl.constexpr,
    S: tl.constexpr,
    PER_E: tl.constexpr,
    BM: tl.constexpr,
):
    # One program per local expert: rank its routes in token order and fill its blocks (sentinel M*8).
    e = tl.program_id(0)
    s = tl.arange(0, S)
    ids = tl.load(IDS + s, s < M * 8, other=-1)
    hit = (ids == START + e) & (s < M * 8)
    rank = tl.cumsum(hit.to(tl.int32), axis=0) - 1
    nslots = tl.cdiv(tl.sum(hit.to(tl.int32), axis=0), BM) * BM
    base = tl.load(FIRST + e) * BM
    c = tl.arange(0, PER_E * BM)
    tl.store(SORTED + base + c, M * 8, c < nslots)
    tl.debug_barrier()
    tl.store(SORTED + base + rank, s, hit)


@triton.jit
def _expert_a4(
    A,
    AS,
    W,
    WS,
    SORTED,
    EXPERT,
    OUT,
    OS,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ACT: tl.constexpr,
    BM: tl.constexpr,
):
    expert_block, n_block = tl.program_id(1), tl.program_id(0)
    expert = tl.load(EXPERT + expert_block)
    if expert >= 0:
        slot = tl.load(SORTED + expert_block * BM + tl.arange(0, BM))
        valid = slot < ROWS
        src = slot // 8 if ACT else slot
        n = n_block * BN + tl.arange(0, BN)
        kp = tl.arange(0, BK // 2)
        ks = tl.arange(0, BK // 32)
        wn: tl.constexpr = 8192 if ACT else 4096
        acc = tl.full((BM, BN), 0, tl.float32)
        if ACT:
            up = tl.full((BM, BN), 0, tl.float32)
        for tile in range(4096 // BK):
            a = tl.load(
                A + src[:, None] * 2048 + tile * (BK // 2) + kp[None, :],
                valid[:, None],
                other=0,
            )
            asc = tl.load(
                AS + src[:, None] * 128 + tile * (BK // 32) + ks[None, :],
                valid[:, None],
                other=127,
            )
            w = tl.load(
                W
                + expert * (wn * 2048)
                + n[None, :] * 2048
                + tile * (BK // 2)
                + kp[:, None]
            )
            ws = tl.load(
                WS
                + expert * (wn * 128)
                + n[:, None] * 128
                + tile * (BK // 32)
                + ks[None, :]
            )
            acc = tl.dot_scaled(a, asc, "e2m1", w, ws, "e2m1", acc)
            if ACT:
                wu = tl.load(
                    W
                    + expert * (wn * 2048)
                    + (n[None, :] + 4096) * 2048
                    + tile * (BK // 2)
                    + kp[:, None]
                )
                wsu = tl.load(
                    WS
                    + expert * (wn * 128)
                    + (n[:, None] + 4096) * 128
                    + tile * (BK // 32)
                    + ks[None, :]
                )
                up = tl.dot_scaled(a, asc, "e2m1", wu, wsu, "e2m1", up)
        if ACT:
            activated = (acc * tl.sigmoid(acc) * up).to(tl.bfloat16).to(tl.float32)
            q, s = _mxfp4_quant_op(activated, BN, BM, 32)
            pn = n_block * (BN // 2) + tl.arange(0, BN // 2)
            sn = n_block * (BN // 32) + tl.arange(0, BN // 32)
            tl.store(OUT + slot[:, None] * 2048 + pn[None, :], q, valid[:, None])
            tl.store(OS + slot[:, None] * 128 + sn[None, :], s, valid[:, None])
        else:
            # Preserve the BF16 per-slot boundary before the Muse finalizer.
            tl.store(OUT + slot[:, None] * 4096 + n[None, :], acc, valid[:, None])


def compact_a4_applies(m: int, h: int, w13, w2, s13, s2) -> bool:
    return (
        0 < m <= MAX_ROWS
        and m % 8 == 0
        and h == 4096
        and w13.shape == (32, 8192, 2048)
        and w2.shape == (32, 4096, 2048)
        and s13.shape == (32, 8192, 128)
        and s2.shape == (32, 4096, 128)
        and all(
            t.dtype == torch.uint8 and t.is_contiguous() for t in (w13, w2, s13, s2)
        )
    )


def _compact_a4_experts_incumbent(x, ids, w13, w2, s13, s2, *, local_start):
    """Per-(token, slot) expert outputs BF16 [M * 8, 4096] for the 32 local experts starting at ``local_start``."""
    m, h = x.shape
    if not (
        compact_a4_applies(m, h, w13, w2, s13, s2)
        and x.dtype == torch.bfloat16
        and ids.shape == (m, 8)
    ):
        raise ValueError(
            f"A4 requires M a multiple of 8 up to {MAX_ROWS}, native TP8 local32 checkpoint weights"
        )
    bm = BLOCK_M
    rows, cap = m * 8, m * 8 + 32 * (bm - 1)
    nb = triton.cdiv(cap, bm)
    sid = torch.empty(cap, device=x.device, dtype=torch.int32)
    eid = torch.empty(nb, device=x.device, dtype=torch.int32)
    post = torch.empty(1, device=x.device, dtype=torch.int32)
    q = torch.empty((m, 2048), device=x.device, dtype=torch.uint8)
    qs = torch.empty((m, 128), device=x.device, dtype=torch.uint8)
    inter = torch.empty((rows, 2048), device=x.device, dtype=torch.uint8)
    inter_scale = torch.empty((rows, 128), device=x.device, dtype=torch.uint8)
    y = torch.empty((rows, h), device=x.device, dtype=torch.bfloat16)
    first = torch.empty(32, device=x.device, dtype=torch.int32)
    s_pow2, per_e = (
        triton.next_power_of_2(rows),
        triton.next_power_of_2(triton.cdiv(rows, bm)),
    )
    _prepare_a4[(1 + m * 4,)](
        x,
        q,
        qs,
        ids,
        eid,
        post,
        first,
        m,
        local_start,
        nb,
        triton.next_power_of_2(nb),
        s_pow2,
        per_e,
        bm,
        num_warps=4,
    )
    _scatter_a4[(32,)](ids, sid, first, m, local_start, s_pow2, per_e, bm, num_warps=4)
    grid = (4096 // 64, nb)
    options = dict(num_warps=4, num_stages=2, matrix_instr_nonkdim=16)
    _expert_a4[grid](
        q,
        qs,
        w13,
        s13,
        sid,
        eid,
        inter,
        inter_scale,
        rows,
        64,
        512,
        True,
        bm,
        **options,
    )
    _expert_a4[grid](
        inter, inter_scale, w2, s2, sid, eid, y, y, rows, 64, 512, False, bm, **options
    )
    return y


# ---------------------------------------------------------------------------------------------------------------------
# archive gemm-a4g: several 16-row blocks of one expert per weight sweep (AKLR@9a296161 flydsl-kernel-optimization moe/INDEX.md,
# "m 64-4096 with 33 local experts: several row tiles of one expert per weight sweep"). Default off: with
# SGLANG_MAINTAINER_GEMM_A4G unset, compact_a4_experts is the incumbent function above, unchanged.
# The routing / sort (16-row blocks, token order per expert) is the incumbent's; a group map built in the same
# prepare launch lists, per expert, runs of up to G consecutive blocks; one program per (N tile, group) streams the
# expert's weight tile once for all rows of the group (tile M = 16 * G). Per-row math and K order are unchanged.
# ---------------------------------------------------------------------------------------------------------------------
import logging as _logging
import os as _os

_log = _logging.getLogger(__name__)
_A4G = _os.environ.get("SGLANG_MAINTAINER_GEMM_A4G", "") not in ("", "0")
_a4g_logged: set = set()
# (G, BN_gate_up, BK_gate_up, warps_gate_up, stages_gate_up, BN_down, BK_down, warps_down, stages_down) by rows M,
# from graph-replay sweeps with the served routing (W/gemm/results/a6-grid-lo, a7-grid-hi): two rows per group below
# M 704, four rows per group (gate/up N tile 128) from M 704.
A4G_SMALL = (2, 64, 512, 4, 2, 64, 512, 4, 2)
A4G_LARGE = (4, 128, 512, 4, 2, 64, 512, 4, 2)
A4G_SPLIT_M = 704
# Below this many rows the grouped path did not beat the incumbent on every sampled rank (M 8..256: up to +7 %,
# W/gemm/results/v1-on-lo), so those calls keep the incumbent kernels even with the switch on.
A4G_MIN_M = 320


def a4g_config(m: int) -> tuple:
    return A4G_SMALL if m < A4G_SPLIT_M else A4G_LARGE


@triton.jit
def _prepare_a4g(
    X,
    Q,
    QS,
    IDS,
    EXPERT,
    POST,
    FIRST,
    GEXP,
    GB0,
    GNB,
    M: tl.constexpr,
    START: tl.constexpr,
    NB: tl.constexpr,
    NBB: tl.constexpr,
    S: tl.constexpr,
    PER_E: tl.constexpr,
    BM: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NGB: tl.constexpr,
    PER_EG: tl.constexpr,
):
    # As _prepare_a4, plus the group map: per expert, groups of up to G consecutive blocks.
    pid = tl.program_id(0)
    if pid == 0:
        r = tl.arange(0, S)
        e = tl.arange(0, 32)
        ids = tl.load(IDS + r, r < M * 8, other=-1)
        hits = (ids[None, :] == START + e[:, None]) & (r[None, :] < M * 8)
        blocks = tl.cdiv(tl.sum(hits.to(tl.int32), axis=1), BM)
        first = tl.cumsum(blocks, axis=0) - blocks
        groups = tl.cdiv(blocks, G)
        gfirst = tl.cumsum(groups, axis=0) - groups
        b = tl.arange(0, NBB)
        tl.store(EXPERT + b, -1, b < NB)
        g = tl.arange(0, NGB)
        tl.store(GEXP + g, -1, g < NG)
        tl.store(FIRST + e, first)
        tl.debug_barrier()
        eb = tl.arange(0, PER_E)
        tl.store(
            EXPERT + first[:, None] + eb[None, :],
            e[:, None],
            eb[None, :] < blocks[:, None],
        )
        eg = tl.arange(0, PER_EG)
        gmask = eg[None, :] < groups[:, None]
        tl.store(GEXP + gfirst[:, None] + eg[None, :], e[:, None], gmask)
        tl.store(GB0 + gfirst[:, None] + eg[None, :], first[:, None] + eg[None, :] * G, gmask)
        tl.store(
            GNB + gfirst[:, None] + eg[None, :],
            tl.minimum(blocks[:, None] - eg[None, :] * G, G),
            gmask,
        )
        tl.store(POST, tl.sum(blocks, axis=0) * BM)
    else:
        row = (pid - 1) // 4
        tile = (pid - 1) % 4
        col = tile * 1024 + tl.arange(0, 1024)
        x = tl.load(X + row * 4096 + col).to(tl.float32)
        q, qscale = _mxfp4_quant_op(x[None, :], 1024, 1, 32)
        packed_col = tile * 512 + tl.arange(0, 512)
        scale_col = tile * 32 + tl.arange(0, 32)
        tl.store(Q + row * 2048 + packed_col, tl.reshape(q, (512,)))
        tl.store(QS + row * 128 + scale_col, tl.reshape(qscale, (32,)))


@triton.jit
def _expert_a4g(
    A,
    AS,
    W,
    WS,
    SORTED,
    GEXP,
    GB0,
    GNB,
    OUT,
    OS,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ACT: tl.constexpr,
    BM: tl.constexpr,
    G: tl.constexpr,
):
    group, n_block = tl.program_id(1), tl.program_id(0)
    expert = tl.load(GEXP + group)
    if expert >= 0:
        b0 = tl.load(GB0 + group)
        nb = tl.load(GNB + group)
        r = tl.arange(0, BM * G)
        slot = tl.load(SORTED + b0 * BM + r, r < nb * BM, other=ROWS)
        valid = slot < ROWS
        src = slot // 8 if ACT else slot
        n = n_block * BN + tl.arange(0, BN)
        kp = tl.arange(0, BK // 2)
        ks = tl.arange(0, BK // 32)
        wn: tl.constexpr = 8192 if ACT else 4096
        acc = tl.full((BM * G, BN), 0, tl.float32)
        if ACT:
            up = tl.full((BM * G, BN), 0, tl.float32)
        for tile in range(4096 // BK):
            a = tl.load(
                A + src[:, None] * 2048 + tile * (BK // 2) + kp[None, :],
                valid[:, None],
                other=0,
            )
            asc = tl.load(
                AS + src[:, None] * 128 + tile * (BK // 32) + ks[None, :],
                valid[:, None],
                other=127,
            )
            w = tl.load(
                W
                + expert * (wn * 2048)
                + n[None, :] * 2048
                + tile * (BK // 2)
                + kp[:, None]
            )
            ws = tl.load(
                WS
                + expert * (wn * 128)
                + n[:, None] * 128
                + tile * (BK // 32)
                + ks[None, :]
            )
            acc = tl.dot_scaled(a, asc, "e2m1", w, ws, "e2m1", acc)
            if ACT:
                wu = tl.load(
                    W
                    + expert * (wn * 2048)
                    + (n[None, :] + 4096) * 2048
                    + tile * (BK // 2)
                    + kp[:, None]
                )
                wsu = tl.load(
                    WS
                    + expert * (wn * 128)
                    + (n[:, None] + 4096) * 128
                    + tile * (BK // 32)
                    + ks[None, :]
                )
                up = tl.dot_scaled(a, asc, "e2m1", wu, wsu, "e2m1", up)
        if ACT:
            activated = (acc * tl.sigmoid(acc) * up).to(tl.bfloat16).to(tl.float32)
            q, s = _mxfp4_quant_op(activated, BN, BM * G, 32)
            pn = n_block * (BN // 2) + tl.arange(0, BN // 2)
            sn = n_block * (BN // 32) + tl.arange(0, BN // 32)
            tl.store(OUT + slot[:, None] * 2048 + pn[None, :], q, valid[:, None])
            tl.store(OS + slot[:, None] * 128 + sn[None, :], s, valid[:, None])
        else:
            tl.store(OUT + slot[:, None] * 4096 + n[None, :], acc, valid[:, None])


def compact_a4_experts_grouped(x, ids, w13, w2, s13, s2, *, local_start, cfg=None):
    """Same contract as the incumbent compact_a4_experts; cfg = (G, BN1, BK1, W1, S1, BN2, BK2, W2, S2)."""
    m, h = x.shape
    if not (
        compact_a4_applies(m, h, w13, w2, s13, s2)
        and x.dtype == torch.bfloat16
        and ids.shape == (m, 8)
    ):
        raise ValueError(
            f"A4 requires M a multiple of 8 up to {MAX_ROWS}, native TP8 local32 checkpoint weights"
        )
    g, bn1, bk1, nw1, ns1, bn2, bk2, nw2, ns2 = cfg or a4g_config(m)
    bm = BLOCK_M
    rows, cap = m * 8, m * 8 + 32 * (bm - 1)
    nb = triton.cdiv(cap, bm)
    ng = triton.cdiv(nb, g) + 32
    sid = torch.empty(cap, device=x.device, dtype=torch.int32)
    eid = torch.empty(nb, device=x.device, dtype=torch.int32)
    gexp = torch.empty(ng, device=x.device, dtype=torch.int32)
    gb0 = torch.empty(ng, device=x.device, dtype=torch.int32)
    gnb = torch.empty(ng, device=x.device, dtype=torch.int32)
    post = torch.empty(1, device=x.device, dtype=torch.int32)
    q = torch.empty((m, 2048), device=x.device, dtype=torch.uint8)
    qs = torch.empty((m, 128), device=x.device, dtype=torch.uint8)
    inter = torch.empty((rows, 2048), device=x.device, dtype=torch.uint8)
    inter_scale = torch.empty((rows, 128), device=x.device, dtype=torch.uint8)
    y = torch.empty((rows, h), device=x.device, dtype=torch.bfloat16)
    first = torch.empty(32, device=x.device, dtype=torch.int32)
    s_pow2, per_e = (
        triton.next_power_of_2(rows),
        triton.next_power_of_2(triton.cdiv(rows, bm)),
    )
    _prepare_a4g[(1 + m * 4,)](
        x, q, qs, ids, eid, post, first, gexp, gb0, gnb,
        m, local_start, nb, triton.next_power_of_2(nb), s_pow2, per_e, bm,
        g, ng, triton.next_power_of_2(ng), triton.next_power_of_2(triton.cdiv(per_e, g)),
        num_warps=4,
    )
    _scatter_a4[(32,)](ids, sid, first, m, local_start, s_pow2, per_e, bm, num_warps=4)
    _expert_a4g[(4096 // bn1, ng)](
        q, qs, w13, s13, sid, gexp, gb0, gnb, inter, inter_scale, rows, bn1, bk1, True, bm, g,
        num_warps=nw1, num_stages=ns1, matrix_instr_nonkdim=16,
    )
    _expert_a4g[(4096 // bn2, ng)](
        inter, inter_scale, w2, s2, sid, gexp, gb0, gnb, y, y, rows, bn2, bk2, False, bm, g,
        num_warps=nw2, num_stages=ns2, matrix_instr_nonkdim=16,
    )
    return y


def compact_a4_experts(x, ids, w13, w2, s13, s2, *, local_start):
    """Per-(token, slot) expert outputs BF16 [M * 8, 4096] for the 32 local experts starting at ``local_start``."""
    m = x.shape[0]
    if not _A4G or m < A4G_MIN_M:
        return _compact_a4_experts_incumbent(x, ids, w13, w2, s13, s2, local_start=local_start)
    if m not in _a4g_logged:
        _a4g_logged.add(m)
        _log.info("archive gemm-a4g compact A4: rows=%d cfg=%s", m, a4g_config(m))
    return compact_a4_experts_grouped(x, ids, w13, w2, s13, s2, local_start=local_start)
