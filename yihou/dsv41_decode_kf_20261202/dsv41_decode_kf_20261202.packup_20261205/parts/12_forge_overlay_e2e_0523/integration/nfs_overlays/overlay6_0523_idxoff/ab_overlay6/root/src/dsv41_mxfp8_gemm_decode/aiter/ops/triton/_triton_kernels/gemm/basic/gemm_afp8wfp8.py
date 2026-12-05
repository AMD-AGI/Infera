# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

_gemm_afp8wfp8_repr = make_kernel_repr(
    "_gemm_afp8wfp8_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "A_SCALE_K_GROUP",
        "B_SCALE_N_GROUP",
        "B_SCALE_K_GROUP",
        "FUSED_SPLITS",
        "N_FIRST",
        "num_warps",
        "num_stages",
        "waves_per_eu",
        "matrix_instr_nonkdim",
        "cache_modifier",
        "NUM_KSPLIT",
        "SPLITK_BLOCK_SIZE",
    ],
)


@triton.heuristics(
    {
        "EVEN_K": lambda args: (args["K"] % args["BLOCK_SIZE_K"] == 0),
        "BROADCAST_A": lambda args: args["M"] == 1,
    }
)
@triton.jit(repr=_gemm_afp8wfp8_repr)
def _gemm_afp8wfp8_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scales_ptr,
    b_scales_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    A_SCALE_K_GROUP: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    BROADCAST_A: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
    waves_per_eu: tl.constexpr,
    matrix_instr_nonkdim: tl.constexpr,
    cache_modifier: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    B_SCALE_N_GROUP: tl.constexpr = 128,
    B_SCALE_K_GROUP: tl.constexpr = 128,
    N_FIRST: tl.constexpr = False,
    FUSED_SPLITS: tl.constexpr = 1,
    ws_ptr=None,
    cnt_ptr=None,
    CNT_STRIDE: tl.constexpr = 1,
):
    """
    Kernel for computing the matmul C = A x B.
    A and B inputs are FP8 e4m3 (1 byte per element).
    A_scales are e8m0 (uint8) with shape (M, K // A_SCALE_K_GROUP), where
    A_SCALE_K_GROUP is 32 for MX activations or 128 for blockscale activations;
    coarser-than-32 scales are broadcast to the 32-element groups tl.dot_scaled
    requires. The caller folds a transposed scale buffer into stride_asm /
    stride_ask, so both layouts are handled here identically.
    B_scales are stored compact e8m0 (uint8) with shape (ceil(N / B_SCALE_N_GROUP), K // B_SCALE_K_GROUP),
    representing configurable weight blocks. Broadcast inside kernel to (N, K // 32).
    A has shape (M, K), B has shape (K, N) and C has shape (M, N).
    Output dtype is determined by c_ptr (bf16, fp16, or fp32).
    When NUM_KSPLIT > 1, K is split into NUM_KSPLIT partitions of
    SPLITK_BLOCK_SIZE elements and the partial result for partition pid_k is
    written to c_ptr + pid_k * stride_ck; a downstream reduce kernel sums them.
    With FUSED_SPLITS > 1, the last CTA combines FP32 partials in this launch.
    """

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)
    tl.assume(stride_asm > 0)
    tl.assume(stride_ask > 0)
    tl.assume(stride_bsk > 0)
    tl.assume(stride_bsn > 0)

    GRID_MN = tl.cdiv(M, BLOCK_SIZE_M) * tl.cdiv(N, BLOCK_SIZE_N)

    pid_unified = tl.program_id(axis=0)
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if FUSED_SPLITS > 1:
        pid_m, pid_n, tile, pid_k = _tile_on_xcd(N, BLOCK_SIZE_N, FUSED_SPLITS)
        if pid_m * BLOCK_SIZE_M >= M:
            return
    elif N_FIRST:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    elif NUM_KSPLIT == 1:
        pid = remap_xcd(pid, GRID_MN, NUM_XCDS=NUM_XCDS)
        pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    # Scale group sizes
    SCALE_GROUP_SIZE: tl.constexpr = 32  # A: per 32 elements along K
    tl.static_assert(BLOCK_SIZE_K >= 64 and BLOCK_SIZE_K % 32 == 0)
    tl.static_assert(SPLITK_BLOCK_SIZE % BLOCK_SIZE_K == 0)

    if (pid_k * SPLITK_BLOCK_SIZE) < K:
        # K-block iteration range for this split (absolute block indices).
        num_k_iter = tl.cdiv(SPLITK_BLOCK_SIZE, BLOCK_SIZE_K)

        # Create pointers for first block of A and B input matrices. The K
        # offset is the absolute start of this split's K range.
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = pid_k * SPLITK_BLOCK_SIZE + offs_k
        # Preserve the original M=1 broadcast layout; other tiles use masked
        # rows rather than runtime modulo, avoiding repeated padded loads.
        if BROADCAST_A:
            offs_am = tl.full((BLOCK_SIZE_M,), 0, tl.int32)
        else:
            offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )

        # A-scale row offsets. The K index is computed per-iteration below from
        # absolute K, so a scale group coarser than 32 is simply read by several
        # of the 32-element groups (and split-K addresses the right group).
        offs_asm = offs_am * stride_asm

        # Compact weight scales are broadcast by their logical N/K groups.
        # K indices are computed per-iteration below
        # using absolute K (so split-K naturally addresses the right b-scale block).
        offs_bsn = offs_bn // B_SCALE_N_GROUP  # (BLOCK_SIZE_N,)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        offs_scale_k_a = tl.arange(0, BLOCK_SIZE_K // SCALE_GROUP_SIZE)

        for k in range(
            pid_k * num_k_iter,
            tl.minimum((pid_k + 1) * num_k_iter, tl.cdiv(K, BLOCK_SIZE_K)),
        ):
            # K base for this iteration (in elements, absolute).
            k_base = k * BLOCK_SIZE_K

            # ---- Load A scales (BLOCK_SIZE_M, BLOCK_SIZE_K // 32) ----
            offs_ask = (k_base // SCALE_GROUP_SIZE + offs_scale_k_a) // (
                A_SCALE_K_GROUP // SCALE_GROUP_SIZE
            )  # (BLOCK_SIZE_K // 32,)
            a_scale_ptrs = (
                a_scales_ptr + offs_asm[:, None] + offs_ask[None, :] * stride_ask
            )
            if EVEN_K:
                a_scales = tl.load(a_scale_ptrs, mask=offs_am[:, None] < M, other=0)
            else:
                a_scale_mask = offs_scale_k_a[None, :] < (
                    K // SCALE_GROUP_SIZE - k * (BLOCK_SIZE_K // SCALE_GROUP_SIZE)
                )
                a_scales = tl.load(
                    a_scale_ptrs, mask=a_scale_mask & (offs_am[:, None] < M), other=0
                )

            # ---- Load and broadcast B scales (BLOCK_SIZE_N, BLOCK_SIZE_K // 32) ----
            offs_bsk = (k_base // SCALE_GROUP_SIZE + offs_scale_k_a) // (
                B_SCALE_K_GROUP // SCALE_GROUP_SIZE
            )  # (BLOCK_SIZE_K // 32,)
            b_scale_ptrs = (
                b_scales_ptr
                + offs_bsn[:, None] * stride_bsn
                + offs_bsk[None, :] * stride_bsk
            )
            if EVEN_K:
                b_scales = tl.load(
                    b_scale_ptrs,
                    mask=offs_bn[:, None] < N,
                    other=0,
                    cache_modifier=cache_modifier,
                )
            else:
                # OOB along K: load with the same mask as a-scales
                b_scale_mask = offs_scale_k_a[None, :] < (
                    K // SCALE_GROUP_SIZE - k * (BLOCK_SIZE_K // SCALE_GROUP_SIZE)
                )
                b_scales = tl.load(
                    b_scale_ptrs,
                    mask=b_scale_mask & (offs_bn[:, None] < N),
                    other=0,
                    cache_modifier=cache_modifier,
                )

            # ---- Load A, B data ----
            if EVEN_K:
                a = tl.load(a_ptrs, mask=offs_am[:, None] < M, other=0.0)
                b = tl.load(
                    b_ptrs,
                    mask=offs_bn[None, :] < N,
                    other=0.0,
                    cache_modifier=cache_modifier,
                )
            else:
                a = tl.load(
                    a_ptrs,
                    mask=(offs_k[None, :] < K - k * BLOCK_SIZE_K)
                    & (offs_am[:, None] < M),
                    other=0.0,
                )
                b = tl.load(
                    b_ptrs,
                    mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K)
                    & (offs_bn[None, :] < N),
                    other=0.0,
                    cache_modifier=cache_modifier,
                )

            accumulator = tl.dot_scaled(
                a, a_scales, "e4m3", b, b_scales, "e4m3", accumulator
            )

            # Advance the ptrs to the next K block (scale ptrs are rebuilt from
            # absolute K each iteration).
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        c = accumulator.to(c_ptr.type.element_ty)

        # Write back the block of the output matrix C with masks. For
        # NUM_KSPLIT > 1, each pid_k writes to a separate slab of c_ptr.
        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        c_ptrs = (
            c_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
            + pid_k.to(tl.int64) * stride_ck
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if FUSED_SPLITS > 1:
            _sum_splits_on_xcd(
                accumulator,
                c_ptrs,
                c_mask,
                ws_ptr + tile * (FUSED_SPLITS * BLOCK_SIZE_M * BLOCK_SIZE_N),
                cnt_ptr + tile * CNT_STRIDE,
                pid_k,
                M - pid_m * BLOCK_SIZE_M,
                FUSED_SPLITS,
            )
        else:
            tl.store(c_ptrs, c, mask=c_mask)


_gemm_afp8wfp8_packed_repr = make_kernel_repr(
    "_gemm_afp8wfp8_packed_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "K_PACK",
        "A_SCALE_K_GROUP",
        "B_SCALE_N_GROUP",
        "B_SCALE_K_GROUP",
        "SPLITK_BLOCK_SIZE",
        "FUSED_SPLITS",
        "B_CACHE_MODIFIER",
        "N",
        "K",
        "LAUNCH_OPTIONS",
    ],
)


@triton.jit
def _tile_on_xcd(N: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, SPLITS: tl.constexpr):
    """(pid_m, pid_n, tile, split) of a 1D grid, all splits of a tile on one XCD.

    CTAs go to XCDs by pid % 8, a multiple of every gfx950 XCD count.
    """
    pid = tl.program_id(0)
    tile = (pid // 8 // SPLITS) * 8 + pid % 8
    grid_n: tl.constexpr = (N + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
    return tile // grid_n, tile % grid_n, tile, pid // 8 % SPLITS


@triton.jit
def _sum_splits_on_xcd(
    partial, c_ptrs, mask, slot, counter, split, rows, SPLITS: tl.constexpr
):
    """The tile's last CTA to arrive sums its splits in split order.

    The splits share one XCD's L2, so a completed store is visible without an
    agent-scope release and its L2 writeback. Only the tile's `rows` real rows
    are published and read back; padding rows are never written to C.
    """
    BM: tl.constexpr = partial.shape[0]
    BN: tl.constexpr = partial.shape[1]
    row = tl.arange(0, BM)[:, None]
    local = row * BN + tl.arange(0, BN)[None, :]
    live = row < rows
    tl.store(slot + split * BM * BN + local, partial, mask=live)
    # debug_barrier is a bare s_barrier: drain this wave's stores first.
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,v", [split], dtype=tl.int32, is_pure=False, pack=1
    )
    tl.debug_barrier()
    if tl.atomic_add(counter, 1, sem="acq_rel", scope="cta") == SPLITS - 1:
        total = tl.zeros((BM, BN), tl.float32)
        for s in tl.static_range(SPLITS):
            # .cv skips this CU's L1, which never saw the other splits.
            total += tl.load(
                slot + s * BM * BN + local, mask=live, other=0.0, cache_modifier=".cv"
            )
        tl.store(c_ptrs, total.to(c_ptrs.dtype.element_ty), mask)
        tl.store(counter, 0)


@triton.jit(repr=_gemm_afp8wfp8_packed_repr, do_not_specialize=["M"])
def _gemm_afp8wfp8_packed_kernel(
    a_ptr,
    b_ptr,
    a_scale_ptr,
    b_scale_ptr,
    c_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    K_PACK: tl.constexpr,
    LAUNCH_OPTIONS: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    stride_ck,
    SPLITK_BLOCK_SIZE: tl.constexpr = 0,
    FUSED_SPLITS: tl.constexpr = 1,
    B_CACHE_MODIFIER: tl.constexpr = None,
    A_SCALE_K_GROUP: tl.constexpr = 32,
    B_SCALE_N_GROUP: tl.constexpr = 32,
    B_SCALE_K_GROUP: tl.constexpr = 32,
    NUM_KSPLIT: tl.constexpr = 1,
    CNT_STRIDE: tl.constexpr = 1,
):
    """Small-M E4M3 GEMM with K panels packed into MFMA rows/columns.

    Each packed row/column retains its own E8M0 scales. Only matching panel
    pairs contribute to the output; cross-panel products are discarded. One
    CTA owns the K reduction, or with FUSED_SPLITS > 1 one SPLITK_BLOCK_SIZE
    of it, summed in this launch. BLOCK_SIZE_M is an unpacked token tile,
    independent of runtime M. B_CACHE_MODIFIER applies to the weight and
    weight-scale loads.
    """
    tl.static_assert(K_PACK == 1 or K_PACK == 2 or K_PACK == 4)
    tl.static_assert(BLOCK_SIZE_M * K_PACK >= 16)
    tl.static_assert(BLOCK_SIZE_K >= 128 and BLOCK_SIZE_K % 32 == 0)
    STEP: tl.constexpr = BLOCK_SIZE_K * K_PACK
    tl.static_assert(SPLITK_BLOCK_SIZE % STEP == 0)
    if FUSED_SPLITS > 1:
        tl.static_assert(SPLITK_BLOCK_SIZE % STEP == 0)
        pid_m, pid_n, tile, split = _tile_on_xcd(N, BLOCK_SIZE_N, FUSED_SPLITS)
        if pid_m * BLOCK_SIZE_M >= M:
            return
        start = split * SPLITK_BLOCK_SIZE
        stop = tl.minimum(start + SPLITK_BLOCK_SIZE, K)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if NUM_KSPLIT == 1:
            # Preserve a compile-time trip count for the common unsplit path.
            split = 0
            start = 0
            stop = K
        else:
            split = tl.program_id(2)
            start = split * SPLITK_BLOCK_SIZE
            stop = tl.minimum(start + SPLITK_BLOCK_SIZE, K)
    rows = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M * K_PACK) // K_PACK
    a_panel = tl.arange(0, BLOCK_SIZE_M * K_PACK) % K_PACK
    cols = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N * K_PACK) // K_PACK
    b_panel = tl.arange(0, BLOCK_SIZE_N * K_PACK) % K_PACK
    ks = tl.arange(0, BLOCK_SIZE_K)
    gs = tl.arange(0, BLOCK_SIZE_K // 32)
    groups: tl.constexpr = K // 32
    accumulator = tl.zeros((BLOCK_SIZE_M * K_PACK, BLOCK_SIZE_N * K_PACK), tl.float32)
    for base in range(start, stop, STEP):
        ak = base + a_panel[:, None] * BLOCK_SIZE_K + ks[None, :]
        bk = base + b_panel[:, None] * BLOCK_SIZE_K + ks[None, :]
        a = tl.load(
            a_ptr + rows[:, None] * stride_am + ak * stride_ak,
            (rows[:, None] < M) & (ak < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + cols[:, None] * stride_bn + bk * stride_bk,
            (cols[:, None] < N) & (bk < K),
            other=0.0,
            cache_modifier=B_CACHE_MODIFIER,
        )
        ag = base // 32 + a_panel[:, None] * (BLOCK_SIZE_K // 32) + gs[None, :]
        bg = base // 32 + b_panel[:, None] * (BLOCK_SIZE_K // 32) + gs[None, :]
        a_code = tl.load(
            a_scale_ptr
            + rows[:, None] * stride_asm
            + (ag // (A_SCALE_K_GROUP // 32)) * stride_ask,
            (rows[:, None] < M) & (ag < groups),
            other=0,
        )
        b_code = tl.load(
            b_scale_ptr
            + (cols[:, None] // B_SCALE_N_GROUP) * stride_bsn
            + (bg // (B_SCALE_K_GROUP // 32)) * stride_bsk,
            (cols[:, None] < N) & (bg < groups),
            other=0,
            cache_modifier=B_CACHE_MODIFIER,
        )
        accumulator = tl.dot_scaled(
            a, a_code, "e4m3", b.T, b_code, "e4m3", acc=accumulator
        )
    panels = accumulator.reshape(BLOCK_SIZE_M, K_PACK, BLOCK_SIZE_N, K_PACK).trans(
        0, 2, 1, 3
    )
    pair = tl.arange(0, K_PACK)
    diagonal = tl.where(
        pair[None, None, :, None] == pair[None, None, None, :], panels, 0.0
    )
    output = tl.sum(tl.sum(diagonal, 3), 2)
    row = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    col = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = (
        c_ptr + row[:, None] * stride_cm + col[None, :] * stride_cn + split * stride_ck
    )
    mask = (row[:, None] < M) & (col[None, :] < N)
    if FUSED_SPLITS > 1:
        _sum_splits_on_xcd(
            output,
            c_ptrs,
            mask,
            ws_ptr + tile * (FUSED_SPLITS * BLOCK_SIZE_M * BLOCK_SIZE_N),
            cnt_ptr + tile * CNT_STRIDE,
            split,
            M - pid_m * BLOCK_SIZE_M,
            FUSED_SPLITS,
        )
    else:
        tl.store(c_ptrs, output, mask)


_gemm_afp8wfp8_preshuffle_repr = make_kernel_repr(
    "_gemm_afp8wfp8_preshuffle_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_N",
        "BLOCK_SIZE_K",
        "GROUP_SIZE_M",
        "A_SCALE_K_GROUP",
        "num_warps",
        "num_stages",
        "waves_per_eu",
        "matrix_instr_nonkdim",
        "cache_modifier",
        "NUM_KSPLIT",
        "SPLITK_BLOCK_SIZE",
    ],
)


@triton.heuristics(
    {
        "EVEN_K": lambda args: (args["K"] % args["BLOCK_SIZE_K"] == 0),
    }
)
@triton.jit(repr=_gemm_afp8wfp8_preshuffle_repr)
def _gemm_afp8wfp8_preshuffle_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    a_scales_ptr,
    b_scales_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_ck,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    A_SCALE_K_GROUP: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
    waves_per_eu: tl.constexpr,
    matrix_instr_nonkdim: tl.constexpr,
    cache_modifier: tl.constexpr,
    NUM_XCDS: tl.constexpr,
):
    """
    Preshuffle variant of _gemm_afp8wfp8_kernel. Weight tensor has been shuffled
    via aiter.ops.shuffle.shuffle_weight(layout=(16, 16)) so that 16-row N tiles
    are interleaved with their 32-col K chunks in storage. The kernel loads the
    shuffled tile in storage order (BLOCK_SIZE_N // 16, BLOCK_SIZE_K * 16) then
    reshape+permute+trans inside the kernel to restore logical (K, N) layout
    before tl.dot_scaled. Scales remain in the unshuffled compact 128x128 layout.
    When NUM_KSPLIT > 1, K is split into NUM_KSPLIT partitions of
    SPLITK_BLOCK_SIZE elements; each pid_k writes to c_ptr + pid_k * stride_ck.
    """

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)
    tl.assume(stride_asm > 0)
    tl.assume(stride_ask > 0)
    tl.assume(stride_bsk > 0)
    tl.assume(stride_bsn > 0)

    GRID_MN = tl.cdiv(M, BLOCK_SIZE_M) * tl.cdiv(N, BLOCK_SIZE_N)

    pid_unified = tl.program_id(axis=0)
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    if NUM_KSPLIT == 1:
        pid = remap_xcd(pid, GRID_MN, NUM_XCDS=NUM_XCDS)
        pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    SCALE_GROUP_SIZE: tl.constexpr = 32  # A: per-32 along K
    B_SCALE_K_GROUP: tl.constexpr = 128  # B compact: per-128 along K
    B_SCALE_N_GROUP: tl.constexpr = 128  # B compact: per-128 along N

    if (pid_k * SPLITK_BLOCK_SIZE) < K:
        num_k_iter = tl.cdiv(SPLITK_BLOCK_SIZE, BLOCK_SIZE_K)

        # A pointers (offset by this split's K start).
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = pid_k * SPLITK_BLOCK_SIZE + offs_k
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )

        # B pointers for preshuffled layout. The shuffled storage is viewed as
        # (N // 16, K * 16) elements. pid_n indexes BLOCK_SIZE_N // 16 N-tiles per
        # step; the K dimension is expanded by 16x in byte addresses. The split
        # offsets the K-byte axis by pid_k * SPLITK_BLOCK_SIZE * 16.
        offs_bn_shuffle = pid_n * (BLOCK_SIZE_N // 16) + tl.arange(
            0, BLOCK_SIZE_N // 16
        )
        offs_k_shuffle_arr = tl.arange(0, BLOCK_SIZE_K * 16)
        offs_k_shuffle = pid_k * SPLITK_BLOCK_SIZE * 16 + offs_k_shuffle_arr
        b_ptrs = b_ptr + (
            offs_bn_shuffle[:, None] * stride_bn + offs_k_shuffle[None, :] * stride_bk
        )

        # A-scale row offsets. The K index is computed per-iteration below from
        # absolute K, so a scale group coarser than 32 is simply read by several
        # of the 32-element groups (and split-K addresses the right group).
        offs_asm = offs_am * stride_asm

        # B-scale pointers: compact (N // 128, K // 128). The N index needs the
        # ORIGINAL (logical) row, not the shuffled row index.
        offs_bn_logical = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
        offs_bsn = offs_bn_logical // B_SCALE_N_GROUP

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        offs_scale_k_a = tl.arange(0, BLOCK_SIZE_K // SCALE_GROUP_SIZE)

        for k in range(pid_k * num_k_iter, (pid_k + 1) * num_k_iter):
            k_base = k * BLOCK_SIZE_K  # absolute K base

            # Load A scales (broadcast when A_SCALE_K_GROUP > 32).
            offs_ask = (k_base + offs_scale_k_a * SCALE_GROUP_SIZE) // A_SCALE_K_GROUP
            a_scale_ptrs = (
                a_scales_ptr + offs_asm[:, None] + offs_ask[None, :] * stride_ask
            )
            if EVEN_K:
                a_scales = tl.load(a_scale_ptrs)
            else:
                a_scale_mask = offs_scale_k_a[None, :] < (
                    K // SCALE_GROUP_SIZE - k * (BLOCK_SIZE_K // SCALE_GROUP_SIZE)
                )
                a_scales = tl.load(a_scale_ptrs, mask=a_scale_mask, other=0)

            # Load and broadcast B scales (computed from absolute K).
            offs_bsk = (k_base + offs_scale_k_a * SCALE_GROUP_SIZE) // B_SCALE_K_GROUP
            b_scale_ptrs = (
                b_scales_ptr
                + offs_bsn[:, None] * stride_bsn
                + offs_bsk[None, :] * stride_bsk
            )
            if EVEN_K:
                b_scales = tl.load(b_scale_ptrs, cache_modifier=cache_modifier)
            else:
                b_scale_mask = offs_scale_k_a[None, :] < (
                    K // SCALE_GROUP_SIZE - k * (BLOCK_SIZE_K // SCALE_GROUP_SIZE)
                )
                b_scales = tl.load(
                    b_scale_ptrs,
                    mask=b_scale_mask,
                    other=0,
                    cache_modifier=cache_modifier,
                )

            # Load A and B (preshuffled).
            if EVEN_K:
                a = tl.load(a_ptrs)
                b_shuf = tl.load(b_ptrs, cache_modifier=cache_modifier)
            else:
                a = tl.load(
                    a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_SIZE_K, other=0
                )
                b_shuf = tl.load(
                    b_ptrs,
                    mask=offs_k_shuffle_arr[None, :] < (K - k * BLOCK_SIZE_K) * 16,
                    other=0,
                    cache_modifier=cache_modifier,
                )

            # Unshuffle B in-kernel. Inverse of the shuffle_weight permute:
            # shuffle:   (N // 16, 16, K // 32, 2, 16) --[perm 0,1,3,4,2,5]-> (N // 16, K // 32, 2, 16, 16)
            # unshuffle: (N // 16, K // 32, 2, 16, 16) --[perm 0,1,4,2,3,5]-> (N // 16, 16, K // 32, 2, 16)
            # then flatten to (N, K) and trans to (K, N).
            b = (
                b_shuf.reshape(
                    1,
                    BLOCK_SIZE_N // 16,
                    BLOCK_SIZE_K // 32,
                    2,
                    16,
                    16,
                )
                .permute(0, 1, 4, 2, 3, 5)
                .reshape(BLOCK_SIZE_N, BLOCK_SIZE_K)
                .trans(1, 0)
            )

            accumulator = tl.dot_scaled(
                a, a_scales, "e4m3", b, b_scales, "e4m3", accumulator
            )

            # Advance pointers (scale ptrs are rebuilt from absolute K each iter).
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * 16 * stride_bk

        c = accumulator.to(c_ptr.type.element_ty)

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
        c_ptrs = (
            c_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
            + pid_k.to(tl.int64) * stride_ck
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


def _get_config(
    M: int,
    N: int,
    K: int,
    config_name: str = "GEMM-AFP8WFP8",
    backend: str = "triton",
):
    return get_gemm_config(config_name, M, N, K, backend=backend)


# ---------------------------------------------------------------------------
# Gluon split-1 ring kernel: MXFP8 (1x32 activation / 32x32 weight e8m0).
# The K loop is unrolled into an explicit ring of NBUF LDS slots filled by
# direct-to-LDS async copies, one commit group per K step. Every scale byte
# of the tile is loaded into registers before the first copy is issued, so
# no scale load sits behind a tile copy in the in-order vmcnt queue: each
# step waits only for its own group and keeps NBUF-2 groups in flight.
# The MFMA chain over K (one 128-K instruction per K group, in K order) is
# the one tl.dot_scaled builds, so the sum order matches the plain kernel.
# ---------------------------------------------------------------------------
from triton.experimental import gluon  # noqa: E402
from triton.experimental.gluon import language as gl  # noqa: E402


@gluon.jit
def _paired_a_scales(as_ptr, soff, s_l: gl.constexpr, R: gl.constexpr, KG: gl.constexpr, STEPS: gl.constexpr):
    """Activation scales of every K step from 8-byte loads, two K steps (BK = 128) per load.

    soff is the byte offset of each lane's (row, K group) scale at step 0. With K // 32 % 8 == 0 and an 8-byte
    aligned table, a row start plus an even step is 8-byte aligned; byte j of step s sits at bit 8 * j of the
    word (+ 32 for the odd step of the pair).
    """
    jj = gl.arange(0, 4, gl.SliceLayout(0, s_l))[None, :]
    base = soff - jj  # row start of each lane's row (byte offset), K group 0
    sh = jj * 8
    pw = as_ptr.to(gl.pointer_type(gl.uint64), bitcast=True)
    out = ()
    for s in gl.static_range(0, STEPS - 1, 2):
        v = gl.load(pw + (base + s * 4) // 8)
        out += (((v >> sh) & 0xFF).to(gl.uint8),)
        out += (((v >> (sh + 32)) & 0xFF).to(gl.uint8),)
    if STEPS % 2 == 1:
        out += (gl.load(as_ptr + soff + (STEPS - 1) * 4),)
    return out


@gluon.jit
def _uniform_b_scales(bs_ptr, pid_n, bs_l: gl.constexpr, BN: gl.constexpr, KG: gl.constexpr, STEPS: gl.constexpr):
    """Weight scales of every K step for one BN panel, from wave-uniform dword loads.

    The 32x32 weight scale of row n is row n // 32 of the scale table, so a BN panel reads only
    ceil(BN / 32) rows of K // 32 bytes (a 16-wide panel shares its row with its neighbour); with BK = 128 one
    dword holds the 4 scale bytes of one K step. The dwords are loaded as uniform scalars (no per-lane
    vector-memory instruction) and each lane picks its row's dword and byte.
    """
    NB32: gl.constexpr = (BN + 31) // 32
    KW: gl.constexpr = KG // 4
    bw = bs_ptr.to(gl.pointer_type(gl.uint32), bitcast=True) + ((pid_n * BN) // 32) * KW
    blk = (gl.arange(0, BN, gl.SliceLayout(1, bs_l)) // 32)[:, None]
    sh = (gl.arange(0, 4, gl.SliceLayout(0, bs_l)) * 8)[None, :]
    words = ()
    for s in gl.static_range(STEPS):
        for b in gl.static_range(NB32):
            words += (gl.load(bw + b * KW + s),)
    sb_t = ()
    for s in gl.static_range(STEPS):
        v = gl.zeros([BN, 4], gl.uint32, bs_l) + words[s * NB32]
        for b in gl.static_range(1, NB32):
            v = gl.where(blk == b, words[s * NB32 + b], v)
        sb_t += (((v >> sh) & 0xFF).to(gl.uint8),)
    return sb_t


@gluon.jit
def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: gl.constexpr,
                 BN: gl.constexpr, BK: gl.constexpr, KG: gl.constexpr, SG: gl.constexpr, STEPS: gl.constexpr,
                 SPLITS: gl.constexpr, BS_UNIFORM: gl.constexpr, AS_PAIR: gl.constexpr):
    """Activation and weight scales of every K step of the ring kernel (registers); row0 is the block's first row."""
    sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    sk = gl.arange(0, SG, gl.SliceLayout(0, as_l))
    sn = (pid_n * BN + gl.arange(0, BN, gl.SliceLayout(1, bs_l))) // 32
    sj = gl.arange(0, SG, gl.SliceLayout(0, bs_l))
    a_soff = sm[:, None] * KG + sk[None, :] + SOFF
    b_soff = sn[:, None] * KG + sj[None, :] + SOFF
    sa_t = ()
    sb_t = ()
    if BS_UNIFORM:
        # Weight scales from wave-uniform dwords (needs BK = 128; BN a multiple of 32, or 16).
        gl.static_assert(BK == 128)
        sb_t = _uniform_b_scales(bs_ptr + SOFF, pid_n, bs_l, BN, KG, STEPS)
    if AS_PAIR:
        gl.static_assert((BK == 128) & (KG % 8 == 0) & ((SPLITS == 1) | (STEPS % 2 == 0)))
        sa_t = _paired_a_scales(as_ptr, a_soff, as_l, BM, KG, STEPS)
    for s in gl.static_range(STEPS):
        if not AS_PAIR:
            sa_t += (gl.load(as_ptr + a_soff + s * SG),)
        if not BS_UNIFORM:
            sb_t += (gl.load(bs_ptr + b_soff + s * SG),)
    return sa_t, sb_t


@gluon.jit
def _gemm_afp8wfp8_ring_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    M,
    ws_ptr,
    cnt_ptr,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    NBUF: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    INSTR: gl.constexpr,
    SWZ: gl.constexpr,
    B_CG: gl.constexpr = 0,
    BS_UNIFORM: gl.constexpr = 0,
    AS_PAIR: gl.constexpr = 0,
    SPLITS: gl.constexpr = 1,
    CNT_STRIDE: gl.constexpr = 32,
    SC_ORDER: gl.constexpr = 0,
    A8: gl.constexpr = 0,
    RAG: gl.constexpr = 0,
):
    # A8 (BM 16, M <= 8): A is copied as an 8-row tile into rows 0-7 of each A slot; rows 8-15 hold stale LDS and
    # feed only output rows >= 8, which are never stored.
    # SC_ORDER > 0: the scale loads are issued after the SC_ORDER-th prologue copy group instead of before all
    # copies (copies retire in order with them, so their first use also waits for those groups).
    # SPLITS > 1: each workgroup walks K // SPLITS of K; all splits of a tile run on one XCD and the tile's
    # last workgroup to arrive sums the fp32 partials in split order (deterministic, no arrival-order sum).
    # RAG > 0: K // BK does not divide by SPLITS. Each split walks STEPS = ceil(K // BK / SPLITS) steps; the last
    # split's window is shifted back to end at K (every address in bounds) and its first RAG steps, which the
    # previous split also covers, are dropped from its accumulator by a select.
    if RAG > 0:
        STEPS: gl.constexpr = (K // BK + SPLITS - 1) // SPLITS
        gl.static_assert(SPLITS * STEPS - K // BK == RAG)
        gl.static_assert(RAG < STEPS)
        gl.static_assert((not AS_PAIR) or ((STEPS % 2 == 0) and ((K // BK - STEPS) % 2 == 0)))
    else:
        gl.static_assert(K % (BK * SPLITS) == 0)
        STEPS: gl.constexpr = K // BK // SPLITS
    KG: gl.constexpr = K // 32
    SG: gl.constexpr = BK // 32
    NW: gl.constexpr = WARPS_M * WARPS_N
    GRID_N: gl.constexpr = N // BN
    gl.static_assert(N % BN == 0)
    gl.static_assert(K % BK == 0)
    gl.static_assert(NBUF >= 2)

    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[INSTR, INSTR, 2048 // INSTR],
        transposed=True,
        warps_per_cta=[WARPS_M, WARPS_N],
    )
    a_dot: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    b_dot: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    as_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_dot, [BM, SG])
    bs_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(b_dot, [BN, SG])
    TPR: gl.constexpr = BK // 16
    copy: gl.constexpr = gl.BlockedLayout([1, 16], [64 // TPR, TPR], [NW, 1], [1, 0])
    # SWZ: 16-byte chunk c of LDS row r holds K chunk c ^ (r % 8). The copy
    # writes an unswizzled view, so the XOR goes on the global offsets.
    if SWZ:
        sh: gl.constexpr = gl.SwizzledSharedLayout(16, 1, 8, [1, 0])
    else:
        sh: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    lin: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    # B_CG: B tile copies carry the .cg (stream past L2) cache hint.
    if B_CG:
        CM: gl.constexpr = ".cg"
    else:
        CM: gl.constexpr = ""
    pid = gl.program_id(0)
    if SPLITS == 1:
        tile = pid
        split = 0
    else:
        tile = (pid // 8 // SPLITS) * 8 + pid % 8
        split = pid // 8 % SPLITS
    pid_m = tile // GRID_N
    pid_n = tile % GRID_N
    # A8: M-blocks of 8 rows (the 8-row A copy) computed on the 16-row MFMA tile; rows 8-15 are never stored.
    if A8:
        RB: gl.constexpr = 8
    else:
        RB: gl.constexpr = BM
    row0 = pid_m * RB
    if SPLITS > 1:
        if row0 >= M:
            return
    if RAG > 0:
        kstart = gl.minimum(split * STEPS, K // BK - STEPS)
        KOFF = kstart * BK
        SOFF = kstart * SG
    else:
        KOFF = split * (STEPS * BK)
        SOFF = split * (STEPS * SG)

    # Scales of every K step (registers): ahead of every tile copy, or (SC_ORDER) after the first copy groups.
    if SC_ORDER == 0:
        sa_t, sb_t = _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l, bs_l, BM, BN, BK, KG, SG, STEPS,
                                  SPLITS, BS_UNIFORM, AS_PAIR)

    lr_a = gl.arange(0, BM, gl.SliceLayout(1, copy))
    lr_b = gl.arange(0, BN, gl.SliceLayout(1, copy))
    cols = gl.arange(0, BK, gl.SliceLayout(0, copy))
    if SWZ:
        a_col = cols[None, :] ^ ((lr_a[:, None] % 8) * 16)
        b_col = cols[None, :] ^ ((lr_b[:, None] % 8) * 16)
    else:
        a_col = cols[None, :] + 0 * lr_a[:, None]
        b_col = cols[None, :] + 0 * lr_b[:, None]
    rows = gl.minimum(row0 + lr_a, M - 1)
    nrow = pid_n * BN + lr_b
    a_off = rows[:, None] * K + a_col
    b_off = nrow[:, None] * K + b_col
    if SPLITS > 1:
        a_off += KOFF
        b_off += KOFF
    if A8:
        gl.static_assert((BM == 16) & (BK == 128) & ((NW == 1) | (NW == 2) | (NW == 4)))
        # One wave: a 16-byte copy per lane; more waves: 4-byte copies (an LDS DMA moves 4, 12 or 16 bytes a lane).
        AV: gl.constexpr = 16 if NW == 1 else 4
        copy8: gl.constexpr = gl.BlockedLayout([1, AV], [64 * AV // BK, BK // AV], [NW, 1], [1, 0])
        lr8 = gl.arange(0, 8, gl.SliceLayout(1, copy8))
        cols8 = gl.arange(0, BK, gl.SliceLayout(0, copy8))
        if SWZ:
            a_col8 = cols8[None, :] ^ ((lr8[:, None] % 8) * 16)
        else:
            a_col8 = cols8[None, :] + 0 * lr8[:, None]
        a_off = gl.minimum(row0 + lr8, M - 1)[:, None] * K + a_col8
        if SPLITS > 1:
            a_off += KOFF
        a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, AV]), [1, AV])
        AR: gl.constexpr = 8
    else:
        a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
        AR: gl.constexpr = BM
    b_off = gl.max_contiguous(gl.multiple_of(b_off, [1, 16]), [1, 16])

    a_bufs = ()
    b_bufs = ()
    for i in gl.static_range(NBUF):
        a_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM, BK], sh),)
        b_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BN, BK], sh),)

    for s in gl.static_range(NBUF - 1):
        if s < STEPS:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin).slice(0, AR, dim=0), a_ptr, a_off + s * BK)
            gl.amd.cdna4.async_copy.buffer_load_to_shared(b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK,
                                                           cache_modifier=CM)
            gl.amd.cdna4.async_copy.commit_group()
            if SC_ORDER > 0:
                if s == SC_ORDER - 1:
                    sa_t, sb_t = _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l, bs_l, BM, BN, BK, KG, SG,
                                              STEPS, SPLITS, BS_UNIFORM, AS_PAIR)

    acc = gl.zeros([BM, BN], gl.float32, mma)
    for s in gl.static_range(STEPS):
        if STEPS - 1 - s < NBUF - 2:
            gl.amd.cdna4.async_copy.wait_group(STEPS - 1 - s)
        else:
            gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
        a = a_bufs[s % NBUF].load(a_dot)
        b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
        if s + NBUF - 1 < STEPS:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(a_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin).slice(0, AR, dim=0), a_ptr, a_off + (s + NBUF - 1) * BK
            )
            gl.amd.cdna4.async_copy.buffer_load_to_shared(b_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + (s + NBUF - 1) * BK,
                cache_modifier=CM)
            gl.amd.cdna4.async_copy.commit_group()
        acc = gl.amd.cdna4.mfma_scaled(a, sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)
        if RAG > 0:
            if s == RAG - 1:
                # The last split's first RAG steps belong to the previous split: drop them (select, not multiply).
                acc = gl.where(split == SPLITS - 1, gl.zeros_like(acc), acc)

    om = row0 + gl.arange(0, BM, gl.SliceLayout(1, mma))
    on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, mma))
    if A8:
        om_live = (om < M) & (om < row0 + RB)
    else:
        om_live = om < M
    if SPLITS == 1:
        gl.store(
            c_ptr + om[:, None] * N + on[None, :],
            acc.to(c_ptr.dtype.element_ty),
            mask=om_live[:, None] & (on[None, :] < N),
        )
    else:
        lr = gl.arange(0, BM, gl.SliceLayout(1, mma))
        lc = gl.arange(0, BN, gl.SliceLayout(0, mma))
        local = lr[:, None] * BN + lc[None, :]
        live = om_live[:, None] & (lc[None, :] < BN)
        slot = ws_ptr + tile * (SPLITS * BM * BN)
        gl.store(slot + split * (BM * BN) + local, acc, mask=live)
        # gl.barrier is a bare s_barrier: drain this wave's partial stores first.
        gl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=v,v", [split], dtype=gl.int32, is_pure=False, pack=1)
        gl.barrier()
        cnt = cnt_ptr + tile * CNT_STRIDE
        if gl.atomic_add(cnt, 1, sem="acq_rel", scope="cta") == SPLITS - 1:
            total = gl.zeros([BM, BN], gl.float32, mma)
            for s in gl.static_range(SPLITS):
                # .cv skips this CU's L1, which never saw the other splits. The folding split's own partial comes
                # from its registers (same fp32 bits as its stored slot, same add order). A buffer load masks by
                # offset, so the loads of every partial issue back to back (a masked global load branched and
                # waited on each 16-byte load).
                v = gl.amd.cdna4.buffer_load(slot, s * (BM * BN) + local, mask=live & (split != s), other=0.0,
                                             cache=".cv")
                total += gl.where(split == s, acc, v)
            gl.store(c_ptr + om[:, None] * N + on[None, :], total.to(c_ptr.dtype.element_ty), mask=live)
            gl.store(cnt, 0)


# ---------------------------------------------------------------------------
# Ragged-M ring: one workgroup covers BM + BM_T rows (a power-of-two main block
# plus a power-of-two tail) against one BN panel, so an M that is not a power of
# two is not padded to the next one. The main and tail A tiles and the B tile of
# each 128-K step arrive in one commit group of an NBUF-slot LDS ring; the B dot
# fragment is read from LDS once per step and feeds both MFMA chains (same mma
# layout). Each chain is the one-instruction-per-128-K chain of the ring kernel.
# ---------------------------------------------------------------------------
@gluon.jit
def _gemm_afp8wfp8_ragged_ring_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BM_T: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    NBUF: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    B_CG: gl.constexpr,
    T_VEC: gl.constexpr,
    EPI: gl.constexpr = 0,
    BS_UNIFORM: gl.constexpr = 0,
    AS_PAIR: gl.constexpr = 0,
    PF: gl.constexpr = 0,
    A_REG: gl.constexpr = 0,
):
    STEPS: gl.constexpr = K // BK
    KG: gl.constexpr = K // 32
    SG: gl.constexpr = BK // 32
    NW: gl.constexpr = WARPS_M * WARPS_N
    GRID_N: gl.constexpr = N // BN
    ROWS: gl.constexpr = BM + BM_T
    gl.static_assert(not (A_REG and PF))
    gl.static_assert(N % BN == 0)
    gl.static_assert(K % BK == 0)
    gl.static_assert(NBUF >= 2)
    gl.static_assert(BM_T > 0)

    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[WARPS_M, WARPS_N],
    )
    a_dot: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    b_dot: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    as_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_dot, [BM, SG])
    at_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_dot, [BM_T, SG])
    bs_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(b_dot, [BN, SG])
    TPR: gl.constexpr = BK // 16
    copy: gl.constexpr = gl.BlockedLayout([1, 16], [64 // TPR, TPR], [NW, 1], [1, 0])
    TPR_T: gl.constexpr = BK // T_VEC
    copy_t: gl.constexpr = gl.BlockedLayout([1, T_VEC], [64 // TPR_T, TPR_T], [NW, 1], [1, 0])
    sh: gl.constexpr = gl.SwizzledSharedLayout(16, 1, 8, [1, 0])
    lin: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    if B_CG:
        CM: gl.constexpr = ".cg"
    else:
        CM: gl.constexpr = ""
    pid = gl.program_id(0)
    pid_m = pid // GRID_N
    pid_n = pid % GRID_N
    row0 = pid_m * ROWS

    sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    sk = gl.arange(0, SG, gl.SliceLayout(0, as_l))
    smt = gl.minimum(row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, at_l)), M - 1)
    skt = gl.arange(0, SG, gl.SliceLayout(0, at_l))
    sn = (pid_n * BN + gl.arange(0, BN, gl.SliceLayout(1, bs_l))) // 32
    sj = gl.arange(0, SG, gl.SliceLayout(0, bs_l))
    a_soff = sm[:, None] * KG + sk[None, :]
    t_soff = smt[:, None] * KG + skt[None, :]
    b_soff = sn[:, None] * KG + sj[None, :]
    sa_t = ()
    st_t = ()
    sb_t = ()
    if BS_UNIFORM:
        gl.static_assert(BK == 128)
        sb_t = _uniform_b_scales(bs_ptr, pid_n, bs_l, BN, KG, STEPS)
    if AS_PAIR:
        gl.static_assert((BK == 128) & (KG % 8 == 0))
        sa_t = _paired_a_scales(as_ptr, a_soff, as_l, BM, KG, STEPS)
        st_t = _paired_a_scales(as_ptr, t_soff, at_l, BM_T, KG, STEPS)
    for s in gl.static_range(STEPS):
        if not AS_PAIR:
            sa_t += (gl.load(as_ptr + a_soff + s * SG),)
            st_t += (gl.load(as_ptr + t_soff + s * SG),)
        if not BS_UNIFORM:
            sb_t += (gl.load(bs_ptr + b_soff + s * SG),)

    lr_a = gl.arange(0, BM, gl.SliceLayout(1, copy))
    lr_b = gl.arange(0, BN, gl.SliceLayout(1, copy))
    cols = gl.arange(0, BK, gl.SliceLayout(0, copy))
    lr_t = gl.arange(0, BM_T, gl.SliceLayout(1, copy_t))
    cols_t = gl.arange(0, BK, gl.SliceLayout(0, copy_t))
    a_col = cols[None, :] ^ ((lr_a[:, None] % 8) * 16)
    b_col = cols[None, :] ^ ((lr_b[:, None] % 8) * 16)
    t_col = cols_t[None, :] ^ ((lr_t[:, None] % 8) * 16)
    rows = gl.minimum(row0 + lr_a, M - 1)
    rows_t = gl.minimum(row0 + BM + lr_t, M - 1)
    nrow = pid_n * BN + lr_b
    a_off = rows[:, None] * K + a_col
    t_off = rows_t[:, None] * K + t_col
    b_off = nrow[:, None] * K + b_col
    a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
    t_off = gl.max_contiguous(gl.multiple_of(t_off, [1, T_VEC]), [1, T_VEC])
    b_off = gl.max_contiguous(gl.multiple_of(b_off, [1, 16]), [1, 16])

    a_bufs = ()
    t_bufs = ()
    b_bufs = ()
    for i in gl.static_range(NBUF):
        if not A_REG:
            a_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM, BK], sh),)
            t_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM_T, BK], sh),)
        b_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BN, BK], sh),)

    if A_REG:
        # A_REG: each wave reads only its own rows of A, so the main and tail A tiles are loaded straight into the
        # MFMA operand layout (no LDS); only B goes through the ring. A(g) is issued in the same iteration as B's
        # copy for step g, just before it, so the wait that lands B(g) has also retired A(g) (in-order returns).
        ra = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, a_dot)), M - 1)
        rt = gl.minimum(row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, a_dot)), M - 1)
        ka = gl.arange(0, BK, gl.SliceLayout(0, a_dot))
        a_roff = gl.max_contiguous(gl.multiple_of(ra[:, None] * K + ka[None, :], [1, 16]), [1, 16])
        t_roff = gl.max_contiguous(gl.multiple_of(rt[:, None] * K + ka[None, :], [1, 16]), [1, 16])
        a_t = ()
        at_t = ()
        for s in gl.static_range(NBUF - 1):
            if s < STEPS:
                a_t += (gl.amd.cdna4.buffer_load(a_ptr, a_roff + s * BK),)
                at_t += (gl.amd.cdna4.buffer_load(a_ptr, t_roff + s * BK),)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
        acc = gl.zeros([BM, BN], gl.float32, mma)
        acc_t = gl.zeros([BM_T, BN], gl.float32, mma)
        for s in gl.static_range(STEPS):
            if STEPS - 1 - s < NBUF - 2:
                gl.amd.cdna4.async_copy.wait_group(STEPS - 1 - s)
            else:
                gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
            b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
            if s + NBUF - 1 < STEPS:
                a_t += (gl.amd.cdna4.buffer_load(a_ptr, a_roff + (s + NBUF - 1) * BK),)
                at_t += (gl.amd.cdna4.buffer_load(a_ptr, t_roff + (s + NBUF - 1) * BK),)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr,
                    b_off + (s + NBUF - 1) * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
            acc = gl.amd.cdna4.mfma_scaled(a_t[s], sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)
            acc_t = gl.amd.cdna4.mfma_scaled(at_t[s], st_t[s], "e4m3", b, sb_t[s], "e4m3", acc_t)
    elif PF:
        # PF: as in the ring kernel, step s's two MFMA chains run on fragments read during step s-1.
        gl.static_assert(NW >= 2)
        for s in gl.static_range(NBUF):
            if s < STEPS:
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    t_bufs[s]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
        if NBUF < STEPS:
            gl.amd.cdna4.async_copy.wait_group(NBUF - 1)
        else:
            gl.amd.cdna4.async_copy.wait_group(STEPS - 1)
        b = b_bufs[0].permute((1, 0)).load(b_dot)
        a = a_bufs[0].load(a_dot)
        at = t_bufs[0].load(a_dot)
        acc = gl.zeros([BM, BN], gl.float32, mma)
        acc_t = gl.zeros([BM_T, BN], gl.float32, mma)
        for s in gl.static_range(STEPS):
            if s + 1 < STEPS:
                if STEPS - 2 - s < NBUF - 2:
                    gl.amd.cdna4.async_copy.wait_group(STEPS - 2 - s)
                else:
                    gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
                if s + NBUF < STEPS:
                    gl.amd.cdna4.async_copy.buffer_load_to_shared(
                        a_bufs[s % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + (s + NBUF) * BK)
                    gl.amd.cdna4.async_copy.buffer_load_to_shared(
                        t_bufs[s % NBUF]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + (s + NBUF) * BK)
                    gl.amd.cdna4.async_copy.buffer_load_to_shared(
                        b_bufs[s % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + (s + NBUF) * BK,
                        cache_modifier=CM)
                    gl.amd.cdna4.async_copy.commit_group()
                bn = b_bufs[(s + 1) % NBUF].permute((1, 0)).load(b_dot)
                an = a_bufs[(s + 1) % NBUF].load(a_dot)
                atn = t_bufs[(s + 1) % NBUF].load(a_dot)
            acc = gl.amd.cdna4.mfma_scaled(a, sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)
            acc_t = gl.amd.cdna4.mfma_scaled(at, st_t[s], "e4m3", b, sb_t[s], "e4m3", acc_t)
            if s + 1 < STEPS:
                a = an
                at = atn
                b = bn
    else:
        for s in gl.static_range(NBUF - 1):
            if s < STEPS:
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    t_bufs[s]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()

        acc = gl.zeros([BM, BN], gl.float32, mma)
        acc_t = gl.zeros([BM_T, BN], gl.float32, mma)
        for s in gl.static_range(STEPS):
            if STEPS - 1 - s < NBUF - 2:
                gl.amd.cdna4.async_copy.wait_group(STEPS - 1 - s)
            else:
                gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
            b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
            a = a_bufs[s % NBUF].load(a_dot)
            at = t_bufs[s % NBUF].load(a_dot)
            if s + NBUF - 1 < STEPS:
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    a_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + (s + NBUF - 1) * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    t_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + (s + NBUF - 1) * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + (s + NBUF - 1) * BK,
                    cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
            acc = gl.amd.cdna4.mfma_scaled(a, sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)
            acc_t = gl.amd.cdna4.mfma_scaled(at, st_t[s], "e4m3", b, sb_t[s], "e4m3", acc_t)

    if EPI == 1:
        # Round to bf16 first, then exchange through LDS so each lane stores 16 contiguous bytes.
        out_l: gl.constexpr = gl.BlockedLayout([1, 8], [64 // (BN // 8), BN // 8], [NW, 1], [1, 0])
        ce = acc.to(c_ptr.dtype.element_ty)
        ce = gl.convert_layout(ce, out_l)
        on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, out_l))
        om = row0 + gl.arange(0, BM, gl.SliceLayout(1, out_l))
        gl.store(c_ptr + om[:, None] * N + on[None, :], ce, mask=(om[:, None] < M) & (on[None, :] < N))
        cet = acc_t.to(c_ptr.dtype.element_ty)
        cet = gl.convert_layout(cet, out_l)
        omt = row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, out_l))
        gl.store(c_ptr + omt[:, None] * N + on[None, :], cet, mask=(omt[:, None] < M) & (on[None, :] < N))
    else:
        on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, mma))
        om = row0 + gl.arange(0, BM, gl.SliceLayout(1, mma))
        gl.store(c_ptr + om[:, None] * N + on[None, :], acc.to(c_ptr.dtype.element_ty),
                 mask=(om[:, None] < M) & (on[None, :] < N))
        omt = row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, mma))
        gl.store(c_ptr + omt[:, None] * N + on[None, :], acc_t.to(c_ptr.dtype.element_ty),
                 mask=(omt[:, None] < M) & (on[None, :] < N))
