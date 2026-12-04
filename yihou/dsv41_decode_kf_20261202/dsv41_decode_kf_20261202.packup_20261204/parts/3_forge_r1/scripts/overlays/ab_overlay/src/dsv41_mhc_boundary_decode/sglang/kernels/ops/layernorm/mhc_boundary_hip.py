"""HIP mHC sublayer boundary: hc_post + collapse + mixing statistics, with the
reduce + sinkhorn launched alone or hosted by the layer's next RMSNorm (HcCoefficients)."""

import functools
from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95 import (
    rmsnorm_fake_quant_row,
    rmsnorm_row_chunk,
    row_major_2d,
)
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
    Fp8GridActivation,
    Mxfp8Activation,
)
from sglang.srt.utils.device import is_gfx95_supported, is_hip

_is_hip = is_hip()
# CDNA has no tf32 (the CUDA kernel uses tf32x3): the mixing dot runs on the bf16 MFMA with hc_fn split into
# MIX_TERMS bf16 terms (activations are bf16 already)
_HC_MIX_TERMS = 2

# a CTA owns every HC copy of its tile: a row's fp32 operation order depends on (H, HC), not on M
_HC_BOUNDARY_BLOCK_M = 16
_HC_BOUNDARY_BLOCK_K = 64
_HC_BOUNDARY_NUM_WARPS = 2
_HC_BOUNDARY_NUM_STAGES = 1
# the reduce + sinkhorn row uses the norm kernel's warp count whether hosted there or launched alone
_HC_SINKHORN_NUM_WARPS = 4


@triton.jit
def _hc_rcp(s):
    """1/s as one v_rcp_f32 (1 ulp; s is a softmax / sinkhorn sum, a normal positive fp32)."""
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [s], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _hc_slice_block(part_mix_ptr, part_sq_ptr, row, m, j, jj, kk,
                    S0: tl.constexpr, SN: tl.constexpr, NUM_SLICES: tl.constexpr,
                    MIX: tl.constexpr, HC: tl.constexpr):
    """Sums of slices [S0, S0 + SN) of one row's partials (pre, post, comb, sq)."""
    s_idx = S0 + tl.arange(0, SN)
    s_ok = s_idx < NUM_SLICES
    off = (s_idx * m + row) * MIX
    a_pre = tl.sum(
        tl.load(part_mix_ptr + off[:, None] + j[None, :], mask=s_ok[:, None], other=0.0),
        axis=0,
    )
    a_post = tl.sum(
        tl.load(part_mix_ptr + off[:, None] + HC + j[None, :], mask=s_ok[:, None], other=0.0),
        axis=0,
    )
    c16 = tl.arange(0, HC * HC)
    a_comb = tl.sum(
        tl.load(part_mix_ptr + off[:, None] + 2 * HC + c16[None, :], mask=s_ok[:, None], other=0.0),
        axis=0,
    )
    sq = tl.sum(tl.load(part_sq_ptr + s_idx * m + row, mask=s_ok, other=0.0), axis=0)
    return a_pre, a_post, a_comb, sq


@triton.jit
def _hc_mix_reduce_sinkhorn_row(
    row,
    part_mix_ptr,
    part_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    m,
    inv_k,
    rms_eps,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    SLICES_A: tl.constexpr,
    SLICES_B: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    REP: tl.constexpr,
):
    """_hc_mix_reduce_sinkhorn_kernel for one row: the slices reduce as a block of SLICES_A plus a
    block of SLICES_B (fixed by NUM_SLICES alone), the sinkhorn normalizes by reciprocals."""
    j = tl.arange(0, HC)
    jj = j[:, None]
    kk = j[None, :]
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    b_pre = tl.load(base_ptr + j)
    b_post = tl.load(base_ptr + HC + j)
    b_comb = tl.load(base_ptr + 2 * HC + tl.arange(0, HC * HC))

    a_pre, a_post, a_comb, sq = _hc_slice_block(
        part_mix_ptr, part_sq_ptr, row, m, j, jj, kk, 0, SLICES_A, NUM_SLICES, MIX, HC
    )
    if SLICES_B > 0:
        b0, b1, b2, b3 = _hc_slice_block(
            part_mix_ptr, part_sq_ptr, row, m, j, jj, kk, SLICES_A, SLICES_B, NUM_SLICES, MIX, HC
        )
        a_pre += b0
        a_post += b1
        a_comb += b2
        sq += b3
    rsqrt = tl.math.rsqrt(sq * inv_k + rms_eps)

    pre = tl.sigmoid(a_pre * rsqrt * s0 + b_pre) + EPS
    tl.store(pre_ptr + row * HC + j, pre)
    post = 2.0 * tl.sigmoid(a_post * rsqrt * s1 + b_post)
    tl.store(post_ptr + row * HC + j, post)

    # the 4x4 sinkhorn runs replicated REP times, one element per lane: every row / column sum stays
    # inside a lane group of one wave (no LDS round trip, no barrier), one reciprocal per lane and step
    zero3 = tl.zeros([REP, HC, HC], dtype=tl.float32)
    comb = tl.reshape(a_comb * rsqrt * s2 + b_comb, (HC, HC))[None, :, :] + zero3
    comb = tl.exp(comb - tl.max(comb, axis=2)[:, :, None])
    comb = comb * _hc_rcp(tl.sum(comb, axis=2))[:, :, None] + EPS
    comb = comb * _hc_rcp(tl.sum(comb, axis=1) + EPS)[:, None, :]
    for _ in tl.static_range(ITERS - 1):
        comb = comb * _hc_rcp(tl.sum(comb, axis=2) + EPS)[:, :, None]
        comb = comb * _hc_rcp(tl.sum(comb, axis=1) + EPS)[:, None, :]
    rr = tl.arange(0, REP)[:, None, None]
    comb = tl.sum(tl.where(rr == 0, comb, 0.0), axis=0)
    tl.store(comb_ptr + row * HC * HC + jj * HC + kk, comb)


def _hc_sinkhorn_rep(num_warps: int) -> int:
    """Copies of the 4x4 sinkhorn tile that give every lane of the launch one element."""
    return num_warps * 64 // 16


def _hc_slice_blocks(num_slices: int) -> Tuple[int, int]:
    """(SLICES_A, SLICES_B): a power-of-two block and a power-of-two (masked if short) rest."""
    a = triton.next_power_of_2(num_slices)
    if a != num_slices:
        a //= 2
    rest = num_slices - a
    return a, (triton.next_power_of_2(rest) if rest else 0)


@triton.jit
def _hc_mix_reduce_sinkhorn_vec_kernel(
    part_mix_ptr,
    part_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    m,
    inv_k,
    rms_eps,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    SLICES_A: tl.constexpr,
    SLICES_B: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    REP: tl.constexpr,
):
    """One program per row of _hc_mix_reduce_sinkhorn_row."""
    _hc_mix_reduce_sinkhorn_row(
        tl.program_id(0),
        part_mix_ptr,
        part_sq_ptr,
        scale_ptr,
        base_ptr,
        pre_ptr,
        post_ptr,
        comb_ptr,
        m,
        inv_k,
        rms_eps,
        MIX=MIX,
        HC=HC,
        NUM_SLICES=NUM_SLICES,
        SLICES_A=SLICES_A,
        SLICES_B=SLICES_B,
        ITERS=ITERS,
        EPS=EPS,
        REP=REP,
    )


@triton.jit
def _rmsnorm_sinkhorn_kernel(
    x_ptr,
    w_ptr,
    out_fq_ptr,
    out_norm_ptr,
    out_scale_ptr,
    K,
    stride_xm,
    stride_fm,
    stride_nm,
    stride_sm,
    eps,
    part_mix_ptr,
    part_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    M,
    m,
    inv_k,
    rms_eps,
    WRITE_NORM: tl.constexpr,
    EMIT_FP8: tl.constexpr,
    FAKE_QUANT: tl.constexpr,
    CHUNK: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    SLICES_A: tl.constexpr,
    SLICES_B: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
    REP: tl.constexpr,
):
    """Grid (m + M,): programs [0, m) run _hc_mix_reduce_sinkhorn_row on the pending boundary's
    rows (the longer rows start first), programs [m, m + M) rmsnorm_fake_quant_row on the norm's
    rows; each row keeps its standalone kernel's arithmetic (same tiles, same warps)."""
    pid = tl.program_id(0)
    if pid >= m:
        rmsnorm_fake_quant_row(
            (pid - m).to(tl.int64),
            x_ptr,
            w_ptr,
            x_ptr,
            out_fq_ptr,
            out_norm_ptr,
            out_scale_ptr,
            K,
            stride_xm,
            0,
            stride_fm,
            stride_nm,
            stride_sm,
            eps,
            HAS_RESIDUAL=False,
            WRITE_NORM=WRITE_NORM,
            EMIT_FP8=EMIT_FP8,
            FAKE_QUANT=FAKE_QUANT,
            CHUNK=CHUNK,
            NUM_CHUNKS=NUM_CHUNKS,
        )
    else:
        _hc_mix_reduce_sinkhorn_row(
            pid,
            part_mix_ptr,
            part_sq_ptr,
            scale_ptr,
            base_ptr,
            pre_ptr,
            post_ptr,
            comb_ptr,
            m,
            inv_k,
            rms_eps,
            MIX=MIX,
            HC=HC,
            NUM_SLICES=NUM_SLICES,
            SLICES_A=SLICES_A,
            SLICES_B=SLICES_B,
            ITERS=ITERS,
            EPS=EPS,
            REP=REP,
        )


def hc_mix_reduce_sinkhorn_vec(
    part_mix: torch.Tensor,
    part_sq: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    *,
    k: int,
    rms_eps: float,
    mix: int,
    hc_mult: int,
    num_slices: int,
    sinkhorn_iters: int,
    hc_eps: float,
) -> None:
    """Reduce the [num_slices, m, mix] partials and run the sinkhorn into pre/post/comb."""
    m = part_sq.shape[1]
    slices_a, slices_b = _hc_slice_blocks(num_slices)
    _hc_mix_reduce_sinkhorn_vec_kernel[(m,)](
        part_mix,
        part_sq,
        hc_scale.float().contiguous(),
        hc_base.float().contiguous(),
        pre,
        post,
        comb,
        m,
        1.0 / k,
        rms_eps,
        MIX=mix,
        HC=hc_mult,
        NUM_SLICES=num_slices,
        SLICES_A=slices_a,
        SLICES_B=slices_b,
        ITERS=sinkhorn_iters,
        EPS=hc_eps,
        REP=_hc_sinkhorn_rep(_HC_SINKHORN_NUM_WARPS),
        num_warps=_HC_SINKHORN_NUM_WARPS,
    )


class HcCoefficients:
    """One boundary's mixing coefficients, held as split-K partials until rmsnorm_with_sinkhorn
    hosts their reduce + sinkhorn or the first access of pre / post / comb launches it."""

    def __init__(
        self,
        part_mix: torch.Tensor,
        part_sq: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        *,
        k: int,
        rms_eps: float,
        mix: int,
        hc_mult: int,
        num_slices: int,
        sinkhorn_iters: int,
        hc_eps: float,
    ):
        m = part_sq.shape[1]
        dev = part_mix.device
        self.part_mix = part_mix
        self.part_sq = part_sq
        self.hc_scale = hc_scale.float().contiguous()
        self.hc_base = hc_base.float().contiguous()
        self.k = k
        self.rms_eps = rms_eps
        self.mix = mix
        self.hc_mult = hc_mult
        self.num_slices = num_slices
        self.sinkhorn_iters = sinkhorn_iters
        self.hc_eps = hc_eps
        self.num_rows = m
        self._pre = torch.empty(m, hc_mult, dtype=torch.float32, device=dev)
        self._post = torch.empty(m, hc_mult, dtype=torch.float32, device=dev)
        self._comb = torch.empty(m, hc_mult, hc_mult, dtype=torch.float32, device=dev)
        self.materialized = m == 0

    def materialize(self) -> None:
        """Run the reduce + sinkhorn alone unless a norm launch already hosted it."""
        if self.materialized:
            return
        self.materialized = True
        hc_mix_reduce_sinkhorn_vec(
            self.part_mix,
            self.part_sq,
            self.hc_scale,
            self.hc_base,
            self._pre,
            self._post,
            self._comb,
            k=self.k,
            rms_eps=self.rms_eps,
            mix=self.mix,
            hc_mult=self.hc_mult,
            num_slices=self.num_slices,
            sinkhorn_iters=self.sinkhorn_iters,
            hc_eps=self.hc_eps,
        )

    @property
    def pre(self) -> torch.Tensor:
        self.materialize()
        return self._pre

    @property
    def post(self) -> torch.Tensor:
        self.materialize()
        return self._post

    @property
    def comb(self) -> torch.Tensor:
        self.materialize()
        return self._comb

    def tensors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.pre, self.post, self.comb


def rmsnorm_with_sinkhorn(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    coefficients: HcCoefficients,
    *,
    emit_fp8: bool = False,
    fake_quant: bool = True,
) -> Tuple[Union[Fp8GridActivation, Mxfp8Activation, None], torch.Tensor]:
    """rmsnorm_fake_quant_fp8(x, weight, eps) (the plain bf16 RMSNorm when fake_quant is
    False) with the pending reduce + sinkhorn of coefficients in the same launch; returns
    (fake_quant or None, norm)."""
    assert x.dim() == 2 and x.shape[-1] % 32 == 0, x.shape
    assert weight.dim() == 1 and weight.shape[0] == x.shape[-1], weight.shape
    assert weight.dtype == x.dtype, (weight.dtype, x.dtype)
    x = row_major_2d(x)
    weight = weight.contiguous()
    M, K = x.shape
    assert coefficients.num_rows == M, (
        f"coefficients hold {coefficients.num_rows} rows, the norm input {M}"
    )
    dev = x.device
    out_fq = (
        torch.empty(
            (M, K), dtype=torch.float8_e4m3fn if emit_fp8 else x.dtype, device=dev
        )
        if fake_quant
        else None
    )
    out_scale = (
        torch.empty((M, K // 32), dtype=torch.uint8, device=dev)
        if fake_quant and emit_fp8
        else None
    )
    out_norm = torch.empty((M, K), dtype=x.dtype, device=dev)
    if fake_quant:
        quant = (
            Mxfp8Activation(out_fq, out_scale)
            if emit_fp8
            else Fp8GridActivation(out_fq)
        )
    else:
        quant = None
    if M == 0:
        return quant, out_norm
    m = 0 if coefficients.materialized else M
    coefficients.materialized = True
    CHUNK = rmsnorm_row_chunk(K)
    slices_a, slices_b = _hc_slice_blocks(coefficients.num_slices)
    _rmsnorm_sinkhorn_kernel[(m + M,)](
        x,
        weight,
        out_fq if out_fq is not None else x,
        out_norm,
        out_scale if out_scale is not None else x,
        K,
        x.stride(0),
        out_fq.stride(0) if out_fq is not None else 0,
        out_norm.stride(0),
        out_scale.stride(0) if out_scale is not None else 0,
        eps,
        coefficients.part_mix,
        coefficients.part_sq,
        coefficients.hc_scale,
        coefficients.hc_base,
        coefficients._pre,
        coefficients._post,
        coefficients._comb,
        M,
        m,
        1.0 / coefficients.k,
        coefficients.rms_eps,
        WRITE_NORM=True,
        EMIT_FP8=emit_fp8,
        FAKE_QUANT=fake_quant,
        CHUNK=CHUNK,
        NUM_CHUNKS=triton.cdiv(K, CHUNK),
        MIX=coefficients.mix,
        HC=coefficients.hc_mult,
        NUM_SLICES=coefficients.num_slices,
        SLICES_A=slices_a,
        SLICES_B=slices_b,
        ITERS=coefficients.sinkhorn_iters,
        EPS=coefficients.hc_eps,
        REP=_hc_sinkhorn_rep(_HC_SINKHORN_NUM_WARPS),
        num_warps=_HC_SINKHORN_NUM_WARPS,
    )
    return quant, out_norm


@triton.jit
def _hc_boundary_partial_kernel(
    x_ptr,
    res_ptr,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_ptr,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    M,
    H,
    x_stride_m,
    res_stride_m,
    w_stride_n,
    HC: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    MIX_TERMS: tl.constexpr,
    HAS_POST: tl.constexpr,
    HAS_COMBINE: tl.constexpr,
    W_PREFETCH: tl.constexpr,
    ysq_ptr=None,
    WRITE_YSQ: tl.constexpr = False,
):
    """Grid (H // BLOCK_K, cdiv(M, BLOCK_M)), one hidden slice of every copy per program: the slice index is the
    fastest grid axis, so (80 slices = 0 mod 8) every row block of a slice lands on the same XCD and shares its hc_fn
    slice in that L2. HAS_POST: res_out[k] = post[k]*x + sum_j comb[j,k]*res[j] in aiter::mhc_post's order, read back
    as bf16 for the statistics; HAS_COMBINE: y = sum_k pre_prev[k] * copy_k in _hc_combine_kernel's order.
    W_PREFETCH: load all four hc_fn tiles before the copy loop (small M) instead of each where it is used.
    WRITE_YSQ: also store ysq[slice, row] = sum over the slice of bf16(y)^2 (the next RMSNorm's statistics)."""
    tl.static_assert(HC == 4)
    pid_t = tl.program_id(0)
    pid_m = tl.program_id(1)
    # int64: offs_m * (HC * H) passes 2**31 at ~105k rows of H=5120
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < M
    offs_h = pid_t * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, MIX_PAD)
    mask_n = offs_n < MIX
    m2 = mask_m[:, None]
    w_off = offs_n[None, :] * w_stride_n + offs_h[:, None]
    if HAS_POST:
        xa = tl.load(
            x_ptr + offs_m[:, None] * x_stride_m + offs_h[None, :], mask=m2, other=0.0
        ).to(tl.float32)
        r_off = offs_m[:, None] * res_stride_m + offs_h[None, :]
        r0 = tl.load(res_ptr + r_off + 0 * H, mask=m2, other=0.0).to(tl.float32)
        r1 = tl.load(res_ptr + r_off + 1 * H, mask=m2, other=0.0).to(tl.float32)
        r2 = tl.load(res_ptr + r_off + 2 * H, mask=m2, other=0.0).to(tl.float32)
        r3 = tl.load(res_ptr + r_off + 3 * H, mask=m2, other=0.0).to(tl.float32)
        # one tile load per coefficient tensor; a one-hot sum extracts a column exactly (per-column loads
        # instead moved the elementwise chain into the load layout and rematerialized it per dot: 1.4-2x slower)
        cj = tl.arange(0, HC)
        post_tile = tl.load(
            post_in_ptr + offs_m[:, None] * HC + cj[None, :], mask=m2, other=0.0
        ).to(tl.float32)
        cc = tl.arange(0, HC * HC)
        comb_tile = tl.load(
            comb_in_ptr + offs_m[:, None] * (HC * HC) + cc[None, :], mask=m2, other=0.0
        ).to(tl.float32)
    if HAS_COMBINE:
        pj = tl.arange(0, HC)
        pre_tile = tl.load(
            pre_prev_ptr + offs_m[:, None] * HC + pj[None, :], mask=m2, other=0.0
        ).to(tl.float32)
        y = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
    if W_PREFETCH:
        w0 = tl.load(w_ptr + w_off + 0 * H, mask=mask_n[None, :], other=0.0)
        w1 = tl.load(w_ptr + w_off + 1 * H, mask=mask_n[None, :], other=0.0)
        w2 = tl.load(w_ptr + w_off + 2 * H, mask=mask_n[None, :], other=0.0)
        w3 = tl.load(w_ptr + w_off + 3 * H, mask=mask_n[None, :], other=0.0)
    acc = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    if MIX_TERMS == 3:
        acc_lo2 = tl.zeros([BLOCK_M, MIX_PAD], dtype=tl.float32)
    sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k in tl.static_range(HC):
        if HAS_POST:
            pk = tl.sum(tl.where((cj == k)[None, :], post_tile, 0.0), axis=1)
            c0 = tl.sum(tl.where((cc == 0 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c1 = tl.sum(tl.where((cc == 1 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c2 = tl.sum(tl.where((cc == 2 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            c3 = tl.sum(tl.where((cc == 3 * HC + k)[None, :], comb_tile, 0.0), axis=1)
            v = xa * pk[:, None]
            v += r0 * c0[:, None]
            v += r1 * c1[:, None]
            v += r2 * c2[:, None]
            v += r3 * c3[:, None]
            vb = v.to(res_out_ptr.dtype.element_ty)
            tl.store(
                res_out_ptr + offs_m[:, None] * (HC * H) + k * H + offs_h[None, :],
                vb,
                mask=m2,
            )
            xb = vb.to(tl.bfloat16)
            xt = vb.to(tl.float32)
        else:
            xb = tl.load(
                x_ptr + offs_m[:, None] * x_stride_m + k * H + offs_h[None, :],
                mask=m2,
                other=0.0,
            ).to(tl.bfloat16)
            xt = xb.to(tl.float32)
        if HAS_COMBINE:
            pp = tl.sum(tl.where((pj == k)[None, :], pre_tile, 0.0), axis=1)
            y += pp[:, None] * xt
        if W_PREFETCH:
            if k == 0:
                w_tile = w0
            elif k == 1:
                w_tile = w1
            elif k == 2:
                w_tile = w2
            else:
                w_tile = w3
        else:
            # loading each copy's tile where it is used keeps fewer live registers than prefetching all four
            w_tile = tl.load(w_ptr + w_off + k * H, mask=mask_n[None, :], other=0.0)
        # fp32 hc_fn split into bf16 terms: every bf16 x bf16 product is exact in fp32, so only the fp32
        # accumulation rounds (two terms keep 16 significant bits of each weight, three all 24)
        w_hi = w_tile.to(tl.bfloat16, fp_downcast_rounding="rtz")
        w_res = w_tile - w_hi.to(tl.float32)
        if MIX_TERMS == 3:
            w_mid = w_res.to(tl.bfloat16, fp_downcast_rounding="rtz")
            w_lo = (w_res - w_mid.to(tl.float32)).to(tl.bfloat16)
            acc_lo2 = tl.dot(xb, w_lo, acc_lo2)
        else:
            w_mid = w_res.to(tl.bfloat16)
        acc = tl.dot(xb, w_hi, acc)
        acc_lo = tl.dot(xb, w_mid, acc_lo)
        sq += tl.sum(xt * xt, axis=1)
    if MIX_TERMS == 3:
        acc_lo = acc_lo + acc_lo2
    tl.store(
        part_mix_ptr + (pid_t * M + offs_m[:, None]) * MIX + offs_n[None, :],
        acc + acc_lo,
        mask=m2 & mask_n[None, :],
    )
    tl.store(part_sq_ptr + pid_t * M + offs_m, sq, mask=mask_m)
    if HAS_COMBINE:
        yb = y.to(y_ptr.dtype.element_ty)
        tl.store(
            y_ptr + offs_m[:, None] * H + offs_h[None, :],
            yb,
            mask=m2,
        )
        if WRITE_YSQ:
            yf = yb.to(tl.float32)
            tl.store(ysq_ptr + pid_t * M + offs_m, tl.sum(yf * yf, axis=1), mask=mask_m)


@gluon.jit
def _hc_gl_mix_tail(vb, w, part_mix_ptr, pid_t, pid_m, M, col0, ncols, mma: gl.constexpr, xs_l: gl.constexpr,
                    mx_l: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_M: gl.constexpr):
    """The mixing dot of _hc_boundary_partial_kernel_gl for a program that skips the y path: the same split-bf16
    MFMA chain, copy fold tree and masked part_mix store as its uneven-partition branch."""
    w_hi = w.to(gl.bfloat16, fp_downcast_rounding="rtz")
    w_lo = (w - w_hi.to(gl.float32)).to(gl.bfloat16)
    acc = gl.amd.cdna4.mfma(vb, w_hi, gl.zeros([vb.shape[0], BLOCK_M, MIX_PAD], gl.float32, mma))
    acc = gl.amd.cdna4.mfma(vb, w_lo, acc)
    acc_s = gl.allocate_shared_memory(gl.float32, [vb.shape[0], BLOCK_M, MIX_PAD], xs_l, acc)
    fa = gl.reshape(gl.permute(acc_s.load(mx_l), [1, 2, 0]), [BLOCK_M, MIX_PAD, 2, 2])
    fe, fo = gl.split(fa)
    f0, f2 = gl.split(fe)
    f1, f3 = gl.split(fo)
    mixv = (f0 + f1) + (f2 + f3)
    om = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, mixv.type.layout))
    ol = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mixv.type.layout))
    on = col0 + ol
    gl.store(part_mix_ptr + (pid_t * M + om[:, None]) * MIX + on[None, :], mixv,
             mask=(om < M)[:, None] & ((ol < ncols) & (on < MIX))[None, :])


@gluon.jit
def _hc_boundary_partial_kernel_gl(
    x_ptr,
    res_ptr,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_ptr,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    ysq_ptr,
    M,
    H,
    x_stride_m,
    res_stride_m,
    w_stride_n,
    HC: gl.constexpr,
    MIX: gl.constexpr,
    MIX_PAD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NSPLIT: gl.constexpr = 1,
    NCOL0: gl.constexpr = 0,
    NCOL: gl.constexpr = 0,
):
    """Gluon, HAS_POST + HAS_COMBINE + ysq, 4 waves, grid (H // BLOCK_K, cdiv(M, BLOCK_M), NSPLIT): wave k owns hidden
    copy k; program n of axis 2 owns mixing columns [n * MIX_PAD, (n + 1) * MIX_PAD) (NCOL == 0), or with NCOL > 0
    program 0 owns NCOL0 columns and each later program NCOL (NCOL0 = 0: program 0 loads no hc_fn bytes and stores
    no part_mix); only n = 0 writes residual_out / y / part_sq / ysq.
    Every [HC, BLOCK_M, BLOCK_K] tensor lives in the A-operand layout of a rank-3 bf16 [16, 16, 32] MFMA with
    warps_per_cta [4, 1, 1], so res_out[k] = post[k]*x + sum_j comb[j,k]*res[j] (aiter::mhc_post's order) is
    computed, stored and fed to the matrix core with no layout change; x / res are loaded by every wave (L1-served).
    The mixing dot runs on split bf16 hc_fn terms (hi rtz + lo, chained on one accumulator). part_mix and y fold the
    copy axis through one LDS exchange each (the copies land in a lane's registers, then a fixed tree); part_sq and ysq
    fold with gl.sum across the waves; every order is fixed."""
    gl.static_assert(HC == 4)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[4, 1, 1])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    a2: gl.constexpr = gl.SliceLayout(2, a_l)
    a1: gl.constexpr = gl.SliceLayout(1, a_l)
    pid_t = gl.program_id(0)
    pid_m = gl.program_id(1)
    if NSPLIT > 1:
        pid_n = gl.program_id(2)
    else:
        pid_n = 0
    # [HC, BLOCK_M, BLOCK_K] indices in a_l
    c3 = gl.arange(0, HC, gl.SliceLayout(1, a2))[:, None][:, :, None]
    rows = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(0, a2))
    m3 = rows[None, :][:, :, None]
    h3 = (pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, a1)))[None, :][:, None, :]
    mm3 = m3 < M
    m64 = m3.to(gl.int64)
    # hc_fn: [HC, BLOCK_K, MIX_PAD] in the B-operand layout (8 consecutive hidden indices per lane); with NSPLIT
    # programs along axis 2, program n owns mixing columns [n * MIX_PAD, (n + 1) * MIX_PAD)
    b2: gl.constexpr = gl.SliceLayout(2, b_l)
    b1: gl.constexpr = gl.SliceLayout(1, b_l)
    wc = gl.arange(0, HC, gl.SliceLayout(1, b2))[:, None][:, :, None]
    wh = (pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, b2)))[None, :][:, :, None]
    if NCOL == 0:
        wn = (pid_n * MIX_PAD + gl.arange(0, MIX_PAD, gl.SliceLayout(0, b1)))[None, :][:, None, :]
        w = gl.load(w_ptr + wn * w_stride_n + wc * H + wh, mask=wn < MIX, other=0.0)
    else:
        # uneven partition: program 0 owns columns [0, NCOL0), program n >= 1 owns NCOL columns after them
        # (NCOL0 <= NCOL, so col0 = max(n * NCOL + NCOL0 - NCOL, 0)); NCOL0 = 0 leaves program 0 the y path only
        col0 = gl.maximum(pid_n * NCOL + (NCOL0 - NCOL), 0)
        ncols = NCOL - (pid_n == 0).to(gl.int32) * (NCOL - NCOL0)
        wl = gl.arange(0, MIX_PAD, gl.SliceLayout(0, b1))[None, :][:, None, :]
        wn = col0 + wl
        w = gl.load(w_ptr + wn * w_stride_n + wc * H + wh, mask=(wl < ncols) & (wn < MIX), other=0.0)
    xa = gl.load(x_ptr + m64 * x_stride_m + h3, mask=mm3, other=0.0).to(gl.float32)
    r_off = m64 * res_stride_m + h3
    r0 = gl.load(res_ptr + r_off + 0 * H, mask=mm3, other=0.0).to(gl.float32)
    r1 = gl.load(res_ptr + r_off + 1 * H, mask=mm3, other=0.0).to(gl.float32)
    r2 = gl.load(res_ptr + r_off + 2 * H, mask=mm3, other=0.0).to(gl.float32)
    r3 = gl.load(res_ptr + r_off + 3 * H, mask=mm3, other=0.0).to(gl.float32)
    # + 0.0 maps -0.0 to +0.0 as the Triton kernel's one-hot extraction does
    pk = gl.load(post_in_ptr + m64 * HC + c3, mask=mm3, other=0.0) + 0.0
    q0 = gl.load(comb_in_ptr + m64 * (HC * HC) + 0 * HC + c3, mask=mm3, other=0.0) + 0.0
    q1 = gl.load(comb_in_ptr + m64 * (HC * HC) + 1 * HC + c3, mask=mm3, other=0.0) + 0.0
    q2 = gl.load(comb_in_ptr + m64 * (HC * HC) + 2 * HC + c3, mask=mm3, other=0.0) + 0.0
    q3 = gl.load(comb_in_ptr + m64 * (HC * HC) + 3 * HC + c3, mask=mm3, other=0.0) + 0.0
    pp = gl.load(pre_prev_ptr + m64 * HC + c3, mask=mm3, other=0.0).to(gl.float32) + 0.0
    v = xa * pk
    v = v + r0 * q0
    v = v + r1 * q1
    v = v + r2 * q2
    v = v + r3 * q3
    vb = v.to(gl.bfloat16)
    # NCOL0 == 0 (with NCOL > 0): program 0 runs the y path only, the others the mixing dot only
    Y_ONLY0: gl.constexpr = NCOL > 0 and NCOL0 == 0
    if not Y_ONLY0:
        w_hi = w.to(gl.bfloat16, fp_downcast_rounding="rtz")
        w_lo = (w - w_hi.to(gl.float32)).to(gl.bfloat16)
        acc = gl.amd.cdna4.mfma(vb, w_hi, gl.zeros([HC, BLOCK_M, MIX_PAD], gl.float32, mma))
        acc = gl.amd.cdna4.mfma(vb, w_lo, acc)
    xs_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    mx_l: gl.constexpr = gl.BlockedLayout([HC, 1, MIX_PAD // 16], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    yx_l: gl.constexpr = gl.BlockedLayout([HC, 1, 4], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    # the y path first: its stores, LDS fold and part_sq / ysq sums run while the MFMA chain is in flight
    if pid_n == 0:
        gl.store(res_out_ptr + m64 * (HC * H) + c3 * H + h3, vb, mask=mm3)
        xt = vb.to(gl.float32)
        # copy-axis folds through one LDS exchange each: the copy axis lands in a lane's registers
        t_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, BLOCK_K], xs_l, xt * pp)
        sq = gl.sum(gl.sum(xt * xt, axis=2), axis=0)
        sm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, sq.type.layout)
        gl.store(part_sq_ptr + pid_t * M + sm, sq, mask=sm < M)
        y = gl.sum(t_s.load(yx_l), axis=0)
        yb = y.to(gl.bfloat16)
        ym = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, y.type.layout))
        yh = pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, y.type.layout))
        gl.store(y_ptr + ym.to(gl.int64)[:, None] * H + yh[None, :], yb, mask=(ym < M)[:, None])
        yf = yb.to(gl.float32)
        ys = gl.sum(yf * yf, axis=1)
        gl.store(ysq_ptr + pid_t * M + ym, ys, mask=ym < M)
    if Y_ONLY0:
        if pid_n > 0:
            _hc_gl_mix_tail(vb, w, part_mix_ptr, pid_t, pid_m, M, col0, ncols, mma, xs_l, mx_l,
                            MIX=MIX, MIX_PAD=MIX_PAD, BLOCK_M=BLOCK_M)
    else:
        acc_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, MIX_PAD], xs_l, acc)
        # the copy fold of part_mix as an explicit (c0 + c1) + (c2 + c3) tree: the order gl.sum takes over 4 in-thread
        # copies at MIX_PAD 32, kept explicit so the bits do not depend on MIX_PAD (the N split)
        fa = gl.reshape(gl.permute(acc_s.load(mx_l), [1, 2, 0]), [BLOCK_M, MIX_PAD, 2, 2])
        fe, fo = gl.split(fa)
        f0, f2 = gl.split(fe)
        f1, f3 = gl.split(fo)
        mixv = (f0 + f1) + (f2 + f3)
        om = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, mixv.type.layout))
        if NCOL == 0:
            on = pid_n * MIX_PAD + gl.arange(0, MIX_PAD, gl.SliceLayout(0, mixv.type.layout))
            gl.store(part_mix_ptr + (pid_t * M + om[:, None]) * MIX + on[None, :], mixv,
                     mask=(om < M)[:, None] & (on < MIX)[None, :])
        else:
            ol = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mixv.type.layout))
            on = col0 + ol
            gl.store(part_mix_ptr + (pid_t * M + om[:, None]) * MIX + on[None, :], mixv,
                     mask=(om < M)[:, None] & ((ol < ncols) & (on < MIX))[None, :])


@gluon.jit
def _gl_rows_coefs(k: gl.constexpr, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC: gl.constexpr):
    """Row coefficients of copy k (block-local rows rl, clamped in range: no mask). + 0.0 maps -0.0 to +0.0 as the
    Triton kernel's one-hot extraction does."""
    pk = gl.amd.cdna4.buffer_load(post_in_ptr, rl * HC + k) + 0.0
    q0 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (0 * HC + k)) + 0.0
    q1 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (1 * HC + k)) + 0.0
    q2 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (2 * HC + k)) + 0.0
    q3 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (3 * HC + k)) + 0.0
    pp = gl.amd.cdna4.buffer_load(pre_prev_ptr, rl * HC + k).to(gl.float32) + 0.0
    return pk, q0, q1, q2, q3, pp


@gluon.jit
def _gl_rows_copy(k: gl.constexpr, xa, r0, r1, r2, r3, w, pk, q0, q1, q2, q3, pp, y, acc, ro_off, m2,
                  res_out_ptr, H):
    """Copy k of one row block: stores res_out[k] (from the A-operand layout), adds its pre_prev[k] term to y and
    its split-bf16 mixing dot (hi rtz, then lo) to acc (the caller passes zeros: one accumulator per copy, as one
    chain over the copies serialized the MFMAs); returns y, its row sum of squares and acc."""
    v = xa.to(gl.float32) * pk[:, None]
    v = v + r0.to(gl.float32) * q0[:, None]
    v = v + r1.to(gl.float32) * q1[:, None]
    v = v + r2.to(gl.float32) * q2[:, None]
    v = v + r3.to(gl.float32) * q3[:, None]
    vb = v.to(gl.bfloat16)
    gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2)
    xt = vb.to(gl.float32)
    y = y + xt * pp[:, None]
    sq = gl.sum(xt * xt, axis=1)
    w_hi = w.to(gl.bfloat16, fp_downcast_rounding="rtz")
    w_lo = (w - w_hi.to(gl.float32)).to(gl.bfloat16)
    acc = gl.amd.cdna4.mfma(vb, w_hi, acc)
    acc = gl.amd.cdna4.mfma(vb, w_lo, acc)
    return y, sq, acc


@gluon.jit
def _hc_boundary_partial_kernel_gl_rows(
    x_ptr,
    res_ptr,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_ptr,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    ysq_ptr,
    M,
    H,
    x_stride_m,
    res_stride_m,
    w_stride_n,
    HC: gl.constexpr,
    MIX: gl.constexpr,
    MIX_PAD: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NW: gl.constexpr,
    WN: gl.constexpr,
    PF: gl.constexpr,
):
    """Gluon, HAS_POST + HAS_COMBINE + ysq, grid (H // BLOCK_K, cdiv(M, 16 * NW)), NW x WN waves: each wave owns 16
    rows (and MIX_PAD / WN mixing columns) and runs all four copies, so x / residual are loaded once per wave and every
    copy fold stays in registers, no LDS. The [16 * NW, BLOCK_K] tiles live in the A-operand layout of a bf16
    [16, 16, 32] MFMA and the fp32 hc_fn tile is loaded straight into the B-operand layout and split there into bf16 hi
    (rtz) + lo terms. Copy folds, all fixed: part_mix and part_sq (c0 + c1) + (c2 + c3), y
    sequential from copy 0 (residual_out and y match the Triton kernel bitwise).
    PF = 2 DMAs the four hc_fn tiles to LDS after the register loads (one VMEM phase, no VGPRs held for them: register
    loads of hc_fn were sunk by LLVM to their uses, one exposed round trip per tile); PF = 4 loads the four hc_fn tiles
    up front, PF = 1 issues copy k + 1's load before copy k's work (both compile to the sunk order)."""
    gl.static_assert(HC == 4)
    BLOCK_M: gl.constexpr = 16 * NW
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[NW, WN])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    pid_t = gl.program_id(0)
    pid_m = gl.program_id(1)
    # every access is a buffer op: the CTA's origin rides the scalar base, lanes take 32-bit block-local offsets
    row0 = pid_m * BLOCK_M
    r0_64 = row0.to(gl.int64)
    col0 = pid_t * BLOCK_K
    x_ptr += r0_64 * x_stride_m + col0
    res_ptr += r0_64 * res_stride_m + col0
    res_out_ptr += r0_64 * (HC * H) + col0
    y_ptr += r0_64 * H + col0
    post_in_ptr += r0_64 * HC
    comb_in_ptr += r0_64 * (HC * HC)
    pre_prev_ptr += r0_64 * HC
    w_ptr += col0
    sl = pid_t * M + row0
    part_mix_ptr += sl.to(gl.int64) * MIX
    part_sq_ptr += sl
    ysq_ptr += sl
    lr = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_l))
    m2 = (row0 + lr < M)[:, None]
    # loads read row min(row, M - 1): no load masks (stores stay masked)
    rl = gl.minimum(lr, M - 1 - row0)
    hk = gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_l))
    wk = gl.arange(0, BLOCK_K, gl.SliceLayout(1, b_l))
    wn = gl.arange(0, MIX_PAD, gl.SliceLayout(0, b_l))
    w_off = wn[None, :] * w_stride_n + wk[:, None]
    wmask = (wn < MIX)[None, :] & (wk >= 0)[:, None]
    if PF == 2:
        xa = gl.amd.cdna4.buffer_load(x_ptr, rl[:, None] * x_stride_m + hk[None, :])
        r_off = rl[:, None] * res_stride_m + hk[None, :]
        r0 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 0 * H)
        r1 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 1 * H)
        r2 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 2 * H)
        r3 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 3 * H)
        p0, q00, q01, q02, q03, pp0 = _gl_rows_coefs(0, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p1, q10, q11, q12, q13, pp1 = _gl_rows_coefs(1, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p2, q20, q21, q22, q23, pp2 = _gl_rows_coefs(2, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p3, q30, q31, q32, q33, pp3 = _gl_rows_coefs(3, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        # the four hc_fn tiles DMA'd straight to LDS ([copy * MIX_PAD + n, k], 16 B per lane), no VGPRs held;
        # rows n >= MIX read row MIX - 1 (no mask): they reach only acc columns the store drops
        cp_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NW * WN, 1], [1, 0])
        cr = gl.arange(0, HC * MIX_PAD, gl.SliceLayout(1, cp_l))
        ck = gl.arange(0, BLOCK_K, gl.SliceLayout(0, cp_l))
        cn = gl.minimum(cr % MIX_PAD, MIX - 1)
        c_off = (cn * w_stride_n + (cr // MIX_PAD) * H)[:, None] + ck[None, :]
        w_s = gl.allocate_shared_memory(gl.float32, [HC * MIX_PAD, BLOCK_K],
                                        gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
        gl.amd.cdna4.async_copy.buffer_load_to_shared(w_s, w_ptr, c_off)
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(0)
        w0 = w_s.slice(0 * MIX_PAD, MIX_PAD).permute((1, 0)).load(b_l)
        w1 = w_s.slice(1 * MIX_PAD, MIX_PAD).permute((1, 0)).load(b_l)
        w2 = w_s.slice(2 * MIX_PAD, MIX_PAD).permute((1, 0)).load(b_l)
        w3 = w_s.slice(3 * MIX_PAD, MIX_PAD).permute((1, 0)).load(b_l)
    else:
        w0 = gl.amd.cdna4.buffer_load(w_ptr, w_off + 0 * H, mask=wmask, other=0.0)
        w1 = gl.amd.cdna4.buffer_load(w_ptr, w_off + 1 * H, mask=wmask, other=0.0)
        if PF == 4:
            w2 = gl.amd.cdna4.buffer_load(w_ptr, w_off + 2 * H, mask=wmask, other=0.0)
            w3 = gl.amd.cdna4.buffer_load(w_ptr, w_off + 3 * H, mask=wmask, other=0.0)
        xa = gl.amd.cdna4.buffer_load(x_ptr, rl[:, None] * x_stride_m + hk[None, :])
        r_off = rl[:, None] * res_stride_m + hk[None, :]
        r0 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 0 * H)
        r1 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 1 * H)
        r2 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 2 * H)
        r3 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 3 * H)
        p0, q00, q01, q02, q03, pp0 = _gl_rows_coefs(0, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p1, q10, q11, q12, q13, pp1 = _gl_rows_coefs(1, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p2, q20, q21, q22, q23, pp2 = _gl_rows_coefs(2, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p3, q30, q31, q32, q33, pp3 = _gl_rows_coefs(3, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    ro_off = lr[:, None] * (HC * H) + hk[None, :]
    y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, a_l)
    zacc = gl.zeros([BLOCK_M, MIX_PAD], gl.float32, mma)
    y, s0, a0 = _gl_rows_copy(0, xa, r0, r1, r2, r3, w0, p0, q00, q01, q02, q03, pp0, y, zacc,
                                 ro_off, m2, res_out_ptr, H)
    if PF == 1:
        w2 = gl.amd.cdna4.buffer_load(w_ptr, w_off + 2 * H, mask=wmask, other=0.0)
    y, s1, a1 = _gl_rows_copy(1, xa, r0, r1, r2, r3, w1, p1, q10, q11, q12, q13, pp1, y, zacc,
                                 ro_off, m2, res_out_ptr, H)
    if PF == 1:
        w3 = gl.amd.cdna4.buffer_load(w_ptr, w_off + 3 * H, mask=wmask, other=0.0)
    y, s2, a2 = _gl_rows_copy(2, xa, r0, r1, r2, r3, w2, p2, q20, q21, q22, q23, pp2, y, zacc,
                                 ro_off, m2, res_out_ptr, H)
    y, s3, a3 = _gl_rows_copy(3, xa, r0, r1, r2, r3, w3, p3, q30, q31, q32, q33, pp3, y, zacc,
                                 ro_off, m2, res_out_ptr, H)
    yb = y.to(gl.bfloat16)
    gl.amd.cdna4.buffer_store(yb, y_ptr, lr[:, None] * H + hk[None, :], mask=m2)
    yf = yb.to(gl.float32)
    rm = row0 + lr < M
    gl.amd.cdna4.buffer_store(gl.sum(yf * yf, axis=1), ysq_ptr, lr, mask=rm)
    gl.amd.cdna4.buffer_store((s0 + s1) + (s2 + s3), part_sq_ptr, lr, mask=rm)
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mma))
    on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mma))
    acc = (a0 + a1) + (a2 + a3)
    gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * MIX + on[None, :],
                              mask=(row0 + om < M)[:, None] & (on < MIX)[None, :])


@gluon.jit
def _gl_persist_coefs(k: gl.constexpr, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC: gl.constexpr):
    """Copy of _gl_rows_coefs (same arithmetic)."""
    pk = gl.amd.cdna4.buffer_load(post_in_ptr, rl * HC + k) + 0.0
    q0 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (0 * HC + k)) + 0.0
    q1 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (1 * HC + k)) + 0.0
    q2 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (2 * HC + k)) + 0.0
    q3 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (3 * HC + k)) + 0.0
    pp = gl.amd.cdna4.buffer_load(pre_prev_ptr, rl * HC + k).to(gl.float32) + 0.0
    return pk, q0, q1, q2, q3, pp


@gluon.jit
def _gl_persist_copy(k: gl.constexpr, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, pk, q0, q1, q2, q3, pp, y, acc, ro_off,
                     m2, res_out_ptr, H, b_l: gl.constexpr, MIX_PAD: gl.constexpr, SHARED_SPLIT: gl.constexpr):
    """Copy of _gl_rows_copy with the fp32 hc_fn tile of copy k read from LDS (rows k * MIX_PAD.., [N, K])."""
    v = xa.to(gl.float32) * pk[:, None]
    v = v + r0.to(gl.float32) * q0[:, None]
    v = v + r1.to(gl.float32) * q1[:, None]
    v = v + r2.to(gl.float32) * q2[:, None]
    v = v + r3.to(gl.float32) * q3[:, None]
    vb = v.to(gl.bfloat16)
    gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2)
    xt = vb.to(gl.float32)
    y = y + xt * pp[:, None]
    sq = gl.sum(xt * xt, axis=1)
    if SHARED_SPLIT:
        w_hi = hi_s.slice(k * MIX_PAD, MIX_PAD, dim=0).permute((1, 0)).load(b_l)
        w_lo = lo_s.slice(k * MIX_PAD, MIX_PAD, dim=0).permute((1, 0)).load(b_l)
    else:
        w = w_s.slice(k * MIX_PAD, MIX_PAD, dim=0).permute((1, 0)).load(b_l)
        w_hi = w.to(gl.bfloat16, fp_downcast_rounding="rtz")
        w_lo = (w - w_hi.to(gl.float32)).to(gl.bfloat16)
    acc = gl.amd.cdna4.mfma(vb, w_hi, acc)
    acc = gl.amd.cdna4.mfma(vb, w_lo, acc)
    return y, sq, acc


@gluon.jit
def _hc_boundary_partial_kernel_gl_persist(
    x_ptr,
    res_ptr,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_ptr,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    ysq_ptr,
    M,
    H,
    x_stride_m,
    res_stride_m,
    w_stride_n,
    HC: gl.constexpr,
    MIX: gl.constexpr,
    MIX_PAD: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NW: gl.constexpr,
    WN: gl.constexpr,
    SHARED_SPLIT: gl.constexpr,
):
    """The rows kernel (_hc_boundary_partial_kernel_gl_rows, same arithmetic and folds, bitwise the same outputs)
    with one load phase per CTA: the CTA's four fp32 hc_fn tiles go straight to LDS by DMA ([HC * MIX_PAD, BLOCK_K],
    N-major, 16-byte chunks XOR-swizzled by row so the B-operand reads are conflict free; rows past MIX read 0), then
    x / residual / coefficients are issued, then one wait. Each wave reads its B columns from LDS per copy."""
    gl.static_assert(HC == 4)
    BLOCK_M: gl.constexpr = 16 * NW
    NWT: gl.constexpr = NW * WN
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[NW, WN])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    cp_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NWT, 1], [1, 0])
    sw_l: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 16, [1, 0])
    lin_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    pid_t = gl.program_id(0)
    pid_m = gl.program_id(1)
    row0 = pid_m * BLOCK_M
    r0_64 = row0.to(gl.int64)
    col0 = pid_t * BLOCK_K
    x_ptr += r0_64 * x_stride_m + col0
    res_ptr += r0_64 * res_stride_m + col0
    res_out_ptr += r0_64 * (HC * H) + col0
    y_ptr += r0_64 * H + col0
    post_in_ptr += r0_64 * HC
    comb_in_ptr += r0_64 * (HC * HC)
    pre_prev_ptr += r0_64 * HC
    w_ptr += col0
    sl = pid_t * M + row0
    part_mix_ptr += sl.to(gl.int64) * MIX
    part_sq_ptr += sl
    ysq_ptr += sl
    # hc_fn: LDS row r = k * MIX_PAD + n, 16-byte chunk c holds global chunk c ^ (r % 16)
    w_s = gl.allocate_shared_memory(gl.float32, [HC * MIX_PAD, BLOCK_K], sw_l)
    cr = gl.arange(0, HC * MIX_PAD, gl.SliceLayout(1, cp_l))
    cc = gl.arange(0, BLOCK_K, gl.SliceLayout(0, cp_l))
    cn = cr % MIX_PAD
    ck = cr // MIX_PAD
    gcol = ((cc[None, :] // 4) ^ (cr[:, None] % 16)) * 4 + (cc[None, :] % 4)
    w_off = (cn * w_stride_n + ck * H)[:, None] + gcol
    w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 4]), [1, 4])
    wmask = (cn < MIX)[:, None] & (cc >= 0)[None, :]
    gl.amd.cdna4.async_copy.buffer_load_to_shared(w_s._reinterpret(gl.float32, [HC * MIX_PAD, BLOCK_K], lin_l),
                                                  w_ptr, w_off, mask=wmask)
    gl.amd.cdna4.async_copy.commit_group()
    lr = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_l))
    m2 = (row0 + lr < M)[:, None]
    rl = gl.minimum(lr, M - 1 - row0)
    hk = gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_l))
    xa = gl.amd.cdna4.buffer_load(x_ptr, rl[:, None] * x_stride_m + hk[None, :])
    r_off = rl[:, None] * res_stride_m + hk[None, :]
    r0 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 0 * H)
    r1 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 1 * H)
    r2 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 2 * H)
    r3 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 3 * H)
    ro_off = lr[:, None] * (HC * H) + hk[None, :]
    p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs(0, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs(1, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs(2, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs(3, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    gl.amd.cdna4.async_copy.wait_group(0)
    if SHARED_SPLIT:
        # the hi (rtz) / lo split once per CTA (not once per wave), into two bf16 [N, K] LDS tiles
        wf = w_s.load(cp_l)
        whi = wf.to(gl.bfloat16, fp_downcast_rounding="rtz")
        wlo = (wf - whi.to(gl.float32)).to(gl.bfloat16)
        hs_l: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        hi_s = gl.allocate_shared_memory(gl.bfloat16, [HC * MIX_PAD, BLOCK_K], hs_l, whi)
        lo_s = gl.allocate_shared_memory(gl.bfloat16, [HC * MIX_PAD, BLOCK_K], hs_l, wlo)
    else:
        hi_s = w_s
        lo_s = w_s
    y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, a_l)
    zacc = gl.zeros([BLOCK_M, MIX_PAD], gl.float32, mma)
    y, s0, a0 = _gl_persist_copy(0, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p0, q00, q01, q02, q03, pp0, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    y, s1, a1 = _gl_persist_copy(1, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p1, q10, q11, q12, q13, pp1, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    y, s2, a2 = _gl_persist_copy(2, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p2, q20, q21, q22, q23, pp2, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    y, s3, a3 = _gl_persist_copy(3, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p3, q30, q31, q32, q33, pp3, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    yb = y.to(gl.bfloat16)
    gl.amd.cdna4.buffer_store(yb, y_ptr, lr[:, None] * H + hk[None, :], mask=m2)
    yf = yb.to(gl.float32)
    rm = row0 + lr < M
    gl.amd.cdna4.buffer_store(gl.sum(yf * yf, axis=1), ysq_ptr, lr, mask=rm)
    gl.amd.cdna4.buffer_store((s0 + s1) + (s2 + s3), part_sq_ptr, lr, mask=rm)
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mma))
    on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mma))
    acc = (a0 + a1) + (a2 + a3)
    gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * MIX + on[None, :],
                              mask=(row0 + om < M)[:, None] & (on < MIX)[None, :])


@gluon.jit
def _gl_persist_block(pid_t, row0, x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr, res_out_ptr, y_ptr,
                      part_mix_ptr, part_sq_ptr, ysq_ptr, M, H, x_stride_m, res_stride_m, w_stride_n,
                      HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_K: gl.constexpr,
                      NW: gl.constexpr, WN: gl.constexpr, SHARED_SPLIT: gl.constexpr):
    """The body of _hc_boundary_partial_kernel_gl_persist for the [16 * NW]-row block at row0 (same arithmetic)."""
    BLOCK_M: gl.constexpr = 16 * NW
    NWT: gl.constexpr = NW * WN
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[NW, WN])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    cp_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NWT, 1], [1, 0])
    sw_l: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 16, [1, 0])
    lin_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    r0_64 = row0.to(gl.int64)
    col0 = pid_t * BLOCK_K
    x_ptr += r0_64 * x_stride_m + col0
    res_ptr += r0_64 * res_stride_m + col0
    res_out_ptr += r0_64 * (HC * H) + col0
    y_ptr += r0_64 * H + col0
    post_in_ptr += r0_64 * HC
    comb_in_ptr += r0_64 * (HC * HC)
    pre_prev_ptr += r0_64 * HC
    w_ptr += col0
    sl = pid_t * M + row0
    part_mix_ptr += sl.to(gl.int64) * MIX
    part_sq_ptr += sl
    ysq_ptr += sl
    w_s = gl.allocate_shared_memory(gl.float32, [HC * MIX_PAD, BLOCK_K], sw_l)
    cr = gl.arange(0, HC * MIX_PAD, gl.SliceLayout(1, cp_l))
    cc = gl.arange(0, BLOCK_K, gl.SliceLayout(0, cp_l))
    cn = cr % MIX_PAD
    ck = cr // MIX_PAD
    gcol = ((cc[None, :] // 4) ^ (cr[:, None] % 16)) * 4 + (cc[None, :] % 4)
    w_off = (cn * w_stride_n + ck * H)[:, None] + gcol
    w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 4]), [1, 4])
    wmask = (cn < MIX)[:, None] & (cc >= 0)[None, :]
    gl.amd.cdna4.async_copy.buffer_load_to_shared(w_s._reinterpret(gl.float32, [HC * MIX_PAD, BLOCK_K], lin_l),
                                                  w_ptr, w_off, mask=wmask)
    gl.amd.cdna4.async_copy.commit_group()
    lr = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_l))
    m2 = (row0 + lr < M)[:, None]
    rl = gl.minimum(lr, M - 1 - row0)
    hk = gl.arange(0, BLOCK_K, gl.SliceLayout(0, a_l))
    xa = gl.amd.cdna4.buffer_load(x_ptr, rl[:, None] * x_stride_m + hk[None, :])
    r_off = rl[:, None] * res_stride_m + hk[None, :]
    r0 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 0 * H)
    r1 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 1 * H)
    r2 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 2 * H)
    r3 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 3 * H)
    ro_off = lr[:, None] * (HC * H) + hk[None, :]
    p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs(0, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs(1, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs(2, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs(3, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    gl.amd.cdna4.async_copy.wait_group(0)
    if SHARED_SPLIT:
        wf = w_s.load(cp_l)
        whi = wf.to(gl.bfloat16, fp_downcast_rounding="rtz")
        wlo = (wf - whi.to(gl.float32)).to(gl.bfloat16)
        hs_l: gl.constexpr = gl.SwizzledSharedLayout(8, 1, 8, [1, 0])
        hi_s = gl.allocate_shared_memory(gl.bfloat16, [HC * MIX_PAD, BLOCK_K], hs_l, whi)
        lo_s = gl.allocate_shared_memory(gl.bfloat16, [HC * MIX_PAD, BLOCK_K], hs_l, wlo)
    else:
        hi_s = w_s
        lo_s = w_s
    y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, a_l)
    zacc = gl.zeros([BLOCK_M, MIX_PAD], gl.float32, mma)
    y, s0, a0 = _gl_persist_copy(0, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p0, q00, q01, q02, q03, pp0, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    y, s1, a1 = _gl_persist_copy(1, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p1, q10, q11, q12, q13, pp1, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    y, s2, a2 = _gl_persist_copy(2, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p2, q20, q21, q22, q23, pp2, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    y, s3, a3 = _gl_persist_copy(3, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p3, q30, q31, q32, q33, pp3, y, zacc,
                                 ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT)
    yb = y.to(gl.bfloat16)
    gl.amd.cdna4.buffer_store(yb, y_ptr, lr[:, None] * H + hk[None, :], mask=m2)
    yf = yb.to(gl.float32)
    rm = row0 + lr < M
    gl.amd.cdna4.buffer_store(gl.sum(yf * yf, axis=1), ysq_ptr, lr, mask=rm)
    gl.amd.cdna4.buffer_store((s0 + s1) + (s2 + s3), part_sq_ptr, lr, mask=rm)
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mma))
    on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mma))
    acc = (a0 + a1) + (a2 + a3)
    gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * MIX + on[None, :],
                              mask=(row0 + om < M)[:, None] & (on < MIX)[None, :])


@gluon.jit
def _gl4_tail_block(pid_t, pid_m, x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr, res_out_ptr, y_ptr,
                    part_mix_ptr, part_sq_ptr, ysq_ptr, M, H, x_stride_m, res_stride_m, w_stride_n,
                    HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_M: gl.constexpr,
                    BLOCK_K: gl.constexpr):
    """The body of _hc_boundary_partial_kernel_gl at NSPLIT 1, NCOL 0 for the 16-row block pid_m (same arithmetic)."""
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[4, 1, 1])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    a2: gl.constexpr = gl.SliceLayout(2, a_l)
    a1: gl.constexpr = gl.SliceLayout(1, a_l)
    c3 = gl.arange(0, HC, gl.SliceLayout(1, a2))[:, None][:, :, None]
    rows = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(0, a2))
    m3 = rows[None, :][:, :, None]
    h3 = (pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, a1)))[None, :][:, None, :]
    mm3 = m3 < M
    m64 = m3.to(gl.int64)
    b2: gl.constexpr = gl.SliceLayout(2, b_l)
    b1: gl.constexpr = gl.SliceLayout(1, b_l)
    wc = gl.arange(0, HC, gl.SliceLayout(1, b2))[:, None][:, :, None]
    wh = (pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, b2)))[None, :][:, :, None]
    wn = gl.arange(0, MIX_PAD, gl.SliceLayout(0, b1))[None, :][:, None, :]
    w = gl.load(w_ptr + wn * w_stride_n + wc * H + wh, mask=wn < MIX, other=0.0)
    xa = gl.load(x_ptr + m64 * x_stride_m + h3, mask=mm3, other=0.0).to(gl.float32)
    r_off = m64 * res_stride_m + h3
    r0 = gl.load(res_ptr + r_off + 0 * H, mask=mm3, other=0.0).to(gl.float32)
    r1 = gl.load(res_ptr + r_off + 1 * H, mask=mm3, other=0.0).to(gl.float32)
    r2 = gl.load(res_ptr + r_off + 2 * H, mask=mm3, other=0.0).to(gl.float32)
    r3 = gl.load(res_ptr + r_off + 3 * H, mask=mm3, other=0.0).to(gl.float32)
    pk = gl.load(post_in_ptr + m64 * HC + c3, mask=mm3, other=0.0) + 0.0
    q0 = gl.load(comb_in_ptr + m64 * (HC * HC) + 0 * HC + c3, mask=mm3, other=0.0) + 0.0
    q1 = gl.load(comb_in_ptr + m64 * (HC * HC) + 1 * HC + c3, mask=mm3, other=0.0) + 0.0
    q2 = gl.load(comb_in_ptr + m64 * (HC * HC) + 2 * HC + c3, mask=mm3, other=0.0) + 0.0
    q3 = gl.load(comb_in_ptr + m64 * (HC * HC) + 3 * HC + c3, mask=mm3, other=0.0) + 0.0
    pp = gl.load(pre_prev_ptr + m64 * HC + c3, mask=mm3, other=0.0).to(gl.float32) + 0.0
    v = xa * pk
    v = v + r0 * q0
    v = v + r1 * q1
    v = v + r2 * q2
    v = v + r3 * q3
    vb = v.to(gl.bfloat16)
    w_hi = w.to(gl.bfloat16, fp_downcast_rounding="rtz")
    w_lo = (w - w_hi.to(gl.float32)).to(gl.bfloat16)
    acc = gl.amd.cdna4.mfma(vb, w_hi, gl.zeros([HC, BLOCK_M, MIX_PAD], gl.float32, mma))
    acc = gl.amd.cdna4.mfma(vb, w_lo, acc)
    xs_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    mx_l: gl.constexpr = gl.BlockedLayout([HC, 1, MIX_PAD // 16], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    yx_l: gl.constexpr = gl.BlockedLayout([HC, 1, 4], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    gl.store(res_out_ptr + m64 * (HC * H) + c3 * H + h3, vb, mask=mm3)
    xt = vb.to(gl.float32)
    t_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, BLOCK_K], xs_l, xt * pp)
    sq = gl.sum(gl.sum(xt * xt, axis=2), axis=0)
    sm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, sq.type.layout)
    gl.store(part_sq_ptr + pid_t * M + sm, sq, mask=sm < M)
    y = gl.sum(t_s.load(yx_l), axis=0)
    yb = y.to(gl.bfloat16)
    ym = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, y.type.layout))
    yh = pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, y.type.layout))
    gl.store(y_ptr + ym.to(gl.int64)[:, None] * H + yh[None, :], yb, mask=(ym < M)[:, None])
    yf = yb.to(gl.float32)
    ys = gl.sum(yf * yf, axis=1)
    gl.store(ysq_ptr + pid_t * M + ym, ys, mask=ym < M)
    acc_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, MIX_PAD], xs_l, acc)
    fa = gl.reshape(gl.permute(acc_s.load(mx_l), [1, 2, 0]), [BLOCK_M, MIX_PAD, 2, 2])
    fe, fo = gl.split(fa)
    f0, f2 = gl.split(fe)
    f1, f3 = gl.split(fo)
    mixv = (f0 + f1) + (f2 + f3)
    om = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, mixv.type.layout))
    on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mixv.type.layout))
    gl.store(part_mix_ptr + (pid_t * M + om[:, None]) * MIX + on[None, :], mixv,
             mask=(om < M)[:, None] & (on < MIX)[None, :])


@gluon.jit
def _hc_boundary_partial_kernel_gl_persist2(
    x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr, res_out_ptr, y_ptr, part_mix_ptr, part_sq_ptr,
    ysq_ptr, M, H, x_stride_m, res_stride_m, w_stride_n,
    HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_K: gl.constexpr, NP: gl.constexpr,
    TAIL_FIRST: gl.constexpr,
):
    """Two roles in one 4-wave grid (H // BLOCK_K, NP + cdiv(M - 64 * NP, 16)): NP 64-row persist blocks (NW 4, WN 1,
    shared split) cover rows [0, 64 * NP), 16-row gl4 blocks (NSPLIT 1) the rest; each row's outputs are bitwise
    those of the kernel its role copies. TAIL_FIRST puts the tail blocks at the low pid_m."""
    pid_t = gl.program_id(0)
    pid_m = gl.program_id(1)
    if TAIL_FIRST:
        ntail = gl.num_programs(1) - NP
        is_persist = pid_m >= ntail
        pb = pid_m - ntail
        tb = pid_m
    else:
        is_persist = pid_m < NP
        pb = pid_m
        tb = pid_m - NP
    if is_persist:
        _gl_persist_block(pid_t, pb * 64, x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr, res_out_ptr,
                          y_ptr, part_mix_ptr, part_sq_ptr, ysq_ptr, M, H, x_stride_m, res_stride_m, w_stride_n,
                          HC, MIX, MIX_PAD, BLOCK_K, 4, 1, 1)
    else:
        _gl4_tail_block(pid_t, 4 * NP + tb, x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr,
                        res_out_ptr, y_ptr, part_mix_ptr, part_sq_ptr, ysq_ptr, M, H, x_stride_m, res_stride_m,
                        w_stride_n, HC, MIX, MIX_PAD, 16, BLOCK_K)


# _hc_boundary_partial_kernel_gl_persist where _HC_BOUNDARY_GL_ROUTE says "persist": ((max M, (NW, WN, SHARED_SPLIT)),
# ...), first match wins, past the table the Triton kernel. MI355X, launch 1 alone in graph replay (us, Triton -> NW 4
# WN 1 shared split): M108 8.28 -> 7.50, M120 8.39 -> 7.57, M144 8.64 -> 7.76, M168 8.99 -> 7.94, M192 9.21 -> 8.12,
# but M240 10.76 -> 10.85 (320 CTAs, past one CTA per CU). Per-wave split (SHARED_SPLIT 0) was 0.2-0.35 us slower; NW 2
# WN 2 (the rows grid) +1.1 us, NW 8 WN 1 +2.5 us, NW 1 WN 1 tied at M108 and lost from M144 (+8 us at M240), NW 2 WN 1
# +0.1..+1.4 us. At M <= 96 it takes the rows grid (NW 2 WN 2, per-wave split, bitwise the rows PF2 outputs; (2, 2, 1)
# 0.02-0.04 us slower, NW 4 / NW 8 +0.45 / +2.2 us at M60-96). An 80-row CTA for M240 (240 CTAs, the 16-row tail stacked
# one copy per wave) was bitwise but 11.61 against 10.79 us, at 242 VGPRs: five copies per wave against persist's four.
_HC_BOUNDARY_GL_PERSIST_CFG = ((96, (2, 2, 0)), (192, (4, 1, 1)))
# persist configurations compiled with FMA contraction (the hc_post chain and the y fold become v_fma / v_fmac: 52 of
# them, static VALU 1145 -> 1083, 170 VGPRs either way). MI355X, whole call, driver graph replay, 2 alternated runs:
# -0.07..-0.10 us at M108-192. (4, 1, 1) then no longer matches the rows / (2, 2, 0) / Triton bits (batch invariance
# across the M96 / M97 route edge changes; each kernel stays deterministic). (2, 2, 0) stays unfused: it must stay
# bitwise the rows kernel it alternates with in _HC_BOUNDARY_GL_ROUTE.
_HC_BOUNDARY_GL_PERSIST_FMA = ((4, 1, 1),)
# _hc_boundary_partial_kernel_gl_persist2 past the route table up to this M: NP 64-row persist blocks (rows
# [0, 64 * NP)) + 16-row gl4 tail blocks in one 4-wave grid, 32 KB LDS, 168 VGPRs, so a persist CTA and a tail CTA share
# a CU (320 CTAs at M240 instead of persist's 4th 64-row block doubling 64 CUs). Rows below 64 * NP are bitwise persist
# (4, 1, 1), the rest gl4 at NSPLIT 1 (fused when _HC_BOUNDARY_GL_PERSIST2_FMA, so not the unfused gl4 bits). MI355X,
# whole call M240, driver graph replay, 2 runs each: Triton 16.80 / 16.83 us, persist2 unfused 16.32 / 16.30, fused
# 16.23 / 16.28 / 16.21 / 16.21; tail blocks first (TAIL_FIRST) 17.11 / 17.11; NP 2 (7 tail blocks, 720 CTAs) 19.09 /
# 19.05. Splitting M132 / M144 the same way (NP 2 + tail) tied persist (12.87-12.89 / 13.08-13.14 against
# 12.90-12.92 / 13.08), so those stay on persist.
_HC_BOUNDARY_GL_PERSIST2_MAX_M = 240
_HC_BOUNDARY_GL_PERSIST2_BLOCKS = 3
_HC_BOUNDARY_GL_PERSIST2_TAIL_FIRST = False
_HC_BOUNDARY_GL_PERSIST2_FMA = True
# Which Gluon launch 1 serves M: ((max M, "gl4" | "persist" | "rows"), ...), first match wins; past the table the
# Triton kernel. MI355X, launch 1 alone in graph replay, two runs in opposite arm order agreeing within 0.02 us
# (us, gl4 / persist (2, 2, 0) / rows PF2): M18 5.92 / 5.84 / 6.19, M24 6.27 / 6.05 / 6.37, M30 6.45 / 6.23 / 6.55,
# M36 6.49 / 6.31 / 6.08, M42 6.53 / 6.35 / 6.23, M48 6.56 / 6.37 / 6.36, M60 - / 6.46 / 6.66, M72 - / 6.52 / 6.37,
# M84 - / 6.59 / 6.66, M96 - / 6.67 / 6.92. The 32-row grids (80-240 CTAs) beat gl4's 16-row grid from M24 on.
_HC_BOUNDARY_GL_ROUTE = ((18, "gl4"), (30, "persist"), (48, "rows"), (66, "persist"), (78, "rows"), (192, "persist"))


def _gl_route(m: int):
    for max_m, route in _HC_BOUNDARY_GL_ROUTE:
        if m <= max_m:
            return route
    return None


def _gl_persist_cfg(m: int):
    """(NW, WN, SHARED_SPLIT) for M, or None past the table (the Triton kernel)."""
    for max_m, cfg in _HC_BOUNDARY_GL_PERSIST_CFG:
        if m <= max_m:
            return cfg
    return None


# _hc_boundary_partial_kernel_gl_rows where _HC_BOUNDARY_GL_ROUTE says "rows" (or persist cannot take M) while its
# grid of [16 * NW]-row CTAs fits one dispatch round (M <= 96 on 256 CUs); past that the Triton kernel is faster. MI355X, whole call, driver graph replay
# (us, Triton -> NW 2 WN 2): M60 13.08 -> 12.30, M72 13.27 -> 12.04, M84 13.54 -> 12.47, M96 13.61 -> 12.81, but M108
# 13.99 -> 14.70 and M240 17.26 -> 20.4. WN 1 lost 0.5-1.0 us to WN 2 at M60-96, NW 1 / 4 lost 0.4-2.5 us, all four
# hc_fn tiles up front (PF 4) lost 0.15 us, and one MFMA accumulator chained over the copies (instead of one per copy)
# cost WN 1 about 4 us. The hc_fn tiles DMA'd to LDS (PF 2, bitwise the same outputs) took M60-96 another 0.39-0.42 us
# below PF 1 (3 alternated driver runs); issuing that DMA before the register loads gained only 0.0-0.3 us, and register
# loads forced up front (an impure ~{memory} asm, or waves_per_eu 1 / 2) lost 0.2-3 us.
_HC_BOUNDARY_GL_ROWS_NW = 2
_HC_BOUNDARY_GL_ROWS_WN = 2
_HC_BOUNDARY_GL_ROWS_PF = 2


_HC_BOUNDARY_GLUON = True
_HC_BOUNDARY_GL_WARPS = 4
_HC_BOUNDARY_GL_BLOCK_M = 16
# split the mixing columns over 2 programs up to this M (bitwise the same outputs; MI355X, launch 1 alone in graph
# replay: -0.6 us at M6-12, -0.5 at M18, -0.13 at M24, +0.32 at M30, +0.4..+0.5 at M36-48)
_HC_BOUNDARY_GL_NSPLIT_MAX_M = 24
# uneven column partitions, ((max_m, (programs, columns of program 0, columns of each later program)), ...), first
# match wins; M past every entry takes the even split above. Bitwise the same outputs. Program 0 always carries the
# y path (res_out / y / part_sq / ysq), so at M <= 16 it gets no mixing columns (and runs no MFMA) and two programs
# take 12 each: 240 CTAs, one dispatch round (MI355X, launch 1 alone in graph replay: -0.83 us at M6-16, whole call
# -1.0 us at M6 / M12; past one round, M18-48, it lost +0.3..+2.2 us, and 0+8+8+8 lost everywhere but M6). At M18 program 0 keeps 8 columns (-0.11 us); 8+16 and
# 12+12 were within 0.01 us of 16+8 at M24.
_HC_BOUNDARY_GL_SPLIT = ((16, (3, 0, 12)), (18, (2, 8, 16)))


@functools.cache
def _num_cus(dev: torch.device) -> int:
    return torch.cuda.get_device_properties(dev).multi_processor_count


# the gfx950 prefill kernel computes the mixing dot in fp32 (not bitwise the split-bf16 Triton kernel)
_HC_BOUNDARY_PREFILL_MIN_M = 1024
_HC_BOUNDARY_PREFILL_AUTO = False


# the prefill kernel needs gfx950 (v_permlane*_swap, 16-byte LDS DMA)
_hc_boundary_prefill_available = is_gfx95_supported


@cache_once
def _hc_boundary_prefill_module():
    kernel = "mhc_boundary_hip::HcBoundaryPrefillKernel"
    return load_jit(
        "hc_boundary_prefill_hip",
        cuda_files=["deepseek_v4/mhc_boundary_gfx95.cuh"],
        cuda_wrappers=[
            ("post_combine", f"{kernel}<true>::run"),
            ("stats_only", f"{kernel}<false>::run"),
        ],
        # the hc_post chain must stay separate multiplies and adds, as in the Triton binary
        extra_cuda_cflags=["-ffp-contract=off"],
    )


def _hc_boundary_use_prefill(
    m: int, has_post: bool, has_combine: bool, x: Optional[torch.Tensor]
) -> bool:
    # The decode kernel's mixing dot now runs on split bf16 terms, which the gfx950 prefill kernel does not
    # reproduce: keep every M on the Triton kernel so a row's bits do not depend on M (prefill=True still forces it).
    if not _HC_BOUNDARY_PREFILL_AUTO:
        return False
    if m < _HC_BOUNDARY_PREFILL_MIN_M or not _hc_boundary_prefill_available():
        return False
    if (has_post, has_combine) not in ((True, True), (False, False)):
        return False
    # The LDS DMA moves 16-byte chunks: rows of x must stay 16-byte aligned.
    return x is None or x.stride(0) % 8 == 0


def _hc_boundary_partials(
    x: Optional[torch.Tensor],
    residual: torch.Tensor,
    post_in: Optional[torch.Tensor],
    comb_in: Optional[torch.Tensor],
    pre_prev: Optional[torch.Tensor],
    hc_fn: torch.Tensor,
    residual_out: Optional[torch.Tensor],
    y: Optional[torch.Tensor],
    *,
    hc_mult: int,
    prefill: Optional[bool] = None,
    ysq: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The boundary's first launch: writes residual_out / y when given
    and returns the [slices, M, MIX] mixing partials and [slices, M] row
    sums of squares. prefill forces a regime (tests); None selects by M."""
    m, _, h = residual.shape
    mix = hc_fn.shape[0]
    dev = residual.device
    has_post = x is not None
    has_combine = pre_prev is not None
    num_slices = h // _HC_BOUNDARY_BLOCK_K
    part_mix = torch.empty((num_slices, m, mix), dtype=torch.float32, device=dev)
    part_sq = torch.empty((num_slices, m), dtype=torch.float32, device=dev)
    if m == 0:
        return part_mix, part_sq
    if prefill is None:
        prefill = ysq is None and _hc_boundary_use_prefill(m, has_post, has_combine, x)
    assert not (prefill and ysq is not None)
    placeholder = part_sq
    if prefill:
        mod = _hc_boundary_prefill_module()
        # CTAs per hidden slice: 8 waves each, one CTA per CU by LDS
        ctas = max(6, min(16, triton.cdiv(m, _HC_BOUNDARY_BLOCK_M) // 64))
        fn = mod.post_combine if has_post else mod.stats_only
        fn(
            x if has_post else placeholder,
            residual,
            post_in if has_post else placeholder,
            comb_in if has_post else placeholder,
            pre_prev if has_combine else placeholder,
            hc_fn,
            residual_out if has_post else placeholder,
            y if has_combine else placeholder,
            part_mix,
            part_sq,
            ctas,
        )
        return part_mix, part_sq
    mix_pad = max(16, triton.next_power_of_2(mix))
    # Gluon launch 1 by _HC_BOUNDARY_GL_ROUTE: the 4-wave 16-row kernel at small M, the 32-row persist / rows kernels
    # (one load phase, hc_fn by DMA) up to M96 and persist (64-row CTAs) to M192, each while its grid fits one dispatch
    # round; past them the Triton kernel. The persist and rows outputs are bitwise the same; a row's part_mix /
    # part_sq / y / ysq bits differ between them and the 16-row kernel and the Triton kernel (each deterministic).
    gluon = _HC_BOUNDARY_GLUON and has_post and has_combine and ysq is not None and hc_mult == 4
    route = _gl_route(m) if gluon else None
    if (route == "persist" and mix_pad == 32 and _gl_persist_cfg(m) is not None
            # the 16-byte hc_fn DMA needs offsets the launch proves 16-element aligned
            and hc_fn.stride(0) % 16 == 0 and h % 16 == 0 and hc_fn.data_ptr() % 16 == 0):
        nw, wn, shared = _gl_persist_cfg(m)
        _hc_boundary_partial_kernel_gl_persist[(num_slices, triton.cdiv(m, 16 * nw))](
            x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, part_mix, part_sq, ysq,
            m, h, x.stride(0), residual.stride(0), hc_fn.stride(0),
            HC=hc_mult, MIX=mix, MIX_PAD=mix_pad, BLOCK_K=_HC_BOUNDARY_BLOCK_K, NW=nw, WN=wn,
            SHARED_SPLIT=shared, num_warps=nw * wn, enable_fp_fusion=(nw, wn, shared) in _HC_BOUNDARY_GL_PERSIST_FMA,
        )
        return part_mix, part_sq
    np2 = _HC_BOUNDARY_GL_PERSIST2_BLOCKS
    if (gluon and route is None and 64 * np2 < m <= _HC_BOUNDARY_GL_PERSIST2_MAX_M and mix_pad == 32
            and (np2 + triton.cdiv(m - 64 * np2, 16)) * num_slices <= 2 * _num_cus(dev)
            and hc_fn.stride(0) % 16 == 0 and h % 16 == 0 and hc_fn.data_ptr() % 16 == 0):
        _hc_boundary_partial_kernel_gl_persist2[(num_slices, np2 + triton.cdiv(m - 64 * np2, 16))](
            x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, part_mix, part_sq, ysq,
            m, h, x.stride(0), residual.stride(0), hc_fn.stride(0),
            HC=hc_mult, MIX=mix, MIX_PAD=mix_pad, BLOCK_K=_HC_BOUNDARY_BLOCK_K, NP=np2,
            TAIL_FIRST=_HC_BOUNDARY_GL_PERSIST2_TAIL_FIRST, num_warps=4,
            enable_fp_fusion=_HC_BOUNDARY_GL_PERSIST2_FMA,
        )
        return part_mix, part_sq
    # the rows kernel where routed, or where persist's hc_fn alignment does not hold
    nw, wn = _HC_BOUNDARY_GL_ROWS_NW, _HC_BOUNDARY_GL_ROWS_WN
    if (route in ("rows", "persist") and mix_pad == 32
            and triton.cdiv(m, 16 * nw) * num_slices <= _num_cus(dev)):
        # block-local 32-bit buffer offsets: a CTA spans 16 * NW rows of residual_out, far below 2**31 bytes
        _hc_boundary_partial_kernel_gl_rows[(num_slices, triton.cdiv(m, 16 * nw))](
            x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, part_mix, part_sq, ysq,
            m, h, x.stride(0), residual.stride(0), hc_fn.stride(0),
            HC=hc_mult, MIX=mix, MIX_PAD=mix_pad, BLOCK_K=_HC_BOUNDARY_BLOCK_K, NW=nw, WN=wn,
            PF=_HC_BOUNDARY_GL_ROWS_PF, num_warps=nw * wn, enable_fp_fusion=False,
        )
        return part_mix, part_sq
    gl_bm = _HC_BOUNDARY_GL_BLOCK_M
    if gluon and triton.cdiv(m, gl_bm) * num_slices <= _num_cus(dev):
        bm = gl_bm
        ns = 2 if m <= _HC_BOUNDARY_GL_NSPLIT_MAX_M and mix_pad % 32 == 0 else 1
        tile, ncol0, ncol = mix_pad // ns, 0, 0
        for max_m, (z, c0, c) in _HC_BOUNDARY_GL_SPLIT:
            if m <= max_m:
                if c0 <= c <= 16 and c0 + (z - 1) * c == mix:
                    ns, tile, ncol0, ncol = z, 16, c0, c
                break
        _hc_boundary_partial_kernel_gl[(num_slices, triton.cdiv(m, bm), ns)](
            x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, part_mix, part_sq, ysq,
            m, h, x.stride(0), residual.stride(0), hc_fn.stride(0),
            HC=hc_mult, MIX=mix, MIX_PAD=tile, BLOCK_M=bm, BLOCK_K=_HC_BOUNDARY_BLOCK_K,
            NSPLIT=ns, NCOL0=ncol0, NCOL=ncol, num_warps=_HC_BOUNDARY_GL_WARPS, enable_fp_fusion=False,
        )
        return part_mix, part_sq
    narrow = dict(
        BLOCK_M=_HC_BOUNDARY_BLOCK_M,
        num_warps=_HC_BOUNDARY_NUM_WARPS,
        num_stages=_HC_BOUNDARY_NUM_STAGES,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=False,
    )
    # One 16-row tile at every M (one per-row arithmetic). While the grid fits one dispatch round, all four hc_fn
    # tiles are loaded up front (latency-bound); past it co-resident CTAs hide the latency and the prefetch's
    # registers cost more. With the split-bf16 dot the 32-row tile lost to this at M60-96 (MI355X, measured).
    cus = _num_cus(dev)
    prefetch = triton.cdiv(m, _HC_BOUNDARY_BLOCK_M) * num_slices <= cus
    launch = narrow
    block_m = launch["BLOCK_M"]
    grid_m = triton.cdiv(m, block_m)
    _hc_boundary_partial_kernel[(num_slices, grid_m)](
        x if has_post else residual,
        residual,
        post_in if has_post else placeholder,
        comb_in if has_post else placeholder,
        pre_prev if has_combine else placeholder,
        hc_fn,
        residual_out if has_post else placeholder,
        y if has_combine else placeholder,
        part_mix,
        part_sq,
        m,
        h,
        x.stride(0) if has_post else residual.stride(0),
        residual.stride(0),
        hc_fn.stride(0),
        HC=hc_mult,
        MIX=mix,
        MIX_PAD=mix_pad,
        BLOCK_K=_HC_BOUNDARY_BLOCK_K,
        MIX_TERMS=_HC_MIX_TERMS,
        HAS_POST=has_post,
        HAS_COMBINE=has_combine,
        W_PREFETCH=prefetch,
        ysq_ptr=ysq,
        WRITE_YSQ=ysq is not None,
        **launch,
    )
    return part_mix, part_sq


def hc_boundary_fused_deferred(
    x: Optional[torch.Tensor],
    residual: torch.Tensor,
    post_in: Optional[torch.Tensor],
    comb_in: Optional[torch.Tensor],
    pre_prev: Optional[torch.Tensor],
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int,
    sinkhorn_iters: int,
    rms_eps: float,
    hc_eps: float,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], HcCoefficients]:
    """HIP mHC sublayer boundary with the reduce + sinkhorn left pending: residual_out =
    hc_post(x, residual, post_in, comb_in) when x is given, y = sum_k pre_prev[k] * copy_k
    when pre_prev is; returns (residual_out, y, coefficients), see HcCoefficients for how
    the last launch is hosted by the norm that follows the boundary."""
    assert _is_hip, "hc_boundary_fused_deferred launches HIP-only kernels"
    assert hc_mult == 4 and residual.dim() == 3 and residual.shape[1] == hc_mult
    assert residual.stride(2) == 1 and residual.stride(1) == residual.shape[2]
    assert hc_fn.dtype == torch.float32 and hc_fn.stride(1) == 1
    m, _, h = residual.shape
    k = hc_mult * h
    mix = hc_fn.shape[0]
    assert mix == (2 + hc_mult) * hc_mult and hc_fn.shape[1] == k
    assert h % _HC_BOUNDARY_BLOCK_K == 0, h
    dev = residual.device
    has_post = x is not None
    has_combine = pre_prev is not None
    if has_post:
        assert post_in is not None and comb_in is not None
        assert x.shape == (m, h) and x.stride(1) == 1
        post_in = post_in.contiguous().float()
        comb_in = comb_in.contiguous().float()
        residual_out = torch.empty_like(residual)
    else:
        residual_out = None
    if has_combine:
        pre_prev = pre_prev.contiguous()
        y = torch.empty((m, h), dtype=residual.dtype, device=dev)
    else:
        y = None
    part_mix, part_sq = _hc_boundary_partials(
        x,
        residual,
        post_in,
        comb_in,
        pre_prev,
        hc_fn,
        residual_out,
        y,
        hc_mult=hc_mult,
    )
    coefficients = HcCoefficients(
        part_mix,
        part_sq,
        hc_scale,
        hc_base,
        k=k,
        rms_eps=rms_eps,
        mix=mix,
        hc_mult=hc_mult,
        num_slices=part_sq.shape[0],
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
    )
    return residual_out, y, coefficients
