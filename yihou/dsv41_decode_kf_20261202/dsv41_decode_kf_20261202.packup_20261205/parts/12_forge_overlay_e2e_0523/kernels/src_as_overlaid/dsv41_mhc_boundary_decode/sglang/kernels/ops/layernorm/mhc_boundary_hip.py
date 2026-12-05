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
def _gl_st(base, offs, v, mask, CACHE: gl.constexpr):
    """A masked store: "" / ".cs" / ".wt" a gl.store with that cache string; "b" / "b.cs" / "b.wt" a buffer store
    (int32 element offsets, the caller proves every byte below 2**31 - 2) with the cache string after the "b"."""
    if CACHE == "":
        gl.store(base + offs, v, mask=mask)
    elif CACHE == "b":
        gl.amd.cdna4.buffer_store(v, base, offs.to(gl.int32), mask=gl.broadcast(mask, offs)[0])
    elif CACHE == "b.wt":
        gl.amd.cdna4.buffer_store(v, base, offs.to(gl.int32), mask=gl.broadcast(mask, offs)[0], cache=".wt")
    elif CACHE == "b.cs":
        gl.amd.cdna4.buffer_store(v, base, offs.to(gl.int32), mask=gl.broadcast(mask, offs)[0], cache=".cs")
    else:
        gl.store(base + offs, v, mask=mask, cache_modifier=CACHE)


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
def _gl_ld(ptr, offs, mask, BUF: gl.constexpr):
    """A masked load reading 0 off the mask: a buffer load (one offset select, no exec branch; int32 element offsets)
    or a gl.load (exec-mask branch around each vector)."""
    if BUF:
        full = gl.broadcast(mask, offs)[0]
        return gl.amd.cdna4.buffer_load(ptr, offs, mask=full)
    else:
        return gl.load(ptr + offs, mask=mask, other=0.0)


@gluon.jit
def _gl4_act_loads(x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, m3, c3, h3, M, H, x_stride_m,
                   res_stride_m, HC: gl.constexpr, BUF: gl.constexpr):
    """x / residual (raw bf16) and the fp32 coefficients of the rows m3 < M (0 elsewhere), copy c3, hidden h3."""
    mm3 = m3 < M
    if BUF:
        r_off = m3 * res_stride_m + h3
        x_off = m3 * x_stride_m + h3
        c_off = m3 * HC + c3
        cc_off = m3 * (HC * HC) + c3
    else:
        m64 = m3.to(gl.int64)
        r_off = m64 * res_stride_m + h3
        x_off = m64 * x_stride_m + h3
        c_off = m64 * HC + c3
        cc_off = m64 * (HC * HC) + c3
    xa = _gl_ld(x_ptr, x_off, mm3, BUF)
    r0 = _gl_ld(res_ptr, r_off + 0 * H, mm3, BUF)
    r1 = _gl_ld(res_ptr, r_off + 1 * H, mm3, BUF)
    r2 = _gl_ld(res_ptr, r_off + 2 * H, mm3, BUF)
    r3 = _gl_ld(res_ptr, r_off + 3 * H, mm3, BUF)
    pk = _gl_ld(post_in_ptr, c_off, mm3, BUF)
    q0 = _gl_ld(comb_in_ptr, cc_off + 0 * HC, mm3, BUF)
    q1 = _gl_ld(comb_in_ptr, cc_off + 1 * HC, mm3, BUF)
    q2 = _gl_ld(comb_in_ptr, cc_off + 2 * HC, mm3, BUF)
    q3 = _gl_ld(comb_in_ptr, cc_off + 3 * HC, mm3, BUF)
    pp = _gl_ld(pre_prev_ptr, c_off, mm3, BUF).to(gl.float32)
    return xa, r0, r1, r2, r3, pk, q0, q1, q2, q3, pp


@gluon.jit
def _hc_boundary_partial_kernel_gl(
    # argument order = kernarg order: the first 14 SGPRs are preloaded, so what the first loads need (x / residual,
    # their row strides, M, H, then the coefficients) comes first and the activation loads issue before any
    # s_waitcnt lgkmcnt on the kernarg segment
    x_ptr,
    res_ptr,
    M,
    H,
    x_stride_m,
    res_stride_m,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_ptr,
    w_stride_n,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    ysq_ptr,
    HC: gl.constexpr,
    MIX: gl.constexpr,
    MIX_PAD: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NSPLIT: gl.constexpr = 1,
    NCOL0: gl.constexpr = 0,
    NCOL: gl.constexpr = 0,
    W_LATE: gl.constexpr = False,
    BUF: gl.constexpr = False,
    TSW: gl.constexpr = (1, 1),
    ASW: gl.constexpr = (1, 1),
    RO_CACHE: gl.constexpr = "",
    Y_CACHE: gl.constexpr = "",
    PM_CACHE: gl.constexpr = "",
    SQ_CACHE: gl.constexpr = "",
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
        w_msk = wn < MIX
    else:
        # uneven partition: program 0 owns columns [0, NCOL0), program n >= 1 owns NCOL columns after them
        # (NCOL0 <= NCOL, so col0 = max(n * NCOL + NCOL0 - NCOL, 0)); NCOL0 = 0 leaves program 0 the y path only
        col0 = gl.maximum(pid_n * NCOL + (NCOL0 - NCOL), 0)
        ncols = NCOL - (pid_n == 0).to(gl.int32) * (NCOL - NCOL0)
        wl = gl.arange(0, MIX_PAD, gl.SliceLayout(0, b1))[None, :][:, None, :]
        wn = col0 + wl
        w_msk = (wl < ncols) & (wn < MIX)
    w_off = wn * w_stride_n + wc * H + wh
    if not W_LATE:
        w = _gl_ld(w_ptr, w_off, w_msk, BUF)
    xa, r0, r1, r2, r3, pk, q0, q1, q2, q3, pp = _gl4_act_loads(
        x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, m3, c3, h3, M, H, x_stride_m, res_stride_m, HC, BUF)
    if W_LATE:
        # hc_fn issued after x / residual / coefficients behind a scheduling fence (see _HC_BOUNDARY_GL_W_LATE)
        _gl_sched_fence()
        w = _gl_ld(w_ptr, w_off, w_msk, BUF)
    # + 0.0 maps -0.0 to +0.0 as the Triton kernel's one-hot extraction does
    pk, q0, q1, q2, q3, pp = pk + 0.0, q0 + 0.0, q1 + 0.0, q2 + 0.0, q3 + 0.0, pp + 0.0
    xa = xa.to(gl.float32)
    r0 = r0.to(gl.float32)
    r1 = r1.to(gl.float32)
    r2 = r2.to(gl.float32)
    r3 = r3.to(gl.float32)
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
    ts_l: gl.constexpr = gl.SwizzledSharedLayout(TSW[0], 1, TSW[1], [2, 1, 0])
    xs_l: gl.constexpr = gl.SwizzledSharedLayout(ASW[0], 1, ASW[1], [2, 1, 0])
    mx_l: gl.constexpr = gl.BlockedLayout([HC, 1, MIX_PAD // 16], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    yx_l: gl.constexpr = gl.BlockedLayout([HC, 1, 4], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    # the y path first: its stores, LDS fold and part_sq / ysq sums run while the MFMA chain is in flight
    if pid_n == 0:
        _gl_st(res_out_ptr, m64 * (HC * H) + c3 * H + h3, vb, mm3, RO_CACHE)
        xt = vb.to(gl.float32)
        # copy-axis folds through one LDS exchange each: the copy axis lands in a lane's registers
        t_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, BLOCK_K], ts_l, xt * pp)
        sq = gl.sum(gl.sum(xt * xt, axis=2), axis=0)
        sm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, sq.type.layout)
        _gl_st(part_sq_ptr, pid_t * M + sm, sq, sm < M, SQ_CACHE)
        y = gl.sum(t_s.load(yx_l), axis=0)
        yb = y.to(gl.bfloat16)
        ym = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, y.type.layout))
        yh = pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, y.type.layout))
        _gl_st(y_ptr, ym.to(gl.int64)[:, None] * H + yh[None, :], yb, (ym < M)[:, None], Y_CACHE)
        yf = yb.to(gl.float32)
        ys = gl.sum(yf * yf, axis=1)
        _gl_st(ysq_ptr, pid_t * M + ym, ys, ym < M, SQ_CACHE)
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
            _gl_st(part_mix_ptr, (pid_t * M + om[:, None]) * MIX + on[None, :], mixv,
                   (om < M)[:, None] & (on < MIX)[None, :], PM_CACHE)
        else:
            ol = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mixv.type.layout))
            on = col0 + ol
            _gl_st(part_mix_ptr, (pid_t * M + om[:, None]) * MIX + on[None, :], mixv,
                   (om < M)[:, None] & ((ol < ncols) & (on < MIX))[None, :], PM_CACHE)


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
                     m2, res_out_ptr, H, b_l: gl.constexpr, MIX_PAD: gl.constexpr, SHARED_SPLIT: gl.constexpr,
                     RO_CACHE: gl.constexpr = ""):
    """Copy of _gl_rows_copy with the fp32 hc_fn tile of copy k read from LDS (rows k * MIX_PAD.., [N, K])."""
    v = xa.to(gl.float32) * pk[:, None]
    v = v + r0.to(gl.float32) * q0[:, None]
    v = v + r1.to(gl.float32) * q1[:, None]
    v = v + r2.to(gl.float32) * q2[:, None]
    v = v + r3.to(gl.float32) * q3[:, None]
    vb = v.to(gl.bfloat16)
    if RO_CACHE == "":
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2)
    else:
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2, cache=RO_CACHE)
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
def _gl_pin_bf16(t):
    """An impure empty asm with a tied operand: memory-ordered after the preceding DMA issue, so the arithmetic on
    its result cannot be scheduled above that DMA (LLVM otherwise sinks the DMA below the A-path)."""
    return gl.inline_asm_elementwise("", "=v,0", [t], dtype=gl.bfloat16, is_pure=False, pack=2)


@gluon.jit
def _gl_pin_bf16_after(t, dep):
    """_gl_pin_bf16 that also reads dep (an fp32 tile of t's shape and layout): the arithmetic producing dep is
    scheduled above this pin, and so above the wait LLVM places at it."""
    return gl.inline_asm_elementwise("", "=v,0,v,v", [t, dep], dtype=gl.bfloat16, is_pure=False, pack=2)


@gluon.jit
def _gl_sched_fence():
    """An impure empty scalar asm: no memory access is scheduled across it."""
    gl.inline_asm_elementwise("s_mov_b32 $0, 0", "=s", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _gl_sched_fence_z():
    """_gl_sched_fence returning its zero: an offset that adds it is computed below the fence, so a kernarg past the
    14 preloaded SGPRs (outputs, hc_fn) is not waited for (s_waitcnt lgkmcnt(0)) ahead of the loads issued above."""
    return gl.inline_asm_elementwise("s_mov_b32 $0, 0", "=s", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _gl_pin_f32(t):
    return gl.inline_asm_elementwise("", "=v,0", [t], dtype=gl.float32, is_pure=False, pack=1)


@gluon.jit
def _gl_persist_coefs_raw(k: gl.constexpr, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC: gl.constexpr):
    """_gl_persist_coefs's loads without the + 0.0 (_gl_persist_coefs_pin applies it after the pin)."""
    pk = gl.amd.cdna4.buffer_load(post_in_ptr, rl * HC + k)
    q0 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (0 * HC + k))
    q1 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (1 * HC + k))
    q2 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (2 * HC + k))
    q3 = gl.amd.cdna4.buffer_load(comb_in_ptr, rl * (HC * HC) + (3 * HC + k))
    pp = gl.amd.cdna4.buffer_load(pre_prev_ptr, rl * HC + k).to(gl.float32)
    return pk, q0, q1, q2, q3, pp


@gluon.constexpr_function
def _gl_persist_ld_layout(a_l, load_layout):
    """One digit of LOAD_LAYOUT. 0: a_l itself. 2: cs_l (below). 1 (a_l of a [64, 64] NW 4 x WN 1 bf16 tile, k_width 8): a_l with lane bit 3 (row
    8) and register bit 3 (column 32) traded, so lanes 8-15 hold the upper column half of lanes 0-7's rows and a
    16-byte load per lane covers 8 whole 128 B rows (KB triton/gluon/layouts.md 7: one transposition, a lane
    shuffle, no LDS)."""
    if load_layout == 0:
        return a_l
    if load_layout == 2:
        # coalesced: lanes 0-7 one row's 128 B, lane bits 3-5 rows 1/2/4, register bit 3 row 8
        return gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]],
                                          lane_bases=[[0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0]],
                                          warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[64, 64])
    return gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]],
                                      lane_bases=[[1, 0], [2, 0], [4, 0], [0, 32], [0, 8], [0, 16]],
                                      warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[64, 64])


@gluon.jit
def _gl_persist_coefs_cvt(pk, q0, q1, q2, q3, pp, ld_l: gl.constexpr):
    """The six pinned coefficients of one copy, SliceLayout(1, a_l) -> SliceLayout(1, ld_l)."""
    sl: gl.constexpr = gl.SliceLayout(1, ld_l)
    return (gl.convert_layout(pk, sl), gl.convert_layout(q0, sl), gl.convert_layout(q1, sl),
            gl.convert_layout(q2, sl), gl.convert_layout(q3, sl), gl.convert_layout(pp, sl))


@gluon.jit
def _gl_cstage_issue(row0, M, RB: gl.constexpr, ROWS: gl.constexpr, post_in_ptr, comb_in_ptr, pre_prev_ptr,
                     HC: gl.constexpr, BLOCK_M: gl.constexpr, MODE: gl.constexpr):
    """Cooperative coefficient loads (APATH bit 3): each wave loads its own 16 rows once, comb [16, 16] as one dwordx4
    per lane, post / pre_prev [16, 4] as one dword per lane (rows clamped as the per-copy loads clamp them)."""
    gl.static_assert(HC == 4 and BLOCK_M == 64)
    c16_l: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [4, 1], [1, 0])
    if MODE == 2:
        # post / pre_prev straight in the per-row layout (one dwordx4 per row register), comb cooperative only
        c4_l: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 1], [0, 2], [8, 0]], lane_bases=[[0, 0], [0, 0], [0, 0], [1, 0], [2, 0], [4, 0]],
            warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[BLOCK_M, 4])
    else:
        c4_l: gl.constexpr = gl.BlockedLayout([1, 1], [16, 4], [4, 1], [1, 0])
    r16 = gl.arange(0, BLOCK_M, gl.SliceLayout(1, c16_l))
    k16 = gl.arange(0, HC * HC, gl.SliceLayout(0, c16_l))
    r4 = gl.arange(0, BLOCK_M, gl.SliceLayout(1, c4_l))
    k4 = gl.arange(0, HC, gl.SliceLayout(0, c4_l))
    if ROWS:
        r16 = gl.minimum(r16, gl.minimum(RB - 1, M - 1 - row0))
        r4 = gl.minimum(r4, gl.minimum(RB - 1, M - 1 - row0))
    else:
        r16 = gl.minimum(r16, M - 1 - row0)
        r4 = gl.minimum(r4, M - 1 - row0)
    c_off = gl.max_contiguous(gl.multiple_of(r16[:, None] * (HC * HC) + k16[None, :], [1, 4]), [1, 4])
    comb = gl.amd.cdna4.buffer_load(comb_in_ptr, c_off)
    post = gl.amd.cdna4.buffer_load(post_in_ptr, r4[:, None] * HC + k4[None, :])
    pp = gl.amd.cdna4.buffer_load(pre_prev_ptr, r4[:, None] * HC + k4[None, :]).to(gl.float32)
    return post, comb, pp


@gluon.jit
def _gl_split4(t, sl: gl.constexpr):
    """[BM, 4] (the 4 columns in registers) -> its 4 columns as [BM] tensors in sl (asserted register renaming)."""
    BM: gl.constexpr = t.shape[0]
    e0, e1 = gl.split(gl.reshape(t, [BM, 2, 2]))  # column bit 0
    c0, c2 = gl.split(e0)
    c1, c3 = gl.split(e1)
    return (gl.convert_layout(c0, sl, assert_trivial=True), gl.convert_layout(c1, sl, assert_trivial=True),
            gl.convert_layout(c2, sl, assert_trivial=True), gl.convert_layout(c3, sl, assert_trivial=True))


@gluon.jit
def _gl_cstage_split(post, comb, pp, cm_l: gl.constexpr, MODE: gl.constexpr):
    """The cooperative loads -> per-row registers in SliceLayout(1, cm_l): one wave-local convert per array (lanes
    0-7 of a row read the same values), then register splits. Same values as _gl_persist_coefs_raw."""
    BM: gl.constexpr = comb.shape[0]
    sl: gl.constexpr = gl.SliceLayout(1, cm_l)
    t16: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [8, 0]],
        lane_bases=[[0, 0], [0, 0], [0, 0], [1, 0], [2, 0], [4, 0]],
        warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[BM, 16])
    t4: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [0, 2], [8, 0]],
        lane_bases=[[0, 0], [0, 0], [0, 0], [1, 0], [2, 0], [4, 0]],
        warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[BM, 4])
    c = gl.convert_layout(comb, t16)
    if MODE == 2:
        p = gl.convert_layout(post, t4, assert_trivial=True)
        q = gl.convert_layout(pp, t4, assert_trivial=True)
    elif MODE == 3:
        p = gl.convert_layout(post, t4)
        q = gl.convert_layout(pp, t4)
    else:
        # one convert for both (a second scratch reuse costs an s_barrier)
        t42: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1], [0, 1, 0], [0, 2, 0], [8, 0, 0]],
            lane_bases=[[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]],
            warp_bases=[[16, 0, 0], [32, 0, 0]], block_bases=[], shape=[BM, 4, 2])
        pq = gl.convert_layout(gl.join(post, pp), t42)
        p, q = gl.split(pq)
        p = gl.convert_layout(p, t4, assert_trivial=True)
        q = gl.convert_layout(q, t4, assert_trivial=True)
    p0, p1, p2, p3 = _gl_split4(p, sl)
    pp0, pp1, pp2, pp3 = _gl_split4(q, sl)
    # comb[row, 4 * j + k]: (j, k1, k0) -> split k0, then k1, leaves [BM, 4] over j for each copy k
    f0, f1 = gl.split(gl.reshape(c, [BM, 4, 2, 2]))
    g0, g2 = gl.split(f0)
    g1, g3 = gl.split(f1)
    q00, q01, q02, q03 = _gl_split4(g0, sl)
    q10, q11, q12, q13 = _gl_split4(g1, sl)
    q20, q21, q22, q23 = _gl_split4(g2, sl)
    q30, q31, q32, q33 = _gl_split4(g3, sl)
    return (p0, q00, q01, q02, q03, pp0, p1, q10, q11, q12, q13, pp1,
            p2, q20, q21, q22, q23, pp2, p3, q30, q31, q32, q33, pp3)


@gluon.jit
def _gl_persist_coefs_pin(pk, q0, q1, q2, q3, pp):
    """Pin each raw coefficient, then the same + 0.0 as _gl_persist_coefs (same values)."""
    return (_gl_pin_f32(pk) + 0.0, _gl_pin_f32(q0) + 0.0, _gl_pin_f32(q1) + 0.0, _gl_pin_f32(q2) + 0.0,
            _gl_pin_f32(q3) + 0.0, _gl_pin_f32(pp) + 0.0)


@gluon.jit
def _gl_persist_apart(k: gl.constexpr, xa, r0, r1, r2, r3, pk, q0, q1, q2, q3, pp, y, ro_off, m2, res_out_ptr, H,
                      RO_CACHE: gl.constexpr = ""):
    """The register half of _gl_persist_copy (same arithmetic): residual_out of copy k, its y term and sum of
    squares; returns the bf16 copy for the MFMA half. RO_CACHE: the residual_out store's cache string ("" = none)."""
    v = xa.to(gl.float32) * pk[:, None]
    v = v + r0.to(gl.float32) * q0[:, None]
    v = v + r1.to(gl.float32) * q1[:, None]
    v = v + r2.to(gl.float32) * q2[:, None]
    v = v + r3.to(gl.float32) * q3[:, None]
    vb = v.to(gl.bfloat16)
    if RO_CACHE == "":
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2)
    else:
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2, cache=RO_CACHE)
    xt = vb.to(gl.float32)
    y = y + xt * pp[:, None]
    sq = gl.sum(xt * xt, axis=1)
    return vb, y, sq


@gluon.jit
def _gl_persist_apart_st(k: gl.constexpr, st_l: gl.constexpr, ST_CVT: gl.constexpr, xa, r0, r1, r2, r3, pk, q0, q1,
                         q2, q3, pp, y, ro_off, m2, res_out_ptr, H, RO_CACHE: gl.constexpr = ""):
    """_gl_persist_apart with the residual_out store in st_l (ST_CVT: convert the bf16 copy first)."""
    v = xa.to(gl.float32) * pk[:, None]
    v = v + r0.to(gl.float32) * q0[:, None]
    v = v + r1.to(gl.float32) * q1[:, None]
    v = v + r2.to(gl.float32) * q2[:, None]
    v = v + r3.to(gl.float32) * q3[:, None]
    vb = v.to(gl.bfloat16)
    vs = vb
    if ST_CVT:
        vs = gl.convert_layout(vb, st_l)
    if RO_CACHE == "":
        gl.amd.cdna4.buffer_store(vs, res_out_ptr, ro_off + k * H, mask=m2)
    else:
        gl.amd.cdna4.buffer_store(vs, res_out_ptr, ro_off + k * H, mask=m2, cache=RO_CACHE)
    xt = vb.to(gl.float32)
    y = y + xt * pp[:, None]
    sq = gl.sum(xt * xt, axis=1)
    return vb, y, sq


@gluon.jit
def _gl_persist_mpart(k: gl.constexpr, vb, w_s, hi_s, lo_s, acc, b_l: gl.constexpr, MIX_PAD: gl.constexpr,
                      SHARED_SPLIT: gl.constexpr):
    """The MFMA half of _gl_persist_copy (same split, same two-MFMA chain)."""
    if SHARED_SPLIT:
        w_hi = hi_s.slice(k * MIX_PAD, MIX_PAD, dim=0).permute((1, 0)).load(b_l)
        w_lo = lo_s.slice(k * MIX_PAD, MIX_PAD, dim=0).permute((1, 0)).load(b_l)
    else:
        w = w_s.slice(k * MIX_PAD, MIX_PAD, dim=0).permute((1, 0)).load(b_l)
        w_hi = w.to(gl.bfloat16, fp_downcast_rounding="rtz")
        w_lo = (w - w_hi.to(gl.float32)).to(gl.bfloat16)
    acc = gl.amd.cdna4.mfma(vb, w_hi, acc)
    acc = gl.amd.cdna4.mfma(vb, w_lo, acc)
    return acc


@gluon.constexpr_function
def _gl_persist_half_layout(block_m):
    """a_l of the [64, 64] NW 4 x WN 1 bf16 tile (k_width 8) without its register basis [0, 32]: one column half."""
    return gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4]],
                                      lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8], [0, 16]],
                                      warp_bases=[[16, 0], [32, 0]], block_bases=[], shape=[block_m, 32])


@gluon.jit
def _gl_persist_hpart(k: gl.constexpr, xa, r0, r1, r2, r3, pk, q0, q1, q2, q3, pp, y, ro_off, m2, res_out_ptr, H,
                      RO_CACHE: gl.constexpr = ""):
    """_gl_persist_apart on one column half (same per-element arithmetic), without the row sum of squares."""
    v = xa.to(gl.float32) * pk[:, None]
    v = v + r0.to(gl.float32) * q0[:, None]
    v = v + r1.to(gl.float32) * q1[:, None]
    v = v + r2.to(gl.float32) * q2[:, None]
    v = v + r3.to(gl.float32) * q3[:, None]
    vb = v.to(gl.bfloat16)
    if RO_CACHE == "":
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2)
    else:
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m2, cache=RO_CACHE)
    y = y + vb.to(gl.float32) * pp[:, None]
    return vb, y


@gluon.jit
def _gl_join_halves(a, b, a_l: gl.constexpr):
    """Two [BM, 32] column halves -> the [BM, 64] tile in a_l (register renaming only)."""
    t = gl.permute(gl.join(a, b), (0, 2, 1))
    t = gl.reshape(t, [a.shape[0], 2 * a.shape[1]])
    return gl.convert_layout(t, a_l, assert_trivial=True)


@gluon.jit
def _gl_pm_full_store(acc, ssq, part_mix_ptr, om, on, lstride, om_ok, MIX: gl.constexpr, mma: gl.constexpr,
                      PM_CACHE: gl.constexpr = ""):
    """PM_FULL: one whole-line store per row (part_mix in columns 0..MIX-1, part_sq in column MIX, zeros past it)
    instead of the column-masked part_mix store plus a scattered 4-byte part_sq store. Select only (DMA_TRIM leaves
    garbage, possibly NaN, in the accumulator columns past MIX)."""
    ssq_m = gl.convert_layout(ssq, gl.SliceLayout(1, mma))
    line = gl.where(on[None, :] == MIX, ssq_m[:, None], gl.where(on[None, :] < MIX, acc, 0.0))
    msk = om_ok[:, None] & (on >= 0)[None, :]
    if PM_CACHE == "":
        gl.amd.cdna4.buffer_store(line, part_mix_ptr, om[:, None] * lstride + on[None, :], mask=msk)
    else:
        gl.amd.cdna4.buffer_store(line, part_mix_ptr, om[:, None] * lstride + on[None, :], mask=msk, cache=PM_CACHE)


@gluon.jit
def _gl_persist_trim_offs(w_stride_n, H, HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr,
                          BLOCK_K: gl.constexpr, NWT: gl.constexpr):
    """hc_fn DMA offsets for rows 0-15 and 16-23 of each copy's MIX_PAD rows (rows MIX..MIX_PAD-1 are not copied):
    [HC, 16 | 8, BLOCK_K] in a [1, 1, 4] / [1, 4, 16] / [NWT, 1, 1] layout, wave k copying copy k (4 rows x 256 B per
    dwordx4), the same chunk swizzle as the full copy (LDS row r = k * MIX_PAD + n, chunk c ^ (r % 16) = c ^ (n % 16))."""
    gl.static_assert(NWT == HC and MIX_PAD == 32 and MIX == 24 and BLOCK_K == 64)
    c3_l: gl.constexpr = gl.BlockedLayout([1, 1, 4], [1, 4, 16], [NWT, 1, 1], [2, 1, 0])
    tk = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(2, c3_l)))
    tc = gl.arange(0, BLOCK_K, gl.SliceLayout(0, gl.SliceLayout(1, c3_l)))
    tn16 = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, c3_l)))
    tn8 = 16 + gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, c3_l)))
    k3 = (tk * H)[:, None, None]
    c3 = tc[None, None, :]
    g16 = ((c3 // 4) ^ (tn16 % 16)[None, :, None]) * 4 + (c3 % 4)
    g8 = ((c3 // 4) ^ (tn8 % 16)[None, :, None]) * 4 + (c3 % 4)
    w16 = k3 + (tn16 * w_stride_n)[None, :, None] + g16
    w8 = k3 + (tn8 * w_stride_n)[None, :, None] + g8
    w16 = gl.max_contiguous(gl.multiple_of(w16, [1, 1, 4]), [1, 1, 4])
    w8 = gl.max_contiguous(gl.multiple_of(w8, [1, 1, 4]), [1, 1, 4])
    return w16, w8


@gluon.jit
def _gl_persist_trim_copy(w_s, w_ptr, w16, w8, HC: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_K: gl.constexpr,
                          NWT: gl.constexpr):
    """The trimmed hc_fn DMA (_gl_persist_trim_offs) into the two .slice subviews of w_s's linear 3-D view; the
    caller commits. B column n only reaches acc column n, so the uncopied rows only reach unstored columns."""
    lin3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    w3 = w_s._reinterpret(gl.float32, [HC, MIX_PAD, BLOCK_K], lin3)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(w3.slice(0, 16, dim=1), w_ptr, w16)
    gl.amd.cdna4.async_copy.buffer_load_to_shared(w3.slice(16, 8, dim=1), w_ptr, w8)


@gluon.jit
def _hc_boundary_partial_kernel_gl_persist(
    # gl4's kernarg order (14 preloaded SGPRs: x / residual, M, H, their row strides, the coefficients); the slice
    # count is H // BLOCK_K (the grid's axis 0), not gl.num_programs(0), whose dispatch-packet read took 6 user SGPRs
    # (dispatch / queue / dispatch_id) and cut the preload to 8
    x_ptr,
    res_ptr,
    M,
    H,
    x_stride_m,
    res_stride_m,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_ptr,
    w_stride_n,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    ysq_ptr,
    HC: gl.constexpr,
    MIX: gl.constexpr,
    MIX_PAD: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NW: gl.constexpr,
    WN: gl.constexpr,
    SHARED_SPLIT: gl.constexpr,
    ORDER: gl.constexpr = 0,
    RO_CACHE: gl.constexpr = "",
    Y_CACHE: gl.constexpr = "",
    YSQ_CACHE: gl.constexpr = "",
    PM_LINE: gl.constexpr = 0,
    ROWS: gl.constexpr = 0,
    LOAD_LAYOUT: gl.constexpr = 0,
    APATH: gl.constexpr = 0,
    DMA_TRIM: gl.constexpr = 0,
    PM_FULL: gl.constexpr = 0,
    PM_CACHE: gl.constexpr = "",
    TWO_PHASE: gl.constexpr = 0,
    KFENCE: gl.constexpr = 0,
):
    """The rows kernel (_hc_boundary_partial_kernel_gl_rows, same arithmetic and folds, bitwise the same outputs)
    with one load phase per CTA: the CTA's four fp32 hc_fn tiles go straight to LDS by DMA ([HC * MIX_PAD, BLOCK_K],
    N-major, 16-byte chunks XOR-swizzled by row so the B-operand reads are conflict free; rows past MIX read 0), then
    x / residual / coefficients are issued, then one wait. Each wave reads its B columns from LDS per copy.
    ROWS (0 = BLOCK_M): the CTA's row stride; tile rows from ROWS on re-read row ROWS - 1 and store nothing.
    LOAD_LAYOUT (NW 4, WN 1, ORDER 1; 0 = all a_l): digits (load, compute, store) of the x / residual loads, the
    hc_post / y A-path and the residual_out / y stores, each a _gl_persist_ld_layout (0 a_l, 1 ld_l, 2 cs_l); the
    bf16 copy goes to a_l for the MFMA by lane shuffles (no LDS). residual_out / y / part_mix keep the LOAD_LAYOUT 0
    arithmetic; part_sq / ysq reduce in another order.
    DMA_TRIM (NW * WN == HC): the DMA copies rows 0..MIX-1 of each copy only (_gl_persist_trim_offs); rows MIX.. of
    w_s are left unwritten and reach only the unstored accumulator columns."""
    gl.static_assert(HC == 4)
    BLOCK_M: gl.constexpr = 16 * NW
    RB: gl.constexpr = ROWS if ROWS else BLOCK_M
    gl.static_assert(RB <= BLOCK_M)
    NWT: gl.constexpr = NW * WN
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[NW, WN])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    cp_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NWT, 1], [1, 0])
    sw_l: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 16, [1, 0])
    lin_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    LDY: gl.constexpr = LOAD_LAYOUT // 100
    CMY: gl.constexpr = (LOAD_LAYOUT // 10) % 10
    STY: gl.constexpr = LOAD_LAYOUT % 10
    LDL: gl.constexpr = LDY != 0
    CML: gl.constexpr = CMY != 0
    if LOAD_LAYOUT != 0:
        gl.static_assert(NW == 4 and WN == 1 and BLOCK_K == 64 and ORDER == 1)
    ld_l: gl.constexpr = _gl_persist_ld_layout(a_l, LDY)
    cm_l: gl.constexpr = _gl_persist_ld_layout(a_l, CMY)
    st_l: gl.constexpr = _gl_persist_ld_layout(a_l, STY)
    pid_t = gl.program_id(0)
    pid_m = gl.program_id(1)
    row0 = pid_m * RB
    r0_64 = row0.to(gl.int64)
    col0 = pid_t * BLOCK_K
    # KFENCE (ORDER 1, one phase): the output / hc_fn bases and the DMA offsets are applied below the DMA fence
    # (_gl_sched_fence_z), as in the K-split kernel: their kernargs (w_ptr from 0x38 on) are past the 14 preloaded
    # SGPRs, so computing them here put an s_waitcnt lgkmcnt(0) ahead of the first activation buffer_load
    DEFER: gl.constexpr = KFENCE != 0 and ORDER == 1 and TWO_PHASE == 0
    x_ptr += r0_64 * x_stride_m + col0
    res_ptr += r0_64 * res_stride_m + col0
    ro_b = r0_64 * (HC * H) + col0
    y_b = r0_64 * H + col0
    post_in_ptr += r0_64 * HC
    comb_in_ptr += r0_64 * (HC * HC)
    pre_prev_ptr += r0_64 * HC
    sl = pid_t * M + row0
    if PM_LINE == 1:
        # row-major [M, slices, MIX_PAD] lines: part_mix in columns 0..MIX-1, part_sq in column MIX of the same line
        pm_b = (r0_64 * (H // BLOCK_K) + pid_t) * MIX_PAD
        lstride = (H // BLOCK_K) * MIX_PAD
    elif PM_LINE == 2:
        # slice-major [slices, M, MIX_PAD] lines
        pm_b = sl.to(gl.int64) * MIX_PAD
        lstride = MIX_PAD
    else:
        pm_b = sl.to(gl.int64) * MIX
    # ysq row-block tiled [cdiv(M, 16), slices, 16]: row g at (g // 16) * slices * 16 + g % 16 (with RB % 16 == 0
    # the base folds row0 and the CTA indexes by local row)
    if RB % 16 == 0:
        ysq_b = row0 * (H // BLOCK_K) + pid_t * 16
    else:
        ysq_b = pid_t * 16
    ysq_s16 = (H // BLOCK_K) * 16
    if not DEFER:
        res_out_ptr += ro_b
        y_ptr += y_b
        w_ptr += col0
        part_mix_ptr += pm_b
        if PM_LINE != 0:
            part_sq_ptr = part_mix_ptr + MIX
        else:
            part_sq_ptr += sl
        ysq_ptr += ysq_b
    # hc_fn: LDS row r = k * MIX_PAD + n, 16-byte chunk c holds global chunk c ^ (r % 16)
    w_s = gl.allocate_shared_memory(gl.float32, [HC * MIX_PAD, BLOCK_K], sw_l)
    cr = gl.arange(0, HC * MIX_PAD, gl.SliceLayout(1, cp_l))
    cc = gl.arange(0, BLOCK_K, gl.SliceLayout(0, cp_l))
    cn = cr % MIX_PAD
    ck = cr // MIX_PAD
    gcol = ((cc[None, :] // 4) ^ (cr[:, None] % 16)) * 4 + (cc[None, :] % 4)
    wmask = (cn < MIX)[:, None] & (cc >= 0)[None, :]
    if not DEFER:
        w_off = (cn * w_stride_n + ck * H)[:, None] + gcol
        w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 4]), [1, 4])
        if DMA_TRIM:
            w16, w8 = _gl_persist_trim_offs(w_stride_n, H, HC, MIX, MIX_PAD, BLOCK_K, NWT)
    if ORDER == 0:
        if DMA_TRIM:
            _gl_persist_trim_copy(w_s, w_ptr, w16, w8, HC, MIX_PAD, BLOCK_K, NWT)
        else:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                w_s._reinterpret(gl.float32, [HC * MIX_PAD, BLOCK_K], lin_l), w_ptr, w_off, mask=wmask)
        gl.amd.cdna4.async_copy.commit_group()
    la = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_l))
    lr = gl.arange(0, BLOCK_M, gl.SliceLayout(1, ld_l))
    if ROWS:
        m2 = ((row0 + lr < M) & (lr < RB))[:, None]
        rl = gl.minimum(lr, gl.minimum(RB - 1, M - 1 - row0))
        rla = gl.minimum(la, gl.minimum(RB - 1, M - 1 - row0))
    else:
        m2 = (row0 + lr < M)[:, None]
        rl = gl.minimum(lr, M - 1 - row0)
        rla = gl.minimum(la, M - 1 - row0)
    # APATH bit 1 (CML only): the coefficients load straight in SliceLayout(1, cm_l) (no coefficient converts)
    CDIR: gl.constexpr = CML and (APATH // 2) % 2 == 1
    # APATH bit 3 (CDIR, ORDER 1, one phase): cooperative coefficient loads + wave-local LDS broadcast
    CSTAGE: gl.constexpr = CDIR and ORDER == 1 and TWO_PHASE == 0 and (APATH // 8) % 4 != 0
    CSMODE: gl.constexpr = (APATH // 8) % 4
    if CDIR:
        lcm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, cm_l))
        if ROWS:
            rla = gl.minimum(lcm, gl.minimum(RB - 1, M - 1 - row0))
        else:
            rla = gl.minimum(lcm, M - 1 - row0)
    hk = gl.arange(0, BLOCK_K, gl.SliceLayout(0, ld_l))
    lc = gl.arange(0, BLOCK_M, gl.SliceLayout(1, st_l))
    hc = gl.arange(0, BLOCK_K, gl.SliceLayout(0, st_l))
    if ROWS:
        m2 = ((row0 + lc < M) & (lc < RB))[:, None]
    else:
        m2 = (row0 + lc < M)[:, None]
    if LDL:
        x_off = gl.max_contiguous(gl.multiple_of(rl[:, None] * x_stride_m + hk[None, :], [1, 8]), [1, 8])
        r_off = gl.max_contiguous(gl.multiple_of(rl[:, None] * res_stride_m + hk[None, :], [1, 8]), [1, 8])
    else:
        x_off = rl[:, None] * x_stride_m + hk[None, :]
        r_off = rl[:, None] * res_stride_m + hk[None, :]
    ro_off = lc[:, None] * (HC * H) + hc[None, :]
    if STY != 0:
        ro_off = gl.max_contiguous(gl.multiple_of(ro_off, [1, 8]), [1, 8])
    if TWO_PHASE:
        # two-phase issue (LOAD_LAYOUT 0, ORDER 1): each tensor's two dwordx4 per lane are its column halves (a_l
        # register bit 3 = column 32); issue every column-0 half, the coefficients, every column-32 half, then the
        # DMA. Pinning half 0 waits only for it, so its hc_post / residual_out / y runs while half 1 is in flight.
        # The halves rejoin into a_l by register renaming, so sq / ysq / the MFMA see today's tiles (bitwise).
        gl.static_assert(ORDER == 1 and LOAD_LAYOUT == 0 and NW == 4 and WN == 1 and BLOCK_K == 64)
        h_l: gl.constexpr = _gl_persist_half_layout(BLOCK_M)
        hl = gl.arange(0, BLOCK_M, gl.SliceLayout(1, h_l))
        hk2 = gl.arange(0, 32, gl.SliceLayout(0, h_l))
        if ROWS:
            rlh = gl.minimum(hl, gl.minimum(RB - 1, M - 1 - row0))
            m2h = ((row0 + hl < M) & (hl < RB))[:, None]
        else:
            rlh = gl.minimum(hl, M - 1 - row0)
            m2h = (row0 + hl < M)[:, None]
        xo = gl.max_contiguous(gl.multiple_of(rlh[:, None] * x_stride_m + hk2[None, :], [1, 8]), [1, 8])
        ro = gl.max_contiguous(gl.multiple_of(rlh[:, None] * res_stride_m + hk2[None, :], [1, 8]), [1, 8])
        roh = gl.max_contiguous(gl.multiple_of(hl[:, None] * (HC * H) + hk2[None, :], [1, 8]), [1, 8])
        xa0 = gl.amd.cdna4.buffer_load(x_ptr, xo)
        r00 = gl.amd.cdna4.buffer_load(res_ptr, ro + 0 * H)
        r10 = gl.amd.cdna4.buffer_load(res_ptr, ro + 1 * H)
        r20 = gl.amd.cdna4.buffer_load(res_ptr, ro + 2 * H)
        r30 = gl.amd.cdna4.buffer_load(res_ptr, ro + 3 * H)
        _gl_sched_fence()
        p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_raw(0, rlh, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_raw(1, rlh, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_raw(2, rlh, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_raw(3, rlh, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        _gl_sched_fence()
        xa1 = gl.amd.cdna4.buffer_load(x_ptr, xo + 32)
        r01 = gl.amd.cdna4.buffer_load(res_ptr, ro + (0 * H + 32))
        r11 = gl.amd.cdna4.buffer_load(res_ptr, ro + (1 * H + 32))
        r21 = gl.amd.cdna4.buffer_load(res_ptr, ro + (2 * H + 32))
        r31 = gl.amd.cdna4.buffer_load(res_ptr, ro + (3 * H + 32))
        _gl_sched_fence()
        if DMA_TRIM:
            _gl_persist_trim_copy(w_s, w_ptr, w16, w8, HC, MIX_PAD, BLOCK_K, NWT)
        else:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                w_s._reinterpret(gl.float32, [HC * MIX_PAD, BLOCK_K], lin_l), w_ptr, w_off, mask=wmask)
        gl.amd.cdna4.async_copy.commit_group()
        # phase A: column half 0
        xa0 = _gl_pin_bf16(xa0)
        r00 = _gl_pin_bf16(r00)
        r10 = _gl_pin_bf16(r10)
        r20 = _gl_pin_bf16(r20)
        r30 = _gl_pin_bf16(r30)
        p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_pin(p0, q00, q01, q02, q03, pp0)
        p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_pin(p1, q10, q11, q12, q13, pp1)
        p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_pin(p2, q20, q21, q22, q23, pp2)
        p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_pin(p3, q30, q31, q32, q33, pp3)
        ya = gl.zeros([BLOCK_M, 32], gl.float32, h_l)
        vb00, ya = _gl_persist_hpart(0, xa0, r00, r10, r20, r30, p0, q00, q01, q02, q03, pp0, ya, roh, m2h,
                                     res_out_ptr, H, RO_CACHE)
        vb10, ya = _gl_persist_hpart(1, xa0, r00, r10, r20, r30, p1, q10, q11, q12, q13, pp1, ya, roh, m2h,
                                     res_out_ptr, H, RO_CACHE)
        vb20, ya = _gl_persist_hpart(2, xa0, r00, r10, r20, r30, p2, q20, q21, q22, q23, pp2, ya, roh, m2h,
                                     res_out_ptr, H, RO_CACHE)
        vb30, ya = _gl_persist_hpart(3, xa0, r00, r10, r20, r30, p3, q30, q31, q32, q33, pp3, ya, roh, m2h,
                                     res_out_ptr, H, RO_CACHE)
        # phase B: column half 1 (the first pin reads phase A's y, so phase A's arithmetic sits above its wait)
        xa1 = _gl_pin_bf16_after(xa1, ya)
        r01 = _gl_pin_bf16(r01)
        r11 = _gl_pin_bf16(r11)
        r21 = _gl_pin_bf16(r21)
        r31 = _gl_pin_bf16(r31)
        yb_ = gl.zeros([BLOCK_M, 32], gl.float32, h_l)
        vb01, yb_ = _gl_persist_hpart(0, xa1, r01, r11, r21, r31, p0, q00, q01, q02, q03, pp0, yb_, roh + 32, m2h,
                                      res_out_ptr, H, RO_CACHE)
        vb11, yb_ = _gl_persist_hpart(1, xa1, r01, r11, r21, r31, p1, q10, q11, q12, q13, pp1, yb_, roh + 32, m2h,
                                      res_out_ptr, H, RO_CACHE)
        vb21, yb_ = _gl_persist_hpart(2, xa1, r01, r11, r21, r31, p2, q20, q21, q22, q23, pp2, yb_, roh + 32, m2h,
                                      res_out_ptr, H, RO_CACHE)
        vb31, yb_ = _gl_persist_hpart(3, xa1, r01, r11, r21, r31, p3, q30, q31, q32, q33, pp3, yb_, roh + 32, m2h,
                                      res_out_ptr, H, RO_CACHE)
        vb0 = _gl_join_halves(vb00, vb01, a_l)
        vb1 = _gl_join_halves(vb10, vb11, a_l)
        vb2 = _gl_join_halves(vb20, vb21, a_l)
        vb3 = _gl_join_halves(vb30, vb31, a_l)
        y = _gl_join_halves(ya, yb_, a_l)
        x0 = vb0.to(gl.float32)
        s0 = gl.sum(x0 * x0, axis=1)
        x1 = vb1.to(gl.float32)
        s1 = gl.sum(x1 * x1, axis=1)
        x2 = vb2.to(gl.float32)
        s2 = gl.sum(x2 * x2, axis=1)
        x3 = vb3.to(gl.float32)
        s3 = gl.sum(x3 * x3, axis=1)
    else:
        if CSTAGE:
            # cooperative coefficient loads first: they retire first (in-order vmcnt), so their LDS broadcast below
            # waits only for them while the activation loads and the DMA are still in flight
            cpost, ccomb, cpp = _gl_cstage_issue(row0, M, RB, ROWS, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC,
                                                 BLOCK_M, CSMODE)
            _gl_sched_fence()
        xa = gl.amd.cdna4.buffer_load(x_ptr, x_off)
        r0 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 0 * H)
        r1 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 1 * H)
        r2 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 2 * H)
        r3 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 3 * H)
        if ORDER == 0:
            p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs(0, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
            p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs(1, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
            p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs(2, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
            p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs(3, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        elif CSTAGE:
            pass
        else:
            p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_raw(0, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
            p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_raw(1, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
            p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_raw(2, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
            p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_raw(3, rla, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    if ORDER == 1 and not TWO_PHASE:
        # hc_fn DMA after the register loads: they retire first (in-order vmcnt), so the hc_post / y / sq VALU of
        # all four copies runs while the DMA is still in flight; the pins keep LLVM from sinking the DMA below it
        if DEFER:
            # (x 16: a zero the axis analysis sees as 16-element aligned, so the DMA and the 16-byte stores keep
            # their vectors)
            zf = _gl_sched_fence_z() * 16
            res_out_ptr += ro_b + zf
            y_ptr += y_b + zf
            part_mix_ptr += pm_b + zf
            if PM_LINE != 0:
                part_sq_ptr = part_mix_ptr + MIX
            else:
                part_sq_ptr += sl + zf
            ysq_ptr += ysq_b + zf
            w_ptr += col0 + zf
            w_off = (cn * (w_stride_n + zf) + ck * H)[:, None] + gcol
            w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 4]), [1, 4])
            if DMA_TRIM:
                w16, w8 = _gl_persist_trim_offs(w_stride_n + zf, H, HC, MIX, MIX_PAD, BLOCK_K, NWT)
        else:
            _gl_sched_fence()
        if DMA_TRIM:
            _gl_persist_trim_copy(w_s, w_ptr, w16, w8, HC, MIX_PAD, BLOCK_K, NWT)
        else:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                w_s._reinterpret(gl.float32, [HC * MIX_PAD, BLOCK_K], lin_l), w_ptr, w_off, mask=wmask)
        gl.amd.cdna4.async_copy.commit_group()
        if CSTAGE:
            _gl_sched_fence()
            (p0, q00, q01, q02, q03, pp0, p1, q10, q11, q12, q13, pp1,
             p2, q20, q21, q22, q23, pp2, p3, q30, q31, q32, q33, pp3) = _gl_cstage_split(cpost, ccomb, cpp, cm_l, CSMODE)
        xa = _gl_pin_bf16(xa)
        r0 = _gl_pin_bf16(r0)
        r1 = _gl_pin_bf16(r1)
        r2 = _gl_pin_bf16(r2)
        r3 = _gl_pin_bf16(r3)
        p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_pin(p0, q00, q01, q02, q03, pp0)
        p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_pin(p1, q10, q11, q12, q13, pp1)
        p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_pin(p2, q20, q21, q22, q23, pp2)
        p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_pin(p3, q30, q31, q32, q33, pp3)
        if LDY != CMY:
            xa = gl.convert_layout(xa, cm_l)
            r0 = gl.convert_layout(r0, cm_l)
            r1 = gl.convert_layout(r1, cm_l)
            r2 = gl.convert_layout(r2, cm_l)
            r3 = gl.convert_layout(r3, cm_l)
        CCVT: gl.constexpr = CML and (APATH // 2) % 2 == 0
        if CCVT:
            p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_cvt(p0, q00, q01, q02, q03, pp0, cm_l)
            p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_cvt(p1, q10, q11, q12, q13, pp1, cm_l)
            p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_cvt(p2, q20, q21, q22, q23, pp2, cm_l)
            p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_cvt(p3, q30, q31, q32, q33, pp3, cm_l)
        # APATH bit 0 (CML only): each bf16 copy goes to a_l right after its A-path, not all four after the last
        CEARLY: gl.constexpr = CML and APATH % 2 == 1
        CLATE: gl.constexpr = CML and APATH % 2 == 0
        y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, cm_l)
        vb0, y, s0 = _gl_persist_apart_st(0, st_l, STY != CMY, xa, r0, r1, r2, r3, p0, q00, q01, q02, q03, pp0, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
        if CEARLY:
            vb0 = gl.convert_layout(vb0, a_l)
        vb1, y, s1 = _gl_persist_apart_st(1, st_l, STY != CMY, xa, r0, r1, r2, r3, p1, q10, q11, q12, q13, pp1, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
        if CEARLY:
            vb1 = gl.convert_layout(vb1, a_l)
        vb2, y, s2 = _gl_persist_apart_st(2, st_l, STY != CMY, xa, r0, r1, r2, r3, p2, q20, q21, q22, q23, pp2, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
        if CEARLY:
            vb2 = gl.convert_layout(vb2, a_l)
        vb3, y, s3 = _gl_persist_apart_st(3, st_l, STY != CMY, xa, r0, r1, r2, r3, p3, q30, q31, q32, q33, pp3, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
        if CEARLY:
            vb3 = gl.convert_layout(vb3, a_l)
        if CLATE:
            vb0 = gl.convert_layout(vb0, a_l)
            vb1 = gl.convert_layout(vb1, a_l)
            vb2 = gl.convert_layout(vb2, a_l)
            vb3 = gl.convert_layout(vb3, a_l)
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
    zacc = gl.zeros([BLOCK_M, MIX_PAD], gl.float32, mma)
    if ORDER == 1:
        a0 = _gl_persist_mpart(0, vb0, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        a1 = _gl_persist_mpart(1, vb1, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        a2 = _gl_persist_mpart(2, vb2, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        a3 = _gl_persist_mpart(3, vb3, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
    else:
        y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, a_l)
        y, s0, a0 = _gl_persist_copy(0, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p0, q00, q01, q02, q03, pp0, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
        y, s1, a1 = _gl_persist_copy(1, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p1, q10, q11, q12, q13, pp1, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
        y, s2, a2 = _gl_persist_copy(2, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p2, q20, q21, q22, q23, pp2, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
        y, s3, a3 = _gl_persist_copy(3, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p3, q30, q31, q32, q33, pp3, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
    yb = y.to(gl.bfloat16)
    ybs = yb
    if STY != CMY:
        ybs = gl.convert_layout(yb, st_l)
    if Y_CACHE == "":
        gl.amd.cdna4.buffer_store(ybs, y_ptr, lc[:, None] * H + hc[None, :], mask=m2)
    else:
        gl.amd.cdna4.buffer_store(ybs, y_ptr, lc[:, None] * H + hc[None, :], mask=m2, cache=Y_CACHE)
    yf = yb.to(gl.float32)
    # APATH bit 2 (CML only): ysq / part_sq stored straight from SliceLayout(1, cm_l) (lanes holding one row store
    # the same value), not converted to SliceLayout(1, a_l) first
    SDIR: gl.constexpr = CML and (APATH // 4) % 2 == 1
    SCVT: gl.constexpr = CML and (APATH // 4) % 2 == 0
    if SDIR:
        la = gl.arange(0, BLOCK_M, gl.SliceLayout(1, cm_l))
    rm = row0 + la < M
    if ROWS:
        rm = rm & (la < RB)
    if RB % 16 == 0:
        yq_off = (la // 16) * ysq_s16 + la % 16
    else:
        yg = row0 + la
        yq_off = (yg // 16) * ysq_s16 + yg % 16
    ysq = gl.sum(yf * yf, axis=1)
    ssq = (s0 + s1) + (s2 + s3)
    if SCVT:
        ysq = gl.convert_layout(ysq, gl.SliceLayout(1, a_l))
        ssq = gl.convert_layout(ssq, gl.SliceLayout(1, a_l))
    if YSQ_CACHE == "":
        gl.amd.cdna4.buffer_store(ysq, ysq_ptr, yq_off, mask=rm)
    else:
        gl.amd.cdna4.buffer_store(ysq, ysq_ptr, yq_off, mask=rm, cache=YSQ_CACHE)
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mma))
    on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mma))
    om_ok = row0 + om < M
    if ROWS:
        om_ok = om_ok & (om < RB)
    acc = (a0 + a1) + (a2 + a3)
    if PM_LINE and PM_FULL:
        _gl_pm_full_store(acc, ssq, part_mix_ptr, om, on, lstride, om_ok, MIX, mma, PM_CACHE)
    elif PM_LINE:
        gl.amd.cdna4.buffer_store(ssq, part_sq_ptr, la * lstride, mask=rm)
        gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * lstride + on[None, :],
                                  mask=om_ok[:, None] & (on < MIX)[None, :])
    else:
        gl.amd.cdna4.buffer_store(ssq, part_sq_ptr, la, mask=rm)
        gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * MIX + on[None, :],
                                  mask=om_ok[:, None] & (on < MIX)[None, :])


@gluon.jit
def _gl_ksplit_apart(k: gl.constexpr, xa, r0, r1, r2, r3, pk, q0, q1, q2, q3, pp, y, ro_off, m3, res_out_ptr, H,
                     RO_CACHE: gl.constexpr = ""):
    """_gl_persist_apart on the [2, BLOCK_M, BLOCK_K // 2] K-split tile (same per-element arithmetic)."""
    v = xa.to(gl.float32) * pk[None, :, None]
    v = v + r0.to(gl.float32) * q0[None, :, None]
    v = v + r1.to(gl.float32) * q1[None, :, None]
    v = v + r2.to(gl.float32) * q2[None, :, None]
    v = v + r3.to(gl.float32) * q3[None, :, None]
    vb = v.to(gl.bfloat16)
    if RO_CACHE == "":
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m3)
    else:
        gl.amd.cdna4.buffer_store(vb, res_out_ptr, ro_off + k * H, mask=m3, cache=RO_CACHE)
    xt = vb.to(gl.float32)
    y = y + xt * pp[None, :, None]
    sq = gl.sum(xt * xt, axis=2)
    return vb, y, sq


@gluon.jit
def _gl_ksplit_mpart(k: gl.constexpr, vb, w_s, acc, b_l: gl.constexpr, MIX_PAD: gl.constexpr):
    w = w_s.slice(k * MIX_PAD, MIX_PAD, dim=1).permute((0, 2, 1)).load(b_l)
    w_hi = w.to(gl.bfloat16, fp_downcast_rounding="rtz")
    w_lo = (w - w_hi.to(gl.float32)).to(gl.bfloat16)
    acc = gl.amd.cdna4.mfma(vb, w_hi, acc)
    acc = gl.amd.cdna4.mfma(vb, w_lo, acc)
    return acc


@gluon.constexpr_function
def _gl_ks_coef_layout(nw, bm, ncol, kind):
    """K-split coefficient layouts over [bm, ncol] with the warp bases of the kernel's row layout
    SliceLayout(0, SliceLayout(2, a_l)) (read off to_linear_layout: [[0]] at NW 1, [[16], [0]] at NW 2: the row-block
    bits, then the kh wave bit as a copy). kind 0: rows on lanes 0-3, the columns in registers (the per-row layout);
    1: comb, 4 columns per lane in registers, column bits 2-3 on lanes 0-1, rows on lanes 2-5 (1 KB per wave, one
    dwordx4 per lane); 2: comb, rows on lanes 0-3, column bits 2-3 on lanes 4-5; 3: one dword per lane, column bits
    on lanes 0-1, rows on lanes 2-5."""
    wb = []
    s = 16
    for _ in range(int(nw).bit_length() - 1):
        wb.append([s, 0])
        s *= 2
    wb.append([0, 0])
    if kind == 0:
        regs = [[0, 1 << i] for i in range(int(ncol).bit_length() - 1)]
        lanes = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 0], [0, 0]]
    elif kind == 1:
        regs = [[0, 1], [0, 2]]
        lanes = [[0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]]
    elif kind == 2:
        regs = [[0, 1], [0, 2]]
        lanes = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]]
    else:
        regs = []
        lanes = [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0]]
    return gl.DistributedLinearLayout(reg_bases=regs, lane_bases=lanes, warp_bases=wb, block_bases=[],
                                      shape=[bm, ncol])


@gluon.jit
def _gl_cstage_issue_ks(row0, M, RB: gl.constexpr, ROWS: gl.constexpr, post_in_ptr, comb_in_ptr, pre_prev_ptr,
                        HC: gl.constexpr, BLOCK_M: gl.constexpr, NW: gl.constexpr, MODE: gl.constexpr,
                        CL: gl.constexpr):
    """K-split cooperative coefficient loads: comb [BLOCK_M, 16] as one dwordx4 per lane (CL 0: rows on lanes 2-5;
    1: rows on lanes 0-3, columns 4 / 8 on lanes 4 / 5); MODE 2: post / pre_prev straight in the per-row layout (one
    dwordx4 each), MODE 1: one dword per lane. Rows clamped as the per-row loads clamp them."""
    gl.static_assert(HC == 4)
    c16_l: gl.constexpr = _gl_ks_coef_layout(NW, BLOCK_M, HC * HC, 2 if CL else 1)
    c4_l: gl.constexpr = _gl_ks_coef_layout(NW, BLOCK_M, HC, 0 if MODE == 2 else 3)
    r16 = gl.arange(0, BLOCK_M, gl.SliceLayout(1, c16_l))
    k16 = gl.arange(0, HC * HC, gl.SliceLayout(0, c16_l))
    r4 = gl.arange(0, BLOCK_M, gl.SliceLayout(1, c4_l))
    k4 = gl.arange(0, HC, gl.SliceLayout(0, c4_l))
    if ROWS:
        r16 = gl.minimum(r16, gl.minimum(RB - 1, M - 1 - row0))
        r4 = gl.minimum(r4, gl.minimum(RB - 1, M - 1 - row0))
    else:
        r16 = gl.minimum(r16, M - 1 - row0)
        r4 = gl.minimum(r4, M - 1 - row0)
    c_off = gl.max_contiguous(gl.multiple_of(r16[:, None] * (HC * HC) + k16[None, :], [1, 4]), [1, 4])
    comb = gl.amd.cdna4.buffer_load(comb_in_ptr, c_off)
    if MODE == 2:
        p_off = gl.max_contiguous(gl.multiple_of(r4[:, None] * HC + k4[None, :], [1, 4]), [1, 4])
    else:
        p_off = r4[:, None] * HC + k4[None, :]
    post = gl.amd.cdna4.buffer_load(post_in_ptr, p_off)
    pp = gl.amd.cdna4.buffer_load(pre_prev_ptr, p_off).to(gl.float32)
    return post, comb, pp


@gluon.jit
def _gl_cstage_split_ks(post, comb, pp, sl: gl.constexpr, NW: gl.constexpr, MODE: gl.constexpr):
    """_gl_cstage_issue_ks's loads -> per-row registers in sl (the kernel's row layout): one wave-local convert of
    comb (and, MODE 1, of post / pre_prev joined), then register splits. Same values as _gl_persist_coefs_raw."""
    BM: gl.constexpr = comb.shape[0]
    t16: gl.constexpr = _gl_ks_coef_layout(NW, BM, 16, 0)
    t4: gl.constexpr = _gl_ks_coef_layout(NW, BM, 4, 0)
    c = gl.convert_layout(comb, t16)
    if MODE == 2:
        p = post
        q = pp
    else:
        j = gl.join(post, pp)
        t42: gl.constexpr = gl.DistributedLinearLayout(
            reg_bases=[[0, 0, 1], [0, 1, 0], [0, 2, 0]],
            lane_bases=[[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [0, 0, 0], [0, 0, 0]],
            warp_bases=[[16, 0, 0], [0, 0, 0]] if NW == 2 else [[0, 0, 0]], block_bases=[], shape=[BM, 4, 2])
        pq = gl.convert_layout(j, t42)
        p, q = gl.split(pq)
        p = gl.convert_layout(p, t4, assert_trivial=True)
        q = gl.convert_layout(q, t4, assert_trivial=True)
    p0, p1, p2, p3 = _gl_split4(p, sl)
    pp0, pp1, pp2, pp3 = _gl_split4(q, sl)
    f0, f1 = gl.split(gl.reshape(c, [BM, 4, 2, 2]))
    g0, g2 = gl.split(f0)
    g1, g3 = gl.split(f1)
    q00, q01, q02, q03 = _gl_split4(g0, sl)
    q10, q11, q12, q13 = _gl_split4(g1, sl)
    q20, q21, q22, q23 = _gl_split4(g2, sl)
    q30, q31, q32, q33 = _gl_split4(g3, sl)
    return (p0, q00, q01, q02, q03, pp0, p1, q10, q11, q12, q13, pp1,
            p2, q20, q21, q22, q23, pp2, p3, q30, q31, q32, q33, pp3)


@gluon.jit
def _hc_boundary_partial_kernel_gl_ksplit(
    # gl4's kernarg order (14 preloaded SGPRs: x / residual, M, H, their row strides, the coefficients); the slice
    # count is H // BLOCK_K (the grid's axis 0), not gl.num_programs(0), whose dispatch-packet read took 6 user SGPRs
    # (dispatch / queue / dispatch_id) and cut the preload to 8
    x_ptr,
    res_ptr,
    M,
    H,
    x_stride_m,
    res_stride_m,
    post_in_ptr,
    comb_in_ptr,
    pre_prev_ptr,
    w_ptr,
    w_stride_n,
    res_out_ptr,
    y_ptr,
    part_mix_ptr,
    part_sq_ptr,
    ysq_ptr,
    HC: gl.constexpr,
    MIX: gl.constexpr,
    MIX_PAD: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NW: gl.constexpr,
    PACK: gl.constexpr = 0,
    RO_CACHE: gl.constexpr = "",
    Y_CACHE: gl.constexpr = "",
    YSQ_CACHE: gl.constexpr = "",
    PM_LINE: gl.constexpr = 0,
    ROWS: gl.constexpr = 0,
    RSW: gl.constexpr = (1, 1),
    DMA_TRIM: gl.constexpr = 0,
    CSTAGE: gl.constexpr = 0,
    CSTAGE_CL: gl.constexpr = 0,
):
    """_hc_boundary_partial_kernel_gl_persist (ORDER 1, per-wave split) with the 64-wide hidden slice split over two
    wave groups: wave (kh, i) owns rows 16 i.. and hidden columns 32 kh.. of the slice (a rank-3 [2, NW, 1] MFMA, the
    K half as batch), so no wave repeats another's hc_post / residual_out / y work. residual_out and y keep the
    per-element arithmetic (bitwise persist); part_mix / part_sq / ysq fold each wave's half, then the two halves
    (gl.sum over axis 0), a different association than persist."""
    gl.static_assert(HC == 4)
    BLOCK_M: gl.constexpr = 16 * NW
    RB: gl.constexpr = ROWS if ROWS else BLOCK_M
    gl.static_assert(RB <= BLOCK_M)
    KH: gl.constexpr = BLOCK_K // 2
    NWT: gl.constexpr = 2 * NW
    WR: gl.constexpr = HC * MIX_PAD
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[2, NW, 1])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    cp_l: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [NWT, 1], [1, 0])
    sw_l: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 8, [2, 1, 0])
    lin_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    pid_t = gl.program_id(0)
    pid_m = gl.program_id(1)
    row0 = pid_m * RB
    r0_64 = row0.to(gl.int64)
    col0 = pid_t * BLOCK_K
    x_ptr += r0_64 * x_stride_m + col0
    res_ptr += r0_64 * res_stride_m + col0
    post_in_ptr += r0_64 * HC
    comb_in_ptr += r0_64 * (HC * HC)
    pre_prev_ptr += r0_64 * HC
    # output / hc_fn base offsets: applied below the DMA fence (_gl_sched_fence_z), their pointers are not preloaded
    ro_b = r0_64 * (HC * H) + col0
    y_b = r0_64 * H + col0
    sl = pid_t * M + row0
    if PM_LINE == 1:
        # row-major [M, slices, MIX_PAD] lines: part_mix in columns 0..MIX-1, part_sq in column MIX
        pm_b = (r0_64 * (H // BLOCK_K) + pid_t) * MIX_PAD
        lstride = (H // BLOCK_K) * MIX_PAD
    elif PM_LINE == 2:
        # slice-major [slices, M, MIX_PAD] lines
        pm_b = sl.to(gl.int64) * MIX_PAD
        lstride = MIX_PAD
    else:
        pm_b = sl.to(gl.int64) * MIX
    # ysq row-block tiled [cdiv(M, 16), slices, 16]: row g at (g // 16) * slices * 16 + g % 16 (with RB % 16 == 0
    # the base folds row0 and the CTA indexes by local row)
    if RB % 16 == 0:
        ysq_b = row0 * (H // BLOCK_K) + pid_t * 16
    else:
        ysq_b = pid_t * 16
    ysq_s16 = (H // BLOCK_K) * 16
    # hc_fn: LDS [2, HC * MIX_PAD, KH]; flat row R = kh * WR + k * MIX_PAD + n, 16-byte chunk c holds global chunk
    # c ^ (R % 8) of K half kh (the (4, 1, 8) swizzle's phase, R % WR % 8 == R % 8)
    w_s = gl.allocate_shared_memory(gl.float32, [2, WR, KH], sw_l)
    cr = gl.arange(0, 2 * WR, gl.SliceLayout(1, cp_l))
    cc = gl.arange(0, KH, gl.SliceLayout(0, cp_l))
    ckh = cr // WR
    cn = cr % MIX_PAD
    ck = (cr % WR) // MIX_PAD
    gcol = ((cc[None, :] // 4) ^ (cr[:, None] % 8)) * 4 + (cc[None, :] % 4)
    wmask = (cn < MIX)[:, None] & (cc >= 0)[None, :]
    a2: gl.constexpr = gl.SliceLayout(2, a_l)
    a1: gl.constexpr = gl.SliceLayout(1, a_l)
    kh3 = gl.arange(0, 2, gl.SliceLayout(1, a2))[:, None, None]
    lr = gl.arange(0, BLOCK_M, gl.SliceLayout(0, a2))
    lr3 = lr[None, :, None]
    hk3 = gl.arange(0, KH, gl.SliceLayout(0, a1))[None, None, :]
    if ROWS:
        m3 = (row0 + lr3 < M) & (lr3 < RB) & (kh3 >= 0) & (hk3 >= 0)
        rl = gl.minimum(lr, gl.minimum(RB - 1, M - 1 - row0))
    else:
        m3 = (row0 + lr3 < M) & (kh3 >= 0) & (hk3 >= 0)
        rl = gl.minimum(lr, M - 1 - row0)
    rl3 = rl[None, :, None]
    col3 = kh3 * KH + hk3
    if CSTAGE:
        # cooperative coefficient loads first (they retire first, in-order vmcnt), so the comb convert below waits
        # only for them while the activation loads and the DMA are still in flight
        cpost, ccomb, cpp = _gl_cstage_issue_ks(row0, M, RB, ROWS, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC,
                                                BLOCK_M, NW, CSTAGE, CSTAGE_CL)
        _gl_sched_fence()
    xa = gl.amd.cdna4.buffer_load(x_ptr, rl3 * x_stride_m + col3)
    r_off = rl3 * res_stride_m + col3
    r0 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 0 * H)
    r1 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 1 * H)
    r2 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 2 * H)
    r3 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 3 * H)
    ro_off = lr3 * (HC * H) + col3
    if not CSTAGE:
        p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_raw(0, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_raw(1, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_raw(2, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_raw(3, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    # hc_fn DMA after the register loads (persist ORDER 1)
    # (x 16: a zero the axis analysis sees as 16-element aligned, so the DMA and the 16-byte stores keep their vectors)
    zf = _gl_sched_fence_z() * 16
    res_out_ptr += ro_b + zf
    y_ptr += y_b + zf
    part_mix_ptr += pm_b + zf
    part_sq_ptr += sl + zf
    ysq_ptr += ysq_b + zf
    w_ptr += col0 + zf
    if DMA_TRIM:
        # rows 0-15 / 16-23 of each (kh, k) copy's MIX_PAD rows ([2 * HC, 16 | 8, KH] views, 8 rows x 128 B per
        # dwordx4; rows MIX.. are not copied and reach only accumulator columns zeroed below)
        gl.static_assert(MIX_PAD == 32 and MIX == 24)
        t_l: gl.constexpr = gl.BlockedLayout([1, 1, 4], [1, 8, 8], [NWT, 1, 1], [2, 1, 0])
        tj = gl.arange(0, 2 * HC, gl.SliceLayout(1, gl.SliceLayout(2, t_l)))
        tc = gl.arange(0, KH, gl.SliceLayout(0, gl.SliceLayout(1, t_l)))[None, None, :]
        tn16 = gl.arange(0, 16, gl.SliceLayout(0, gl.SliceLayout(2, t_l)))
        tn8 = 16 + gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, t_l)))
        tb = ((tj % HC) * H + (tj // HC) * KH)[:, None, None]
        w16 = tb + (tn16 * (w_stride_n + zf))[None, :, None] + ((tc // 4) ^ (tn16 % 8)[None, :, None]) * 4 + tc % 4
        w8 = tb + (tn8 * (w_stride_n + zf))[None, :, None] + ((tc // 4) ^ (tn8 % 8)[None, :, None]) * 4 + tc % 4
        w16 = gl.max_contiguous(gl.multiple_of(w16, [1, 1, 4]), [1, 1, 4])
        w8 = gl.max_contiguous(gl.multiple_of(w8, [1, 1, 4]), [1, 1, 4])
        w3 = w_s._reinterpret(gl.float32, [2 * HC, MIX_PAD, KH], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]))
        gl.amd.cdna4.async_copy.buffer_load_to_shared(w3.slice(0, 16, dim=1), w_ptr, w16)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(w3.slice(16, 8, dim=1), w_ptr, w8)
    else:
        w_off = (cn * (w_stride_n + zf) + ck * H + ckh * KH)[:, None] + gcol
        w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 4]), [1, 4])
        gl.amd.cdna4.async_copy.buffer_load_to_shared(w_s._reinterpret(gl.float32, [2 * WR, KH], lin_l),
                                                      w_ptr, w_off, mask=wmask)
    gl.amd.cdna4.async_copy.commit_group()
    if CSTAGE:
        _gl_sched_fence()
        (p0, q00, q01, q02, q03, pp0, p1, q10, q11, q12, q13, pp1,
         p2, q20, q21, q22, q23, pp2, p3, q30, q31, q32, q33, pp3) = _gl_cstage_split_ks(
             cpost, ccomb, cpp, gl.SliceLayout(0, a2), NW, CSTAGE)
    xa = _gl_pin_bf16(xa)
    r0 = _gl_pin_bf16(r0)
    r1 = _gl_pin_bf16(r1)
    r2 = _gl_pin_bf16(r2)
    r3 = _gl_pin_bf16(r3)
    p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_pin(p0, q00, q01, q02, q03, pp0)
    p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_pin(p1, q10, q11, q12, q13, pp1)
    p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_pin(p2, q20, q21, q22, q23, pp2)
    p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_pin(p3, q30, q31, q32, q33, pp3)
    y = gl.zeros([2, BLOCK_M, KH], gl.float32, a_l)
    vb0, y, s0 = _gl_ksplit_apart(0, xa, r0, r1, r2, r3, p0, q00, q01, q02, q03, pp0, y, ro_off, m3, res_out_ptr, H,
                                  RO_CACHE)
    vb1, y, s1 = _gl_ksplit_apart(1, xa, r0, r1, r2, r3, p1, q10, q11, q12, q13, pp1, y, ro_off, m3, res_out_ptr, H,
                                  RO_CACHE)
    vb2, y, s2 = _gl_ksplit_apart(2, xa, r0, r1, r2, r3, p2, q20, q21, q22, q23, pp2, y, ro_off, m3, res_out_ptr, H,
                                  RO_CACHE)
    vb3, y, s3 = _gl_ksplit_apart(3, xa, r0, r1, r2, r3, p3, q30, q31, q32, q33, pp3, y, ro_off, m3, res_out_ptr, H,
                                  RO_CACHE)
    gl.amd.cdna4.async_copy.wait_group(0)
    zacc = gl.zeros([2, BLOCK_M, MIX_PAD], gl.float32, mma)
    a0 = _gl_ksplit_mpart(0, vb0, w_s, zacc, b_l, MIX_PAD)
    a1_ = _gl_ksplit_mpart(1, vb1, w_s, zacc, b_l, MIX_PAD)
    a2_ = _gl_ksplit_mpart(2, vb2, w_s, zacc, b_l, MIX_PAD)
    a3 = _gl_ksplit_mpart(3, vb3, w_s, zacc, b_l, MIX_PAD)
    yb = y.to(gl.bfloat16)
    if Y_CACHE == "":
        gl.amd.cdna4.buffer_store(yb, y_ptr, lr3 * H + col3, mask=m3)
    else:
        gl.amd.cdna4.buffer_store(yb, y_ptr, lr3 * H + col3, mask=m3, cache=Y_CACHE)
    yf = yb.to(gl.float32)
    acc = (a0 + a1_) + (a2_ + a3)
    if PACK:
        # each half's sum of squares rides in the accumulator's padding columns MIX / MIX + 1, so one cross-wave
        # sum (one LDS round trip) folds the two halves of all three outputs
        e_l: gl.constexpr = gl.SliceLayout(2, mma)
        hsq = gl.convert_layout((s0 + s1) + (s2 + s3), e_l)
        hysq = gl.convert_layout(gl.sum(yf * yf, axis=2), e_l)
        on3 = gl.arange(0, MIX_PAD, gl.SliceLayout(0, gl.SliceLayout(1, mma)))[None, None, :]
        if DMA_TRIM:
            acc = gl.where(on3 < MIX, acc, 0.0)
        acc = gl.where(on3 == MIX, hsq[:, :, None], gl.where(on3 == MIX + 1, hysq[:, :, None], acc))
        if PACK == 2:
            # the two halves through one LDS buffer, read back 4 columns per lane over all waves
            r_l: gl.constexpr = gl.SwizzledSharedLayout(RSW[0], 1, RSW[1], [2, 1, 0])
            r_s = gl.allocate_shared_memory(gl.float32, [2, BLOCK_M, MIX_PAD], r_l, acc)
            c_l: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [NWT, 1], [1, 0])
            r2_s = r_s._reinterpret(gl.float32, [2 * BLOCK_M, MIX_PAD],
                                    gl.SwizzledSharedLayout(RSW[0], 1, RSW[1], [1, 0]))
            acc = r2_s.slice(0, BLOCK_M, dim=0).load(c_l) + r2_s.slice(BLOCK_M, BLOCK_M, dim=0).load(c_l)
        else:
            acc = gl.sum(acc, axis=0)
            c_l: gl.constexpr = gl.SliceLayout(0, mma)
        om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, c_l))
        on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, c_l))
        if ROWS:
            rm2 = ((row0 + om < M) & (om < RB))[:, None]
        else:
            rm2 = (row0 + om < M)[:, None]
        if RB % 16 == 0:
            yq2 = (om // 16) * ysq_s16 + om % 16
        else:
            yg2 = row0 + om
            yq2 = (yg2 // 16) * ysq_s16 + yg2 % 16
        z2 = on[None, :] * 0
        if PM_LINE:
            gl.static_assert(PACK == 2)
            # one full 128-byte line per (row, slice); columns MIX + 1.. are never read
            gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * lstride + on[None, :],
                                      mask=rm2 & (on >= 0)[None, :])
        else:
            gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * MIX + on[None, :],
                                      mask=rm2 & (on < MIX)[None, :])
            gl.amd.cdna4.buffer_store(acc, part_sq_ptr, om[:, None] + z2, mask=rm2 & (on == MIX)[None, :])
        if YSQ_CACHE == "":
            gl.amd.cdna4.buffer_store(acc, ysq_ptr, yq2[:, None] + z2, mask=rm2 & (on == MIX + 1)[None, :])
        else:
            gl.amd.cdna4.buffer_store(acc, ysq_ptr, yq2[:, None] + z2, mask=rm2 & (on == MIX + 1)[None, :], cache=YSQ_CACHE)
    else:
        ysq = gl.sum(gl.sum(yf * yf, axis=2), axis=0)
        sq = gl.sum((s0 + s1) + (s2 + s3), axis=0)
        rm = row0 + lr < M
        if ROWS:
            rm = rm & (lr < RB)
        if RB % 16 == 0:
            yq = (lr // 16) * ysq_s16 + lr % 16
        else:
            yg = row0 + lr
            yq = (yg // 16) * ysq_s16 + yg % 16
        if YSQ_CACHE == "":
            gl.amd.cdna4.buffer_store(ysq, ysq_ptr, yq, mask=rm)
        else:
            gl.amd.cdna4.buffer_store(ysq, ysq_ptr, yq, mask=rm, cache=YSQ_CACHE)
        gl.amd.cdna4.buffer_store(sq, part_sq_ptr, lr, mask=rm)
        acc = gl.sum(acc, axis=0)
        c_l: gl.constexpr = gl.SliceLayout(0, mma)
        om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, c_l))
        on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, c_l))
        om_ok = row0 + om < M
        if ROWS:
            om_ok = om_ok & (om < RB)
        gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * MIX + on[None, :],
                                  mask=om_ok[:, None] & (on < MIX)[None, :])


@gluon.jit
def _gl_persist_block(pid_t, row0, x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr, res_out_ptr, y_ptr,
                      part_mix_ptr, part_sq_ptr, ysq_ptr, M, H, x_stride_m, res_stride_m, w_stride_n,
                      HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_K: gl.constexpr,
                      NW: gl.constexpr, WN: gl.constexpr, SHARED_SPLIT: gl.constexpr, ORDER: gl.constexpr = 0,
                      RO_CACHE: gl.constexpr = "", Y_CACHE: gl.constexpr = "",
                      YSQ_CACHE: gl.constexpr = "", PM_LINE: gl.constexpr = 0, LOAD_LAYOUT: gl.constexpr = 0,
                      APATH: gl.constexpr = 0, DMA_TRIM: gl.constexpr = 0, PM_FULL: gl.constexpr = 0,
                      PM_CACHE: gl.constexpr = ""):
    """The body of _hc_boundary_partial_kernel_gl_persist for the [16 * NW]-row block at row0 (same arithmetic, same
    PM_LINE part_mix layouts; LOAD_LAYOUT as there, ORDER 0 too)."""
    BLOCK_M: gl.constexpr = 16 * NW
    NWT: gl.constexpr = NW * WN
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                             warps_per_cta=[NW, WN])
    a_l: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    b_l: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    cp_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [NWT, 1], [1, 0])
    sw_l: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 16, [1, 0])
    lin_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    LDY: gl.constexpr = LOAD_LAYOUT // 100
    CMY: gl.constexpr = (LOAD_LAYOUT // 10) % 10
    STY: gl.constexpr = LOAD_LAYOUT % 10
    if LOAD_LAYOUT != 0:
        gl.static_assert(NW == 4 and WN == 1 and BLOCK_K == 64)
    ld_l: gl.constexpr = _gl_persist_ld_layout(a_l, LDY)
    cm_l: gl.constexpr = _gl_persist_ld_layout(a_l, CMY)
    st_l: gl.constexpr = _gl_persist_ld_layout(a_l, STY)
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
    if PM_LINE == 1:
        part_mix_ptr += (r0_64 * (H // BLOCK_K) + pid_t) * MIX_PAD
        part_sq_ptr = part_mix_ptr + MIX
        lstride = (H // BLOCK_K) * MIX_PAD
    elif PM_LINE == 2:
        part_mix_ptr += sl.to(gl.int64) * MIX_PAD
        part_sq_ptr = part_mix_ptr + MIX
        lstride = MIX_PAD
    else:
        part_mix_ptr += sl.to(gl.int64) * MIX
        part_sq_ptr += sl
        lstride = MIX
    # ysq row-block tiled [cdiv(M, 16), slices, 16] (row0 % 16 == 0): local row r at (r // 16) * slices * 16 + r % 16
    ysq_ptr += row0 * (H // BLOCK_K) + pid_t * 16
    ysq_s16 = (H // BLOCK_K) * 16
    w_s = gl.allocate_shared_memory(gl.float32, [HC * MIX_PAD, BLOCK_K], sw_l)
    cr = gl.arange(0, HC * MIX_PAD, gl.SliceLayout(1, cp_l))
    cc = gl.arange(0, BLOCK_K, gl.SliceLayout(0, cp_l))
    cn = cr % MIX_PAD
    ck = cr // MIX_PAD
    gcol = ((cc[None, :] // 4) ^ (cr[:, None] % 16)) * 4 + (cc[None, :] % 4)
    w_off = (cn * w_stride_n + ck * H)[:, None] + gcol
    w_off = gl.max_contiguous(gl.multiple_of(w_off, [1, 4]), [1, 4])
    wmask = (cn < MIX)[:, None] & (cc >= 0)[None, :]
    if DMA_TRIM:
        w16, w8 = _gl_persist_trim_offs(w_stride_n, H, HC, MIX, MIX_PAD, BLOCK_K, NWT)
    if ORDER == 0:
        if DMA_TRIM:
            _gl_persist_trim_copy(w_s, w_ptr, w16, w8, HC, MIX_PAD, BLOCK_K, NWT)
        else:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                w_s._reinterpret(gl.float32, [HC * MIX_PAD, BLOCK_K], lin_l), w_ptr, w_off, mask=wmask)
        gl.amd.cdna4.async_copy.commit_group()
    # APATH bits 3-4 (CDIR, ORDER 0): cooperative coefficient loads (_gl_cstage_issue, modes as in persist), issued
    # after the DMA and ahead of x / residual, broadcast through LDS after the activation issue
    CSTAGE: gl.constexpr = CMY != 0 and ORDER == 0 and (APATH // 2) % 2 == 1 and (APATH // 8) % 4 != 0
    CSMODE: gl.constexpr = (APATH // 8) % 4
    if CSTAGE:
        cpost, ccomb, cpp = _gl_cstage_issue(row0, M, BLOCK_M, 0, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC,
                                             BLOCK_M, CSMODE)
        _gl_sched_fence()
    lr = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_l))
    rl = gl.minimum(lr, M - 1 - row0)
    lq = gl.arange(0, BLOCK_M, gl.SliceLayout(1, ld_l))
    rq = gl.minimum(lq, M - 1 - row0)
    hk = gl.arange(0, BLOCK_K, gl.SliceLayout(0, ld_l))
    lc = gl.arange(0, BLOCK_M, gl.SliceLayout(1, st_l))
    hc = gl.arange(0, BLOCK_K, gl.SliceLayout(0, st_l))
    m2 = (row0 + lc < M)[:, None]
    x_off = rq[:, None] * x_stride_m + hk[None, :]
    r_off = rq[:, None] * res_stride_m + hk[None, :]
    if LDY != 0:
        x_off = gl.max_contiguous(gl.multiple_of(x_off, [1, 8]), [1, 8])
        r_off = gl.max_contiguous(gl.multiple_of(r_off, [1, 8]), [1, 8])
    xa = gl.amd.cdna4.buffer_load(x_ptr, x_off)
    r0 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 0 * H)
    r1 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 1 * H)
    r2 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 2 * H)
    r3 = gl.amd.cdna4.buffer_load(res_ptr, r_off + 3 * H)
    ro_off = lc[:, None] * (HC * H) + hc[None, :]
    if STY != 0:
        ro_off = gl.max_contiguous(gl.multiple_of(ro_off, [1, 8]), [1, 8])
    # APATH bit 1 (CMY != 0, ORDER 0): the coefficients load straight in SliceLayout(1, cm_l) (no coefficient converts)
    CDIR: gl.constexpr = CMY != 0 and ORDER == 0 and (APATH // 2) % 2 == 1
    rlk = rl
    if CDIR:
        rlk = gl.minimum(gl.arange(0, BLOCK_M, gl.SliceLayout(1, cm_l)), M - 1 - row0)
    if CSTAGE:
        _gl_sched_fence()
        (p0, q00, q01, q02, q03, pp0, p1, q10, q11, q12, q13, pp1,
         p2, q20, q21, q22, q23, pp2, p3, q30, q31, q32, q33, pp3) = _gl_cstage_split(cpost, ccomb, cpp, cm_l, CSMODE)
        p0, q00, q01, q02, q03, pp0 = p0 + 0.0, q00 + 0.0, q01 + 0.0, q02 + 0.0, q03 + 0.0, pp0 + 0.0
        p1, q10, q11, q12, q13, pp1 = p1 + 0.0, q10 + 0.0, q11 + 0.0, q12 + 0.0, q13 + 0.0, pp1 + 0.0
        p2, q20, q21, q22, q23, pp2 = p2 + 0.0, q20 + 0.0, q21 + 0.0, q22 + 0.0, q23 + 0.0, pp2 + 0.0
        p3, q30, q31, q32, q33, pp3 = p3 + 0.0, q30 + 0.0, q31 + 0.0, q32 + 0.0, q33 + 0.0, pp3 + 0.0
    elif ORDER == 0:
        p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs(0, rlk, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs(1, rlk, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs(2, rlk, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs(3, rlk, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    else:
        p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_raw(0, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_raw(1, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_raw(2, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
        p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_raw(3, rl, post_in_ptr, comb_in_ptr, pre_prev_ptr, HC)
    if LOAD_LAYOUT != 0:
        gl.static_assert(ORDER == 0)
        if LDY != CMY:
            xa = gl.convert_layout(xa, cm_l)
            r0 = gl.convert_layout(r0, cm_l)
            r1 = gl.convert_layout(r1, cm_l)
            r2 = gl.convert_layout(r2, cm_l)
            r3 = gl.convert_layout(r3, cm_l)
        CCVT: gl.constexpr = CMY != 0 and ((APATH // 2) % 2 == 0 or ORDER != 0)
        if CCVT:
            p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_cvt(p0, q00, q01, q02, q03, pp0, cm_l)
            p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_cvt(p1, q10, q11, q12, q13, pp1, cm_l)
            p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_cvt(p2, q20, q21, q22, q23, pp2, cm_l)
            p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_cvt(p3, q30, q31, q32, q33, pp3, cm_l)
    if ORDER == 1:
        # hc_fn DMA after the register loads: they retire first (in-order vmcnt), so the hc_post / y / sq VALU of
        # all four copies runs while the DMA is still in flight; the pins keep LLVM from sinking the DMA below it
        _gl_sched_fence()
        if DMA_TRIM:
            _gl_persist_trim_copy(w_s, w_ptr, w16, w8, HC, MIX_PAD, BLOCK_K, NWT)
        else:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                w_s._reinterpret(gl.float32, [HC * MIX_PAD, BLOCK_K], lin_l), w_ptr, w_off, mask=wmask)
        gl.amd.cdna4.async_copy.commit_group()
        xa = _gl_pin_bf16(xa)
        r0 = _gl_pin_bf16(r0)
        r1 = _gl_pin_bf16(r1)
        r2 = _gl_pin_bf16(r2)
        r3 = _gl_pin_bf16(r3)
        p0, q00, q01, q02, q03, pp0 = _gl_persist_coefs_pin(p0, q00, q01, q02, q03, pp0)
        p1, q10, q11, q12, q13, pp1 = _gl_persist_coefs_pin(p1, q10, q11, q12, q13, pp1)
        p2, q20, q21, q22, q23, pp2 = _gl_persist_coefs_pin(p2, q20, q21, q22, q23, pp2)
        p3, q30, q31, q32, q33, pp3 = _gl_persist_coefs_pin(p3, q30, q31, q32, q33, pp3)
        y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, a_l)
        vb0, y, s0 = _gl_persist_apart(0, xa, r0, r1, r2, r3, p0, q00, q01, q02, q03, pp0, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
        vb1, y, s1 = _gl_persist_apart(1, xa, r0, r1, r2, r3, p1, q10, q11, q12, q13, pp1, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
        vb2, y, s2 = _gl_persist_apart(2, xa, r0, r1, r2, r3, p2, q20, q21, q22, q23, pp2, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
        vb3, y, s3 = _gl_persist_apart(3, xa, r0, r1, r2, r3, p3, q30, q31, q32, q33, pp3, y, ro_off, m2,
                                       res_out_ptr, H, RO_CACHE)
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
    zacc = gl.zeros([BLOCK_M, MIX_PAD], gl.float32, mma)
    if ORDER == 1:
        a0 = _gl_persist_mpart(0, vb0, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        a1 = _gl_persist_mpart(1, vb1, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        a2 = _gl_persist_mpart(2, vb2, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        a3 = _gl_persist_mpart(3, vb3, w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
    elif LOAD_LAYOUT != 0:
        # _gl_persist_copy split at the bf16 copy: A-path in cm_l (residual_out stored from st_l), the copy to a_l
        y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, cm_l)
        vb0, y, s0 = _gl_persist_apart_st(0, st_l, STY != CMY, xa, r0, r1, r2, r3, p0, q00, q01, q02, q03, pp0, y,
                                          ro_off, m2, res_out_ptr, H, RO_CACHE)
        a0 = _gl_persist_mpart(0, gl.convert_layout(vb0, a_l), w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        vb1, y, s1 = _gl_persist_apart_st(1, st_l, STY != CMY, xa, r0, r1, r2, r3, p1, q10, q11, q12, q13, pp1, y,
                                          ro_off, m2, res_out_ptr, H, RO_CACHE)
        a1 = _gl_persist_mpart(1, gl.convert_layout(vb1, a_l), w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        vb2, y, s2 = _gl_persist_apart_st(2, st_l, STY != CMY, xa, r0, r1, r2, r3, p2, q20, q21, q22, q23, pp2, y,
                                          ro_off, m2, res_out_ptr, H, RO_CACHE)
        a2 = _gl_persist_mpart(2, gl.convert_layout(vb2, a_l), w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
        vb3, y, s3 = _gl_persist_apart_st(3, st_l, STY != CMY, xa, r0, r1, r2, r3, p3, q30, q31, q32, q33, pp3, y,
                                          ro_off, m2, res_out_ptr, H, RO_CACHE)
        a3 = _gl_persist_mpart(3, gl.convert_layout(vb3, a_l), w_s, hi_s, lo_s, zacc, b_l, MIX_PAD, SHARED_SPLIT)
    else:
        y = gl.zeros([BLOCK_M, BLOCK_K], gl.float32, a_l)
        y, s0, a0 = _gl_persist_copy(0, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p0, q00, q01, q02, q03, pp0, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
        y, s1, a1 = _gl_persist_copy(1, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p1, q10, q11, q12, q13, pp1, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
        y, s2, a2 = _gl_persist_copy(2, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p2, q20, q21, q22, q23, pp2, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
        y, s3, a3 = _gl_persist_copy(3, xa, r0, r1, r2, r3, w_s, hi_s, lo_s, p3, q30, q31, q32, q33, pp3, y, zacc,
                                     ro_off, m2, res_out_ptr, H, b_l, MIX_PAD, SHARED_SPLIT,
                                     RO_CACHE)
    yb = y.to(gl.bfloat16)
    ybs = yb
    if STY != CMY:
        ybs = gl.convert_layout(yb, st_l)
    if Y_CACHE == "":
        gl.amd.cdna4.buffer_store(ybs, y_ptr, lc[:, None] * H + hc[None, :], mask=m2)
    else:
        gl.amd.cdna4.buffer_store(ybs, y_ptr, lc[:, None] * H + hc[None, :], mask=m2, cache=Y_CACHE)
    yf = yb.to(gl.float32)
    rm = row0 + lr < M
    ysq = gl.sum(yf * yf, axis=1)
    ssq = (s0 + s1) + (s2 + s3)
    if CMY != 0:
        ysq = gl.convert_layout(ysq, gl.SliceLayout(1, a_l))
        ssq = gl.convert_layout(ssq, gl.SliceLayout(1, a_l))
    if YSQ_CACHE == "":
        gl.amd.cdna4.buffer_store(ysq, ysq_ptr, (lr // 16) * ysq_s16 + lr % 16, mask=rm)
    else:
        gl.amd.cdna4.buffer_store(ysq, ysq_ptr, (lr // 16) * ysq_s16 + lr % 16, mask=rm, cache=YSQ_CACHE)
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(1, mma))
    on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mma))
    acc = (a0 + a1) + (a2 + a3)
    if PM_LINE and PM_FULL:
        _gl_pm_full_store(acc, ssq, part_mix_ptr, om, on, lstride, row0 + om < M, MIX, mma, PM_CACHE)
    else:
        if PM_LINE:
            gl.amd.cdna4.buffer_store(ssq, part_sq_ptr, lr * lstride, mask=rm)
        else:
            gl.amd.cdna4.buffer_store(ssq, part_sq_ptr, lr, mask=rm)
        gl.amd.cdna4.buffer_store(acc, part_mix_ptr, om[:, None] * lstride + on[None, :],
                                  mask=(row0 + om < M)[:, None] & (on < MIX)[None, :])


@gluon.jit
def _gl4_tail_block(pid_t, pid_m, x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr, res_out_ptr, y_ptr,
                    part_mix_ptr, part_sq_ptr, ysq_ptr, M, H, x_stride_m, res_stride_m, w_stride_n,
                    HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_M: gl.constexpr,
                    BLOCK_K: gl.constexpr, W_LATE: gl.constexpr = False, BUF: gl.constexpr = False,
                    RO_PCACHE: gl.constexpr = "", Y_PCACHE: gl.constexpr = "", PM_LINE: gl.constexpr = 0,
                    TSW: gl.constexpr = (1, 1), ASW: gl.constexpr = (1, 1)):
    """The body of _hc_boundary_partial_kernel_gl at NSPLIT 1, NCOL 0 for the 16-row block pid_m (same arithmetic).
    PM_LINE 1 / 2: part_mix / part_sq as the persist kernel's [M, slices, MIX_PAD] / [slices, M, MIX_PAD] lines.
    Load order and form follow _HC_BOUNDARY_GL_PERSIST2_W_LATE / _BUF (persist2 passes them): bitwise either way."""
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
    w_off = wn * w_stride_n + wc * H + wh
    if not W_LATE:
        w = _gl_ld(w_ptr, w_off, wn < MIX, BUF)
    xa, r0, r1, r2, r3, pk, q0, q1, q2, q3, pp = _gl4_act_loads(
        x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, m3, c3, h3, M, H, x_stride_m, res_stride_m, HC, BUF)
    if W_LATE:
        _gl_sched_fence()
        w = _gl_ld(w_ptr, w_off, wn < MIX, BUF)
    pk, q0, q1, q2, q3, pp = pk + 0.0, q0 + 0.0, q1 + 0.0, q2 + 0.0, q3 + 0.0, pp + 0.0
    xa = xa.to(gl.float32)
    r0 = r0.to(gl.float32)
    r1 = r1.to(gl.float32)
    r2 = r2.to(gl.float32)
    r3 = r3.to(gl.float32)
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
    # t_s / acc_s as (vec, max_phase) XOR swizzles (TSW / ASW; (1, 1) = plain row-major), as the 16-row kernel's
    ts_l: gl.constexpr = gl.SwizzledSharedLayout(TSW[0], 1, TSW[1], [2, 1, 0])
    xs_l: gl.constexpr = gl.SwizzledSharedLayout(ASW[0], 1, ASW[1], [2, 1, 0])
    mx_l: gl.constexpr = gl.BlockedLayout([HC, 1, MIX_PAD // 16], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    yx_l: gl.constexpr = gl.BlockedLayout([HC, 1, 4], [1, 16, 4], [1, 1, 4], [2, 1, 0])
    if RO_PCACHE == "":
        gl.store(res_out_ptr + m64 * (HC * H) + c3 * H + h3, vb, mask=mm3)
    else:
        gl.store(res_out_ptr + m64 * (HC * H) + c3 * H + h3, vb, mask=mm3, cache_modifier=RO_PCACHE)
    xt = vb.to(gl.float32)
    t_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, BLOCK_K], ts_l, xt * pp)
    sq = gl.sum(gl.sum(xt * xt, axis=2), axis=0)
    sm = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, sq.type.layout)
    if PM_LINE == 1:
        gl.store(part_sq_ptr + (sm * (H // BLOCK_K) + pid_t) * MIX_PAD + MIX, sq, mask=sm < M)
    elif PM_LINE == 2:
        gl.store(part_sq_ptr + (pid_t * M + sm) * MIX_PAD + MIX, sq, mask=sm < M)
    else:
        gl.store(part_sq_ptr + pid_t * M + sm, sq, mask=sm < M)
    y = gl.sum(t_s.load(yx_l), axis=0)
    yb = y.to(gl.bfloat16)
    ym = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, y.type.layout))
    yh = pid_t * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, y.type.layout))
    if Y_PCACHE == "":
        gl.store(y_ptr + ym.to(gl.int64)[:, None] * H + yh[None, :], yb, mask=(ym < M)[:, None])
    else:
        gl.store(y_ptr + ym.to(gl.int64)[:, None] * H + yh[None, :], yb, mask=(ym < M)[:, None], cache_modifier=Y_PCACHE)
    yf = yb.to(gl.float32)
    ys = gl.sum(yf * yf, axis=1)
    # ysq row-block tiled [cdiv(M, 16), slices, 16] (BLOCK_M == 16)
    gl.store(ysq_ptr + (pid_m * (H // BLOCK_K) + pid_t) * 16 + (ym - pid_m * BLOCK_M), ys, mask=ym < M)
    acc_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, MIX_PAD], xs_l, acc)
    fa = gl.reshape(gl.permute(acc_s.load(mx_l), [1, 2, 0]), [BLOCK_M, MIX_PAD, 2, 2])
    fe, fo = gl.split(fa)
    f0, f2 = gl.split(fe)
    f1, f3 = gl.split(fo)
    mixv = (f0 + f1) + (f2 + f3)
    om = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, mixv.type.layout))
    on = gl.arange(0, MIX_PAD, gl.SliceLayout(0, mixv.type.layout))
    if PM_LINE == 1:
        pm_off = (om[:, None] * (H // BLOCK_K) + pid_t) * MIX_PAD + on[None, :]
    elif PM_LINE == 2:
        pm_off = (pid_t * M + om[:, None]) * MIX_PAD + on[None, :]
    else:
        pm_off = (pid_t * M + om[:, None]) * MIX + on[None, :]
    gl.store(part_mix_ptr + pm_off, mixv, mask=(om < M)[:, None] & (on < MIX)[None, :])


@gluon.jit
def _hc_boundary_partial_kernel_gl_persist2(
    # 14 preloaded SGPRs: the persist blocks' hc_fn DMA operands (w_ptr, w_stride_n, H) first, then M and the
    # activation operands both roles issue next (slice count H // BLOCK_K, as in the persist kernel)
    w_ptr, w_stride_n, H, M, x_ptr, res_ptr, x_stride_m, res_stride_m, post_in_ptr, comb_in_ptr, pre_prev_ptr,
    res_out_ptr, y_ptr, part_mix_ptr, part_sq_ptr, ysq_ptr,
    HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr, BLOCK_K: gl.constexpr, NP: gl.constexpr,
    TAIL_FIRST: gl.constexpr,
    ORDER: gl.constexpr = 0,
    W_LATE: gl.constexpr = False,
    BUF: gl.constexpr = False,
    RO_CACHE: gl.constexpr = "",
    RO_PCACHE: gl.constexpr = "",
    Y_CACHE: gl.constexpr = "",
    YSQ_CACHE: gl.constexpr = "",
    Y_PCACHE: gl.constexpr = "",
    PM_LINE: gl.constexpr = 0,
    LOAD_LAYOUT: gl.constexpr = 0,
    APATH: gl.constexpr = 0,
    TSW: gl.constexpr = (1, 1),
    ASW: gl.constexpr = (1, 1),
    DMA_TRIM: gl.constexpr = 0,
    PM_FULL: gl.constexpr = 0,
    PM_CACHE: gl.constexpr = "",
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
                          HC, MIX, MIX_PAD, BLOCK_K, 4, 1, 1, ORDER, RO_CACHE, Y_CACHE, YSQ_CACHE, PM_LINE,
                          LOAD_LAYOUT, APATH, DMA_TRIM, PM_FULL, PM_CACHE)
    else:
        _gl4_tail_block(pid_t, 4 * NP + tb, x_ptr, res_ptr, post_in_ptr, comb_in_ptr, pre_prev_ptr, w_ptr,
                        res_out_ptr, y_ptr, part_mix_ptr, part_sq_ptr, ysq_ptr, M, H, x_stride_m, res_stride_m,
                        w_stride_n, HC, MIX, MIX_PAD, 16, BLOCK_K, W_LATE, BUF, RO_PCACHE, Y_PCACHE, PM_LINE, TSW, ASW)


# _hc_boundary_partial_kernel_gl_persist where _HC_BOUNDARY_GL_ROUTE says "persist": ((max M, (NW, WN, SHARED_SPLIT)),
# ...), first match wins, past the table the Triton kernel. MI355X, launch 1 alone in graph replay (us, Triton -> NW 4
# WN 1 shared split): M108 8.28 -> 7.50, M120 8.39 -> 7.57, M144 8.64 -> 7.76, M168 8.99 -> 7.94, M192 9.21 -> 8.12,
# but M240 10.76 -> 10.85 (320 CTAs, past one CTA per CU). Per-wave split (SHARED_SPLIT 0) was 0.2-0.35 us slower; NW 2
# WN 2 (the rows grid) +1.1 us, NW 8 WN 1 +2.5 us, NW 1 WN 1 tied at M108 and lost from M144 (+8 us at M240), NW 2 WN 1
# +0.1..+1.4 us. At M <= 96 it takes the rows grid (NW 2 WN 2, per-wave split, bitwise the rows PF2 outputs; (2, 2, 1)
# 0.02-0.04 us slower, NW 4 / NW 8 +0.45 / +2.2 us at M60-96). An 80-row CTA for M240 (240 CTAs, the 16-row tail stacked
# one copy per wave) was bitwise but 11.61 against 10.79 us, at 242 VGPRs: five copies per wave against persist's four.
# The hc_fn DMA's commit_group (llvm.amdgcn.asyncmark) stops LLVM's AMDGPU attributor from proving any implicit input
# unused, so the K-split / persist / persist2 kernels enabled the dispatch, queue and dispatch_id user SGPRs (6) and
# preloaded 8 kernarg SGPRs, not gl4's 14 (kernel descriptors, Triton 3.8.0, gfx950). None of them reads an implicit
# input (the slice count is H // BLOCK_K, not gl.num_programs), so the launches state the attributes gl4's attributor
# infers itself through HIPOptions.llvm_fn_attrs (applied before optimize_module): 14 preloaded SGPRs, outputs bitwise.
_GL_NO_IMPLICIT_ATTRS = ("amdgpu-no-dispatch-ptr,amdgpu-no-queue-ptr,amdgpu-no-dispatch-id,amdgpu-no-implicitarg-ptr,"
                         "amdgpu-no-hostcall-ptr,amdgpu-no-heap-ptr,amdgpu-no-multigrid-sync-arg,"
                         "amdgpu-no-default-queue,amdgpu-no-completion-action,amdgpu-no-lds-kernel-id")

_HC_BOUNDARY_GL_PERSIST_CFG = ((48, (1, 2, 0)), (96, (2, 2, 0)), (192, (4, 1, 1)))
# persist load order (ORDER constexpr): 1 issues x / residual / coefficients, then (behind a scheduling fence) the hc_fn
# DMA, so the hc_post / y / sq VALU and the residual_out stores of all four copies run while the DMA is in flight (one
# vmcnt(8) before the MFMAs); bitwise the ORDER 0 outputs. Without the fence LLVM sank the DMA below the A-path (or two
# loads below the DMA). MI355X, whole call, driver graph replay, 2 alternated runs: (4, 1, 1) M108 / M144 / M168 / M192
# 12.45 / 12.86 / 13.37 / 13.93 -> 12.08-12.20 / 12.69 / 13.06 / 13.51-13.53 us; (2, 2, 0) M24 / M60 / M96 10.23 / 11.17
# / 11.74 -> 9.99 / 10.83 / 11.40 (ORDER 1 without the fence: +0.1..+0.2 us at (2, 2, 0)). With it, persist beat rows at
# M36 / M48 / M72 (-0.09 / -0.33 / -0.14 us) and gl4 at M18 (-0.41 us, gl4's bits change there), and 16-row CTAs
# (1, 2, 0) beat (2, 2, 0) at M18-48 by 0.4-0.9 us ((1, 1, 0) / (1, 2, 1) slower at M24-30); (1, 2, 0) lost 1.2 us at M60
# / M72 (past one dispatch round) and persist lost to gl4 at M6 / M12 (+1.2 / +0.8 us).
_HC_BOUNDARY_GL_PERSIST_ORDER = 1
# persist configurations compiled with FMA contraction (the hc_post chain and the y fold become v_fma / v_fmac: 52 of
# them, static VALU 1145 -> 1083, 170 VGPRs either way). MI355X, whole call, driver graph replay, 2 alternated runs:
# -0.07..-0.10 us at M108-192. (4, 1, 1) then no longer matches the rows / (2, 2, 0) / Triton bits (batch invariance
# across the M96 / M97 route edge changes; each kernel stays deterministic). (2, 2, 0) stays unfused: it must stay
# bitwise the rows kernel it alternates with in _HC_BOUNDARY_GL_ROUTE.
_HC_BOUNDARY_GL_PERSIST_FMA = ((4, 1, 1),)
# launch 1's residual_out store cache policy per M bucket ((max M, cache string), "" = unhinted; buffer_store path).
# Nothing later in the call reads residual_out, so keeping its dirty lines in L2 buys nothing: ".wt" (sc0 sc1) on the
# persist route (M97-192), ".cs" (sc0 nt) on the K-split (M37-96) and persist2 (M193-240) routes; whole-call graph A/B
# in 2-4 interleaved runs per arm, every hinted run below every unhinted one (M24: no difference, left unhinted).
_HC_BOUNDARY_RO_CACHE = ((36, ""), (96, ".cs"), (192, ".wt"), (240, ".cs"))
# the same for the pointer-path (gl.store) residual_out store of persist2's 16-row tail; ".wt" there is volatile
_HC_BOUNDARY_RO_PCACHE = ((192, ""), (240, ".cs"))


def _hc_ro_cache(m: int) -> str:
    for hi, c in _HC_BOUNDARY_RO_CACHE:
        if m <= hi:
            return c
    return ""


def _hc_ro_pcache(m: int) -> str:
    """The same for a pointer-path (gl.store) residual_out store: ".wt" there is volatile (a wait per store)."""
    for hi, c in _HC_BOUNDARY_RO_PCACHE:
        if m <= hi:
            return c
    return ""


# cache string of launch 1's y store per M bucket (hi, string), ksplit / persist / persist2 buffer stores; Y_PCACHE the
# persist2 tail's gl.store (pointer path: ".cs" only). "" = unhinted. ksplit: ".wt" 0.01-0.035 us faster at M 24..42,
# ".cs" 0.04-0.05 us at M 72..96; persist (M 108..192): ".wt" lost 0.03-0.2 us, ".cs" 0.01-0.06; persist2 M 240: ".cs"
# (both stores) 0.11 us faster (driver, graph replay, MI355X, 3 rotated runs per arm)
_HC_BOUNDARY_Y_CACHE = ((12, ""), (42, ".wt"), (96, ".cs"), (192, ""), (240, ".cs"))
_HC_BOUNDARY_Y_PCACHE = ((192, ""), (240, ".cs"))
# the same for the ysq slice-sum stores (ksplit / persist / persist2's 64-row blocks; the tail stays unhinted). Those
# routes store ysq row-block tiled [cdiv(M, 16), 80, 16] (a 16-row strip per slice is one aligned 64 B piece; the
# next norm's [80, 16] strip is one contiguous block: 0.03-0.28 us faster than [80, M] at most M 18..240, +0.02 us
# at M 30 / 48, mhc_decode._YSQ_TILED_VECTOR); the hints below
# were measured on [80, M]:
# ".wt" lost 0.2-0.34 us at M 18..192 (sub-line 4 B stores past the L2 merge), ".cs" neutral (same runs as above)
_HC_BOUNDARY_YSQ_CACHE = ((240, ""),)


# gl4 (the 4-wave 16-row kernel, M <= 12) store form per M bucket ((max M, string), applied to residual_out, y,
# part_mix and part_sq / ysq; see _gl_st): "b" = buffer stores (no exec branch per masked vector), bitwise the same.
# Whole call (graph of 40 rotated calls, MI355X, 2 interleaved runs per arm): "b" on all four 7.89 -> 7.76 / 7.78 us at
# M6, 8.42 -> 8.36 / 8.35 us at M12; residual_out alone -0.10..-0.15 / -0.01..-0.05 us; "b.wt" on residual_out alone
# matched "b", on residual_out + y +0.0..+0.1 us over base, on all four +0.0..+0.08; "b.cs" on residual_out matched "b";
# the pointer path's ".wt" (volatile, a wait per store) lost 0.6-1.5 us, ".cs" level with unhinted. On the protected
# driver M6 read the other way (6.397 / 6.411 -> 6.443 / 6.437 us, 2 interleaved runs), so M6 stays on gl.store;
# M12 6.835 -> 6.765 us
_HC_BOUNDARY_GL4_STORE = ((6, ""), (12, "b"))


def _gl4_store(m: int, *ts) -> dict:
    """The gl4 store strings, the buffer form only when every byte of each stored tensor is below 2**31 - 2."""
    c = ""
    for hi, v in _HC_BOUNDARY_GL4_STORE:
        if m <= hi:
            c = v
            break
    if c.startswith("b") and not all(t.numel() * t.element_size() < 2 ** 31 - 2 for t in ts):
        c = ""
    return dict(RO_CACHE=c, Y_CACHE=c, PM_CACHE=c, SQ_CACHE=c)


def _hc_ysq_cache(m: int) -> str:
    for hi, c in _HC_BOUNDARY_YSQ_CACHE:
        if m <= hi:
            return c
    return ""


def _hc_y_cache(m: int) -> str:
    for hi, c in _HC_BOUNDARY_Y_CACHE:
        if m <= hi:
            return c
    return ""


def _hc_y_pcache(m: int) -> str:
    for hi, c in _HC_BOUNDARY_Y_PCACHE:
        if m <= hi:
            return c
    return ""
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
# ORDER 1 in persist2's persist blocks lost at M240 (16.22-16.24 -> 16.81-16.89 us with the fence, 16.99 without)
_HC_BOUNDARY_GL_PERSIST2_ORDER = 0
# persist2's tail blocks take gl4's load form below (_HC_BOUNDARY_GL_W_LATE / _BUF; bitwise canonical at M200 / M240,
# 168 VGPRs either way). MI355X, whole call M240, graph replay of 40 rotated copies, 20 alternated reps, median:
# masked buffer loads alone +0.04 us, late w alone (fence, no pins) -0.02, both -0.07 / -0.10 us (two batches); with
# pins (_gl_pin_bf16 / _gl_pin_f32 on x / res / coefficients) late w forced vmcnt(0) right after the w issue and lost
# +3.6 us; a masked buffer_store of residual_out on top tied (-0.07 / +0.02 / -0.03 us at M240 / M12 / M6), so not kept.
# The persist2 grid is 480 CTAs at M240 (80 x (3 + 3)), not 320.
_HC_BOUNDARY_GL_PERSIST2_W_LATE = True
_HC_BOUNDARY_GL_PERSIST2_BUF = True
# Which Gluon launch 1 serves M: ((max M, "gl4" | "persist" | "rows"), ...), first match wins; past the table the
# Triton kernel. MI355X, launch 1 alone in graph replay, two runs in opposite arm order agreeing within 0.02 us
# (us, gl4 / persist (2, 2, 0) / rows PF2): M18 5.92 / 5.84 / 6.19, M24 6.27 / 6.05 / 6.37, M30 6.45 / 6.23 / 6.55,
# M36 6.49 / 6.31 / 6.08, M42 6.53 / 6.35 / 6.23, M48 6.56 / 6.37 / 6.36, M60 - / 6.46 / 6.66, M72 - / 6.52 / 6.37,
# M84 - / 6.59 / 6.66, M96 - / 6.67 / 6.92. The 32-row grids (80-240 CTAs) beat gl4's 16-row grid from M24 on.
# (Those times predate persist ORDER 1; with it persist serves M13-192, see _HC_BOUNDARY_GL_PERSIST_ORDER.)
_HC_BOUNDARY_GL_ROUTE = ((12, "gl4"), (192, "persist"))


def _gl_buf_ok(m, x, residual, hc_fn, post_in, comb_in, pre_prev) -> bool:
    """The buffer-load form takes int32 element offsets and no tensor bound: every byte it reads must lie below
    2**31 - 2 of its base (KB triton/gluon/memory.md 3)."""
    lim = 2 ** 31 - 2
    return (m * x.stride(0) * x.element_size() < lim and m * residual.stride(0) * residual.element_size() < lim
            and hc_fn.shape[0] * hc_fn.stride(0) * hc_fn.element_size() < lim
            and all(t.numel() * t.element_size() < lim and t.is_contiguous() for t in (post_in, comb_in, pre_prev)))


def _gl_route(m: int):
    for max_m, route in _HC_BOUNDARY_GL_ROUTE:
        if m <= max_m:
            return route
    return None


# _hc_boundary_partial_kernel_gl_ksplit: ((max M, NW), ...), first match wins, NW 0 = not routed (gl4 / persist /
# Triton as before). Its waves split the 64-wide slice into two 32-wide K halves (rank-3 [2, NW, 1] MFMA), where
# persist (1, 2, 0) / (2, 2, 0) had both WN waves of a pair repeat the whole hc_post / residual_out / y A-path
# (DotOperand A is replicated over the N waves, KB triton/gluon/layouts.md 3; rank-3 split-K summed over waves,
# 6.7). Compiled for gfx950 (per wave): persist (2, 2, 0) 1208 VALU, 156 VGPRs, 24 buffer loads, 1 s_barrier; K-split NW 2 769 VALU, 92 VGPRs, 19 buffer loads, 3 s_barrier, 32 KB LDS.
# residual_out / y stay bitwise persist; part_mix / part_sq / ysq add the two halves last (rel. diff ~1e-7), so a
# row's partial bits differ from persist / rows / gl4 / Triton (each deterministic). MI355X, whole call, driver graph
# replay (us, canonical -> K-split three gl.sum -> packed gl.sum -> packed hand fold (KSPLIT_PACK 2), two runs each
# for the last two): M18 9.12 -> 8.57 -> 8.44 -> 8.29, M24 9.15-9.22 -> 8.65 -> 8.59 -> 8.46, M48 9.54 -> 9.11 -> 9.00
# -> 8.86, M60 10.72 -> 9.92 -> 9.82 -> 9.73, M96 11.27 -> 10.46 -> 10.32 -> 10.30. NW 2 at M <= 48 tied persist and
# NW 4 at M60-96 lost +1.2 us; at M6 / M12 (NW 1 against gl4) +0.46 / +0.09 us; past M96 NW 2 lost +0.27..+0.4 us at
# M108-192 to persist (4, 1, 1) (NW 4: +0.6..+0.7) and tied persist2 at M240 (15.97 / 16.00).
_HC_BOUNDARY_GL_KSPLIT_CFG = ((12, 0), (48, 1), (96, 2))
# how the two K halves are folded: 0 three gl.sum(axis 0) (13 s_barrier), 1 part_sq / ysq packed into the
# accumulator's padding columns MIX / MIX + 1 and one gl.sum (9), 2 packed, through one [2, BLOCK_M, MIX_PAD] LDS
# buffer read back 4 columns per lane over all waves (3). Bitwise the same outputs.
_HC_BOUNDARY_GL_KSPLIT_PACK = 2
# part_mix layout of the K-split / persist kernels per M bucket ((max M, mode), ...), first match wins, past the
# table 0: 0 [slices, M, MIX] + a separate [slices, M] part_sq; 1 row-major [M, slices, MIX_PAD] and 2 slice-major
# [slices, M, MIX_PAD] full 128-byte lines with part_sq in column MIX (K-split: one full-line store, no masked part_sq
# store), so launch 2's coefficient row reads 80 whole lines instead of 80 96-byte pieces + 80 scattered words.
# Bitwise the same outputs (all 8, M12..240). MI355X, whole call, driver graph replay, 3 interleaved runs per arm (us,
# mode 1 / mode 2 against 0): M18 -0.01 / -0.04, M24 -0.02 / -0.08, M30 +0.03 / 0.00, M36 +0.05 / -0.02, M42 +0.05 /
# +0.03, M48 -0.05 / -0.15, M60 -0.12 / -0.14, M72 -0.22 / -0.27, M84 -0.25 / -0.23, M96 -0.23 / -0.30 (K-split);
# M108 0.00 / +0.13, M120 -0.10 / +0.08, M132 -0.02 / +0.17, M144 -0.02 / +0.12, M156 -0.07 / +0.14, M168 -0.15 /
# +0.02, M180 -0.16 / +0.06, M192 -0.15 / -0.15 (persist). M30-42 and M108: 5 runs, kept 0. M240 (persist2, both roles
# write lines): 4 interleaved runs per arm, mode 0 / 1 / 2 14.29-14.37 / 13.44-13.47 / 13.64-13.76 us (M192 control
# flat); all 8 outputs bitwise at M193 / 200 / 208 / 224 / 240 (NaN-filled scratch). The 16-row Gluon kernel (M6 / M12,
# three programs sharing each line) lost with lines, mode 1 / 2 +0.06..+0.11 / +0.05..+0.06 us in 4 of 4 runs: it
# writes the old layout.
_HC_BOUNDARY_PM_LINE = ((12, 0), (24, 2), (42, 0), (96, 2), (108, 0), (192, 1), (240, 1))


def _hc_pm_line(m: int) -> int:
    for max_m, on in _HC_BOUNDARY_PM_LINE:
        if m <= max_m:
            return on
    return 0


def _gl_ksplit_nw(m: int):
    """NW of the K-split kernel for M (0: not routed)."""
    for max_m, nw in _HC_BOUNDARY_GL_KSPLIT_CFG:
        if m <= max_m:
            return nw
    return 0


# persist (4, 1, 1)'s row stride per M bucket ((max M, ROWS), first match wins, 0 = the 64-row CTA): a 48-row stride
# with the 4th wave masked (it re-reads row 47 and stores nothing), so per-SIMD work is unchanged and only per-CU VMEM /
# store traffic and idle-CU fill change; all 8 outputs bitwise the 64-row CTA's (M97 / 100 / 108 / 120 / 128 / 132 /
# 144), 152 VGPRs / 0 spills / 32 KB LDS in both builds. MI355X, whole call, driver graph replay, 3-5 interleaved runs
# per arm (us, 64 -> 48): M108 10.86 / 10.84 / 10.82 -> 10.48-10.51, M120 10.92-10.94 -> 10.57-10.58, M132 11.06-11.33
# -> 10.70-10.72, M144 11.46-11.47 -> 11.11-11.13; controls M96 9.31-9.35 / M156 11.30-11.35 flat. M144 gains as much as
# M108 at the same 240 CTAs, so per-CU traffic, not idle-CU fill, is the component that pays. Past one dispatch round
# it loses: 48 at M156-192 (320 CTAs) +1.8..+2.7 us, 32 at M108-144 (400 CTAs) +2.0..+2.4 us. residual_out ".cs"
# instead of ".wt" under 48 at M108-144: +0.10..+0.18 us (kept ".wt").
_HC_BOUNDARY_GL_PERSIST_ROWS = ((96, 0), (144, 48), (192, 0))


# Balanced stride over the same 3 row blocks for M97-192: round_up(cdiv(M, 3), 4) rows per CTA (< 64, else the 64-row
# CTA), so the slowest CTA carries the fewest distinct rows at 240 CTAs; strides off a 16-row boundary index the tiled
# ysq by global row. All 8 outputs bitwise the 64/48-row CTAs at M100-192 (NaN-filled scratch). MI355X, whole call,
# driver graph replay, 4 interleaved runs per arm (us, table -> balanced): M108 10.61-10.62 -> 10.35-10.37 (36 rows),
# M120 10.53-10.67 -> 10.30-10.32 (40), M132 10.65 -> 10.48-10.51 (44), M156 11.20-11.22 -> 10.86-10.87 (52), M168
# 11.24-11.26 -> 11.00-11.01 (56), M180 11.34-11.37 -> 11.15-11.18 (60); controls M144 (48) / M192 (64) flat. The cost
# tracks the slowest CTA's distinct rows (about 20-30 ns per row), not the active waves.
_HC_BOUNDARY_GL_PERSIST_BALANCE = (96, 192, 4)


# persist (4, 1, 1) A-path layouts per M ((max M, LOAD_LAYOUT), first match wins, past the table 0). LOAD_LAYOUT is
# three digits (load, compute, store), each 0 = a_l, 1 = ld_l (8 rows x 128 B per dwordx4, row lanes spread over the
# wave), 2 = cs_l (consecutive lanes along a row: lanes 0-7 one 128 B line), _gl_persist_ld_layout. MI355X, whole call,
# driver graph replay, 2 alternated runs (us, 0 / 111 / 002 / 202 / 212 / 222): M108 10.13 / 10.75 / 10.58 / 10.87 /
# 10.98 / 10.46, M132 10.51 / 11.08 / 10.86 / 11.07 / 11.32 / 10.67, M156 10.79 / 11.34 / 11.10 / 11.19 / 11.47 /
# 10.82, M168 11.02 / 11.52 / 11.24 / 11.31 / 11.62 / 10.97, M180 11.12 / 11.63 / 11.37 / 11.33 / 11.67 / 11.01, M192
# 11.45 / 11.83 / 11.45 / 11.43 / 11.81 / 11.16; arms 100 / 011 (ld_l loads / ld_l stores only) +0.12 / +0.6-0.8 us:
# the store lane order, not lines per instruction, is the cost. All arms: no LDS, no new s_barrier, <= 172 VGPRs.
# With _HC_BOUNDARY_GL_PERSIST_APATH 2, whole set, one run each (us, ((156, 0), (192, 222)) APATH 0 -> ((0, 0),
# 222 everywhere) APATH 2): M108 10.08 -> 10.11, M120 10.22 -> 10.31, M132 10.53 -> 10.46, M144 10.75 -> 10.59, M156
# 10.80 -> 10.57, M168 10.96 -> 10.76, M180 10.98 -> 10.76, M192 11.16 -> 10.92: 222 from M132 on.
_HC_BOUNDARY_GL_PERSIST_LDL = ((120, 0), (192, 222))
# persist / persist2 APATH bits (CML builds only; bitwise the same outputs): 1 converts each bf16 copy to a_l right
# after its A-path (no ISA change at M168: LLVM already placed them), 2 loads the coefficients straight in
# SliceLayout(1, cm_l) (M168: ds_bpermute 84 -> 36, 148 -> 136 VGPRs; persist2 M240 188 -> 206 VGPRs, 0 spills, 12.72
# -> 12.56 us), 4 (persist) stores ysq / part_sq from SliceLayout(1, cm_l) (ds_bpermute 36 -> 32).
_HC_BOUNDARY_GL_PERSIST_APATH = 2
_HC_BOUNDARY_GL_PERSIST2_APATH = 2
# Cooperative coefficient loads (APATH bits 3-4 = CSTAGE mode, CDIR builds: persist ORDER 1 at LDL 222, persist2's
# 64-row blocks; _gl_cstage_issue / _gl_cstage_split). Before it, each lane loaded its 2 rows' 24 coefficients
# itself (LLVM merges them to dwordx4: persist 12 of 28 VMEM per wave, 8 lanes per row loading the same bytes). Now
# each wave loads its 16 rows once (comb one dwordx4, post / pre_prev one dword per lane), issued ahead of x /
# residual, and broadcasts them through a wave-local LDS convert after the DMA issue (first wait vmcnt(18) = comb
# only, the activations and DMA still in flight). Modes: 1 post + pre_prev joined into one convert, 2 comb only
# (post / pre_prev loaded straight in the per-row layout), 3 three converts. ISA persist M192 (canonical 28 VMEM, 3
# s_barrier, 136 VGPRs, 32 KB): mode 1 19 VMEM / 4 / 140, mode 2 21 / 3 / 138, mode 3 19 / 5 / 140, all 36 KB, 0
# spills; persist2 M240 (52 VMEM, 8 s_barrier, 206 VGPRs): mode 1 43 / 9 / 202, mode 2 45 / 8 / 206. All 8 outputs
# bitwise canonical (persist M97-192, persist2 M193-240, two input sets). MI355X, whole call, driver graph replay, 4
# interleaved runs per arm (us, off / mode 1 / 2 / 3): M132 9.74-9.75 / 9.47-9.49 / 9.78-9.81 / 9.62-9.64, M144
# 9.96-10.00 / 9.69-9.71 / 10.06-10.10 / 9.86-9.88, M156 10.06-10.09 / 9.76-9.85 / 10.06-10.14 / 9.89-9.98, M168
# 10.16-10.24 / 9.93-9.98 / 10.18-10.23 / 10.08-10.16, M180 10.23-10.28 / 9.96-10.01 / 10.20-10.24 / 10.13-10.20,
# M192 10.37-10.43 / 10.18-10.22 / 10.37-10.40 / 10.35-10.38; persist2 M240 11.22-11.23 / 10.97 / 11.07-11.08
# (mode 1 every run). Not at M108 / M120 (LOAD_LAYOUT 0, no CDIR).
_HC_BOUNDARY_GL_PERSIST_CSTAGE = ((120, 0), (192, 1))
_HC_BOUNDARY_GL_PERSIST2_CSTAGE = 1


def _gl_persist_cstage(m: int) -> int:
    for max_m, on in _HC_BOUNDARY_GL_PERSIST_CSTAGE:
        if m <= max_m:
            return on
    return 0


# persist KFENCE (ORDER 1, one phase): the output bases, w_ptr and the hc_fn DMA offsets (w_off / the trim offsets)
# are applied below the DMA fence (_gl_sched_fence_z, the K-split pattern), not at the top. Their kernargs (w_ptr at
# 0x38 .. ysq at 0x68) lie past the 14 preloaded SGPRs; computed at the top they put an s_waitcnt lgkmcnt(0) ahead of
# the first activation buffer_load (M192 ISA: wait at instruction 54, first buffer_load at 110). With KFENCE all 13
# (LDL 222) / 16 (LDL 0) register loads issue first and the only kernarg wait sits just before the DMA; the 0x38+
# s_loads stay issued at wave start (not sunk below the fence), so moving w_ptr into the preload window (a kernarg
# reorder) was not built: the DMA issues ~13 loads after them. 140 -> 143-145 VGPRs at LDL 222, 258 at LDL 0, 0 spills,
# same buffer_load / lds / s_barrier / ds_* counts; all 8 outputs bitwise (M97-192, two input sets, NaN-filled free
# memory). MI355X, whole call, driver graph replay, 4 interleaved runs per arm (us, off -> on, every run): M108
# 9.22-9.26 -> 8.74-8.80, M120 9.46-9.47 -> 9.02-9.04, M132 9.62 -> 9.35-9.37, M144 9.64-9.67 -> 9.38-9.43, M156
# 9.71-9.79 -> 9.46-9.49, M168 9.94-9.97 -> 9.71-9.73, M180 9.93-9.96 -> 9.71-9.73, M192 10.11-10.16 -> 9.82; M6-96 and
# M240 flat; 21-case mean 8.290 -> 8.175. Then, over KFENCE, a .cs hint on persist's part_mix / part_sq stores (non
# PM_FULL; K2 re-reads them) lost at every persist M in every run: M108 +0.27, M132 +0.32, M156 +0.38, M180 +0.49,
# M192 +0.27 us (mean 8.181 -> 8.309); not kept, and residual_out .cs at M156-192 was not raced after it.
_HC_BOUNDARY_GL_PERSIST_KFENCE = ((120, 1), (192, 1))


def _gl_persist_kfence(m: int) -> int:
    for max_m, on in _HC_BOUNDARY_GL_PERSIST_KFENCE:
        if m <= max_m:
            return on
    return 0
# the same digits for persist2's 64-row blocks (ORDER 0, M193-240). M240, same runs: 0 13.40 / 13.40, 222 12.78 /
# 12.78, 022 13.70 / 13.69, 002 13.23 / 13.21 us (222: 188 VGPRs, 0 spills, no LDS growth)
_HC_BOUNDARY_GL_PERSIST2_LDL = 222
# persist2's 16-row tail blocks: t_s / acc_s (vec, max_phase) XOR swizzles, as _HC_BOUNDARY_GL_TSW / _ASW for the
# 16-row kernel ((1, 1) = the plain row-major buffers it had). Bitwise the same outputs (all 8 at M200 / M240), 206
# VGPRs / 0 spills, 32 KB shared, same ds_* ops and s_barrier count. MI355X, whole call, driver graph replay, 4
# interleaved runs (us, M240): plain 12.548-12.563, (4, 16) + (4, 8) 12.158-12.174, (4, 8) + (4, 4) 12.154-12.168.
# TAIL_FIRST True re-raced with the swizzle: 13.15-13.18 against 12.16-12.19 (3 runs), kept False. APATH 6 for persist
# (ysq / part_sq from SliceLayout(1, cm_l), bitwise, ds_bpermute 36 -> 32) within 0.01 us at M132 / 168 / 192 (3
# runs, M192 mixed), kept 2.
_HC_BOUNDARY_GL_PERSIST2_TSW = (4, 16)
_HC_BOUNDARY_GL_PERSIST2_ASW = (4, 8)


# hc_fn DMA trim (DMA_TRIM, _gl_persist_trim_offs / the K-split's own): copy rows 0..MIX-1 of each copy's MIX_PAD rows as
# two .slice DMAs (16 + 8 rows), not the masked full [HC * MIX_PAD] copy whose rows MIX.. were issued as zero-filling
# DMA instructions. The uncopied rows reach only accumulator columns that are never stored (K-split zeroes them before
# its whole-line scratch store), so all 8 outputs stay bitwise (checked at M18-240 after a kernel that filled every
# CU's LDS with NaN). ((max M, flag), ...), first match wins, past the table 0. ISA: persist 8 -> 6 dwordx4 ... lds per
# wave (VMEM 30 -> 28 at LDL 222, 24 -> 22 at LDL 0; 152 -> 148 VGPRs at M108), persist2 8 -> 6 (206 VGPRs), K-split
# NW2 8 -> 6, NW1 16 -> 12; s_barrier, shared and the 14-SGPR preload unchanged. MI355X, whole call, driver graph
# replay, 4 interleaved runs per arm (us, off -> on): persist M108 9.520 -> 9.492 (3 of 4), M120 9.774 -> 9.796, M132
# 10.06 -> 9.95, M144 10.22 -> 10.01, M156 10.16 -> 10.05, M168 10.30 -> 10.20, M180 10.31 -> 10.24, M192 10.50 ->
# 10.41 (all 4 of 4 from M132); persist2 M240 11.362 -> 11.313 (4 of 4).
_HC_BOUNDARY_GL_DMA_TRIM = ((120, 0), (240, 1))
# the same trim on the K-split kernel, same runs plus 4 per-case pairs (us, off -> on): M18 7.021 -> 7.057, M24 6.995
# -> 7.034, M42 7.325 -> 7.354, M48 7.288 -> 7.317 (NW1, every run slower), M60 7.608 -> 7.569 and 7.558 -> 7.534
# (4 of 4 twice), M72 7.544 -> 7.617 and 7.547 -> 7.588, M84 7.872 -> 7.812 (mixed) and 7.811 -> 7.842, M96 7.910 ->
# 7.935: on at M60 only.
_HC_BOUNDARY_GL_KSPLIT_DMA_TRIM = ((48, 0), (60, 1))
# K-split cooperative coefficient loads (CSTAGE, _gl_cstage_issue_ks / _gl_cstage_split_ks): comb as one dwordx4 per
# lane ([BLOCK_M, 16], rows on lanes 2-5) issued ahead of x / residual and broadcast to the per-row layout by one
# wave-local convert below the DMA commit; mode 2 loads post / pre_prev straight in the per-row layout (one dwordx4
# each), mode 1 as one dword per lane + a joined convert. All 8 outputs bitwise CSTAGE 0 (M30 / M72, two input sets,
# every arm). ISA per wave, M72 NW 2 (M30 NW 1): off 19 (27) buffer_load, 20 ds_*, 3 s_barrier, 32 KB shared; mode 2
# 16 (24), 25 ds_*, 4 s_barrier (the convert's scratch write is replicated over the kh waves, so Membar fences it),
# +2 KB (+1 KB) shared, 143 VGPRs, 0 spills, first vmcnt after the commit 15 (23); mode 1 the same 16 loads, 28 ds_*,
# 6 s_barrier: not timed; CL 1 (rows on lanes 0-3, columns 4 / 8 on lanes 4 / 5) still lowers through LDS (25 ds_*,
# no permlane): dropped. MI355X, whole call, driver graph replay, 4 interleaved runs per arm (us, off -> mode 2): M60
# 7.475-7.494 -> 7.360-7.388, M72 7.492-7.542 -> 7.412-7.464, M84 7.748-7.774 -> 7.640-7.655 (every run); M96
# 7.906 / 7.935 -> 7.918 / 7.938 (2 runs, tied); NW 1, 3 runs: M18 6.736-6.740 -> 6.929-6.940, M30 6.985-7.011 ->
# 7.047-7.063, M48 6.924-6.941 -> 6.981-7.011 (every run slower). ((max M, mode), ...), first match wins, past the
# table 0.
_HC_BOUNDARY_GL_KSPLIT_CSTAGE = ((48, 0), (84, 2))


def _gl_ksplit_cstage(m: int) -> int:
    for hi, v in _HC_BOUNDARY_GL_KSPLIT_CSTAGE:
        if m <= hi:
            return v
    return 0


# PM_FULL (persist / persist2 64-row blocks, PM_LINE builds; _gl_pm_full_store): one whole-line part_mix store with
# part_sq selected into column MIX and zeros past it, instead of the column-masked part_mix store + the 4-byte part_sq
# store. All 8 outputs bitwise (M100-240, two runs identical). MI355X, whole call, driver graph replay, 3 interleaved
# runs per arm (us, off -> on): M120 9.62-9.68 -> 10.14-10.23 (every run), M132 +0.02, M180 +0.03, M192 +0.02, M240
# +0.01, M144-168 within 0.01; 21-case mean 8.459-8.470 -> 8.481-8.492. Off. PM_CACHE (that store's cache string) was
# not raced: it applies only with PM_FULL.
_HC_BOUNDARY_GL_PM_FULL = ((240, 0),)
_HC_BOUNDARY_GL_PM_CACHE = ((240, ""),)


# persist TWO_PHASE (LOAD_LAYOUT 0, ORDER 1 builds only, M97-120): the column-0 halves of x / residual, the
# coefficients, then the column-32 halves and the DMA, each group fenced; phase A (hc_post / residual_out / y of half
# 0 for all four copies) behind vmcnt(13) (5 half-1 loads + 8 DMA), phase B's pin reading phase A's y so LLVM cannot
# hoist its wait (without that dependency all three waits sat above phase A). The halves rejoin into a_l by register
# renaming (assert_trivial), so sq / ysq / MFMA see today's tiles: all 8 outputs bitwise (M100-128). ISA: 176 VGPRs, 0
# spills, no LDS / s_barrier change (the canonical wpe-1 build allocates 256 VGPRs + 2 AGPRs at M108). MI355X, whole
# call, driver graph replay, 4 interleaved runs per arm (us, off -> on): M108 9.24-9.29 -> 9.76-9.81, M120 9.49-9.50
# -> 10.10-10.13 (every run); controls M96 / M132 / M144 flat. Off.
_HC_BOUNDARY_GL_PERSIST_2PH = ((120, 0), (192, 0))


def _gl_persist_2ph(m: int, ldl: int) -> int:
    if ldl != 0 or _HC_BOUNDARY_GL_PERSIST_ORDER != 1:
        return 0
    for hi, v in _HC_BOUNDARY_GL_PERSIST_2PH:
        if m <= hi:
            return v
    return 0


def _gl_pm_full(m: int):
    for hi, v in _HC_BOUNDARY_GL_PM_FULL:
        if m <= hi:
            return v
    return 0


def _gl_pm_cache(m: int):
    for hi, v in _HC_BOUNDARY_GL_PM_CACHE:
        if m <= hi:
            return v
    return ""


def _gl_dma_trim(m: int) -> int:
    for hi, v in _HC_BOUNDARY_GL_DMA_TRIM:
        if m <= hi:
            return v
    return 0


def _gl_dma_trim_ks(m: int) -> int:
    for hi, v in _HC_BOUNDARY_GL_KSPLIT_DMA_TRIM:
        if m <= hi:
            return v
    return 0


def _gl_persist_ldl(m: int) -> int:
    for hi, v in _HC_BOUNDARY_GL_PERSIST_LDL:
        if m <= hi:
            return v
    return 0


def _gl_persist_rows(m: int) -> int:
    """persist's row stride for M (0: the 64-row CTA): balanced over 3 blocks in the balance band, else the table."""
    lo, hi, q = _HC_BOUNDARY_GL_PERSIST_BALANCE
    if lo < m <= hi:
        rb = triton.cdiv(triton.cdiv(m, 3), q) * q
        return rb if rb < 64 else 0
    for max_m, rows in _HC_BOUNDARY_GL_PERSIST_ROWS:
        if m <= max_m:
            return rows
    return 0


# K-split row stride: the same cdiv(M, 16 * NW) row blocks with round_up(cdiv(M, blocks), 2) rows each (0 = the
# [16 * NW]-row CTA), at NW 1 only. Bitwise the full-stride outputs at M13-90 (NaN-filled scratch). MI355X, whole call,
# driver graph replay, 3 interleaved runs per arm (us, full -> balanced): M18 7.89-7.90 -> 7.84-7.85, M36 8.12-8.14 ->
# 8.10-8.11, M42 8.17 -> 8.14-8.15, M24 tied; at NW 2 it lost (M72 8.80-8.81 -> 8.88-8.89, M84 9.03-9.05 -> 9.05-9.06,
# M60 tied), with a rounding of 4 as with 2.
_HC_BOUNDARY_GL_KSPLIT_BALANCE = ((1, 2),)


# K-split's minimum row-block count per M bucket at NW 1 ((max M, blocks), first match wins, past the table the
# cdiv(M, 16) blocks): M13-32 as 3 blocks of round_up(cdiv(M, 3), 2) rows (240 CTAs). All 8 outputs bitwise the
# 16-row / balanced strides at M13-32 (NaN-filled scratch); 91 VGPRs, 0 spills in the ROWS 6/8/10 builds. MI355X,
# whole call, driver graph replay, 3 interleaved runs per arm (us): M18 -0.040, M24 -0.055, M30 -0.093. 6 blocks
# (480 CTAs, past one CTA per CU) lost +1.4..+1.6 us at every M <= 48; M12 on K-split at 3 x 4 rows tied gl4 (-0.011,
# ranges overlap), so M <= 12 stays on gl4.
_HC_BOUNDARY_GL_KSPLIT_MINB = ((32, 3),)
# K-split per M bucket ((max M, enable_fp_fusion), first match wins, past the table False). FMA contraction gives 26
# v_fma per wave, -22..-28 VALU, VGPRs flat (92 -> 91 at NW 2), 0 spills; residual_out / y / x_fp8 / scales / norm
# stay bitwise, pre / post / comb move ~1 ulp (run-to-run byte-identical). MI355X, whole call, driver graph replay,
# 3 interleaved runs per arm (us): M60 -0.04 / -0.08, M72 -0.09 / -0.10, M84 -0.06 / -0.08 (two sessions); M96 +0.02 /
# +0.01 and NW 1 (M18-48) -0.013..+0.029, so off there. Re-timed with the r_s swizzle (_HC_BOUNDARY_GL_KSPLIT_SWZ),
# 3 interleaved runs: M96 on 8.759-8.770 against off 8.749-8.773, still neutral.
_HC_BOUNDARY_GL_KSPLIT_FMA = ((48, False), (84, True))


def _gl_ksplit_fma(m: int) -> bool:
    for max_m, on in _HC_BOUNDARY_GL_KSPLIT_FMA:
        if m <= max_m:
            return on
    return False


def _gl_ksplit_minb(m: int) -> int:
    for max_m, b in _HC_BOUNDARY_GL_KSPLIT_MINB:
        if m <= max_m:
            return b
    return 0


def _gl_ksplit_rows(m: int, ks: int) -> int:
    """K-split's row stride for M at NW = ks (0: the [16 * ks]-row CTA)."""
    for nw, q in _HC_BOUNDARY_GL_KSPLIT_BALANCE:
        if ks == nw:
            bm = 16 * ks
            blocks = max(triton.cdiv(m, bm), _gl_ksplit_minb(m))
            rb = triton.cdiv(triton.cdiv(m, blocks), q) * q
            return rb if rb < bm else 0
    return 0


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
# gl4 load form (bitwise the same outputs, all 8 checked at M6 / M7 / M12): BUF issues the masked x / residual /
# coefficient / hc_fn loads as buffer loads (masked lanes read 0 by the offset select) where gl.load put an exec-mask
# branch around every vector and dword (KB triton/gluon/memory.md 4); W_LATE issues hc_fn after the activations behind
# _gl_sched_fence (no operand pins). Program 0 (Y_ONLY0) still emits its fully masked hc_fn loads. One vmcnt(0)
# remains before the hc_post chain either way; with gl.load the late order took 96 -> 76 VGPRs. MI355X, whole call,
# graph replay of 40 rotated copies, 20 alternated reps, median (us, M6 / M12): BUF alone -0.09 / -0.22, W_LATE alone
# -0.10 / -0.08, both -0.43 / -0.52 and -0.37 / -0.38 (two batches); W_LATE with pins (vmcnt(0) right after the late
# hc_fn issue, 139 VGPRs) +1.39 / +2.90. Lane 1's fused copy of this body should take the same form.
_HC_BOUNDARY_GL_W_LATE = True
_HC_BOUNDARY_GL_BUF = True
# gl4 waves_per_eu per M bucket, ((max_m, wpe), ...), first match wins, 0 = unset (82 VGPRs); wpe 1 / 2 schedule the
# same body at 139 VGPRs (one 240-CTA round, so occupancy is not what moves). Bitwise the same outputs. Driver graph
# replay (MI355X, us, 5 alternated rounds): M12 unset 6.923-6.946, wpe 1 6.841-6.856, wpe 2 6.850-6.866; M6 unset
# 6.411-6.447, wpe 1 6.451-6.474, wpe 2 6.433-6.476; wpe 4 (128 VGPRs) +1.1 us at both. Also measured and dropped:
# splitting the Y_ONLY0 body into a y role (no hc_fn load) and a mix role (no pre_prev load) on the uniform pid_n,
# bitwise, all loads still issued ahead of the first vmcnt (xa pinned after them), +0.08..+0.12 / +0.05 us at M6 / M12.
_HC_BOUNDARY_GL_WPE = ((6, 0), (12, 1))


# The K-split launch's waves_per_eu per M bucket (same table form; unset past it). Bitwise the same outputs. Driver
# graph replay (MI355X, us, unset -> wpe 1, 2-3 alternated rounds each, every round): M18 6.99-7.01 -> 6.90-6.91, M24
# 6.98-7.05 -> 6.85-6.90, M30 7.17-7.19 -> 7.12-7.13, M36 7.24-7.30 -> 7.17-7.18, M42 7.28-7.34 -> 7.18-7.20, M48
# 7.31-7.32 -> 7.06-7.08, M60 7.53-7.58 -> 7.48-7.50, M72 7.54-7.56 -> 7.49-7.54, M84 7.83-7.86 -> 7.79-7.81; M96
# 7.91 -> 7.90-7.92 (flat, left unset); wpe 2 between the two at M24 / M48, +0.07 at M96.
_HC_BOUNDARY_GL_KSPLIT_WPE = ((84, 1),)
# The persist launch's (M97..192) waves_per_eu, same form. Bitwise the same outputs. Driver graph replay (MI355X, us,
# unset -> wpe 1, 3-5 alternated rounds, every round): M108 9.49-9.56 -> 9.42-9.46, M120 9.77-9.82 -> 9.68-9.69; lost
# past one CTA per SIMD's worth of rows: M132 +0.23, M144 +0.31, M192 +0.33 (wpe 2: M108 +0.2, M144 +0.4).
_HC_BOUNDARY_GL_PERSIST_WPE = ((120, 1),)


def _gl_wpe(table, m: int) -> dict:
    """waves_per_eu launch option from a ((max_m, wpe), ...) table, first match wins; 0 or past the table: unset."""
    for max_m, wpe in table:
        if m <= max_m:
            return {"waves_per_eu": wpe} if wpe else {}
    return {}


# The 16-row kernel's two copy-fold LDS buffers as (vec, max_phase) XOR swizzles on 16-byte fp32 chunks: t_s
# (256-byte rows) and acc_s (128-byte rows, 64 at MIX_PAD 16; the phase wraps at the row's chunk count). Both are
# written in the MFMA A-operand / accumulator layouts with 16 lanes on 16 rows of one column chunk, which with plain
# row-major rows puts every row on the same banks. Bitwise the same outputs (addresses only); shared bytes, barriers
# and the b128 LDS widths unchanged. Driver graph replay (MI355X, us, M6 / M12, two runs): plain 7.05 / 7.66;
# (4, 16) + (4, 8) 6.87-6.89 / 7.41-7.44; (4, 8) + (4, 4), (4, 16) + (4, 4), (4, 8) + (4, 8), (8, 8) + (4, 4) within
# 0.04 of it; only one buffer swizzled (t_s 4x16 or acc_s 4x8) 7.02-7.03 / 7.56-7.76 -- with the 3-way column split
# program 0 folds only t_s and programs 1-2 only acc_s, so the slower of the two sets the time.
_HC_BOUNDARY_GL_TSW = (4, 16)
_HC_BOUNDARY_GL_ASW = (4, 8)
# The K-split kernel's PACK 2 half-fold buffer r_s ([2, BLOCK_M, 32] fp32, written from the MFMA accumulator, read
# back 8 lanes per 128-byte row) as a (vec, max_phase) swizzle per M bucket; its flat [2 * BLOCK_M, 32] view keeps
# the phase as BLOCK_M % 8 == 0. Bitwise the same outputs. Driver graph replay (MI355X, us, two to three runs):
# M18 / 24 / 30 / 36 / 42 plain 7.46 / 7.54-7.58 / 7.75 / 7.89-7.90 / 7.88; (4, 4) 7.44 / 7.49-7.50 / 7.66-7.68 /
# 7.82-7.84 / 7.84-7.85; (4, 8) 7.49-7.50 / 7.55 / 7.73 / 7.86-7.87 / 7.86-7.89 (M18 +0.03 in 3 of 3); (8, 4), (2, 4)
# within 0.02 of (4, 4); (4, 2) 7.48-7.49 / 7.60 / 7.78. M48 / 60 / 72 / 84 / 96 plain 7.93-7.96 / 8.63 / 8.53-8.55 /
# 8.88-8.89 / 8.93; (4, 8) 7.81-7.82 / 8.43-8.44 / 8.34-8.35 / 8.68-8.69 / 8.73-8.75; (4, 4) 7.84-7.85 / 8.47 /
# 8.38-8.40 / 8.73-8.74 / 8.76-8.79; (8, 4) 7.85-7.87 / 8.46 / 8.36-8.39 / 8.71 / 8.73-8.76; (2, 16) narrowed the
# r_s writes to ds_write_b64.
_HC_BOUNDARY_GL_KSPLIT_SWZ = ((42, (4, 4)), (240, (4, 8)))


def _gl_ksplit_swz(m: int):
    for max_m, v in _HC_BOUNDARY_GL_KSPLIT_SWZ:
        if m <= max_m:
            return v
    return (1, 1)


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
    pm_line: bool = False,
    ysq_tiled: bool = False,
):
    """The boundary's first launch: writes residual_out / y when given
    and returns the [slices, M, MIX] mixing partials and [slices, M] row
    sums of squares. prefill forces a regime (tests); None selects by M. pm_line (the caller reads either layout):
    where the K-split, persist or persist2 kernel runs and _HC_BOUNDARY_PM_LINE allows it, part_mix comes back as
    [M, slices, MIX_PAD] (mode 1) or [slices, M, MIX_PAD] (mode 2) full lines with part_sq in column MIX, and part_sq as an empty tensor. ysq_tiled (the caller reads either ysq
    layout, ysq sized cdiv(M, 16) * slices * 16): a third value names the layout the launch actually wrote, 0 slice-major
    [slices, M] (prefill, rows, 16-row Gluon, Triton), 1 row-block tiled [cdiv(M, 16), slices, 16] (K-split, persist,
    persist2)."""

    # the K-split / persist / persist2 writers store ysq tiled: a caller passing ysq must read the reported layout
    assert ysq is None or ysq_tiled

    def _ret(layout):
        return (part_mix, part_sq, layout) if ysq_tiled else (part_mix, part_sq)

    m, _, h = residual.shape
    mix = hc_fn.shape[0]
    dev = residual.device
    has_post = x is not None
    has_combine = pre_prev is not None
    num_slices = h // _HC_BOUNDARY_BLOCK_K
    mix_pad = max(16, triton.next_power_of_2(mix))
    gluon = _HC_BOUNDARY_GLUON and has_post and has_combine and ysq is not None and hc_mult == 4
    ks = _gl_ksplit_nw(m) if gluon and m > 0 and not prefill else 0
    ks_ok = bool(ks and mix_pad == 32 and mix < mix_pad
                 and hc_fn.stride(0) % 16 == 0 and h % 16 == 0 and hc_fn.data_ptr() % 16 == 0)
    route = _gl_route(m) if gluon else None
    ps_ok = bool(not ks_ok and route == "persist" and mix_pad == 32 and mix < mix_pad and _gl_persist_cfg(m) is not None
                 and hc_fn.stride(0) % 16 == 0 and h % 16 == 0 and hc_fn.data_ptr() % 16 == 0)
    np2 = _HC_BOUNDARY_GL_PERSIST2_BLOCKS
    # the persist2 launch's own predicate (its branch below tests this value): only a writer that will run may be
    # handed a line buffer, else e.g. the Triton kernel past 2 * CUs would write [slices, M, MIX] into it unnoticed
    p2_ok = bool(gluon and not ks and route is None and 64 * np2 < m <= _HC_BOUNDARY_GL_PERSIST2_MAX_M and mix_pad == 32
                 and (np2 + triton.cdiv(m - 64 * np2, 16)) * num_slices <= 2 * _num_cus(dev)
                 and hc_fn.stride(0) % 16 == 0 and h % 16 == 0 and hc_fn.data_ptr() % 16 == 0)
    line = (pm_line and _hc_pm_line(m)
            and ((ks_ok and _HC_BOUNDARY_GL_KSPLIT_PACK == 2) or ps_ok or (p2_ok and mix < mix_pad)))
    line = _hc_pm_line(m) if line else 0
    if line:
        # the layout is told by part_sq's rank (an empty tensor): 1 row-major, 2 slice-major
        part_mix = torch.empty((m, num_slices, mix_pad) if line == 1 else (num_slices, m, mix_pad),
                               dtype=torch.float32, device=dev)
        part_sq = torch.empty((0,) * line, dtype=torch.float32, device=dev)
    else:
        # one allocation, the [slices, M] sums right after the [slices, M, MIX] partials (the K2 kernarg window
        # derives part_sq_ptr from part_mix_ptr; mhc_decode checks the adjacency on the host)
        n_mix = num_slices * m * mix
        buf = torch.empty((n_mix + num_slices * m,), dtype=torch.float32, device=dev)
        part_mix = buf[:n_mix].view(num_slices, m, mix)
        part_sq = buf[n_mix:].view(num_slices, m)
    if m == 0:
        return _ret(0)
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
        return _ret(0)
    # Gluon launch 1: the K-split kernel where _HC_BOUNDARY_GL_KSPLIT_CFG routes M, else by _HC_BOUNDARY_GL_ROUTE: the 4-wave 16-row kernel at small M, the 32-row persist / rows kernels
    # (one load phase, hc_fn by DMA) up to M96 and persist (64-row CTAs) to M192, each while its grid fits one dispatch
    # round; past them the Triton kernel. The persist and rows outputs are bitwise the same; a row's part_mix /
    # part_sq / y / ysq bits differ between them and the 16-row kernel and the Triton kernel (each deterministic).
    if ks and mix_pad == 32 and hc_fn.stride(0) % 16 == 0 and h % 16 == 0 and hc_fn.data_ptr() % 16 == 0:
        krows = _gl_ksplit_rows(m, ks)
        _hc_boundary_partial_kernel_gl_ksplit[(num_slices, triton.cdiv(m, krows or 16 * ks))](
            x_ptr=x, res_ptr=residual, M=m, H=h, x_stride_m=x.stride(0), res_stride_m=residual.stride(0),
            post_in_ptr=post_in, comb_in_ptr=comb_in, pre_prev_ptr=pre_prev, w_ptr=hc_fn, w_stride_n=hc_fn.stride(0),
            res_out_ptr=residual_out, y_ptr=y, part_mix_ptr=part_mix, part_sq_ptr=part_mix if line else part_sq,
            ysq_ptr=ysq,
            HC=hc_mult, MIX=mix, MIX_PAD=mix_pad, BLOCK_K=_HC_BOUNDARY_BLOCK_K, NW=ks,
            PACK=_HC_BOUNDARY_GL_KSPLIT_PACK, RO_CACHE=_hc_ro_cache(m), Y_CACHE=_hc_y_cache(m), YSQ_CACHE=_hc_ysq_cache(m), PM_LINE=line, ROWS=krows, num_warps=2 * ks, enable_fp_fusion=_gl_ksplit_fma(m), **_gl_wpe(_HC_BOUNDARY_GL_KSPLIT_WPE, m),
            RSW=_gl_ksplit_swz(m), DMA_TRIM=_gl_dma_trim_ks(m), llvm_fn_attrs=_GL_NO_IMPLICIT_ATTRS,
            CSTAGE=_gl_ksplit_cstage(m),
        )
        return _ret(1)
    if (route == "persist" and mix_pad == 32 and _gl_persist_cfg(m) is not None
            # the 16-byte hc_fn DMA needs offsets the launch proves 16-element aligned
            and hc_fn.stride(0) % 16 == 0 and h % 16 == 0 and hc_fn.data_ptr() % 16 == 0):
        nw, wn, shared = _gl_persist_cfg(m)
        rows = _gl_persist_rows(m) if (nw, wn, shared) == (4, 1, 1) else 0
        _hc_boundary_partial_kernel_gl_persist[(num_slices, triton.cdiv(m, rows or 16 * nw))](
            x_ptr=x, res_ptr=residual, M=m, H=h, x_stride_m=x.stride(0), res_stride_m=residual.stride(0),
            post_in_ptr=post_in, comb_in_ptr=comb_in, pre_prev_ptr=pre_prev, w_ptr=hc_fn, w_stride_n=hc_fn.stride(0),
            res_out_ptr=residual_out, y_ptr=y, part_mix_ptr=part_mix, part_sq_ptr=part_mix if line else part_sq,
            ysq_ptr=ysq,
            HC=hc_mult, MIX=mix, MIX_PAD=mix_pad, BLOCK_K=_HC_BOUNDARY_BLOCK_K, NW=nw, WN=wn,
            SHARED_SPLIT=shared, ORDER=_HC_BOUNDARY_GL_PERSIST_ORDER, RO_CACHE=_hc_ro_cache(m), Y_CACHE=_hc_y_cache(m), YSQ_CACHE=_hc_ysq_cache(m), PM_LINE=line, ROWS=rows, **_gl_wpe(_HC_BOUNDARY_GL_PERSIST_WPE, m), num_warps=nw * wn,
            LOAD_LAYOUT=_gl_persist_ldl(m) if (nw, wn) == (4, 1) and _HC_BOUNDARY_GL_PERSIST_ORDER == 1 else 0,
            APATH=_HC_BOUNDARY_GL_PERSIST_APATH | (8 * _gl_persist_cstage(m)), DMA_TRIM=_gl_dma_trim(m) if (nw, wn) == (4, 1) else 0,
            PM_FULL=_gl_pm_full(m), PM_CACHE=_gl_pm_cache(m),
            TWO_PHASE=_gl_persist_2ph(m, _gl_persist_ldl(m)) if (nw, wn) == (4, 1) else 0,
            KFENCE=_gl_persist_kfence(m),
            enable_fp_fusion=(nw, wn, shared) in _HC_BOUNDARY_GL_PERSIST_FMA, llvm_fn_attrs=_GL_NO_IMPLICIT_ATTRS,
        )
        return _ret(1)
    if p2_ok:
        _hc_boundary_partial_kernel_gl_persist2[(num_slices, np2 + triton.cdiv(m - 64 * np2, 16))](
            x_ptr=x, res_ptr=residual, M=m, H=h, x_stride_m=x.stride(0), res_stride_m=residual.stride(0),
            post_in_ptr=post_in, comb_in_ptr=comb_in, pre_prev_ptr=pre_prev, w_ptr=hc_fn, w_stride_n=hc_fn.stride(0),
            res_out_ptr=residual_out, y_ptr=y, part_mix_ptr=part_mix, part_sq_ptr=part_mix if line else part_sq,
            ysq_ptr=ysq,
            HC=hc_mult, MIX=mix, MIX_PAD=mix_pad, BLOCK_K=_HC_BOUNDARY_BLOCK_K, NP=np2,
            TAIL_FIRST=_HC_BOUNDARY_GL_PERSIST2_TAIL_FIRST, ORDER=_HC_BOUNDARY_GL_PERSIST2_ORDER,
            W_LATE=_HC_BOUNDARY_GL_PERSIST2_W_LATE, RO_CACHE=_hc_ro_cache(m), RO_PCACHE=_hc_ro_pcache(m), Y_CACHE=_hc_y_cache(m), YSQ_CACHE=_hc_ysq_cache(m), Y_PCACHE=_hc_y_pcache(m),
            BUF=_HC_BOUNDARY_GL_PERSIST2_BUF and _gl_buf_ok(m, x, residual, hc_fn, post_in, comb_in, pre_prev),
            PM_LINE=line, num_warps=4, LOAD_LAYOUT=_HC_BOUNDARY_GL_PERSIST2_LDL if _HC_BOUNDARY_GL_PERSIST2_ORDER == 0 else 0,
            APATH=_HC_BOUNDARY_GL_PERSIST2_APATH | (8 * _HC_BOUNDARY_GL_PERSIST2_CSTAGE), PM_FULL=_gl_pm_full(m), PM_CACHE=_gl_pm_cache(m), TSW=_HC_BOUNDARY_GL_PERSIST2_TSW, ASW=_HC_BOUNDARY_GL_PERSIST2_ASW,
            DMA_TRIM=_gl_dma_trim(m),
            enable_fp_fusion=_HC_BOUNDARY_GL_PERSIST2_FMA,
            # TAIL_FIRST reads gl.num_programs(1) (the dispatch packet)
            llvm_fn_attrs="" if _HC_BOUNDARY_GL_PERSIST2_TAIL_FIRST else _GL_NO_IMPLICIT_ATTRS,
        )
        return _ret(1)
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
        return _ret(0)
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
            x, residual, m, h, x.stride(0), residual.stride(0), post_in, comb_in, pre_prev, hc_fn, hc_fn.stride(0),
            residual_out, y, part_mix, part_sq, ysq,
            HC=hc_mult, MIX=mix, MIX_PAD=tile, BLOCK_M=bm, BLOCK_K=_HC_BOUNDARY_BLOCK_K,
            NSPLIT=ns, NCOL0=ncol0, NCOL=ncol, W_LATE=_HC_BOUNDARY_GL_W_LATE,
            BUF=_HC_BOUNDARY_GL_BUF and _gl_buf_ok(m, x, residual, hc_fn, post_in, comb_in, pre_prev),
            num_warps=_HC_BOUNDARY_GL_WARPS,
            enable_fp_fusion=False, TSW=_HC_BOUNDARY_GL_TSW, ASW=_HC_BOUNDARY_GL_ASW, **_gl_wpe(_HC_BOUNDARY_GL_WPE, m),
            **_gl4_store(m, residual_out, y, part_mix, part_sq, ysq),
        )
        return _ret(0)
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
    return _ret(0)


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
