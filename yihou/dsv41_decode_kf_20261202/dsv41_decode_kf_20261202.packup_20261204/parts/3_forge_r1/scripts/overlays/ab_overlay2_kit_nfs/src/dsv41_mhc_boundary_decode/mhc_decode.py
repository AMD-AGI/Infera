"""mHC sublayer boundary at decode rows (DSv4.1-Flash, gfx950): apply the pending hc_post of the previous sublayer onto
the 4 hidden-state copies, collapse them with pre_prev, take the mixing statistics, then the coefficient reduce +
sinkhorn + the next RMSNorm with MXFP8 quantization.

entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight) -> (residual_out [M,4,5120] bf16,
y [M,5120] bf16, pre [M,4] f32, post [M,4] f32, comb [M,4,4] f32, x_fp8 [M,5120] e4m3, x_scale [M,160] ue8m0 bytes,
norm [M,5120] bf16); x [M,5120] bf16, residual [M,4,5120] bf16, post [M,4] f32, comb [M,4,4] f32, pre_prev [M,4] f32,
hc_fn [24,20480] f32, hc_scale [3], hc_base [24] f32, norm_weight [5120] bf16; hc_mult 4, sinkhorn 20 iters,
rms_eps 1e-20, hc_eps 1e-6, norm eps 1e-20. Two launches: _hc_boundary_partial_kernel (a 4-wave Gluon kernel, one
copy per wave, at M <= 12; to M 192 a Gluon kernel with hc_fn DMA'd to LDS behind the activation loads, so the
hc_post VALU overlaps the DMA (16-, 32-, 64-row CTAs by M); past it 64-row blocks + 16-row tail blocks in one grid to
M 240, the Triton kernel past that; residual_out, y, the
[80 slices, M, 24] partials and the [80, M] slice sums of bf16(y)^2) and _k2_kernel (one program per row for the
reduce + sinkhorn, then norm + MXFP8 tiles whose rstd comes from the slice sums, so y is read once). Editable: this
file and, in this checkout, sglang/kernels/ops/layernorm/mhc_boundary_hip.py and
sglang/kernels/ops/layernorm/rmsnorm_fake_quant_amd_gfx95.py. M = 6..240 decode verify rows. A fused single launch is
welcome.
"""
import importlib
import importlib.abc
import importlib.util
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent


def _install_checkout_modules(names):
    """Resolve the editable kernel modules from this checkout (not the image's site-packages)."""
    hit = [m for m in names if m in sys.modules]
    if hit:
        raise RuntimeError(f"editable modules imported before the entry: {hit}")

    class _CheckoutModules(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name not in names:
                return None
            return importlib.util.spec_from_file_location(name, _ROOT.joinpath(*name.split(".")).with_suffix(".py"))

    sys.meta_path.insert(0, _CheckoutModules())
    for m in names:
        importlib.import_module(m)
        if not pathlib.Path(sys.modules[m].__file__).resolve().is_relative_to(_ROOT):
            raise RuntimeError(f"{m} resolved to {sys.modules[m].__file__}, not the checkout {_ROOT}")


_install_checkout_modules((
    "sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95",
    "sglang.kernels.ops.layernorm.mhc_boundary_hip",
))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from sglang.kernels.ops.layernorm import mhc_boundary_hip as _hb  # noqa: E402

_NUM_SLICES = 80          # H // 64: launch 1's hidden slices, the granularity of ysq
_NORM_BM = 16             # norm tile rows
_NORM_BH = 64             # norm tile columns (two MXFP8 groups)
# one wave per program: the reduce + sinkhorn row is a latency chain (no cross-wave reduce at 1 warp) and the norm
# tiles are small; 1 warp beat 4 and 2 at M 6..240 (graph replay, MI355X)
_K2_WARPS = 1


@triton.jit
def _fp8_grid_quant_mul(xg):
    """fp8_grid_quant (smallest power of two >= amax / 448, ue8m0 exponent) with the divide by the power of two
    as a multiply by its exact reciprocal 2^(127 - e), built from the exponent bits: bitwise the same codes
    (e <= 247 for any finite bf16 amax, so the reciprocal stays a normal fp32)."""
    amax = tl.maximum(tl.max(tl.abs(xg), axis=1), 1e-10)
    raw = amax * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    e = (bits >> 23) & 0xFF
    e = e + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    e = tl.minimum(tl.maximum(e, 1), 254)
    inv = ((254 - tl.minimum(e, 253)) << 23).to(tl.float32, bitcast=True)
    scaled = tl.clamp(xg * inv[:, None], -448.0, 448.0)
    return scaled.to(tl.float8e4nv), e

@triton.jit
def _colsum16(x):
    """Column sum of the one-wave [REP, 4, 4] sinkhorn tile (lane = rep*16 + 4j + k): the sum over lanes
    {i, i+4, i+8, i+12} mod 16 of each 16-lane DPP row as (x + x[ror 8]) + its ror-4 image, two DPP ops where the
    xor-4/xor-8 butterfly takes three. The s_nops cover the VALU-write -> DPP-read hazard LLVM does not pad inside
    inline asm."""
    return tl.inline_asm_elementwise(
        "s_nop 1\n v_mov_b32_dpp $0, $1 row_ror:8 row_mask:0xf bank_mask:0xf\n v_add_f32_e32 $0, $1, $0\n"
        " s_nop 1\n v_add_f32_dpp $0, $0, $0 row_ror:4 row_mask:0xf bank_mask:0xf",
        "=&v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _k2_sinkhorn_row(
    row, part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, m, inv_k, rms_eps,
    MIX: tl.constexpr, HC: tl.constexpr, NUM_SLICES: tl.constexpr, SLICES_A: tl.constexpr,
    SLICES_B: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr, REP: tl.constexpr,
):
    """_hb._hc_mix_reduce_sinkhorn_row with every partial load issued before the first reduce: the partials are
    fresh from launch 1 (another XCD's L2), so each load phase is a full round trip. Same tensors, same sums."""
    j = tl.arange(0, HC)
    jj = j[:, None]
    kk = j[None, :]
    c16 = tl.arange(0, HC * HC)
    sa = tl.arange(0, SLICES_A)
    offa = (sa * m + row) * MIX
    la_pre = tl.load(part_mix_ptr + offa[:, None] + j[None, :])
    la_post = tl.load(part_mix_ptr + offa[:, None] + HC + j[None, :])
    la_comb = tl.load(part_mix_ptr + offa[:, None] + 2 * HC + c16[None, :])
    la_sq = tl.load(part_sq_ptr + sa * m + row)
    if SLICES_B > 0:
        sb = SLICES_A + tl.arange(0, SLICES_B)
        sb_ok = sb < NUM_SLICES
        offb = (sb * m + row) * MIX
        lb_pre = tl.load(part_mix_ptr + offb[:, None] + j[None, :], mask=sb_ok[:, None], other=0.0)
        lb_post = tl.load(part_mix_ptr + offb[:, None] + HC + j[None, :], mask=sb_ok[:, None], other=0.0)
        lb_comb = tl.load(part_mix_ptr + offb[:, None] + 2 * HC + c16[None, :], mask=sb_ok[:, None], other=0.0)
        lb_sq = tl.load(part_sq_ptr + sb * m + row, mask=sb_ok, other=0.0)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    b_pre = tl.load(base_ptr + j)
    b_post = tl.load(base_ptr + HC + j)
    b_comb = tl.load(base_ptr + 2 * HC + c16)

    a_pre = tl.sum(la_pre, axis=0)
    a_post = tl.sum(la_post, axis=0)
    a_comb = tl.sum(la_comb, axis=0)
    sq = tl.sum(la_sq, axis=0)
    if SLICES_B > 0:
        a_pre += tl.sum(lb_pre, axis=0)
        a_post += tl.sum(lb_post, axis=0)
        a_comb += tl.sum(lb_comb, axis=0)
        sq += tl.sum(lb_sq, axis=0)
    rsqrt = tl.math.rsqrt(sq * inv_k + rms_eps)

    pre = tl.sigmoid(a_pre * rsqrt * s0 + b_pre) + EPS
    tl.store(pre_ptr + row * HC + j, pre)
    post = 2.0 * tl.sigmoid(a_post * rsqrt * s1 + b_post)
    tl.store(post_ptr + row * HC + j, post)

    zero3 = tl.zeros([REP, HC, HC], dtype=tl.float32)
    comb = tl.reshape(a_comb * rsqrt * s2 + b_comb, (HC, HC))[None, :, :] + zero3
    comb = tl.exp(comb - tl.max(comb, axis=2)[:, :, None])
    comb = comb * _hb._hc_rcp(tl.sum(comb, axis=2))[:, :, None] + EPS
    comb = comb * _hb._hc_rcp(_colsum16(comb) + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb * _hb._hc_rcp(tl.sum(comb, axis=2) + EPS)[:, :, None]
        comb = comb * _hb._hc_rcp(_colsum16(comb) + EPS)
    rr = tl.arange(0, REP)[:, None, None]
    comb = tl.sum(tl.where(rr == 0, comb, 0.0), axis=0)
    tl.store(comb_ptr + row * HC * HC + jj * HC + kk, comb)


@triton.jit
def _k2_kernel(
    y_ptr, w_ptr, ysq_ptr, out_fq_ptr, out_norm_ptr, out_scale_ptr,
    part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr,
    M, H, inv_h, eps, inv_k, rms_eps, grid_m,
    MIX: tl.constexpr, HC: tl.constexpr, NUM_SLICES: tl.constexpr, SLICES_PAD: tl.constexpr,
    SLICES_A: tl.constexpr, SLICES_B: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr, REP: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr,
):
    """Programs [0, M): the coefficient reduce + sinkhorn of one row; then one program per [BM, BH] norm tile
    (hidden slice fastest): rstd from the [NUM_SLICES, BM] slice sums of squares in a fixed order, the bf16 norm
    and its per-32 MXFP8 codes + ue8m0 exponents."""
    pid = tl.program_id(0)
    if pid < M:
        _k2_sinkhorn_row(
            pid, part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, M, inv_k, rms_eps,
            MIX=MIX, HC=HC, NUM_SLICES=NUM_SLICES, SLICES_A=SLICES_A, SLICES_B=SLICES_B, ITERS=ITERS, EPS=EPS,
            REP=REP,
        )
    else:
        t = pid - M
        nh = H // BH
        pid_h = t % nh
        pid_m = t // nh
        rows = pid_m * BM + tl.arange(0, BM)
        rmask = rows < M
        sl = tl.arange(0, SLICES_PAD)
        sq = tl.load(ysq_ptr + sl[:, None] * M + rows[None, :],
                     mask=(sl < NUM_SLICES)[:, None] & rmask[None, :], other=0.0)
        var = tl.sum(sq, axis=0) * inv_h
        rstd = 1.0 / tl.sqrt_rn(var + eps)
        cols = pid_h * BH + tl.arange(0, BH)
        r64 = rows.to(tl.int64)
        m2 = rmask[:, None]
        off = r64[:, None] * H + cols[None, :]
        y = tl.load(y_ptr + off, mask=m2, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols).to(tl.float32)
        nb = (y * rstd[:, None] * w[None, :]).to(out_norm_ptr.dtype.element_ty)
        tl.store(out_norm_ptr + off, nb, mask=m2)
        q8, e8 = _fp8_grid_quant_mul(tl.reshape(nb.to(tl.float32), (BM * BH // 32, 32)))
        tl.store(out_fq_ptr + off, tl.reshape(q8, (BM, BH)), mask=m2)
        g = tl.reshape(e8.to(tl.uint8), (BM, BH // 32))
        goff = r64[:, None] * (H // 32) + pid_h * (BH // 32) + tl.arange(0, BH // 32)[None, :]
        tl.store(out_scale_ptr + goff, g, mask=m2)


def entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight):
    M, HC, H = residual.shape
    dev = residual.device
    mix = hc_fn.shape[0]
    res_out = torch.empty_like(residual)
    y = torch.empty((M, H), dtype=residual.dtype, device=dev)
    ysq = torch.empty((_NUM_SLICES, M), dtype=torch.float32, device=dev)
    part_mix, part_sq = _hb._hc_boundary_partials(
        x, residual, post.contiguous().float(), comb.contiguous().float(), pre_prev.contiguous(), hc_fn,
        res_out, y, hc_mult=HC, ysq=ysq)
    pre_o = torch.empty((M, HC), dtype=torch.float32, device=dev)
    post_o = torch.empty((M, HC), dtype=torch.float32, device=dev)
    comb_o = torch.empty((M, HC, HC), dtype=torch.float32, device=dev)
    xq = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty((M, H // 32), dtype=torch.uint8, device=dev)
    norm = torch.empty((M, H), dtype=residual.dtype, device=dev)
    # [16, 64] tiles while the rows fit one 16-row block (M <= 16), else [16, 128] tiles: half the [slices, BM]
    # ysq strip per lane of a 32-row tile at the same program count as [32, 64] (driver, graph replay, MI355X:
    # 16x128 beat 32x128 by 0.3-0.6 us at M 60..240, 32x64 / 8x128 / 8x256 / 16x64 / 16x256 / 8x512 by 0-0.7 us;
    # at M 6..16 16x64 beat 16x128 by up to 0.15 us)
    bm = _NORM_BM
    bh = _NORM_BH if M <= _NORM_BM else 2 * _NORM_BH
    grid_m = triton.cdiv(M, bm)
    sa, sb = _hb._hc_slice_blocks(_NUM_SLICES)
    _k2_kernel[(M + grid_m * (H // bh),)](
        y, norm_weight, ysq, xq, norm, xs,
        part_mix, part_sq, hc_scale.float(), hc_base.float(), pre_o, post_o, comb_o,
        M, H, 1.0 / H, 1e-20, 1.0 / (HC * H), 1e-20, grid_m,
        MIX=mix, HC=HC, NUM_SLICES=_NUM_SLICES, SLICES_PAD=triton.next_power_of_2(_NUM_SLICES),
        SLICES_A=sa, SLICES_B=sb, ITERS=20, EPS=1e-6, REP=_hb._hc_sinkhorn_rep(_K2_WARPS),
        BM=bm, BH=bh, num_warps=_K2_WARPS,
    )
    return res_out, y, pre_o, post_o, comb_o, xq, xs, norm

