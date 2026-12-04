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
[80 slices, M, 24] partials (or 32-float lines carrying the slice sums of squares, see _k2_sinkhorn_row) and the
slice sums of bf16(y)^2, [80, M] or row-block tiled [cdiv(M, 16), 80, 16] by route) and _k2_kernel (one program per row for the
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
# norm tiles take the low program ids (sinkhorn rows after them) for M in (16, 192]: 0.03-0.08 us faster at M 18..84
# and 108..132 (driver, graph replay, MI355X, parent 8ddff47); re-timed after the line partials / K-split changes: at
# M 96 0.03 us (pooled 10 runs, 9 faster) and at M 144..192 0.03-0.10 us faster in 4 of 4 interleaved runs, at M 240
# rows first stays faster (0.19 us), at M 6 / 12 neutral
_NORM_FIRST_LO = 16
_NORM_FIRST_HI = 192
_NORM_FIRST_SKIP = ()
# extra M taking norm-first outside (LO, HI]
_NORM_FIRST_ADD = ()
# XCD-affine norm tile order per M bucket ((hi, value), ...): tile programs congruent to x mod 8 take the hidden slices
# congruent to x mod 8 instead of XCD_REMAP's contiguous runs. Meant to read y from the L2 of launch 1's writer XCD (its
# grid dim 0 is the 80 slices on every route), but the premise did not hold: a control shifted by 4 XCDs (XCD_OFF 4)
# timed the same as the aligned order at every M, and both lost 0.05-0.2 us at M 18..240 (lost XCD_REMAP strip
# locality). At M 6 the order is 0.05 us faster in 8 of 8 runs (aligned or shifted alike; M 12 lost 0.06 us)
_K2_XCD_AFFINE = ((6, 1),)
_K2_XCD_OFF = 0
# M taking the row-class XCD grouping (ROW_XCD): the sinkhorn rows' programs congruent mod 8 (one XCD) take a contiguous
# run of rows instead of every 8th row. Bitwise (a bijection of the rows). Faster in 5 of 5 interleaved runs at M 108
# (0.15 us), 192 (0.11 us), 120 / 144 / 156 / 180 / 240 (0.03-0.04 us); neutral at M 6..42 / 132 / 168, lost 0.03-0.19
# us at M 18 / 48..96 (the [slices, M, 32] line partials), with norm tiles first switched off it lost 0.13-0.23 us at
# M 30..108 (driver, graph replay, MI355X)
_K2_ROW_XCD = (108, 120, 144, 156, 180, 192, 240)


def _k2_norm_first(M):
    return (_NORM_FIRST_LO < M <= _NORM_FIRST_HI and M not in _NORM_FIRST_SKIP) or M in _NORM_FIRST_ADD


def _k2_xcd_affine(M):
    for hi, v in _K2_XCD_AFFINE:
        if M <= hi:
            return v
    return 0
# ysq strip without the M % 16 alignment proof from this M (see _k2_flags)
_YSQ_SCALAR_MIN = 192
# with the row-block tiled ysq (launch 1's K-split / persist / persist2 routes, M 13..240) the strip load hides the
# alignment proof except at these M: the scalar strip beat the tiled dwordx4 strip by 0.15-0.33 us at M 108..192 and
# 0.05-0.17 us at M 60..96 / 240, tied at M 18 / 24 (driver, graph replay, MI355X, 4 interleaved runs per arm); tiled
# scalar vs the slice-major [80, M] strip: 0.03-0.28 us faster at M 18..24 / 42 / 60..96 / 120..240 in every run,
# +0.01-0.02 us at M 30 / 48, mean 9.73 -> 9.67 us
_YSQ_TILED_VECTOR = ()
# cache string of the norm / x_fp8 stores per M bucket (hi, string); "" = unhinted. ".wt" (buffer_store sc0 sc1, no
# wait) beat ".cs" (sc0 nt) by 0.06-0.39 us at M 48..240 and unhinted by 0.01-0.11 us at M 6..42, ".cs" beat unhinted
# by 0.02-0.24 us at M 48..240 (driver, graph replay, MI355X, 3 interleaved runs per arm, every run). The ue8m0 scale
# bytes stay unhinted (sub-line byte stores rely on L2 merging)
_K2_OUT_CACHE = ((240, ".wt"),)


def _k2_out_cache(M):
    for hi, c in _K2_OUT_CACHE:
        if M <= hi:
            return c
    return ""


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

# the 4-lane sums of the one-wave [REP, 4, 4] sinkhorn tile (lane = rep*16 + 4j + k) as two DPP steps each
_SK_ROW = ("quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]")   # over k (lane bits 0-1): xor 2, then xor 1
_SK_COL = ("row_ror:8", "row_ror:4")                         # over j (lane bits 2-3): ror 8, then ror 4


def _sk_chain_asm(iters):
    """The sinkhorn after the first row normalization as one asm block: a column half-step, then (iters - 1) x
    (row, column). Half-step: t = x + x[p0]; c * v_rcp((t + 1e-6) + t[p1]). The eps add sits in the DPP read-after-
    VALU gap (2 wait states: it + s_nop 0), off the dependent chain; s_nop 1 before the first DPP read of the fresh
    product, s_nop 0 between v_rcp and its use (KB triton/gluon/wave_ops.md 9.2; LLVM pads neither inside inline
    asm and adds an s_nop 0 between consecutive asm blocks, hence a single block). Operands: $4 the input, $0 / $2
    ping-pong (ending in $0), $1 the sum, $3 the sum + eps."""
    halves = [_SK_COL] + [h for _ in range(iters - 1) for h in (_SK_ROW, _SK_COL)]
    n = len(halves)
    lines, cur = [], "$4"
    for i, (p0, p1) in enumerate(halves):
        dst = ("$0", "$2")[(n - 1 - i) % 2]
        lines += ["s_nop 1", f"v_add_f32_dpp $1, {cur}, {cur} {p0} row_mask:0xf bank_mask:0xf",
                  "v_add_f32_e32 $3, 0x358637bd, $1", "s_nop 0",
                  f"v_add_f32_dpp $1, $1, $3 {p1} row_mask:0xf bank_mask:0xf",
                  "v_rcp_f32_e32 $1, $1", "s_nop 0", f"v_mul_f32_e32 {dst}, {cur}, $1"]
        cur = dst
    return "\n".join(lines)


_SK_ITERS = tl.constexpr(20)
_SK_CHAIN = tl.constexpr(_sk_chain_asm(_SK_ITERS.value))   # 0x358637bd = fp32(1e-6), the hc eps


@triton.jit
def _sk_chain(c):
    out, _t, _p, _e = tl.inline_asm_elementwise(_SK_CHAIN, "=&v,=&v,=&v,=&v,v", [c],
                                                dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
                                                is_pure=True, pack=1)
    return out


@triton.jit
def _k2_sinkhorn_row(
    row, part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, m, inv_k, rms_eps,
    MIX: tl.constexpr, HC: tl.constexpr, NUM_SLICES: tl.constexpr, SLICES_A: tl.constexpr,
    SLICES_B: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr, REP: tl.constexpr, PM_LINE: tl.constexpr = 0,
):
    """_hb._hc_mix_reduce_sinkhorn_row with every partial load issued before the first reduce: the partials are
    fresh from launch 1 (another XCD's L2), so each load phase is a full round trip. Same tensors; the slice sums
    run in a different fixed order (SLICES_A / SLICES_B are unused here). PM_LINE 1 / 2: the partials are [M, slices, 32]
    / [slices, M, 32] lines with the slice sum of squares in column MIX, so a row reads 80 whole lines."""
    j = tl.arange(0, HC)
    jj = j[:, None]
    kk = j[None, :]
    c16 = tl.arange(0, HC * HC)
    # NUM_SLICES // SG slices per lane summed in ascending order, then one cross-lane fold over the SG slice groups:
    # no masks, no padded slice block, a fixed summation order (DPP ops before the sinkhorn 63 -> 12 at M 12, the
    # [SG, 16] comb tile loads as dwordx4). SG 16 vs the 64 + 16 slice-block reduce: 0.11-0.27 us faster at M 6..108,
    # 0.04-0.13 us at 120..180, neutral at 192 / 240; SG 8 matched it at M <= 84 but lost up to 0.18 us at M 120..240
    # (driver, graph replay, MI355X, 2 interleaved runs per arm)
    SG: tl.constexpr = 16
    SPL: tl.constexpr = NUM_SLICES // SG
    tl.static_assert(NUM_SLICES % SG == 0)
    sg = tl.arange(0, SG)
    acc_pre = tl.zeros([SG, HC], tl.float32)
    acc_post = tl.zeros([SG, HC], tl.float32)
    acc_sq = tl.zeros([SG], tl.float32)
    # RA (PM_LINE 0 / 2): the comb partials load straight into the sinkhorn's [REP, HC, HC] tile (lane = rep * 16 +
    # 4j + k): lane rep owns the slice groups g * REP + rep (g = 0..3), each summed over its SPL slices in ascending
    # order, then (g0 + g2) + (g1 + g3) and the rep fold on lane bits 4-5 -- the [SG, 16] tile's lane-butterfly pairing
    # (sg ^ 8, ^ 4, ^ 2, ^ 1), so comb stays bitwise -- with no reshape / broadcast round trip through LDS before the
    # softmax (2 ds_write_b128 + 2 ds_read_b32 and 8 permlane + 24 DPP -> 4 permlane + 8 DPP). The tile loads as
    # [HC (j), REP, HC (k)]: with k the only contiguous axis the coalescer orders the rest by axis index (lane = k + 4j +
    # 16 rep) and the permute to [REP, HC, HC] relabels it with no data movement; `z` (a runtime 0 of unknown
    # divisibility) drops the alignment proof so the loads stay one element per lane instead of dwordx4 + a conversion.
    # RA vs the [SG, 16] tile: 0.06-0.16 us faster at M 6..48 / 84, -0.02..+0.02 at 60 / 72 / 96 / 120..144, +0.05 at
    # M 108; at PM_LINE 1 (M 120..240) +0.01-0.04 us, so that class keeps the [SG, 16] tile (driver, graph replay,
    # MI355X, 4 interleaved runs per arm)
    RA: tl.constexpr = PM_LINE != 1
    if RA:
        tl.static_assert(SG == 4 * REP)
        rep3 = tl.arange(0, REP)[None, :, None]
        z = (inv_k < 0.0).to(tl.int32)
        c3 = j[:, None, None] * HC + j[None, None, :] + rep3 * 0 + z
        acc_c0 = tl.zeros([HC, REP, HC], tl.float32)
        acc_c1 = tl.zeros([HC, REP, HC], tl.float32)
        acc_c2 = tl.zeros([HC, REP, HC], tl.float32)
        acc_c3 = tl.zeros([HC, REP, HC], tl.float32)
    else:
        acc_comb = tl.zeros([SG, HC * HC], tl.float32)
    for i in tl.static_range(SPL):
        s = sg * SPL + i
        if PM_LINE == 1:
            off = (row * NUM_SLICES + s) * 32
        elif PM_LINE == 2:
            off = (s * m + row) * 32
        else:
            off = (s * m + row) * MIX
        acc_pre += tl.load(part_mix_ptr + off[:, None] + j[None, :])
        acc_post += tl.load(part_mix_ptr + off[:, None] + HC + j[None, :])
        if RA:
            for g in tl.static_range(4):
                s3 = (g * REP + rep3) * SPL + i
                if PM_LINE == 2:
                    off3 = (s3 * m + row) * 32
                else:
                    off3 = (s3 * m + row) * MIX
                v = tl.load(part_mix_ptr + off3 + 2 * HC + c3)
                if g == 0:
                    acc_c0 += v
                elif g == 1:
                    acc_c1 += v
                elif g == 2:
                    acc_c2 += v
                else:
                    acc_c3 += v
        else:
            acc_comb += tl.load(part_mix_ptr + off[:, None] + 2 * HC + c16[None, :])
        if PM_LINE:
            acc_sq += tl.load(part_mix_ptr + off + MIX)
        else:
            acc_sq += tl.load(part_sq_ptr + s * m + row)
    # the scale / base loads after the partial loads (issued ahead of them: 0.05-0.15 us slower at every M)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    b_pre = tl.load(base_ptr + j)
    b_post = tl.load(base_ptr + HC + j)
    if RA:
        b_comb = tl.permute(tl.load(base_ptr + 2 * HC + c3), (1, 0, 2))
    else:
        b_comb = tl.load(base_ptr + 2 * HC + c16)

    a_pre = tl.sum(acc_pre, axis=0)
    a_post = tl.sum(acc_post, axis=0)
    zero3 = tl.zeros([REP, HC, HC], dtype=tl.float32)
    if RA:
        a_comb = tl.sum(tl.permute((acc_c0 + acc_c2) + (acc_c1 + acc_c3), (1, 0, 2)), axis=0)[None, :, :] + zero3
    else:
        a_comb = tl.sum(acc_comb, axis=0)
    sq = tl.sum(acc_sq, axis=0)
    rsqrt = tl.math.rsqrt(sq * inv_k + rms_eps)

    pre = tl.sigmoid(a_pre * rsqrt * s0 + b_pre) + EPS
    tl.store(pre_ptr + row * HC + j, pre)
    post = 2.0 * tl.sigmoid(a_post * rsqrt * s1 + b_post)
    tl.store(post_ptr + row * HC + j, post)

    if RA:
        comb = a_comb * rsqrt * s2 + b_comb
    else:
        comb = tl.reshape(a_comb * rsqrt * s2 + b_comb, (HC, HC))[None, :, :] + zero3
    comb = tl.exp(comb - tl.max(comb, axis=2)[:, :, None])
    comb = comb * _hb._hc_rcp(tl.sum(comb, axis=2))[:, :, None] + EPS
    tl.static_assert(EPS == 1e-6)
    tl.static_assert(ITERS == _SK_ITERS)
    comb = _sk_chain(comb)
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
    BM: tl.constexpr, BH: tl.constexpr, XCD_REMAP: tl.constexpr, NORM_FIRST: tl.constexpr,
    YSQ_M1, YSQ_SCALAR: tl.constexpr, OUT_CACHE: tl.constexpr = "", PM_LINE: tl.constexpr = 0,
    YSQ_TILED: tl.constexpr = 0, XCD_AFFINE: tl.constexpr = 0, XCD_OFF: tl.constexpr = 0, ROW_XCD: tl.constexpr = 0,
):
    """ysq: slice-major [NUM_SLICES, M] (YSQ_TILED 0) or row-block tiled [grid_m, NUM_SLICES, BM] (1), as launch 1
    reports it. Programs [0, M): the coefficient reduce + sinkhorn of one row; then one program per [BM, BH] norm tile
    (hidden slice fastest): rstd from the [NUM_SLICES, BM] slice sums of squares in a fixed order, the bf16 norm
    and its per-32 MXFP8 codes + ue8m0 exponents. NORM_FIRST swaps the order: the norm tiles take programs
    [0, NT) and the sinkhorn rows follow."""
    pid = tl.program_id(0)
    nh = H // BH
    if NORM_FIRST:
        is_row = pid >= grid_m * nh
        row = pid - grid_m * nh
        t = pid
    else:
        is_row = pid < M
        row = pid
        t = pid - M
    if is_row:
        if ROW_XCD:
            # rows congruent mod 8 share an XCD (the row class starts at a multiple of 8): give XCD x a contiguous run
            # of q + (x < r) rows (a bijection on [0, M)), so neighbouring rows' partial lines come from one L2
            xr = row % 8
            row = xr * (M // 8) + tl.minimum(xr, M % 8) + row // 8
        _k2_sinkhorn_row(
            row, part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, M, inv_k, rms_eps,
            MIX=MIX, HC=HC, NUM_SLICES=NUM_SLICES, SLICES_A=SLICES_A, SLICES_B=SLICES_B, ITERS=ITERS, EPS=EPS,
            REP=REP, PM_LINE=PM_LINE,
        )
    else:
        if XCD_AFFINE:
            # program pid runs on XCD (pid + c) % 8 and launch 1 wrote slice s on XCD (s + c) % 8: give it the slices
            # congruent to pid % 8 (XCD_OFF shifts that, a control). (pid % 8, t // 8) is a bijection of the NT tiles
            # (NT = grid_m * nh a multiple of 8, pid - t a constant); BH 128 takes slices s0 and s0 + 8
            NJ: tl.constexpr = NUM_SLICES // 8 // (BH // 64)
            xg = (pid + XCD_OFF) % 8
            idx = t // 8
            pid_m = idx // NJ
            s0 = xg + (BH // 64) * 8 * (idx % NJ)
            cb = tl.arange(0, BH)
            cols = (s0 + 8 * (cb // 64)) * 64 + cb % 64
            gi = tl.arange(0, BH // 32)
            gsl = (s0 + 8 * (gi // 2)) * 2 + gi % 2
        else:
            if XCD_REMAP:
                # bijective remap: XCD x (programs congruent mod 8) owns a contiguous run of NT / 8 tiles, so each
                # row block's ysq strip is shared by <= 2 XCDs instead of 8 (NT = grid_m * nh is a multiple of 8)
                nt8 = (grid_m * nh) // 8
                t = (t % 8) * nt8 + t // 8
            pid_h = t % nh
            pid_m = t // nh
            cols = pid_h * BH + tl.arange(0, BH)
            gsl = pid_h * (BH // 32) + tl.arange(0, BH // 32)
        rows = pid_m * BM + tl.arange(0, BM)
        rmask = rows < M
        r64 = rows.to(tl.int64)
        m2 = rmask[:, None]
        off = r64[:, None] * H + cols[None, :]
        # y and w do not depend on rstd: issue them ahead of the ysq strip so their round trip overlaps it
        y = tl.load(y_ptr + off, mask=m2, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols).to(tl.float32)
        sl = tl.arange(0, SLICES_PAD)
        # YSQ_SCALAR: the strip's row stride and row bound as YSQ_M1 - 1 (== M, YSQ_M1 = M + 1 at runtime), so the
        # strip offsets carry no alignment proof
        if YSQ_TILED:
            # row-block tiled [grid_m, NUM_SLICES, BM]: the tile's strip is one contiguous 128 B-aligned block; no row
            # mask (pad rows hold garbage that only reaches the masked-off rows' rstd). YSQ_SCALAR: the slice stride
            # as YSQ_M1 - 1 (YSQ_M1 = BM + 1 at runtime), no alignment proof
            if YSQ_SCALAR:
                yst = YSQ_M1 - 1
            else:
                yst = BM
            sq = tl.load(ysq_ptr + pid_m * (NUM_SLICES * BM) + sl[:, None] * yst + tl.arange(0, BM)[None, :],
                         mask=(sl < NUM_SLICES)[:, None], other=0.0)
        else:
            if YSQ_SCALAR:
                ym = YSQ_M1 - 1
            else:
                ym = M
            sq = tl.load(ysq_ptr + sl[:, None] * ym + rows[None, :],
                         mask=(sl < NUM_SLICES)[:, None] & (rows < ym)[None, :], other=0.0)
        var = tl.sum(sq, axis=0) * inv_h
        rstd = 1.0 / tl.sqrt_rn(var + eps)
        nb = (y * rstd[:, None] * w[None, :]).to(out_norm_ptr.dtype.element_ty)
        if OUT_CACHE == "":
            tl.store(out_norm_ptr + off, nb, mask=m2)
        else:
            tl.store(out_norm_ptr + off, nb, mask=m2, cache_modifier=OUT_CACHE)
        q8, e8 = _fp8_grid_quant_mul(tl.reshape(nb.to(tl.float32), (BM * BH // 32, 32)))
        if OUT_CACHE == "":
            tl.store(out_fq_ptr + off, tl.reshape(q8, (BM, BH)), mask=m2)
        else:
            tl.store(out_fq_ptr + off, tl.reshape(q8, (BM, BH)), mask=m2, cache_modifier=OUT_CACHE)
        g = tl.reshape(e8.to(tl.uint8), (BM, BH // 32))
        goff = r64[:, None] * (H // 32) + gsl[None, :]
        tl.store(out_scale_ptr + goff, g, mask=m2)


def _k2_flags(M, ysq_layout=0):
    """Strip-load layout of the norm tiles. With no alignment proof on M the [slices, BM] ysq strip compiles to
    scalar loads with the lanes along the slices; at M % 16 == 0 the launch marks M divisible by 16 and the strip
    becomes 4-row dwordx4 vectors. Hiding the proof (stride and bound as YSQ_M1 - 1, YSQ_M1 = M + 1) won at M 192 / 240
    (0.09 / 0.15 us), lost 0.03 us at M 96, neutral at 48 / 144; the reverse (M4 * 4 at M % 4 == 0) lost 0.1-0.3 us at
    M 72..132 (driver, graph replay, MI355X, 5 interleaved runs per arm). ysq_layout 1 (row-block tiled, reported by
    launch 1): the strip is one contiguous [slices, 16] block; see _YSQ_TILED_VECTOR."""
    if ysq_layout == 1:
        return dict(YSQ_M1=_NORM_BM + 1, YSQ_SCALAR=M not in _YSQ_TILED_VECTOR, YSQ_TILED=1)
    return dict(YSQ_M1=M + 1, YSQ_SCALAR=M >= _YSQ_SCALAR_MIN and M % 16 == 0)


def entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight):
    M, HC, H = residual.shape
    dev = residual.device
    mix = hc_fn.shape[0]
    res_out = torch.empty_like(residual)
    y = torch.empty((M, H), dtype=residual.dtype, device=dev)
    grid_m = triton.cdiv(M, _NORM_BM)
    # flat: launch 1 writes either the slice-major [80, M] prefix or the row-block tiled [grid_m, 80, 16] layout and
    # reports which (ysq_layout 0 / 1); pad rows of the tiled layout are never written and only reach masked rows
    ysq = torch.empty((grid_m * _NUM_SLICES * _NORM_BM,), dtype=torch.float32, device=dev)
    part_mix, part_sq, ysq_layout = _hb._hc_boundary_partials(
        x, residual, post.contiguous().float(), comb.contiguous().float(), pre_prev.contiguous(), hc_fn,
        res_out, y, hc_mult=HC, ysq=ysq, pm_line=True, ysq_tiled=True)
    # launch 1 returns either the [slices, M, MIX] partials + [slices, M] sums, or (K-split / persist,
    # _hb._HC_BOUNDARY_PM_LINE) 32-float lines with the sums in column MIX and an empty part_sq whose rank names the
    # layout (1 [M, slices, 32], 2 [slices, M, 32]): decided from the shapes alone (graph-capture safe)
    pm_line = part_sq.dim() if part_mix.dim() == 3 and part_mix.shape[-1] == 32 and part_sq.numel() == 0 else 0
    if pm_line:
        part_sq = part_mix
    pre_o = torch.empty((M, HC), dtype=torch.float32, device=dev)
    post_o = torch.empty((M, HC), dtype=torch.float32, device=dev)
    comb_o = torch.empty((M, HC, HC), dtype=torch.float32, device=dev)
    xq = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev)
    xs = torch.empty((M, H // 32), dtype=torch.uint8, device=dev)
    norm = torch.empty((M, H), dtype=residual.dtype, device=dev)
    # [16, 64] tiles while the rows fit one 16-row block (M <= 16), else [16, 128] tiles: half the [slices, BM]
    # ysq strip per lane of a 32-row tile at the same program count as [32, 64] (driver, graph replay, MI355X:
    # 16x128 beat 32x128 by 0.3-0.6 us at M 60..240, 32x64 / 8x128 / 8x256 / 16x64 / 16x256 / 8x512 by 0-0.7 us;
    # at M 6..16 16x64 beat 16x128 by up to 0.15 us). XCD_REMAP (a bijection, taken whenever the tile count is a
    # multiple of 8): 0.05-0.3 us faster at M 12..240, neutral at M 6; splitting the ysq strip into unmasked 64 + 16
    # slice loads lost 0.1-0.3 us at M 18..180 (driver, graph replay, MI355X)
    bm = _NORM_BM
    bh = _NORM_BH if M <= _NORM_BM else 2 * _NORM_BH
    sa, sb = _hb._hc_slice_blocks(_NUM_SLICES)
    nt = grid_m * (H // bh)
    xa = _k2_xcd_affine(M) if H == _NUM_SLICES * 64 and nt % 8 == 0 and bh in (64, 128) else 0
    nf = _k2_norm_first(M)
    # the row class must start at a multiple of 8 for row % 8 to name its XCD group
    rx = int(M > 8 and (not nf or nt % 8 == 0) and M in _K2_ROW_XCD)
    _k2_kernel[(M + grid_m * (H // bh),)](
        y, norm_weight, ysq, xq, norm, xs,
        part_mix, part_sq, hc_scale.float(), hc_base.float(), pre_o, post_o, comb_o,
        M, H, 1.0 / H, 1e-20, 1.0 / (HC * H), 1e-20, grid_m,
        MIX=mix, HC=HC, NUM_SLICES=_NUM_SLICES, SLICES_PAD=triton.next_power_of_2(_NUM_SLICES),
        SLICES_A=sa, SLICES_B=sb, ITERS=20, EPS=1e-6, REP=_hb._hc_sinkhorn_rep(_K2_WARPS),
        BM=bm, BH=bh, XCD_REMAP=nt % 8 == 0 and not xa, NORM_FIRST=nf,
        **_k2_flags(M, ysq_layout), OUT_CACHE=_k2_out_cache(M), PM_LINE=pm_line, XCD_AFFINE=xa, XCD_OFF=_K2_XCD_OFF if xa else 0,
        ROW_XCD=rx,
        num_warps=_K2_WARPS,
    )
    return res_out, y, pre_o, post_o, comb_o, xq, xs, norm

