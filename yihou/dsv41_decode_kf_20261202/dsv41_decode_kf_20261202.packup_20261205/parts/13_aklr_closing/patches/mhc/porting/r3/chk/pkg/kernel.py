"""DeepSeek-V4's mHC sublayer boundary at decode rows with the RMSNorm that follows it, on gfx950: the pending
hc_post of the sublayer output onto the 4 residual copies, the collapse by the previous pre, the mixing statistics,
then the coefficients' reduce + sinkhorn and the norm of the collapse with its MXFP8 (fp8 e4m3 + ue8m0 per 32
columns) quantization. Two launches. Launch 1 (boundary.py) writes residual_out, y, the mixing partials per 64-column
hidden slice and the slice sums of squares of bf16(y). Launch 2 runs one program per row for the reduce + sinkhorn
(every partial load issued before the first reduce, the sinkhorn after its first row normalisation one inline-asm DPP
chain) and one program per [16, 64] / [16, 128] norm tile whose rstd comes from the slice sums of squares, so y is
read once; the tile order groups each XCD's tiles on a contiguous run. hc_eps 1e-6 and 20 sinkhorn iterations are
compiled in; hidden_size is 80 slices of 64 columns."""

import torch
import triton
import triton.language as tl

from .boundary import _hc_boundary_partials, _hc_rcp, _hc_sinkhorn_rep, _hc_slice_blocks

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
# M keeping the runtime tile count per row block (NH 0): the constexpr NH lost 0.06-0.08 us at M 132 / 168 in 3 of 3
# interleaved runs, -0.09..+0.02 us elsewhere. H itself stays a runtime argument: H constexpr (which also folds the
# row / scale-byte address arithmetic) lost 0.1-0.23 us at M 18..108 (driver, graph replay, MI355X)
_K2_NH_SKIP = (132, 168)
# M whose norm tiles take rstd as v_rsq (tl.math.rsqrt) instead of 1 / sqrt_rn: not bitwise (<= 1 ulp of rstd), same
# SNR. 0.06-0.19 us faster at these M in 4 of 4 interleaved runs; lost 0.035 us at M 48 and 0.21 us at M 240, < 0.02 us
# either way elsewhere (driver, graph replay, MI355X)
_K2_NORM_RSQ = (60, 72, 84, 96, 108, 120, 132, 156, 168, 180, 192)


def _k2_norm_first(M):
    return (_NORM_FIRST_LO < M <= _NORM_FIRST_HI and M not in _NORM_FIRST_SKIP) or M in _NORM_FIRST_ADD


def _k2_xcd_affine(M):
    for hi, v in _K2_XCD_AFFINE:
        if M <= hi:
            return v
    return 0
# M whose K2 runs one role per XCD ((M, s), SEG): program groups congruent mod 8 below s run only sinkhorn rows, the
# others only norm tiles (bitwise, a bijection of both roles; overrides NORM_FIRST / ROW_XCD / XCD_REMAP). s 2..6 lost
# 0.1-1.75 us at M 108..240 (s 2 and 6 worst, rows confined to few XCDs or norm to few), so co-residency of the two
# roles is not the excess K2 pays over its slower role; only M 132 at s 5 won, 0.08 us in 4 of 4 interleaved runs
# (with the role groups shifted by 4 XCDs 0.03 us) (driver, graph replay, MI355X)
_K2_SEG = ((132, 5),)


# LLVM machine-scheduler strategy of K2 per M (llvm_fn_attrs amdgpu-sched-strategy; same instructions reordered, all 8
# outputs bitwise identical, 0 spills, VGPRs 56-81 so occupancy unchanged). Unset vs max-ilp vs iterative-maxocc, 11
# interleaved full-suite runs (us): max-ilp -0.10..-0.16 at M 18..48 in every run, -0.07 at M 240, +0.06..+0.24 at
# M 108..192; iterative-maxocc -0.03..-0.10 at M 144 / 156 / 180 / 192 / 240 in >= 3 of 4 runs, M 120 -0.03 / 0.00
# (left unset), +-0.02 elsewhere. max-memory-clause lost +0.03..+0.26 at M 18..132; iterative-minreg lost 2-3.5 us
# everywhere; iterative-ilp does not compile (LLVM "Virtual register defs don't dominate all uses"). waves_per_eu 1 / 2
# compile to the unset ISA (58 VGPRs sits under every cap), 4 / 8 change the schedule but lost +0.01..+0.07 at M 108..
# 240 and tied elsewhere; amdgpu-ieee false tied everywhere (+-0.03) (driver, graph replay, MI355X)
_K2_SCHED = ((18, "max-ilp"), (24, "max-ilp"), (30, "max-ilp"), (36, "max-ilp"), (42, "max-ilp"), (48, "max-ilp"),
             (144, "iterative-maxocc"), (156, "iterative-maxocc"), (180, "iterative-maxocc"),
             (192, "iterative-maxocc"), (240, "iterative-maxocc"))


# M whose norm tiles (row-block tiled ysq) sum the strip as a [4, BM] accumulator over slices g + 4 i (STRIP_IL): the
# canonical [128, 16] strip already compiles to 21 scalar loads per lane (the slice mask folds the 48 pad slots away at
# compile time) and the same 4-group cross-lane fold, but builds the 20 addresses with ~9 more v_mad_u64_u32; the
# [4, BM] form builds them as an add chain (M 144 ISA: 11 -> 2 v_mad_u64_u32, same loads / ds_* / 56 VGPRs). Not
# bitwise (the canonical in-lane sum is a tree: norm / x_fp8 / x_scale differ at 12 of 21 M), deterministic, same
# SNR. 0.02-0.05 us faster at M 24..48 in 3 of 3 runs (and 3-4 of 4 in a first set, M 18 included), lost 0.02-0.06 us
# at M 60..192 (driver, graph replay, MI355X, 4 + 3 interleaved runs per arm). Contiguous slice groups g * 20 + i (N1)
# compile to the same 20 loads + fold: no structural change, not timed. Loading w as a [BM, BH] broadcast in the y
# tile's layout (removes the w ds_write_b64 + 4 ds_read_b128 conversion, VGPRs 64 -> 53, bitwise) lost 0.04-0.18 us
# at M 60..120 / 168 / 180 in 4 of 4 runs and tied elsewhere: the norm role is not bound on that LDS round trip.
# Remaining norm-role LDS: rstd -> y rows 2 ds_bpermute, the bf16 store's [1,16]x[8,8] -> [1,8]x[4,16] conversion
# 16 ds_bpermute (layout of the fp8 reshape)
_K2_STRIP_IL = (18, 24, 30, 36, 42, 48)


def _k2_strip_il(M):
    return int(M in _K2_STRIP_IL)


def _k2_launch_opts(M):
    for m, v in _K2_SCHED:
        if M == m:
            return dict(llvm_fn_attrs=[["amdgpu-sched-strategy", v]])
    return {}


def _k2_seg(M):
    for m, v in _K2_SEG:
        if M == m:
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
# K2's ue8m0 scale rows are 160 B, so a 16-row block is 20 whole 128 B lines but one tile writes 4 B of each of its
# rows: a scale line is whole and single-writer only if one XCD runs every tile of its row block. XCD_REMAP's runs of
# NT / 8 tiles split a block across two XCDs at each run edge inside a block (M 192: 4 of 12). M taking XCD_RB (program group x
# runs row blocks x, x + 8, ... whole; padded to 8 * nh * cdiv(grid_m, 8) programs, pads idle; bitwise, all 8 outputs
# byte-equal at all 21 M, 2 input sets, under arms 1 / 1 + XCD_OFF 4 / split). Call period, driver graph replay, 4
# interleaved rounds (us): M 192 canonical 9.754-9.782, XCD_RB 9.625-9.667 (-0.115..-0.138, 4 of 4), XCD_OFF 4 the
# same (9.633 / 9.638), split control (XCD x: last half of block x + first half of block x + 1, every block's lines on
# two L2s) 9.928-10.167 (+0.30..+0.51 over XCD_RB). M 96 -0.022..-0.062 (4 of 4, split +0.13), M 156 -0.005..-0.036
# (3 of 4, split +0.17). So split / partly written scale lines cost ~0.03 us per split block, not any dirty line.
# Lost where whole blocks unbalance the XCDs: M 18 / 24 / 30 / 42 / 60 / 108 / 168 / 240 +0.05..+0.10, M 72 / 120
# +0.03..+0.04, +-0.02 at M 6 / 12 / 36 / 48 / 84 / 132 / 144 / 180 (2 full-suite rounds)
_K2_XCD_RB = (96, 156, 192)

# M kept on _k2_kernel's window (part_sq / grid_m / YSQ_M1 preloaded, scale / base s_loaded behind an lgkmcnt(0)); every
# other M runs _k2_kernel_kw (scale / base in the preloaded window, the rows role issues them right after the partials
# with no kernarg wait). kw vs canonical, 7 interleaved full-suite runs per arm (driver, graph replay, MI355X): M 6
# -0.11 us / 12 -0.16 / 96 -0.05 / 72 -0.04 (6-7 of 7 runs), 18 / 30 / 42 / 60 / 84 / 132 / 156 -0.01..-0.03, +-0.01
# elsewhere, lost +0.06 / +0.08 at M 144 / 192 (7 of 7). Load hints on K2's inputs (".cg", sc0 nt; same load and
# waitcnt counts in the ISA): on the partials +0.05..+1.57 us, on y + the ysq strip +0.01..+0.91 us, both +0.03..+1.57,
# at every M (3 interleaved runs, every run): nt on lines launch 1 just wrote loses, do not retry
_K2_KW_SKIP = (144, 192)
# M whose norm tiles issue the w load after the ysq strip (W_LATE; y, strip, then w): bitwise. On kw2, M 36 / 42
# -0.017..-0.023 us in 10 of 10 runs (turns kw2's +0.02..+0.03 loss there into a win), M 30 -0.02 in 9 of 10 (left
# off); with W_LATE at every M: +0.07..+0.20 at M 72 / 108 / 120 / 180 / 192, +0.02 at M 6 / 18 / 24 / 60
# (timed on kw2, which writes pre / post / comb into its own scratch; here the outputs are the caller's, so M 36 / 42
# run kw: W_LATE on kw not timed)
_K2_W_LATE = (36, 42)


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
    row, part_mix_ptr, part_sq_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, m, inv_k: tl.constexpr,
    rms_eps: tl.constexpr, MIX: tl.constexpr, HC: tl.constexpr, NUM_SLICES: tl.constexpr, SLICES_A: tl.constexpr,
    SLICES_B: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr, REP: tl.constexpr, PM_LINE: tl.constexpr = 0,
):
    """sglang's _hc_mix_reduce_sinkhorn_row with every partial load issued before the first reduce (ISA at M 108 and 240:
    20 / 35 partial loads, none issued after the first vmcnt wait, so there is no chunked issue left to burst): the partials are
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
    # divisibility, from the preloaded M) drops the alignment proof so the loads stay one element per lane instead of dwordx4 + a conversion.
    # RA vs the [SG, 16] tile: 0.06-0.16 us faster at M 6..48 / 84, -0.02..+0.02 at 60 / 72 / 96 / 120..144, +0.05 at
    # M 108; at PM_LINE 1 (M 120..240) +0.01-0.04 us, so that class keeps the [SG, 16] tile (driver, graph replay,
    # MI355X, 4 interleaved runs per arm)
    RA: tl.constexpr = PM_LINE != 1
    if RA:
        tl.static_assert(SG == 4 * REP)
        rep3 = tl.arange(0, REP)[None, :, None]
        z = (m < 0).to(tl.int32)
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

    if RA:
        comb = a_comb * rsqrt * s2 + b_comb
    else:
        comb = tl.reshape(a_comb * rsqrt * s2 + b_comb, (HC, HC))[None, :, :] + zero3
    comb = tl.exp(comb - tl.max(comb, axis=2)[:, :, None])
    comb = comb * _hc_rcp(tl.sum(comb, axis=2))[:, :, None] + EPS
    tl.static_assert(EPS == 1e-6)
    tl.static_assert(ITERS == _SK_ITERS)
    comb = _sk_chain(comb)
    # pre / post after the sinkhorn chain: ahead of it their sigmoids, stores and a vmcnt wait sat on the rows role's
    # critical path (0.01-0.07 us at M 6..108, driver, graph replay, MI355X, 3 interleaved runs)
    pre = tl.sigmoid(a_pre * rsqrt * s0 + b_pre) + EPS
    tl.store(pre_ptr + row * HC + j, pre)
    post = 2.0 * tl.sigmoid(a_post * rsqrt * s1 + b_post)
    tl.store(post_ptr + row * HC + j, post)
    rr = tl.arange(0, REP)[:, None, None]
    if RA:
        # rep 0's lanes store the tile (no cross-lane fold after the chain); bitwise the same as the fold (sinkhorn
        # values are > 0). Not on PM_LINE 1: its broadcast tile's rep 0 lanes are not the folded value there
        tl.store(comb_ptr + row * HC * HC + jj[None, :, :] * HC + kk[None, :, :] + rr * 0, comb,
                 mask=(rr == 0) & (jj[None, :, :] >= 0))
    else:
        comb = tl.sum(tl.where(rr == 0, comb, 0.0), axis=0)
        tl.store(comb_ptr + row * HC * HC + jj * HC + kk, comb)


@triton.jit
def _k2_norm_tile(
    pid, t, part_mix_ptr, y_ptr, ysq_ptr, w_ptr, M, H, grid_m, YSQ_M1, nh, out_fq_ptr, out_norm_ptr, out_scale_ptr,
    inv_h: tl.constexpr, eps: tl.constexpr, NUM_SLICES: tl.constexpr, SLICES_PAD: tl.constexpr, BM: tl.constexpr,
    BH: tl.constexpr, XCD_REMAP: tl.constexpr, YSQ_SCALAR: tl.constexpr, OUT_CACHE: tl.constexpr,
    YSQ_TILED: tl.constexpr, XCD_AFFINE: tl.constexpr, XCD_OFF: tl.constexpr, NORM_RSQ: tl.constexpr,
    STRIP_IL: tl.constexpr = 0, W_LATE: tl.constexpr = 0,
):
    """One [BM, BH] norm tile t (the norm role of _k2_kernel)."""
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
    # y and w do not depend on rstd: issue them ahead of the ysq strip so their round trip overlaps it (strip
    # first: -0.02..+0.05 us, no gain, driver, graph replay, MI355X, 3 interleaved runs)
    y = tl.load(y_ptr + off, mask=m2, other=0.0).to(tl.float32)
    if not W_LATE:
        w = tl.load(w_ptr + cols).to(tl.float32)
    sl = tl.arange(0, SLICES_PAD)
    # YSQ_SCALAR: the strip's row stride and row bound as YSQ_M1 - 1 (== M, YSQ_M1 = M + 1 at runtime), so the
    # strip offsets carry no alignment proof
    if STRIP_IL and YSQ_TILED:
        # [4, BM] strip accumulated over slices g + 4 i (i ascending): the register order of the [SLICES_PAD, BM]
        # strip's in-lane reduce, then the same 4-group cross-lane fold
        if YSQ_SCALAR:
            yst = YSQ_M1 - 1
        else:
            yst = BM
        g4 = tl.arange(0, 4)
        sbase = ysq_ptr + pid_m * (NUM_SLICES * BM) + g4[:, None] * yst + tl.arange(0, BM)[None, :]
        sq = tl.zeros([4, BM], tl.float32)
        for i in tl.static_range(NUM_SLICES // 4):
            sq += tl.load(sbase + (4 * i) * yst)
    elif YSQ_TILED:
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
    if W_LATE:
        w = tl.load(w_ptr + cols).to(tl.float32)
    var = tl.sum(sq, axis=0) * inv_h
    if NORM_RSQ:
        rstd = tl.math.rsqrt(var + eps)
    else:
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


@triton.jit
def _k2_kernel(
    part_mix_ptr, y_ptr, ysq_ptr, w_ptr, part_sq_ptr, M, H, grid_m, YSQ_M1,
    scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, out_fq_ptr, out_norm_ptr, out_scale_ptr,
    inv_h: tl.constexpr, eps: tl.constexpr, inv_k: tl.constexpr, rms_eps: tl.constexpr,
    MIX: tl.constexpr, HC: tl.constexpr, NUM_SLICES: tl.constexpr, SLICES_PAD: tl.constexpr,
    SLICES_A: tl.constexpr, SLICES_B: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr, REP: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr, XCD_REMAP: tl.constexpr, NORM_FIRST: tl.constexpr,
    YSQ_SCALAR: tl.constexpr, OUT_CACHE: tl.constexpr = "", PM_LINE: tl.constexpr = 0,
    YSQ_TILED: tl.constexpr = 0, XCD_AFFINE: tl.constexpr = 0, XCD_OFF: tl.constexpr = 0, ROW_XCD: tl.constexpr = 0,
    NH: tl.constexpr = 0, NORM_RSQ: tl.constexpr = 0, SEG: tl.constexpr = 0, SEG_OFF: tl.constexpr = 0,
    STRIP_IL: tl.constexpr = 0, W_LATE: tl.constexpr = 0, XCD_RB: tl.constexpr = 0,
):
    """ysq: slice-major [NUM_SLICES, M] (YSQ_TILED 0) or row-block tiled [grid_m, NUM_SLICES, BM] (1), as launch 1
    reports it. Programs [0, M): the coefficient reduce + sinkhorn of one row; then one program per [BM, BH] norm tile
    (hidden slice fastest): rstd from the [NUM_SLICES, BM] slice sums of squares in a fixed order, the bf16 norm
    and its per-32 MXFP8 codes + ue8m0 exponents. NORM_FIRST swaps the order: the norm tiles take programs
    [0, NT) and the sinkhorn rows follow. Argument order: every pointer and int either role needs before its first
    load sits in the first 0x38 kernarg bytes, the ones the prologue preloads into SGPRs, so neither role waits on an
    s_load (lgkmcnt(0)) before issuing its loads (0.08-0.50 us faster at M 18..240, 6 of 6 interleaved runs); then the
    sinkhorn row's pointers, then the outputs. The float scalars are constexprs (from H at launch, no kernarg load:
    a further 0.03-0.14 us at M 6..48 / 72 / 96..156, 4 of 4 runs; bitwise, the same fp32 values)."""
    pid = tl.program_id(0)
    if NH > 0:
        # tile count per row block as a constant: t % nh, t // nh and grid_m * nh fold to multiplies
        nh: tl.constexpr = NH
    else:
        nh = H // BH
    if SEG > 0:
        # role per XCD: XCDs (pid + SEG_OFF) % 8 < SEG run only sinkhorn rows (a contiguous run each), the others only
        # norm tiles (a contiguous tile run each); a bijection of both roles, padded programs do nothing
        xr = (pid + SEG_OFF) % 8
        q = pid // 8
        is_row = (xr < SEG) & (q < M // SEG + (xr < M % SEG).to(tl.int32))
        row = xr * (M // SEG) + tl.minimum(xr, M % SEG) + q
        ntt = grid_m * nh
        xn = xr - SEG
        t = xn * (ntt // (8 - SEG)) + tl.minimum(xn, ntt % (8 - SEG)) + q
        is_norm = (xr >= SEG) & (q < ntt // (8 - SEG) + (xn < ntt % (8 - SEG)).to(tl.int32))
    elif NORM_FIRST:
        if XCD_RB:
            ntp = 8 * nh * ((grid_m + 7) // 8)
        else:
            ntp = grid_m * nh
        is_row = pid >= ntp
        row = pid - ntp
        t = pid
    else:
        is_row = pid < M
        row = pid
        t = pid - M
    valid = True
    if XCD_RB:
        # whole row blocks per XCD: program group x (pid congruent mod 8) takes row blocks x, x + 8, ... (all nh
        # tiles each), so every 128 B line of the ue8m0 scale rows (a row block is 20 whole lines) has one writer
        # L2; XCD_RB 2 is the split control (each XCD half of two neighbouring blocks). Padded tiles do nothing
        xr = (pid + XCD_OFF) % 8
        q = t // 8
        tl_ = (xr + 8 * (q // nh)) * nh + q % nh
        if XCD_RB == 2:
            tl_ = (tl_ + nh // 2) % (8 * nh * ((grid_m + 7) // 8))
        t = tl_
        valid = t < grid_m * nh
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
        if SEG > 0:
            if is_norm:
                _k2_norm_tile(pid, t, part_mix_ptr, y_ptr, ysq_ptr, w_ptr, M, H, grid_m, YSQ_M1, nh, out_fq_ptr,
                              out_norm_ptr, out_scale_ptr, inv_h, eps, NUM_SLICES, SLICES_PAD, BM, BH, XCD_REMAP,
                              YSQ_SCALAR, OUT_CACHE, YSQ_TILED, XCD_AFFINE, XCD_OFF, NORM_RSQ, STRIP_IL, W_LATE)
        elif XCD_RB:
            if valid:
                _k2_norm_tile(pid, t, part_mix_ptr, y_ptr, ysq_ptr, w_ptr, M, H, grid_m, YSQ_M1, nh, out_fq_ptr,
                              out_norm_ptr, out_scale_ptr, inv_h, eps, NUM_SLICES, SLICES_PAD, BM, BH, 0,
                              YSQ_SCALAR, OUT_CACHE, YSQ_TILED, 0, 0, NORM_RSQ, STRIP_IL, W_LATE)
        else:
            _k2_norm_tile(pid, t, part_mix_ptr, y_ptr, ysq_ptr, w_ptr, M, H, grid_m, YSQ_M1, nh, out_fq_ptr,
                          out_norm_ptr, out_scale_ptr, inv_h, eps, NUM_SLICES, SLICES_PAD, BM, BH, XCD_REMAP,
                          YSQ_SCALAR, OUT_CACHE, YSQ_TILED, XCD_AFFINE, XCD_OFF, NORM_RSQ, STRIP_IL, W_LATE)


@triton.jit
def _k2_kernel_kw(
    part_mix_ptr, y_ptr, ysq_ptr, w_ptr, scale_ptr, base_ptr, M, H,
    pre_ptr, post_ptr, comb_ptr, out_fq_ptr, out_norm_ptr, out_scale_ptr,
    inv_h: tl.constexpr, eps: tl.constexpr, inv_k: tl.constexpr, rms_eps: tl.constexpr,
    MIX: tl.constexpr, HC: tl.constexpr, NUM_SLICES: tl.constexpr, SLICES_PAD: tl.constexpr,
    SLICES_A: tl.constexpr, SLICES_B: tl.constexpr, ITERS: tl.constexpr, EPS: tl.constexpr, REP: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr, XCD_REMAP: tl.constexpr, NORM_FIRST: tl.constexpr,
    YSQ_SCALAR: tl.constexpr, OUT_CACHE: tl.constexpr = "", PM_LINE: tl.constexpr = 0,
    YSQ_TILED: tl.constexpr = 0, XCD_AFFINE: tl.constexpr = 0, XCD_OFF: tl.constexpr = 0, ROW_XCD: tl.constexpr = 0,
    NH: tl.constexpr = 0, NORM_RSQ: tl.constexpr = 0, SEG: tl.constexpr = 0, SEG_OFF: tl.constexpr = 0,
    STRIP_IL: tl.constexpr = 0, W_LATE: tl.constexpr = 0, XCD_RB: tl.constexpr = 0,
):
    """_k2_kernel with scale_ptr / base_ptr in the preloaded kernarg window (part_mix, y, ysq, w, scale, base, M, H:
    14 SGPRs) instead of part_sq_ptr / grid_m / YSQ_M1, which are derived on the SALU: grid_m = cdiv(M, BM), YSQ_M1
    from a runtime zero (no alignment proof, as the host's M + 1 / BM + 1), part_sq_ptr aliased to part_mix_ptr on
    the line partials (PM_LINE != 0, never read) or the [slices, M] sums placed right after the [slices, M, MIX]
    partials in one allocation (PM_LINE 0, checked on the host). Same instructions per role otherwise, bitwise."""
    z = (M < 0).to(tl.int32)
    grid_m = (M + (BM - 1)) // BM
    if YSQ_TILED:
        ysq_m1 = BM + 1 + z
    else:
        ysq_m1 = M + 1 + z
    if PM_LINE:
        part_sq_ptr = part_mix_ptr
    else:
        part_sq_ptr = part_mix_ptr + NUM_SLICES * MIX * M
    _k2_kernel(
        part_mix_ptr, y_ptr, ysq_ptr, w_ptr, part_sq_ptr, M, H, grid_m, ysq_m1,
        scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, out_fq_ptr, out_norm_ptr, out_scale_ptr,
        inv_h, eps, inv_k, rms_eps, MIX, HC, NUM_SLICES, SLICES_PAD, SLICES_A, SLICES_B, ITERS, EPS, REP,
        BM, BH, XCD_REMAP, NORM_FIRST, YSQ_SCALAR, OUT_CACHE, PM_LINE, YSQ_TILED, XCD_AFFINE, XCD_OFF, ROW_XCD,
        NH, NORM_RSQ, SEG, SEG_OFF, STRIP_IL, W_LATE, XCD_RB,
    )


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


def run(
    *,
    x,
    residual,
    post,
    comb,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    rms_eps,
    norm_eps,
    sinkhorn_iters,
    residual_out,
    y,
    pre_out,
    post_out,
    comb_out,
    x_fp8,
    x_scale,
    norm,
):
    M, HC, H = residual.shape
    mix = hc_fn.shape[0]
    grid_m = triton.cdiv(M, _NORM_BM)
    # launch 1 writes either the slice-major [80, M] prefix or the row-block tiled [grid_m, 80, 16] layout and
    # reports which (ysq_layout 0 / 1); pad rows of the tiled layout are never written and only reach masked rows
    ysq = torch.empty((grid_m * _NUM_SLICES * _NORM_BM,), dtype=torch.float32, device=residual.device)
    part_mix, part_sq, ysq_layout = _hc_boundary_partials(
        x, residual, post.contiguous(), comb.contiguous(), pre_prev.contiguous(), hc_fn,
        residual_out, y, hc_mult=HC, ysq=ysq, pm_line=True, ysq_tiled=True)
    # launch 1 returns either the [slices, M, MIX] partials + [slices, M] sums, or 32-float lines with the sums in
    # column MIX and an empty part_sq whose rank names the layout (1 [M, slices, 32], 2 [slices, M, 32]): decided
    # from the shapes alone (graph-capture safe)
    pm_line = part_sq.dim() if part_mix.dim() == 3 and part_mix.shape[-1] == 32 and part_sq.numel() == 0 else 0
    if pm_line:
        part_sq = part_mix
    # [16, 64] tiles while the rows fit one 16-row block (M <= 16), else [16, 128] tiles
    bm = _NORM_BM
    bh = _NORM_BH if M <= _NORM_BM else 2 * _NORM_BH
    sa, sb = _hc_slice_blocks(_NUM_SLICES)
    nt = grid_m * (H // bh)
    xa = _k2_xcd_affine(M) if H == _NUM_SLICES * 64 and nt % 8 == 0 and bh in (64, 128) else 0
    nf = _k2_norm_first(M)
    # the row class must start at a multiple of 8 for row % 8 to name its XCD group
    rx = int(M > 8 and (not nf or nt % 8 == 0) and M in _K2_ROW_XCD)
    seg = _k2_seg(M)
    grid = M + nt
    # norm role in whole row blocks per XCD (_K2_XCD_RB): needs pid % 8 to name the XCD at the first norm program
    rb = int(M in _K2_XCD_RB and (nf or M % 8 == 0) and not seg)
    if rb:
        xa = 0
        grid = M + 8 * (H // bh) * triton.cdiv(grid_m, 8)
    if seg:
        xa, nf, rx = 0, False, 0
        grid = 8 * max(triton.cdiv(M, seg), triton.cdiv(nt, 8 - seg))
    # the PM_LINE 0 sums must sit right after the partials (one allocation in launch 1): checked from metadata only
    psq_ok = (part_mix.dim() == 3 and tuple(part_mix.shape) == (_NUM_SLICES, M, mix) and part_mix.is_contiguous()
              and tuple(part_sq.shape) == (_NUM_SLICES, M) and part_sq.is_contiguous()
              and part_sq.data_ptr() == part_mix.data_ptr() + part_mix.numel() * part_mix.element_size())
    flags = _k2_flags(M, ysq_layout)
    args = dict(part_mix_ptr=part_mix, y_ptr=y, ysq_ptr=ysq, w_ptr=norm_weight, M=M, H=H,
                pre_ptr=pre_out, post_ptr=post_out, comb_ptr=comb_out)
    if M not in _K2_KW_SKIP and (pm_line or psq_ok):
        flags.pop("YSQ_M1")
        kern = _k2_kernel_kw
    else:
        kern = _k2_kernel
        args.update(part_sq_ptr=part_sq, grid_m=grid_m)
    kern[(grid,)](
        **args, out_fq_ptr=x_fp8, out_norm_ptr=norm, out_scale_ptr=x_scale, scale_ptr=hc_scale, base_ptr=hc_base,
        W_LATE=int(M in _K2_W_LATE), inv_h=1.0 / H, eps=norm_eps, inv_k=1.0 / (HC * H), rms_eps=rms_eps,
        MIX=mix, HC=HC, NUM_SLICES=_NUM_SLICES, SLICES_PAD=triton.next_power_of_2(_NUM_SLICES),
        SLICES_A=sa, SLICES_B=sb, ITERS=sinkhorn_iters, EPS=1e-6, REP=_hc_sinkhorn_rep(_K2_WARPS),
        BM=bm, BH=bh, XCD_REMAP=nt % 8 == 0 and not xa and not seg and not rb, NORM_FIRST=nf, XCD_RB=rb,
        **flags, OUT_CACHE=_k2_out_cache(M), PM_LINE=pm_line, XCD_AFFINE=xa,
        XCD_OFF=_K2_XCD_OFF if xa else 0,
        NORM_RSQ=M in _K2_NORM_RSQ, ROW_XCD=rx, NH=H // bh if M not in _K2_NH_SKIP else 0,
        SEG=seg, STRIP_IL=_k2_strip_il(M), num_warps=_K2_WARPS, **_k2_launch_opts(M),
    )
