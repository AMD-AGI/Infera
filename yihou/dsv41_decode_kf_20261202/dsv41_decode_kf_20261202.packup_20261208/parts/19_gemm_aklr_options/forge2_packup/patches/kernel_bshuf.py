"""MXFP8 linear on gfx950 at decode row counts: out = (x * x_scale) @ (w * w_scale).T in bf16, x fp8 e4m3 [M, K] with
a ue8m0 scale per 1 x 32, w fp8 e4m3 [N, K] with a ue8m0 scale per 32 x 32 block ([N / 32, K / 32]); this source
reads w in aiter shuffle_weight(w, (16, 16))'s layout (_B_SHUF = True, the b_shuffled layout variant): per 16 rows x
32 K, a 512-byte block [k-half][row][16 bytes]. Only the weight addressing differs from the row-major source.

Two Gluon kernels, one workgroup per output tile, no K split: every output element is one chain of scaled MFMAs over
K in K order (one 128-K instruction per K step), stored once.
- ring: an NBUF-slot LDS ring of direct-to-LDS async copies, one commit group per 128-K step, NBUF - 2 groups kept in
  flight. Every K step's scales are loaded to registers before the first tile copy, or after the first SC_ORDER copy
  groups; BS_UNIFORM reads the weight scales of a panel as wave-uniform dwords, AS_PAIR loads two K steps of
  activation scales per 8-byte load. B_CG streams the weight tile copies past L2. A8 (BM 16) makes the M-blocks 8
  rows: an 8-row activation copy into the 16-row MFMA tile, rows 8-15 never stored.
- ragged ring: a BM-row main block plus a BM_T-row tail block of rows per BN panel, both MFMA chains fed by one weight
  fragment per step, so a row count between two powers of two is not padded to the larger one; EPI 1 rounds to bf16
  and exchanges the tile through LDS so that every lane stores 16 contiguous bytes. PF reads each step's LDS
  fragments into registers during the previous step; A_REG loads the activation tiles straight into the MFMA
  operand layout and only the weight tile goes through the LDS ring.
Each (N, K, M) the schema lists has its own config below (a DSpark draft row takes the config of the next verify
row); dispatch serves only those Points. AKLR serves only 16-byte-aligned tensors, which the 4-byte (BS_UNIFORM) and
8-byte (AS_PAIR) scale loads rely on.
"""

import functools

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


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
def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, as_l: gl.constexpr, bs_l: gl.constexpr, BM: gl.constexpr,
                 BN: gl.constexpr, BK: gl.constexpr, KG: gl.constexpr, SG: gl.constexpr, STEPS: gl.constexpr,
                 BS_UNIFORM: gl.constexpr, AS_PAIR: gl.constexpr):
    """Activation and weight scales of every K step of the ring kernel (registers); row0 is the block's first
    row."""
    sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    sk = gl.arange(0, SG, gl.SliceLayout(0, as_l))
    sn = (pid_n * BN + gl.arange(0, BN, gl.SliceLayout(1, bs_l))) // 32
    sj = gl.arange(0, SG, gl.SliceLayout(0, bs_l))
    a_soff = sm[:, None] * KG + sk[None, :]
    b_soff = sn[:, None] * KG + sj[None, :]
    sa_t = ()
    sb_t = ()
    if BS_UNIFORM:
        # Weight scales from wave-uniform dwords (needs BK = 128; BN a multiple of 32, or 16).
        gl.static_assert(BK == 128)
        sb_t = _uniform_b_scales(bs_ptr, pid_n, bs_l, BN, KG, STEPS)
    if AS_PAIR:
        gl.static_assert((BK == 128) & (KG % 8 == 0))
        sa_t = _paired_a_scales(as_ptr, a_soff, as_l, BM, KG, STEPS)
    for s in gl.static_range(STEPS):
        if not AS_PAIR:
            sa_t += (gl.load(as_ptr + a_soff + s * SG),)
        if not BS_UNIFORM:
            sb_t += (gl.load(bs_ptr + b_soff + s * SG),)
    return sa_t, sb_t


@gluon.jit
def _ring_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    M,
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
    B_CG: gl.constexpr,
    BS_UNIFORM: gl.constexpr,
    AS_PAIR: gl.constexpr,
    SC_ORDER: gl.constexpr,
    A8: gl.constexpr,
    B_SHUF: gl.constexpr,
):
    # A8 (BM 16): A is copied as an 8-row tile into rows 0-7 of each A slot; rows 8-15 hold stale LDS and feed only
    # output rows >= 8 of the block, which are never stored.
    # SC_ORDER > 0: the scale loads are issued after the SC_ORDER-th prologue copy group instead of before all
    # copies (copies retire in order with them, so their first use also waits for those groups).
    STEPS: gl.constexpr = K // BK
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
    pid_m = pid // GRID_N
    pid_n = pid % GRID_N
    # A8: M-blocks of 8 rows (the 8-row A copy) computed on the 16-row MFMA tile; rows 8-15 are never stored.
    if A8:
        RB: gl.constexpr = 8
    else:
        RB: gl.constexpr = BM
    row0 = pid_m * RB

    # Scales of every K step (registers): ahead of every tile copy, or (SC_ORDER) after the first copy groups.
    if SC_ORDER == 0:
        sa_t, sb_t = _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, as_l, bs_l, BM, BN, BK, KG, SG, STEPS,
                                  BS_UNIFORM, AS_PAIR)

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
    if B_SHUF:
        # aiter shuffle_weight (16, 16): granule (row n, K bytes c..c+15 of this step) at
        # (n // 16) * 16K + (c // 32) * 512 + ((c % 32) // 16) * 256 + (n % 16) * 16; c's low 4 bits stay contiguous
        b_off = ((nrow[:, None] // 16) * (16 * K) + (b_col // 32) * 512 + ((b_col % 32) // 16) * 256
                 + (nrow[:, None] % 16) * 16 + (b_col % 16))
        KB: gl.constexpr = 16 * BK  # bytes per K step: BK // 32 blocks of 512
    else:
        b_off = nrow[:, None] * K + b_col
        KB: gl.constexpr = BK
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
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin).slice(0, AR, dim=0), a_ptr, a_off + s * BK)
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * KB, cache_modifier=CM)
            gl.amd.cdna4.async_copy.commit_group()
            if SC_ORDER > 0:
                if s == SC_ORDER - 1:
                    sa_t, sb_t = _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, as_l, bs_l, BM, BN, BK, KG, SG,
                                              STEPS, BS_UNIFORM, AS_PAIR)

    acc = gl.zeros([BM, BN], gl.float32, mma)
    for s in gl.static_range(STEPS):
        if STEPS - 1 - s < NBUF - 2:
            gl.amd.cdna4.async_copy.wait_group(STEPS - 1 - s)
        else:
            gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
        a = a_bufs[s % NBUF].load(a_dot)
        b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
        if s + NBUF - 1 < STEPS:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                a_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin).slice(0, AR, dim=0), a_ptr,
                a_off + (s + NBUF - 1) * BK)
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                b_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr,
                b_off + (s + NBUF - 1) * KB, cache_modifier=CM)
            gl.amd.cdna4.async_copy.commit_group()
        acc = gl.amd.cdna4.mfma_scaled(a, sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)

    om = row0 + gl.arange(0, BM, gl.SliceLayout(1, mma))
    on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, mma))
    if A8:
        om_live = (om < M) & (om < row0 + RB)
    else:
        om_live = om < M
    gl.store(
        c_ptr + om[:, None] * N + on[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=om_live[:, None] & (on[None, :] < N),
    )


@gluon.jit
def _ragged_ring_kernel(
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
    EPI: gl.constexpr,
    BS_UNIFORM: gl.constexpr,
    AS_PAIR: gl.constexpr,
    PF: gl.constexpr,
    A_REG: gl.constexpr,
    B_SHUF: gl.constexpr,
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
    if B_SHUF:
        # aiter shuffle_weight (16, 16): granule (row n, K bytes c..c+15 of this step) at
        # (n // 16) * 16K + (c // 32) * 512 + ((c % 32) // 16) * 256 + (n % 16) * 16; c's low 4 bits stay contiguous
        b_off = ((nrow[:, None] // 16) * (16 * K) + (b_col // 32) * 512 + ((b_col % 32) // 16) * 256
                 + (nrow[:, None] % 16) * 16 + (b_col % 16))
        KB: gl.constexpr = 16 * BK  # bytes per K step: BK // 32 blocks of 512
    else:
        b_off = nrow[:, None] * K + b_col
        KB: gl.constexpr = BK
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
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * KB, cache_modifier=CM)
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
                    b_off + (s + NBUF - 1) * KB, cache_modifier=CM)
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
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * KB, cache_modifier=CM)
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
                        b_bufs[s % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + (s + NBUF) * KB,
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
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * KB, cache_modifier=CM)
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
                    b_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + (s + NBUF - 1) * KB,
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


# the weight's layout this source reads: aiter shuffle_weight(w, (16, 16)) (the b_shuffled variant)
_B_SHUF = True


def _rows(ms, cfg):
    return {m: cfg for m in ms}


# Ring configs per (N, K) and M (split 1; the kernel search's K-split rows are not here):
# (BM, BN, BK, NBUF, WARPS_M, WARPS_N, MFMA nonK, XOR-swizzled LDS, waves_per_eu, B_CG, BS_UNIFORM, AS_PAIR, SC_ORDER,
#  A8)
_RING = {
    (5120, 2304): {  # down: paired activation scales on most rows, uniform weight scales on the 32-wide panels
        # M <= 60: 16- or 32-row blocks of 32-wide panels (160-640 workgroups) with half to two thirds of the
        # 18 K steps in flight per workgroup. M 12, 24, 192: the scale loads after the first 1, 1, 2 copy groups.
        6: (16, 32, 128, 12, 1, 2, 16, True, 0, 0, 1, 1, 0, 0),
        12: (16, 32, 128, 12, 1, 2, 16, True, 0, 0, 1, 1, 1, 0),
        **_rows((18, 30), (16, 32, 128, 9, 1, 2, 16, True, 0, 0, 1, 1, 0, 0)),
        24: (16, 32, 128, 9, 1, 2, 16, True, 0, 0, 1, 1, 1, 0),
        **_rows((36, 42, 48, 60), (32, 32, 128, 9, 2, 1, 16, True, 0, 0, 1, 1, 0, 0)),
        # M 72-96: 32-row M-blocks of 64-wide panels on two-wave (2 x 1) workgroups (3 x 80 = 240 workgroups).
        **_rows((72, 84, 96), (32, 64, 128, 9, 2, 1, 16, True, 0, 1, 1, 1, 0, 0)),
        **_rows((132, 144, 156), (64, 64, 128, 6, 4, 1, 16, True, 0, 0, 0, 1, 0, 0)),
        **_rows((168, 180), (64, 64, 128, 6, 4, 1, 16, True, 0, 1, 0, 1, 0, 0)),
        192: (64, 64, 128, 6, 4, 1, 16, True, 0, 1, 0, 1, 2, 0),
    },
    (4608, 5120): {  # gate_up: 16- to 64-row M-blocks of 32- or 64-wide panels
        6: (16, 32, 128, 12, 1, 2, 16, True, 0, 1, 1, 1, 0, 0),
        12: (16, 32, 128, 13, 1, 1, 16, True, 0, 1, 1, 1, 0, 0),
        # M 18 and 24: two 16-row M-blocks of 32-wide panels (288 workgroups); the weight copies stay cached.
        18: (16, 32, 128, 9, 1, 2, 16, True, 0, 0, 1, 1, 0, 0),
        24: (16, 32, 128, 12, 1, 2, 16, True, 0, 0, 1, 1, 0, 0),
        # M 30: two 16-row M-blocks of 32-wide panels on one-wave workgroups (288 workgroups, 8 K steps in flight),
        # unswizzled LDS.
        30: (16, 32, 128, 8, 1, 1, 16, False, 0, 0, 1, 1, 0, 0),
        # M 36-60: two 32-row M-blocks of 32-wide panels (288 workgroups, two per CU by LDS); at M 60 one wave
        # covers the 32 rows.
        **_rows((36, 42, 48), (32, 32, 128, 9, 2, 1, 16, True, 0, 0, 1, 1, 0, 0)),
        60: (32, 32, 128, 9, 1, 1, 16, True, 0, 0, 1, 1, 0, 0),
        # M 132-168: three 64-row M-blocks of 64-wide panels.
        **_rows((132, 144, 156, 168), (64, 64, 128, 6, 4, 1, 16, True, 0, 0, 1, 1, 0, 0)),
    },
    (1792, 5120): {  # wqkv_a: M <= 48 16-row blocks of 16-wide panels, 12-16 of the 40 K steps in flight per
        # workgroup; a 16-wide panel reads its 32-row weight-scale row as uniform dwords (shared with the neighbour).
        # M 6 and 12: 8-row M-blocks (A8) on the 16-row MFMA tile; at M 12 two per panel (224 workgroups).
        **_rows((6, 12), (16, 16, 128, 16, 1, 1, 16, True, 0, 1, 1, 1, 0, 1)),
        **_rows((18, 24, 30), (16, 16, 128, 16, 1, 1, 16, True, 0, 1, 1, 1, 0, 0)),
        **_rows((42, 48), (16, 16, 128, 12, 1, 1, 16, True, 0, 0, 1, 1, 0, 0)),
        # M 36 and 60: two 32-row M-blocks of 16-wide panels (224 workgroups).
        36: (32, 16, 128, 12, 2, 1, 16, True, 0, 0, 1, 1, 0, 0),
        60: (32, 16, 128, 12, 2, 1, 16, True, 0, 1, 1, 1, 0, 0),
        # M 72, 108, 132, 144: 32-row M-blocks of 32-wide panels on two-wave workgroups.
        **_rows((72, 108, 132, 144), (32, 32, 128, 9, 2, 1, 16, True, 0, 0, 1, 1, 0, 0)),
        # M 84, 96, 120: 16-row M-blocks of 32-wide panels on one-wave workgroups (336-448 workgroups).
        **_rows((84, 96), (16, 32, 128, 8, 1, 1, 16, True, 0, 0, 1, 1, 0, 0)),
        120: (16, 32, 128, 8, 1, 1, 16, False, 0, 0, 1, 1, 0, 0),
        # M 156-240: one-wave workgroups on 32-row M-blocks of 32-wide panels (280-448 workgroups), a 7- or 6-slot
        # ring (LDS for two or three workgroups per CU).
        **_rows((156, 168, 180), (32, 32, 128, 7, 1, 1, 16, True, 0, 0, 1, 1, 0, 0)),
        **_rows((192, 240), (32, 32, 128, 6, 1, 1, 16, True, 0, 0, 1, 1, 0, 0)),
    },
    (32768, 1280): {  # wq_b: one M-block per 64-wide weight panel (512 workgroups, two per CU by LDS), weight
        # tile copies streamed past L2.
        **_rows((6, 12), (16, 64, 128, 6, 1, 4, 16, True, 0, 1, 1, 1, 0, 0)),
        18: (32, 64, 128, 5, 2, 2, 16, True, 0, 1, 1, 1, 0, 0),
    },
    (5120, 8192): {  # wo_b: three 64-row M-blocks x 80 N-blocks, uniform weight and paired activation scales
        **_rows((132, 144, 156, 168), (64, 64, 128, 6, 4, 1, 16, True, 0, 0, 1, 1, 0, 0)),
        # M 180: the weight copies streamed (.cg).
        180: (64, 64, 128, 6, 4, 1, 16, True, 0, 1, 1, 1, 0, 0),
    },
}

# Ragged ring configs per (N, K) and M: one workgroup per BN-wide N panel covers a BM-row main block plus a
# BM_T-row tail. (BM, BM_T, BN, BK, NBUF, WARPS_M, WARPS_N, B_CG, T_VEC, waves_per_eu, EPI, BS_UNIFORM, AS_PAIR, PF,
# A_REG)
_RAGGED = {
    (32768, 1280): {  # wq_b
        # M 24-60: a 16- or 32-row main block plus a 16- or 32-row tail per 128-wide panel (256 workgroups).
        **_rows((24, 30), (16, 16, 128, 128, 6, 1, 2, 1, 16, 0, 1, 1, 1, 0, 0)),
        **_rows((36, 42, 48), (32, 16, 128, 128, 4, 2, 2, 1, 16, 0, 1, 1, 1, 0, 0)),
        60: (32, 32, 128, 128, 4, 2, 2, 1, 16, 0, 1, 1, 1, 0, 0),
        **_rows((72, 84, 96), (64, 32, 128, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1, 0, 0)),
        **_rows((108, 120), (64, 64, 128, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1, 0, 0)),
        **_rows((132, 144, 156), (128, 32, 128, 128, 3, 4, 1, 1, 16, 0, 1, 1, 1, 0, 0)),
        **_rows((168, 180, 192), (128, 64, 128, 128, 3, 4, 1, 1, 16, 0, 1, 1, 1, 0, 0)),
        240: (128, 128, 128, 128, 3, 4, 1, 1, 16, 0, 1, 1, 1, 0, 0),
    },
    (5120, 2304): {  # down
        # M 108, 120: a 32-row main block plus a 16-row tail per 64-wide panel (3 x 80 = 240 workgroups).
        **_rows((108, 120), (32, 16, 64, 128, 6, 2, 2, 1, 16, 0, 1, 1, 1, 0, 0)),
        # M 240: 64 + 16 rows (3 x 80 = 240 workgroups), LDS fragments read one step ahead (PF).
        240: (64, 16, 64, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1, 1, 0),
    },
    (4608, 5120): {  # gate_up M 240: 64 + 16 rows (3 x 72 = 216 workgroups), PF.
        240: (64, 16, 64, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1, 1, 0),
    },
}

# DSpark draft rows (5 x the decode batch) borrow the config of the next verify row (6 x batch) at most 11 rows up;
# the kernel search did not tune them.
_DRAFT = {
    (32768, 1280): {5: 6, 10: 12, 15: 24, 20: 24, 25: 30, 40: 48, 70: 72, 80: 84, 90: 96, 100: 108, 110: 120,
                    130: 132, 140: 144, 150: 156, 160: 168},
    (4608, 5120): {5: 6, 10: 12, 15: 18, 20: 24, 25: 30, 35: 36, 40: 42, 50: 60, 130: 132, 140: 144, 150: 156,
                   160: 168},
    (5120, 2304): {5: 6, 10: 12, 15: 18, 20: 24, 25: 30, 35: 36, 40: 42, 50: 60, 70: 72, 80: 84, 90: 96, 100: 108,
                   110: 120, 130: 132, 140: 144, 150: 156, 160: 168},
    (5120, 8192): {130: 132, 140: 144, 150: 156},
}


@functools.cache
def _launch_for(m, n, k):
    """The kernel, its grid and its constexpr arguments at (m, n, k), from the tables above."""
    cm = _DRAFT.get((n, k), {}).get(m, m)  # the row count whose config this call takes
    ragged = _RAGGED.get((n, k), {}).get(cm)
    if ragged is not None:
        bm, bm_t, bn, bk, nbuf, wm, wn, cg, t_vec, wpe, epi, bsu, asp, pf, a_reg = ragged
        meta = {"N": n, "K": k, "BM": bm, "BM_T": bm_t, "BN": bn, "BK": bk, "NBUF": nbuf, "WARPS_M": wm,
                "WARPS_N": wn, "B_CG": cg, "T_VEC": t_vec, "EPI": epi, "BS_UNIFORM": bsu, "AS_PAIR": asp,
                "PF": pf, "A_REG": a_reg, "B_SHUF": _B_SHUF, "num_warps": wm * wn, "waves_per_eu": wpe}
        return _ragged_ring_kernel, ((m + bm + bm_t - 1) // (bm + bm_t) * (n // bn),), meta
    bm, bn, bk, nbuf, wm, wn, instr, swz, wpe, cg, bsu, asp, sc_order, a8 = _RING[(n, k)][cm]
    # a scale-load position past the prologue's copy groups is the default one
    sc_order = sc_order if sc_order < min(nbuf, k // bk + 1) else 0
    # A8 needs the 16-row MFMA tile, 128-K steps and 1, 2 or 4 waves
    a8 = a8 if bm == 16 and bk == 128 and wm * wn in (1, 2, 4) else 0
    rb = 8 if a8 else bm
    meta = {"N": n, "K": k, "BM": bm, "BN": bn, "BK": bk, "NBUF": nbuf, "WARPS_M": wm, "WARPS_N": wn,
            "INSTR": instr, "SWZ": swz, "B_CG": cg, "BS_UNIFORM": bsu, "AS_PAIR": asp, "SC_ORDER": sc_order,
            "A8": a8, "B_SHUF": _B_SHUF, "num_warps": wm * wn, "waves_per_eu": wpe}
    return _ring_kernel, ((m + rb - 1) // rb * (n // bn),), meta


def run(*, x, x_scale, w, w_scale, out):
    m, k = x.shape
    n = w.shape[0]
    kernel, grid, meta = _launch_for(m, n, k)
    kernel[grid](x, w, out, x_scale.view(torch.uint8), w_scale.view(torch.uint8), m, **meta)
