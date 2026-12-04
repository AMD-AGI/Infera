"""Gluon (gfx950) sparse MLA decode over DeepSeek-V4's packed fp8 KV pools, with the
model's inverse RoPE applied to the output in the store epilogue.

Derived from aiter's aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py
(MIT, Copyright (C) 2024-2026, Advanced Micro Devices, Inc.) and remap_xcd of
aiter/ops/triton/_triton_kernels/common/pid_preprocessing.py (MIT), keeping only the
fp8_dsv4_mla walk without split-K. The inverse RoPE evaluates the rotation of sglang's
apply_rotary_emb_flat_kernel (sglang/kernels/ops/attention/dsv4/rope.py, Apache-2.0) on
the bf16-rounded output row, reading sglang's interleaved (cos, sin) table.

A pool row (584 bytes per token): 448 fp8 e4m3 NoPE values and 64 bf16 RoPE values
(576 bytes), the page's rows back to back, then an 8-byte trailer per token after the
page's rows: 7 UE8M0 exponents, one per 64 NoPE values, and a pad byte.

One program = (query, head block). The SWA segment (main) and the top-k segment
(extra) are walked in turn with one online softmax; -1 slots are skipped. A tile's slot
ids are read a tile ahead of its gathers (DSV4_PREFETCH also issues the gathers a tile
ahead); each tile is dequantized into LDS, then QK -> softmax -> PV.
"""

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import PropagateNan
from triton.language.core import _aggregate as aggregate


def _strip_annotate(cls):
    """Drop the compiler-generated __annotate__ (Python 3.14, PEP 649), which Triton's
    aggregate hash walker rejects."""
    for name in ("__annotate__", "__annotate_func__"):
        if name in cls.__dict__:
            try:
                delattr(cls, name)
            except (AttributeError, TypeError):
                pass
    return cls


@triton.jit
def _remap_xcd(pid, GRID_MN, NUM_XCDS: tl.constexpr = 8):
    """Consecutive program ids onto one XCD (aiter's remap_xcd)."""
    pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
    tall_xcds = GRID_MN % NUM_XCDS
    if tall_xcds == 0:
        tall_xcds = tl.cast(NUM_XCDS, tall_xcds.type)
    xcd = pid % NUM_XCDS
    local_pid = pid // NUM_XCDS
    if xcd < tall_xcds:
        pid = xcd * pids_per_xcd + local_pid
    else:
        pid = tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid
    return pid


# Nothing here produces NaN (masked lanes are -inf and the all-masked row is guarded),
# so max propagates instead of paying a canonicalize per operand.
_MAX_PROP_NAN: gl.constexpr = gl.constexpr(PropagateNan.ALL)


@gluon.jit
def _max2(a, b):
    return gl.maximum(a, b, propagate_nan=_MAX_PROP_NAN)


@gluon.jit
def _rmax(x, axis):
    return gl.reduce(x, axis, _max2)


@gluon.constexpr_function
def _row_partials_layout(lin, n_warps):
    """Layout that reads per-warp row partials back from LDS."""
    reg = [[0, 1 << i] for i in range(n_warps.bit_length() - 1)]
    reg += [[b[0], 0] for b in lin.reg_bases if b[0] != 0]
    lane = [[b[0], 0] for b in lin.lane_bases]
    warp = [[b[0], 0] for b in lin.warp_bases]
    return gl.DistributedLinearLayout(
        reg_bases=reg,
        lane_bases=lane,
        warp_bases=warp,
        block_bases=[],
        shape=[lin.shape[0], n_warps],
    )


@gluon.jit
def _row_reduce_lds(cfg, x, red_smem, IS_MAX: gl.constexpr):
    """Row max or sum across the key warps through red_smem: one barrier, and
    gl.reduce's summation order."""
    NW: gl.constexpr = cfg.N_WARPS
    BM: gl.constexpr = cfg.BLOCK_M
    BK: gl.constexpr = cfg.BLOCK_K
    # The 16-key MFMA columns are dealt to the key warps in turn: key = (rep, warp, 16).
    REP: gl.constexpr = BK // (16 * NW)
    gl.static_assert(BK == 16 * NW * REP, "16-key MFMA columns per key warp")
    lin: gl.constexpr = gl.to_linear_layout(cfg.qk_layout, [BM, BK])
    if REP == 1:
        x3 = gl.reshape(gl.convert_layout(x, lin), [BM, NW, BK // NW])
        if IS_MAX:
            part = _rmax(x3, 2)
        else:
            part = gl.sum(x3, axis=2)
    else:
        x4 = gl.reshape(gl.convert_layout(x, lin), [BM, REP, NW, 16])
        if IS_MAX:
            part = _rmax(_rmax(x4, 3), 1)
        else:
            part = gl.sum(gl.sum(x4, axis=3), axis=1)
    red_smem.store(part)
    LD: gl.constexpr = _row_partials_layout(lin, NW)
    allp = red_smem.load(LD)
    if IS_MAX:
        r = _rmax(allp, 1)
    else:
        r = gl.sum(allp, axis=1)
    return gl.convert_layout(r, gl.SliceLayout(1, cfg.qk_layout))


@gluon.jit
def _cache_load(ptr, row, col, USE_BUFFER_LOAD: gl.constexpr):
    """Gather rows[i] + col[j]; row is the per-token offset in ptr's element units, col
    a small compile-time arange. Keeping them apart resolves one pointer per token on
    the 64-bit path (the column offset folds into the load's immediate)."""
    if USE_BUFFER_LOAD:
        return gl.amd.cdna4.buffer_load(
            ptr=ptr,
            offsets=row.to(gl.int32)[:, None] + col.to(gl.int32)[None, :],
            cache="",
        )
    row_ptr = ptr + row.to(gl.int64)
    return gl.load(row_ptr[:, None] + col[None, :], cache_modifier="")


@gluon.jit
def _widen_scales(sc, gather_l: gl.constexpr, NG: gl.constexpr, W_FULL: gl.constexpr):
    """Broadcast [BLOCK_K, NG] group scales to [BLOCK_K, W_FULL] in gather_l (a register
    rename)."""
    wide = gl.expand_dims(sc, 2).broadcast_to([sc.shape[0], NG, W_FULL // NG])
    return gl.convert_layout(wide.reshape([sc.shape[0], W_FULL]), gather_l, assert_trivial=True)


@gluon.jit
def _split_rows(x):
    """Register split along dim 0: [A, B] -> two [A//2, B] in the input's own layout.
    Free only while the row direction is a per-lane register repeat; assert_trivial
    turns anything else into a compile error."""
    layout: gl.constexpr = x.type.layout
    x_r = x.reshape(2, x.shape[0] // 2, x.shape[1]).permute(1, 2, 0)
    x0, x1 = gl.split(x_r)
    x0 = gl.convert_layout(x0, layout, assert_trivial=True)
    x1 = gl.convert_layout(x1, layout, assert_trivial=True)
    return x0, x1


@aggregate
@_strip_annotate
class Cfg:
    """Compile-time geometry and layouts shared by both segments."""

    BLOCK_M: gl.constexpr
    BLOCK_K: gl.constexpr
    KV_DIM: gl.constexpr  # KV buffer width = LDS tile width = V width
    ROPE_DIM: gl.constexpr  # the bf16 tail inside the row
    NUM_WARPS: gl.constexpr
    N_WARPS: gl.constexpr  # warps along the dots' N (keys for QK)
    GATHER_TW1: gl.constexpr  # lanes per gathered row: 16 x 32 B
    GSPT: gl.constexpr  # bytes per lane per gathered row span
    SCL_DWORD: gl.constexpr  # page pitch 4-aligned: exponents readable as dwords
    HEAD_ALIGNED: gl.constexpr
    IDX_BUFFER_LOAD: gl.constexpr
    SLOT_U32: gl.constexpr  # pitches < 16 MB
    qk_layout: gl.constexpr
    pv_layout: gl.constexpr
    q_layout: gl.constexpr
    k_layout: gl.constexpr
    p_layout: gl.constexpr
    v_layout: gl.constexpr
    gather_l: gl.constexpr
    gather_rope_l: gl.constexpr
    slot_l: gl.constexpr
    blocked_q: gl.constexpr
    kv_shared: gl.constexpr
    Q_LDS: gl.constexpr
    q_shared: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        BLOCK_M,
        BLOCK_K,
        KV_DIM,
        ROPE_DIM,
        NUM_WARPS,
        HEAD_ALIGNED,
        IDX_BUFFER_LOAD,
        SLOT_U32,
        SCL_DWORD,
    ):
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.BLOCK_K = gl.constexpr(BLOCK_K)
        self.KV_DIM = gl.constexpr(KV_DIM)
        self.ROPE_DIM = gl.constexpr(ROPE_DIM)
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        GATHER_TW1 = 16
        self.GATHER_TW1 = gl.constexpr(GATHER_TW1)
        GSPT = 16 * (32 // GATHER_TW1)
        self.GSPT = gl.constexpr(GSPT)
        self.SCL_DWORD = gl.constexpr(SCL_DWORD)
        self.HEAD_ALIGNED = gl.constexpr(HEAD_ALIGNED)
        self.IDX_BUFFER_LOAD = gl.constexpr(IDX_BUFFER_LOAD)
        self.SLOT_U32 = gl.constexpr(SLOT_U32)
        # bf16 dots on 16x16x32 (gfx950's full rate)
        MFMA_K = 32
        # Warps tile N; past 16 heads they also tile M, 16 heads per warp.
        M_WARPS = max(1, min(BLOCK_M // 16, NUM_WARPS))
        self.N_WARPS = gl.constexpr(NUM_WARPS // M_WARPS)
        self.qk_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=4,
                instr_shape=[16, 16, MFMA_K],
                transposed=True,
                warps_per_cta=[M_WARPS, NUM_WARPS // M_WARPS],
            )
        )
        self.pv_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=4,
                instr_shape=[16, 16, MFMA_K],
                transposed=True,
                warps_per_cta=[M_WARPS, NUM_WARPS // M_WARPS],
            )
        )
        KW = MFMA_K // 2
        self.q_layout = gl.constexpr(gl.DotOperandLayout(0, self.qk_layout, KW))
        self.k_layout = gl.constexpr(gl.DotOperandLayout(1, self.qk_layout, KW))
        self.p_layout = gl.constexpr(gl.DotOperandLayout(0, self.pv_layout, KW))
        self.v_layout = gl.constexpr(gl.DotOperandLayout(1, self.pv_layout, KW))
        # GSPT bytes per lane: two 128-bit loads on the 16-lane row gather.
        self.gather_l = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, GSPT],
                threads_per_warp=[64 // GATHER_TW1, GATHER_TW1],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )
        # One warp already covers all rope columns; warps on dim 1 would re-gather the
        # same tile NUM_WARPS times.
        self.gather_rope_l = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, 8],
                threads_per_warp=[8, 8],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )
        self.slot_l = gl.constexpr(gl.SliceLayout(1, self.gather_l.value))
        self.blocked_q = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, 8],
                threads_per_warp=[8, 8],
                warps_per_cta=[1, NUM_WARPS],
                order=[1, 0],
            )
        )
        # Pad 8 (16 B, keeps 128-bit accesses aligned) every 128 elements: spreads the
        # 64 B-per-lane row stores and the 16x16x32 K / V reads over the banks.
        self.kv_shared = gl.constexpr(
            gl.PaddedSharedLayout.with_identity_for([[128, 8]], [BLOCK_K, KV_DIM], [1, 0])
        )
        # 64-head programs keep Q in LDS (one copy per program).
        Q_LDS = BLOCK_M >= 64
        self.Q_LDS = gl.constexpr(Q_LDS)
        self.q_shared = gl.constexpr(
            gl.PaddedSharedLayout.with_identity_for([[128, 8]], [BLOCK_M, KV_DIM], [1, 0])
        )


@aggregate
@_strip_annotate
class Fmt:
    """Compile-time description of one segment's pool."""

    BLOCK_SIZE: gl.constexpr  # rows per page, a power of two
    USE_BUFFER_LOAD: gl.constexpr  # the pool spans < 2 GB: 32-bit buffer offsets
    NOPE_CHUNK: gl.constexpr  # rows per dequant piece
    NOPE_DIM: gl.constexpr  # fp8 payload width (448)
    NG: gl.constexpr  # scale groups per row (KV_DIM // 64)
    scl_l: gl.constexpr
    TOK_U8: gl.constexpr  # bytes per token row inside a page (576)
    TOK_U16: gl.constexpr  # the same row in bf16-view units
    ROPE_U16_OFF: gl.constexpr  # bf16-view offset of the rope tail in a row
    SCL_TRAILER_U8: gl.constexpr  # scale bytes per token in the page trailer

    @gluon.constexpr_function
    def __init__(self, cfg, BLOCK_SIZE, USE_BUFFER_LOAD, NOPE_DIM, NOPE_CHUNK):
        self.BLOCK_SIZE = gl.constexpr(BLOCK_SIZE)
        self.USE_BUFFER_LOAD = gl.constexpr(USE_BUFFER_LOAD)
        self.NOPE_CHUNK = gl.constexpr(NOPE_CHUNK)
        self.NOPE_DIM = gl.constexpr(NOPE_DIM)
        KV_DIM = cfg.KV_DIM.value
        ROPE_DIM = cfg.ROPE_DIM.value
        GROUP = 64
        NG = KV_DIM // GROUP
        self.NG = gl.constexpr(NG)
        # 3-D companion of gather_l for the narrow scale gather: dim 1 carries the NG
        # scale groups, dim 2 the columns inside a group, so the [BLOCK_K, NG, GROUP]
        # -> 2-D reshape reproduces gather_l exactly.
        GSPT = cfg.GSPT.value
        TW1 = cfg.GATHER_TW1.value
        assert TW1 % NG == 0 and GSPT * (TW1 // NG) == GROUP, "a group fills whole lanes"
        scl_l3 = gl.BlockedLayout(
            size_per_thread=[1, 1, GSPT],
            threads_per_warp=[64 // TW1, NG, TW1 // NG],
            warps_per_cta=[cfg.NUM_WARPS.value, 1, 1],
            order=[2, 1, 0],
        )
        self.scl_l = gl.constexpr(gl.SliceLayout(2, scl_l3))
        TOK_U8 = NOPE_DIM + 2 * ROPE_DIM  # 448 + 128 = 576
        self.TOK_U8 = gl.constexpr(TOK_U8)
        self.TOK_U16 = gl.constexpr(TOK_U8 // 2)
        self.ROPE_U16_OFF = gl.constexpr(NOPE_DIM // 2)
        self.SCL_TRAILER_U8 = gl.constexpr(8)


@aggregate
@_strip_annotate
class Seg:
    """Runtime context of one segment: the pool as bytes (cache_ptr) and as bf16
    (alt_ptr), its slot list from seg_start, the page pitch in bytes, and the slot the
    -1 sentinels gather (target)."""

    fmt: Fmt
    cache_ptr: gl.tensor
    alt_ptr: gl.tensor
    indices_ptr: gl.tensor
    seg_start: gl.tensor
    cs0: gl.tensor
    target: gl.tensor

    @gluon.constexpr_function
    def __init__(self, fmt, cache_ptr, alt_ptr, indices_ptr, seg_start, cs0, target):
        self.fmt = fmt
        self.cache_ptr = cache_ptr
        self.alt_ptr = alt_ptr
        self.indices_ptr = indices_ptr
        self.seg_start = seg_start
        self.cs0 = cs0
        self.target = target


@gluon.jit
def _deq_store(x_u8, sc, kv_smem, off):
    """Dequant one fp8 slab (rows off..) into kv_smem with the fused fp8 x E8M0 -> bf16
    upcast; sc is the raw exponent byte, already in x_u8's shape and layout."""
    val = gl.amd.cdna4.scaled_upcast(x_u8.to(gl.float8e4nv, bitcast=True), sc, gl.bfloat16)
    kv_smem.slice(off, x_u8.shape[0], dim=0).store(val)


@gluon.jit
def _deq_store_tile(x_u8, sc, kv_smem, fmt):
    """Dequant a gathered fp8 tile into kv_smem in NOPE_CHUNK-row pieces. The splits are
    register renames, and each piece's converts feed its LDS writes and die."""
    NOPE_CHUNK: gl.constexpr = fmt.NOPE_CHUNK
    W: gl.constexpr = x_u8.shape[0]
    if NOPE_CHUNK >= W:
        _deq_store(x_u8, sc, kv_smem, 0)
    else:
        x0, x1 = _split_rows(x_u8)
        s0, s1 = _split_rows(sc)
        W2: gl.constexpr = W // 2
        if NOPE_CHUNK >= W2:
            _deq_store(x0, s0, kv_smem, 0)
            _deq_store(x1, s1, kv_smem, W2)
        else:
            gl.static_assert(NOPE_CHUNK >= W // 4, "at most four dequant pieces")
            x00, x01 = _split_rows(x0)
            s00, s01 = _split_rows(s0)
            x10, x11 = _split_rows(x1)
            s10, s11 = _split_rows(s1)
            W4: gl.constexpr = W // 4
            _deq_store(x00, s00, kv_smem, 0)
            _deq_store(x01, s01, kv_smem, W4)
            _deq_store(x10, s10, kv_smem, 2 * W4)
            _deq_store(x11, s11, kv_smem, 3 * W4)


@gluon.jit
def _read_slots_at(cfg, base, off):
    """Slot ids base[off], base = indices_ptr + the segment's start."""
    if cfg.IDX_BUFFER_LOAD:
        return gl.amd.cdna4.buffer_load(ptr=base, offsets=off, cache="")
    return gl.load(base + off, cache_modifier="")


@gluon.jit
def _first_valid_slot(cfg, seg, target, k, hi):
    """While target < 0, read the slot ids from k on a tile at a time: the largest id
    of the first tile holding a valid one, or -1."""
    SEARCH_L: gl.constexpr = gl.BlockedLayout([1], [64], [cfg.NUM_WARPS], [0])
    rng_s = gl.arange(0, cfg.BLOCK_K, layout=SEARCH_L)
    while (target < 0) & (k < hi):
        first = _read_slots_at(cfg, seg.indices_ptr + seg.seg_start, gl.minimum(k + rng_s, hi - 1))
        target = gl.max(first, axis=0)
        k += cfg.BLOCK_K
    return target


@gluon.jit
def _with_target(seg, target):
    """seg with the slot its -1 sentinels gather."""
    return Seg(seg.fmt, seg.cache_ptr, seg.alt_ptr, seg.indices_ptr, seg.seg_start, seg.cs0, target)


@gluon.jit
def _qk_scores(cfg, q_dot, kv_smem):
    """QK scores for one tile."""
    S = gl.zeros([cfg.BLOCK_M, cfg.BLOCK_K], gl.float32, layout=cfg.qk_layout)
    if cfg.Q_LDS:
        # 128-dim chunks of Q and the matching K slice.
        QC: gl.constexpr = min(128, cfg.KV_DIM)
        gl.static_assert(cfg.KV_DIM % QC == 0, "Q_LDS chunks must tile KV_DIM")
        for c in gl.static_range(cfg.KV_DIM // QC):
            q_c = q_dot.slice(c * QC, QC, dim=1).load(cfg.q_layout)
            k_c = kv_smem.slice(c * QC, QC, dim=1).permute([1, 0]).load(cfg.k_layout)
            S = gl.amd.cdna4.mfma(q_c, k_c, S)
    else:
        k = kv_smem.permute([1, 0]).load(cfg.k_layout)  # [KV_DIM, BLOCK_K]
        S = gl.amd.cdna4.mfma(q_dot, k, S)
    return S


@gluon.jit
def _qkpv_lds(cfg, valid, q_dot, m_i, l_i, acc, head_mask, qk_scale, kv_smem, red_smem):
    """QK -> softmax -> PV over a tile resident in LDS; the row max / sum exchanges go
    through red_smem."""
    neg_inf = float("-inf")
    S = _qk_scores(cfg, q_dot, kv_smem)
    # the tile's range test and the -1 sentinels fold into the score mask
    col_mask = gl.convert_layout(valid, gl.SliceLayout(0, cfg.qk_layout))[None, :]
    if not cfg.HEAD_ALIGNED:
        col_mask = gl.convert_layout(head_mask, gl.SliceLayout(1, cfg.qk_layout))[:, None] & col_mask
    S = gl.where(col_mask, S, neg_inf)
    # Online softmax in the base-2 exponent domain; m_i carries qk_scale
    # (= scale * log2e). max commutes with a positive scale, so scale the row max
    # instead of every element of S; S * qk_scale - m_new lowers to one FMA.
    m_block = _row_reduce_lds(cfg, S, red_smem.slice(0, cfg.BLOCK_M), True) * qk_scale
    m_new = _max2(m_i, m_block)
    m_new = gl.where(m_new > neg_inf, m_new, 0.0)
    p = gl.exp2(S * qk_scale - m_new[:, None])
    alpha = gl.exp2(m_i - m_new)
    l_new = l_i * alpha + _row_reduce_lds(cfg, p, red_smem.slice(cfg.BLOCK_M, cfg.BLOCK_M), False)
    v = kv_smem.load(cfg.v_layout)
    p_dot = gl.convert_layout(p.to(gl.bfloat16), cfg.p_layout)
    alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, cfg.pv_layout))
    acc = acc * alpha_pv[:, None]
    acc = gl.amd.cdna4.mfma(p_dot, v, acc)
    return m_new, l_new, acc


@gluon.jit
def _dsv4_slot_ids(cfg, base, k_start, seg_hi, k_rng_slot, k_rng_rope, k_rng_col):
    """Slot ids of one tile in every layout it uses, in one round trip. Clamped into
    range; the score mask drops the duplicates."""
    last = seg_hi - 1
    s_g = _read_slots_at(cfg, base, gl.minimum(k_start + k_rng_slot, last))
    s_r = _read_slots_at(cfg, base, gl.minimum(k_start + k_rng_rope, last))
    s_c = _read_slots_at(cfg, base, gl.minimum(k_start + k_rng_col, last))
    return s_g, s_r, s_c


@gluon.jit
def _split_slot_pow2(cfg, slot, SHIFT: gl.constexpr):
    """(page, row) of non-negative slot ids, by shifts."""
    if cfg.SLOT_U32:
        slot = slot.to(gl.uint32)
    blk = slot >> SHIFT
    return blk.to(gl.int32), (slot - (blk << SHIFT)).to(gl.int32)


@gluon.jit
def _dsv4_gather(cfg, seg, k_start, seg_hi, offs_full, offs_rope, k_rng_slot, k_rng_rope, k_rng_col, slots):
    """Issue one tile's gathers from slot ids read a tile earlier. Returns
    (x, sc, k_rope, valid), valid in the score-column layout."""
    SHIFT: gl.constexpr = seg.fmt.BLOCK_SIZE.bit_length() - 1
    gl.static_assert(seg.fmt.BLOCK_SIZE == 1 << SHIFT, "pages must be a power of two")
    fmt = seg.fmt
    cache_ptr = seg.cache_ptr
    cs0 = seg.cs0
    s_g, s_r, s_c = slots
    if not fmt.USE_BUFFER_LOAD:
        cs0 = cs0.to(gl.int64)  # >2 GB pool: 64-bit gather offsets
    # sentinels gather the target, the score mask drops them
    v_g = (k_start + k_rng_slot < seg_hi) & (s_g >= 0)
    s_g = gl.where(v_g, s_g, seg.target)
    v_r = (k_start + k_rng_rope < seg_hi) & (s_r >= 0)
    s_r = gl.where(v_r, s_r, seg.target)
    valid = (k_start + k_rng_col < seg_hi) & (s_c >= 0)
    # carried as i32: a loop-carried i1 vector is repacked every iteration
    valid = valid.to(gl.int32)
    bg, pg = _split_slot_pow2(cfg, s_g, SHIFT)
    bgr, pgr = _split_slot_pow2(cfg, s_r, SHIFT)
    nope_row = bg * cs0 + pg * fmt.TOK_U8
    scl_row = bg * cs0 + (fmt.TOK_U8 << SHIFT) + pg * fmt.SCL_TRAILER_U8
    # Scales first (vmcnt counts in order). On the 64-bit path they come as the dwords
    # holding each exponent byte (_dsv4_scales extracts it; carried i8 would be repacked).
    if fmt.USE_BUFFER_LOAD:
        sc = _cache_load(cache_ptr, scl_row, offs_full // 64, True)
    else:
        cols = gl.arange(0, fmt.NG, layout=gl.SliceLayout(0, fmt.scl_l))
        rows = gl.convert_layout(scl_row, gl.SliceLayout(1, fmt.scl_l))
        p32 = cache_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
        sc = gl.load(p32 + ((rows[:, None] + (cols & -4)[None, :]) >> 2), cache_modifier="")
    x_u8 = _cache_load(cache_ptr, nope_row, offs_full, fmt.USE_BUFFER_LOAD)
    k_rope = _cache_load(
        seg.alt_ptr,
        bgr * (cs0 // 2) + pgr * fmt.TOK_U16 + fmt.ROPE_U16_OFF,
        offs_rope,
        fmt.USE_BUFFER_LOAD,
    )
    return x_u8, sc, k_rope, valid


@gluon.jit
def _dsv4_scales(cfg, seg, sc):
    """A gathered tile's exponents as u8 in gather_l: the 64-bit path's [BLOCK_K, NG]
    dwords are unpacked and widened; the buffer-load gather is already wide."""
    fmt = seg.fmt
    if not fmt.USE_BUFFER_LOAD:
        cols = gl.arange(0, fmt.NG, layout=gl.SliceLayout(0, fmt.scl_l))
        sc = ((sc >> ((cols & 3) * 8)[None, :]) & 0xFF).to(gl.uint8)
        sc = _widen_scales(sc, cfg.gather_l, fmt.NG, cfg.KV_DIM)
    return sc


@gluon.jit
def _stage(cfg, seg, x_u8, sc, k_rope, kv_smem):
    """Write one gathered tile into LDS. The KV buffer is the full KV_DIM-wide dequant:
    the gather reads KV_DIM bytes, the last 64 being bf16 rope read as garbage fp8 and
    overwritten by the slice-store, so the gather stays pow-2 wide."""
    _deq_store_tile(x_u8, sc, kv_smem, seg.fmt)
    kv_smem.slice(seg.fmt.NOPE_DIM, cfg.ROPE_DIM, dim=1).store(k_rope)


@gluon.jit
def _dsv4_segment(
    cfg,
    seg,
    q_dot,
    hi,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    kv_smem,
    red_smem,
    PREFETCH: gl.constexpr,
):
    """Walk keys [0, hi) of one segment. A tile's slot ids are read a tile ahead of its
    gathers; PREFETCH also issues the gathers a tile ahead, after staging the current
    tile, so the in-flight tile needs no back-edge copy."""
    BK: gl.constexpr = cfg.BLOCK_K
    offs_full = gl.arange(0, cfg.KV_DIM, layout=gl.SliceLayout(0, cfg.gather_l))
    offs_rope = gl.arange(0, cfg.ROPE_DIM, layout=gl.SliceLayout(0, cfg.gather_rope_l))
    k_rng_slot = gl.arange(0, BK, layout=cfg.slot_l)
    k_rng_rope = gl.arange(0, BK, layout=gl.SliceLayout(1, cfg.gather_rope_l))
    k_rng_col = gl.arange(0, BK, layout=gl.SliceLayout(0, cfg.qk_layout))
    lo = 0
    n = (hi + BK - 1) // BK
    if n > 0:
        base = seg.indices_ptr + seg.seg_start
        ids = _dsv4_slot_ids(cfg, base, lo, hi, k_rng_slot, k_rng_rope, k_rng_col)
        if PREFETCH:
            ids1 = _dsv4_slot_ids(cfg, base, lo + BK, hi, k_rng_slot, k_rng_rope, k_rng_col)
        # Sentinels gather the first tile's largest slot id; only an all-sentinel first
        # tile searches further.
        target = _first_valid_slot(cfg, seg, gl.max(ids[0], axis=0), lo + BK, hi)
        n = gl.where(target < 0, 0, n)
        seg = _with_target(seg, target)
        if n > 0:
            if PREFETCH:
                tile = _dsv4_gather(
                    cfg, seg, lo, hi, offs_full, offs_rope, k_rng_slot, k_rng_rope, k_rng_col, ids
                )
                ids = ids1
            for t in range(n):
                k_t = lo + t * BK
                if not PREFETCH:
                    tile = _dsv4_gather(
                        cfg, seg, k_t, hi, offs_full, offs_rope, k_rng_slot, k_rng_rope, k_rng_col, ids
                    )
                _stage(cfg, seg, tile[0], _dsv4_scales(cfg, seg, tile[1]), tile[2], kv_smem)
                valid = tile[3] != 0
                # In flight during this tile's dots; past the range the ids clamp to the
                # last one.
                if PREFETCH:
                    tile = _dsv4_gather(
                        cfg,
                        seg,
                        k_t + BK,
                        hi,
                        offs_full,
                        offs_rope,
                        k_rng_slot,
                        k_rng_rope,
                        k_rng_col,
                        ids,
                    )
                    ids = _dsv4_slot_ids(cfg, base, k_t + 2 * BK, hi, k_rng_slot, k_rng_rope, k_rng_col)
                else:
                    ids = _dsv4_slot_ids(cfg, base, k_t + BK, hi, k_rng_slot, k_rng_rope, k_rng_col)
                m_i, l_i, acc = _qkpv_lds(
                    cfg, valid, q_dot, m_i, l_i, acc, head_mask, qk_scale, kv_smem, red_smem
                )
    return m_i, l_i, acc


@gluon.jit
def _inv_rope(x, cs_row, ROPE_DIM: gl.constexpr):
    """Inverse GPT-J RoPE on the trailing ROPE_DIM lanes of x [M, D] f32, with the row's
    (cos, sin) pairs interleaved at cs_row: even' = fma(even, cos, odd * sin),
    odd' = fma(odd, cos, -(even * sin)), as sglang's flat-row kernel evaluates it; the
    NoPE lanes pass through."""
    M: gl.constexpr = x.shape[0]
    D: gl.constexpr = x.shape[1]
    even, odd = gl.split(gl.reshape(x, [M, D // 2, 2]))
    k = gl.arange(0, D // 2, layout=gl.SliceLayout(0, even.type.layout))
    k = k - (D - ROPE_DIM) // 2
    is_rope = k >= 0
    kk = gl.where(is_rope, k, 0)
    # buffer_load folds the mask into the offset; a masked gl.load branches on exec.
    cos = gl.amd.cdna4.buffer_load(ptr=cs_row, offsets=2 * kk, mask=is_rope, other=1.0)
    sin = gl.amd.cdna4.buffer_load(ptr=cs_row, offsets=2 * kk + 1, mask=is_rope, other=0.0)
    cos, sin = cos[None, :], sin[None, :]
    e_sin = even * sin
    o_sin = odd * sin
    new_e = gl.fma(even, cos, o_sin)
    new_o = gl.fma(odd, cos, -e_sin)
    rmask = is_rope[None, :]
    new_e = gl.where(rmask, new_e, even)
    new_o = gl.where(rmask, new_o, odd)
    return gl.reshape(gl.join(new_e, new_o), [M, D])


@gluon.jit
def sparse_mla_inv_rope_kernel(
    q_ptr,  # [C, H, S] bf16
    main_cache_ptr,  # SWA pool, u8 view [pages, page rows, 584] (page pitch main_cs0)
    main_cache_bf16_ptr,  # bf16 view of it
    main_indices_ptr,  # [C, main_width] int32 slot ids, -1: none
    extra_cache_ptr,  # top-k pool; aliases main when HAS_EXTRA=False
    extra_cache_bf16_ptr,
    extra_indices_ptr,  # [C, extra_width] int32
    attn_sink_ptr,  # [H] f32
    out_ptr,  # [C, H, S] bf16
    pos_ptr,  # [C] int32 / int64
    cos_sin_ptr,  # [P, ROPE_DIM] f32: (cos, sin) per pair
    scale: gl.constexpr,
    q_stride0: gl.constexpr,
    q_stride1: gl.constexpr,
    out_stride0: gl.constexpr,
    out_stride1: gl.constexpr,
    cs_stride: gl.constexpr,
    main_cs0,
    extra_cs0,
    main_width,
    extra_width,
    num_heads: gl.constexpr,
    HAS_EXTRA: gl.constexpr,
    MAIN_BLOCK_SIZE: gl.constexpr,
    EXTRA_BLOCK_SIZE: gl.constexpr,
    CS0_ALIGN: gl.constexpr,
    NOPE_DIM: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    HEAD_ALIGNED: gl.constexpr,
    NOPE_CHUNK: gl.constexpr,
    MAIN_USE_BUFFER_LOAD: gl.constexpr,
    EXTRA_USE_BUFFER_LOAD: gl.constexpr,
    IDX_BUFFER_LOAD: gl.constexpr,
    SLOT_U32: gl.constexpr,
    XCD_REMAP: gl.constexpr,
    DSV4_PREFETCH: gl.constexpr,
    V_SCALE: gl.constexpr = 1.0,
):
    """One program = (query, head block): the main (SWA) segment, then the extra (top-k)
    one, the sink folded into the normalisation, the output rounded to bf16, its
    trailing ROPE_DIM lanes inverse-rotated, stored."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    gl.static_assert(CS0_ALIGN >= 4, "page pitches are 4-byte aligned")
    if SLOT_U32:
        # No-op given the pitch guarantee; lets block * cs0 use a 24-bit multiply.
        main_cs0 = main_cs0 & 0xFFFFFF
        extra_cs0 = extra_cs0 & 0xFFFFFF
    # Row bases are block*cs0 + pos*TOK with runtime block/pos, so divisibility
    # analysis sees 1-byte alignment unless the driver vouches for cs0.
    main_cs0 = gl.multiple_of(main_cs0, CS0_ALIGN)
    extra_cs0 = gl.multiple_of(extra_cs0, CS0_ALIGN)
    if XCD_REMAP > 0:
        # the head blocks of a row (which read the same KV rows) on one XCD
        nq = gl.num_programs(0)
        nh = gl.num_programs(1)
        w = _remap_xcd(gl.program_id(0) + nq * gl.program_id(1), nq * nh, XCD_REMAP)
        query_idx = w // nh
        pid_h = w % nh
    else:
        query_idx = gl.program_id(0)
        pid_h = gl.program_id(1)

    cfg = Cfg(BLOCK_M, BLOCK_K, HEAD_SIZE, ROPE_DIM, NUM_WARPS, HEAD_ALIGNED, IDX_BUFFER_LOAD, SLOT_U32, True)
    main_fmt = Fmt(cfg, MAIN_BLOCK_SIZE, MAIN_USE_BUFFER_LOAD, NOPE_DIM, NOPE_CHUNK)
    extra_fmt = Fmt(cfg, EXTRA_BLOCK_SIZE, EXTRA_USE_BUFFER_LOAD, NOPE_DIM, NOPE_CHUNK)

    h_off = pid_h * BLOCK_M
    main_start = query_idx * main_width
    if HAS_EXTRA:
        extra_start = query_idx * extra_width
    else:
        extra_start = 0

    # exp2 softmax
    RCP_LN2: gl.constexpr = 1.4426950408889634
    qk_scale = scale * RCP_LN2

    offs_m_q = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.blocked_q))
    offs_d_q = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.blocked_q))
    h_q = h_off + offs_m_q
    h_mask_q = h_q < num_heads
    q_off = (query_idx * q_stride0 + h_q[:, None] * q_stride1 + offs_d_q[None, :]).to(gl.int32)
    # Q is read once per query
    q = gl.amd.cdna4.buffer_load(ptr=q_ptr, offsets=q_off, mask=h_mask_q[:, None], other=0.0, cache=".cg")
    if cfg.Q_LDS:
        q_dot = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_M, HEAD_SIZE], cfg.q_shared)
        q_dot.store(q.to(gl.bfloat16))
    else:
        q_dot = gl.convert_layout(q, cfg.q_layout)

    offs_m_pv = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
    h_pv = h_off + offs_m_pv
    head_mask_pv = h_pv < num_heads
    # The store's table row, by the query's position: issued now, its latency hides
    # under the tile loop.
    cs_row = cos_sin_ptr + gl.load(pos_ptr + query_idx).to(gl.int64) * cs_stride

    # online-softmax state
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, cfg.qk_layout))
    l_i = gl.zeros([BLOCK_M], gl.float32, layout=gl.SliceLayout(1, cfg.qk_layout))
    acc = gl.zeros([BLOCK_M, HEAD_SIZE], gl.float32, layout=cfg.pv_layout)

    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK_K, HEAD_SIZE], cfg.kv_shared)
    # the row max / sum exchange
    red_smem = gl.allocate_shared_memory(
        gl.float32,
        [2 * BLOCK_M, cfg.N_WARPS],
        gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0]),
    )

    main_seg = Seg(
        main_fmt,
        main_cache_ptr,
        main_cache_bf16_ptr,
        main_indices_ptr,
        main_start,
        main_cs0,
        main_start,
    )
    m_i, l_i, acc = _dsv4_segment(
        cfg,
        main_seg,
        q_dot,
        main_width,
        m_i,
        l_i,
        acc,
        head_mask_pv,
        qk_scale,
        kv_smem,
        red_smem,
        DSV4_PREFETCH,
    )
    if HAS_EXTRA:
        extra_seg = Seg(
            extra_fmt,
            extra_cache_ptr,
            extra_cache_bf16_ptr,
            extra_indices_ptr,
            extra_start,
            extra_cs0,
            extra_start,
        )
        m_i, l_i, acc = _dsv4_segment(
            cfg,
            extra_seg,
            q_dot,
            extra_width,
            m_i,
            l_i,
            acc,
            head_mask_pv,
            qk_scale,
            kv_smem,
            red_smem,
            DSV4_PREFETCH,
        )

    m_pv = gl.convert_layout(m_i, gl.SliceLayout(1, cfg.pv_layout))
    l_pv = gl.convert_layout(l_i, gl.SliceLayout(1, cfg.pv_layout))
    # m_pv is in the base-2 exponent domain; lift the sink into it.
    sink = (
        gl.amd.cdna4.buffer_load(ptr=attn_sink_ptr, offsets=h_pv, mask=head_mask_pv, other=float("-inf")).to(
            gl.float32
        )
        * RCP_LN2
    )
    m_final = _max2(m_pv, sink)
    alpha = gl.exp2(m_pv - m_final)
    l_final = l_pv * alpha + gl.exp2(sink - m_final)
    acc = acc * alpha[:, None]
    one_over_l = 1.0 / l_final
    out = acc * one_over_l[:, None]
    if V_SCALE != 1.0:
        # a per-tensor KV scale: on the scores through scale, on the values here
        out = out * V_SCALE
    # Inverse RoPE on the MFMA accumulator layout (transposed 16x16 MFMA: each lane holds
    # 4 consecutive output columns, so every (even, odd) pair is in one thread's
    # registers), on the output rounded to bf16 as the unfused path stores it.
    xr = _inv_rope(out.to(out_ptr.dtype.element_ty).to(gl.float32), cs_row, ROPE_DIM)
    xr = gl.convert_layout(xr, cfg.pv_layout)
    offs_d_o = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.pv_layout))
    o_off = (query_idx * out_stride0 + h_pv[:, None] * out_stride1 + offs_d_o[None, :]).to(gl.int32)
    gl.amd.cdna4.buffer_store(
        xr.to(out_ptr.dtype.element_ty),
        ptr=out_ptr,
        offsets=o_off,
        mask=head_mask_pv[:, None],
    )
