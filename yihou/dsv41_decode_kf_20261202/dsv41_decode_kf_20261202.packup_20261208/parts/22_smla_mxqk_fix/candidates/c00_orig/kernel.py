"""DeepSeek-V4 sparse decode attention on gfx950: 64 query heads of 512 values (448 fp8 NoPE + 64 bf16 RoPE in
sglang's V4 KV pool, a ue8m0 exponent per 64 codes in each page's trailer), every token reading a sliding-window
list in the SWA pool and a top-k list in the compressed pool, the head's sink in the softmax denominator, bf16 out.

One gluon kernel (sparse_mla.py: per program a query row, a split of its key tiles and a block of heads) whose
launch is chosen per row count from a plan raced on MI355X at the decode verify rows (6 per request):

  - _SPLIT_PLAN: split-K count, heads per program (None: the occupancy rule), which split gets the ceil-sized tile
    runs, and the fold: the last split program of a row and head block to arrive merges the bf16 partials in split
    order inside the attention launch (no reduce launch); grids resident all at once merge distributed (each split
    its own share, after a bounded wait). xcd: 64-head split programs of neighbouring rows (one request's verify
    tokens, which share most keys) run on one XCD's L2.
  - _ROW_CROSS: the rows' 2 SWA + 8 top-k tiles as one row-major list cut into runs of about L tiles that may span
    two rows; a row cut by a program boundary merges its pieces in the launch.
  - _UNIFORM_ROWS: every row reads the same widths, so the kernel takes them as constants instead of loading row
    pointers.
  - _MX_QK_ROWS: one split of 64-head programs whose Q.K over the 384 leading fp8 NoPE dims runs on scaled e4m3
    MFMAs from the cache's raw bytes and ue8m0 scales (the rest stays on the bf16 dot).

A row count outside the plan takes the kernel's occupancy rule (one split at 180-240 rows, 64 heads a program),
with the kernel's own bf16-partial reduce where it splits. The fold and the row-crossing merge leave their arrival
counters zero; the counter buffer is allocated and zeroed in `run` on every call (one memset), so no
launch depends on another.

With freqs, the inverse RoPE (each head's last 64 values as 32 complex pairs times the conjugate of the token's
(cos, sin)) runs as a second launch on the bf16 output.
"""

import functools
import math

import torch
import triton
import triton.language as tl

from .sparse_mla import _sparse_mla, _sparse_mla_reduce

try:
    from triton.experimental.gluon.language.amd import cdna4 as _cdna4

    _HAS_SCALED_UPCAST = hasattr(_cdna4, "scaled_upcast")
except ImportError:
    _HAS_SCALED_UPCAST = False

# rows -> (kv splits, heads per program or None, long-last, fold, xcd remap)
_SPLIT_PLAN = {
    6: (10, None, False, True, False),
    12: (5, None, False, True, False),
    18: (6, 16, False, True, False),
    24: (5, 16, False, True, False),
    30: (4, 16, False, True, False),
    36: (5, 64, False, True, False),
    42: (5, 64, False, True, True),
    48: (5, 64, False, True, True),
    60: (4, 64, True, True, True),
    72: (3, 64, True, True, True),
    84: (3, 64, True, True, True),
    96: (2, 64, False, True, True),
    108: (2, 64, False, True, True),
    120: (2, 64, False, True, True),
}
# rows -> tiles per program of the row-crossing walk
_ROW_CROSS = {132: 6, 144: 6, 156: 7, 168: 7}
_UNIFORM_ROWS = frozenset((6, 12, 18, 24, 30, 36, 132, 144, 156, 168))
# rows whose one-split 64-head programs contract Q.K over the fp8 NoPE dims on scaled e4m3 MFMAs (the cache's
# K bytes and ue8m0 scales; Q quantized per head once a program), gathering the next tile after the stage
_MX_QK_ROWS = frozenset((180, 192, 240))

_BLOCK_K = 64
_NOPE_DIM, _ROPE_DIM = 448, 64
_MAX_BYTES = 2**31 - 1
_PREFILL_MIN_ROWS = 2048
_MAX_SPLITS = 64
_FOLD_HC = 16
_FOLD_DIST_MAX_PROGRAMS = 256
_FOLD_LDS_BYTES = {16: 72192, 32: 74752, 64: 145408}
_LDS_PER_CU = 163840
_RC_MAXP = 3


@functools.cache
def _device(index):
    """(compute units, XCDs) of the device."""
    props = torch.cuda.get_device_properties(index)
    xcds = 8 if "gfx950" in props.gcnArchName else 1
    return props.multi_processor_count, xcds


@functools.cache
def _triton_ge_38():
    major, minor = (int(p) for p in triton.__version__.split(".")[:2])
    return (major, minor) >= (3, 8)


def _uniform_indptr(rows, width, device):
    """Row pointers of rows that each read `width` entries: row t reads [t * width, (t + 1) * width)."""
    return torch.arange(0, (rows + 1) * width, width, dtype=torch.int32, device=device)


def _addressable_bytes(t):
    span = 1
    for size, stride in zip(t.shape, t.stride()):
        if size > 1:
            span += (size - 1) * stride
    return span * t.element_size()


def _last_round_fills(programs, num_sms):
    left = programs % num_sms
    return left == 0 or 2 * left > num_sms


def _splits_by_occupancy(num_sms, rows, heads_blocks, avg_main, avg_extra):
    """Split-K count: fill the machine, never a split finer than one key tile, at most _MAX_SPLITS."""
    base_wg = max(1, rows * heads_blocks)
    cta_cap = max(1, (2 * num_sms) // base_wg)
    main_tiles = max(1, math.ceil(avg_main / _BLOCK_K)) if avg_main > 0 else 0
    extra_tiles = max(1, math.ceil(avg_extra / _BLOCK_K)) if avg_extra > 0 else 0
    tiles = max(1, main_tiles, extra_tiles)
    if tiles <= 2:
        return 1
    if base_wg >= num_sms:
        return max(1, min(cta_cap, tiles // 4))
    return max(1, min(cta_cap, tiles, _MAX_SPLITS))


def _heads_by_occupancy(num_sms, heads, rows, splits, row_tiles):
    """Heads per program (16, 32 or 64) at 32 or 64 heads."""
    rows_fill = rows >= num_sms and (_last_round_fills(rows, num_sms) or rows > 4 * num_sms)
    if heads == 64 and splits == 1 and rows_fill:
        return 64
    if heads == 64 and splits == 1 and num_sms // 2 < rows <= num_sms:
        return 64
    tiles = row_tiles / splits
    if tiles > 1:
        programs = rows * (heads // 32) * splits
        if (programs <= 4 * num_sms and _last_round_fills(programs, num_sms)) or (
            programs > 4 * num_sms and tiles >= 4
        ):
            return 32
    return 16


def _fold_dist_fits(num_sms, programs, block_m, num_warps, waves_per_eu):
    """Whether a grid of `programs` folded programs is resident all at once (LDS and wave slots)."""
    if programs <= _FOLD_DIST_MAX_PROGRAMS:
        return True
    lds = _FOLD_LDS_BYTES.get(block_m)
    if lds is None:
        return False
    wave_fit = max(1, (4 * waves_per_eu) // num_warps)
    return programs <= num_sms * min(_LDS_PER_CU // lds, wave_fit)


@functools.cache
def _launch_config(rows, heads, w_main, w_extra, main_block, extra_block, s0, s1, buffer_ok, idx_ok, device):
    """The launch at this shape: ("rc" | "grid", grid, splits, heads per program, constexpr kwargs, counter
    size); everything here derives from the shape alone."""
    num_sms, num_xcds = _device(device.index)
    main_buffer, extra_buffer = buffer_ok
    use_buffer_load = main_buffer and extra_buffer
    prefill = rows >= _PREFILL_MIN_ROWS
    row_tiles = max(w_main, w_extra) / _BLOCK_K
    plan = _SPLIT_PLAN.get(rows) if heads == 64 else None
    row_cross = _ROW_CROSS.get(rows) if heads == 64 else None
    if plan is not None:
        splits, block_m, long_last, fold, xcd_flag = plan
    else:
        splits = 1 if rows >= 1024 else _splits_by_occupancy(num_sms, rows, -(-heads // 16), w_main, w_extra)
        block_m, long_last, fold, xcd_flag = None, False, False, False
    if row_cross:
        block_m = 64
    if block_m is None:
        block_m = _heads_by_occupancy(num_sms, heads, rows, splits, row_tiles) if heads in (32, 64) else 16
    num_warps = 8 if block_m > 16 else _BLOCK_K // 16
    heads_blocks = -(-heads // block_m)
    cs0_align = next((a for a in (16, 8, 4, 2) if s0 % a == 0 and s1 % a == 0), 1)
    nope_chunk = max(1, _BLOCK_K // 4)
    extra_kw = {}
    if prefill:
        extra_kw["SLOT_U32"] = max(s0, s1) < (1 << 24)
        nope_chunk = max(1, _BLOCK_K // 8)
    nope_chunk = max(nope_chunk, 4 * num_warps)
    # rows that share KV rows reuse them through the cache
    extra_kw["GATHER_CACHE"] = ""
    waves_per_eu = 1 if use_buffer_load and rows * heads_blocks * splits <= num_sms else 2
    short_splits = splits > 1 and row_tiles <= 4 * splits
    unpeel = prefill if use_buffer_load else not (_triton_ge_38() and short_splits)
    uniform = (
        dict(UNI_MAIN_W=w_main, UNI_EXTRA_W=w_extra) if rows in _UNIFORM_ROWS and w_main and w_extra else {}
    )
    common = dict(
        HAS_EXTRA=True,
        MAIN_FMT="fp8_dsv4_mla",
        EXTRA_FMT="fp8_dsv4_mla",
        MAIN_BLOCK_SIZE=main_block,
        EXTRA_BLOCK_SIZE=extra_block,
        CS0_ALIGN=cs0_align,
        NOPE_DIM=_NOPE_DIM,
        ROPE_DIM=_ROPE_DIM,
        HEAD_SIZE=512,
        ROPE_SEPARATE=False,
        BLOCK_M=block_m,
        BLOCK_K=_BLOCK_K,
        NOPE_CHUNK=nope_chunk,
        CHUNK_AXIS=0,
        UNI_TILE=True,
        GRID_ORDER="qsh",
        DEQ="upcast" if _HAS_SCALED_UPCAST else "asm",
        MAIN_USE_BUFFER_LOAD=main_buffer,
        EXTRA_USE_BUFFER_LOAD=extra_buffer,
        IDX_BUFFER_LOAD=idx_ok,
        UNPEEL=unpeel,
        num_warps=num_warps,
        enable_fp_fusion=True,
        **extra_kw,
        **uniform,
    )
    rc_mt, rc_et = math.ceil(w_main / _BLOCK_K), math.ceil(w_extra / _BLOCK_K)
    rc_tiles = rows * (rc_mt + rc_et)
    rc_programs = -(-rc_tiles // row_cross) if row_cross else 0
    if (
        row_cross
        and use_buffer_load
        and idx_ok
        and not prefill
        and 0 < rc_programs <= num_sms
        and row_cross <= rc_mt + rc_et
        and rc_tiles // rc_programs >= -(-(rc_mt + rc_et) // (_RC_MAXP - 1))
    ):
        kw = dict(
            common,
            SPLIT_K=True,
            HEAD_ALIGNED=True,
            Q_CACHE="",
            main_num_splits=1,
            ADAPTIVE_SPLITS=0,
            XCD_REMAP=num_xcds,
            DSV4_PREFETCH=3,
            waves_per_eu=1,
            FOLD=True,
            FOLD_SPLITS=_RC_MAXP,
            FOLD_HC=min(block_m, _FOLD_HC),
            PART_STORE_CACHE=".wt",
            ROW_CROSS=True,
            RC_MT=rc_mt,
            RC_ET=rc_et,
            RC_MAXP=_RC_MAXP,
            RC_MAXSUB=2,
        )
        return "rc", (rc_programs, 1, 1), rows, block_m, kw, rows * 32
    rows_share = heads_blocks > 1 or (block_m == 64 and (splits == 1 or xcd_flag))
    mx_qk = heads == 64 and rows in _MX_QK_ROWS
    # the 32 / 64-head programs below prefill size gather a tile ahead: 64-head ones before staging the current
    # tile (3), so the stage covers the gather's latency, or after it (1) with the scaled Q.K
    prefetch = 0
    if not prefill and block_m in (32, 64):
        prefetch = (1 if mx_qk else 3) if block_m == 64 else 1
    kw = dict(
        common,
        SPLIT_K=splits > 1,
        HEAD_ALIGNED=heads % block_m == 0,
        Q_CACHE=".cg" if splits == 1 else "",
        main_num_splits=max(1, min(splits, rc_mt)),
        ADAPTIVE_SPLITS=(2 if long_last else 1) if splits > 1 else 0,
        XCD_REMAP=num_xcds if rows_share else 0,
        MX_QK=mx_qk,
        DSV4_PREFETCH=prefetch,
        waves_per_eu=waves_per_eu,
    )
    counters = 0
    if fold and splits > 1:
        kw.update(FOLD=True, FOLD_SPLITS=splits, FOLD_HC=min(block_m, _FOLD_HC), PART_STORE_CACHE=".wt")
        if _fold_dist_fits(num_sms, rows * splits * heads_blocks, block_m, num_warps, waves_per_eu):
            units = -(-(block_m * 512 // 8) // splits)
            kw["FOLD_NU"] = 1 << (units - 1).bit_length()
        counters = rows * heads_blocks * 32
    else:
        kw["PART_STORE_CACHE"] = ""
    return "grid", (rows, splits, heads_blocks), splits, block_m, kw, counters


@triton.jit
def _inverse_rope(out_ptr, freqs_ptr, positions_ptr, out_stride0, out_stride1, freqs_stride0, num_heads,
                  HEAD_SIZE: tl.constexpr, ROPE: tl.constexpr, BLOCK_H: tl.constexpr):
    """Rotates each head's last ROPE values back by the token's position: pair (x, y) at 2i, 2i + 1 becomes
    (x cos + y sin, y cos - x sin), (cos, sin) = freqs[position, 2i : 2i + 2]."""
    row = tl.program_id(0)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    pairs = tl.arange(0, ROPE // 2)
    position = tl.load(positions_ptr + row)
    cos = tl.load(freqs_ptr + position * freqs_stride0 + 2 * pairs)
    sin = tl.load(freqs_ptr + position * freqs_stride0 + 2 * pairs + 1)
    base = out_ptr + row * out_stride0 + heads[:, None] * out_stride1 + (HEAD_SIZE - ROPE) + 2 * pairs[None, :]
    mask = (heads < num_heads)[:, None]
    x = tl.load(base, mask=mask).to(tl.float32)
    y = tl.load(base + 1, mask=mask).to(tl.float32)
    tl.store(base, (x * cos[None, :] + y * sin[None, :]).to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(base + 1, (y * cos[None, :] - x * sin[None, :]).to(out_ptr.dtype.element_ty), mask=mask)


def run(
    *, q, kv_cache, indices, extra_kv_cache, extra_indices, attn_sink, sm_scale, kv_cache_layout, freqs, positions,
    output,
):
    rows, heads, head_dim = q.shape
    cache = kv_cache.view(torch.uint8).squeeze(2)
    extra_cache = extra_kv_cache.view(torch.uint8).squeeze(2)
    w_main, w_extra = indices.shape[1], extra_indices.shape[1]
    idx = indices.reshape(-1)
    extra_idx = extra_indices.reshape(-1)
    device = q.device
    buffer_ok = (_addressable_bytes(cache) < _MAX_BYTES, _addressable_bytes(extra_cache) < _MAX_BYTES)
    idx_ok = _addressable_bytes(idx) < _MAX_BYTES and _addressable_bytes(extra_idx) < _MAX_BYTES
    form, grid, splits, block_m, kw, counters = _launch_config(
        rows, heads, w_main, w_extra, cache.shape[1], extra_cache.shape[1], int(cache.stride(0)),
        int(extra_cache.stride(0)), buffer_ok, idx_ok, device,
    )
    sink = attn_sink.contiguous().to(torch.float32)
    indptr = _uniform_indptr(rows, w_main, device)
    extra_indptr = _uniform_indptr(rows, w_extra, device)
    if form == "rc":
        part_m = torch.empty((rows, _RC_MAXP, heads), dtype=torch.float32, device=device)
        part_l = torch.empty_like(part_m)
        part_acc = torch.empty((rows, _RC_MAXP, heads, head_dim), dtype=torch.bfloat16, device=device)
    elif splits > 1:
        part_m = torch.empty((rows, splits, heads), dtype=torch.float32, device=device)
        part_l = torch.empty_like(part_m)
        part_acc = torch.empty((rows, splits, heads, head_dim), dtype=torch.bfloat16, device=device)
    else:
        part_m = part_l = part_acc = output  # unread placeholders
    pm0, pms = (part_m.stride(0), part_m.stride(1)) if part_m is not output else (0, 0)
    pa0, pas, pah = (part_acc.stride(0), part_acc.stride(1), part_acc.stride(2)) if part_acc is not output else (0, 0, 0)
    counter_kw = {"cnt_ptr": torch.zeros(counters, dtype=torch.int32, device=device)} if counters else {}
    _sparse_mla[grid](
        q, cache, cache.view(torch.bfloat16), idx, indptr, extra_cache, extra_cache.view(torch.bfloat16),
        extra_idx, extra_indptr, sink, output, part_m, part_l, part_acc, None, None, sm_scale,
        q.stride(0), q.stride(1), output.stride(0), output.stride(1), cache.stride(0), extra_cache.stride(0),
        cache.shape[0] * cache.shape[1], extra_cache.shape[0] * extra_cache.shape[1],
        pm0, pms, pa0, pas, pah, heads,
        HAS_SINK=True,
        num_splits=rows if form == "rc" else splits,
        HAS_INVALID=True,
        **counter_kw,
        **kw,
    )
    if form == "grid" and splits > 1 and not counters:
        _sparse_mla_reduce[(rows, heads)](
            part_m, part_l, part_acc, sink, output, output.stride(0), output.stride(1), pm0, pms, pa0, pas, pah,
            heads,
            HAS_SINK=True,
            HEAD_SIZE=head_dim,
            BLOCK_M=1,
            NUM_SPLITS=splits,
            HEAD_ALIGNED=True,
            ADAPTIVE_SPLITS=True,
            ROPE_DIM=_ROPE_DIM,
            num_warps=1 << (min(4, splits).bit_length() - 1),
            enable_fp_fusion=True,
        )
    if freqs is not None:
        block_h = 16
        _inverse_rope[(rows, -(-heads // block_h))](
            output, freqs, positions, output.stride(0), output.stride(1), freqs.stride(0), heads,
            HEAD_SIZE=head_dim, ROPE=_ROPE_DIM, BLOCK_H=block_h,
        )
