"""Routed-row MXFP4 DP gather for the DP MoE on HIP (GLM-5.x Quark MXFP4 W4A4 MoE).

The vLLM "FP4 dispatch + one all-gather per MoE layer" for SGLang's MAX_LEN DP decode
(SGLANG_HIP_DP_ROUTED_MXFP4_GATHER=1, default off). Each rank routes its own rows and
quantizes them to MXFP4 exactly as AITER's fused MoE quantizes its bf16 input (per
1x32, e8m0 RoundUp scales, unshuffled: the MoE sorts the scales itself), then one
aiter all-gather moves, per rank, one chunk of four planes:

    [ fp4 values  rows x H/2 | e8m0 scales  rows x H/32 | topk ids  rows x K int32 |
      topk weights  rows x K fp32 ]                     (padded to 16 bytes)

about 3.3 KB a row at H 6144, K 9 instead of 12 KB of bf16. The planes are written
straight into the all-gather's registered input pool (the quant kernel writes the
first two, one small kernel the ids / weights and the pad rows), so nothing is staged
twice. After the gather one kernel unpacks the rows into the MoE inputs:

* fp4 mode: fp4 values + e8m0 scales, handed to aiter's fused_moe as pre-quantized
  activations (its fp4x2 + a1_scale branch only sorts the scales). Used where AITER's
  kernel for the gathered token count reads MXFP4 activations (block_m >= 32 rows,
  e.g. 256..2048 tokens on GLM-5.2), checked against aiter's own config lookup.
* bf16 mode: the rows dequantized to bf16 (exact: an e2m1 value times a power of two),
  for the block_m 16 "f16in" kernels (2..128 tokens on GLM-5.2) that quantize their
  bf16 input inline and cannot take MXFP4. With RoundUp scales, re-quantizing the
  dequantized rows gives the same dequantized values, so the MoE still sees exactly
  the activations it would have computed itself.

The fused shared expert (``num_fused_shared_experts``: the last expert slot, appended by
the top-k) is routed with the rest and computed on the gathered rows, as before. A
separate (unfused) shared expert must run on the local rows (SGLANG_DP_SHARED_EXPERT_LOCAL).

Pad rows (``num_token_non_padded`` on) go out as zero values and scales, ids 0..K-1 and
zero weights, so they add nothing and read no stale pool bytes.

Skipped, with a one-time warning: SUM_LEN / prefill gathers, the NextN draft layer, and
any layer or parallel layout this does not cover (see ``_skip_reason``).
"""

import functools
import logging
import os
from contextlib import contextmanager
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_GROUP = 32
_ENABLED = bool(getattr(torch.version, "hip", None)) and os.environ.get(
    "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER", "0"
).strip().lower() in ("1", "true", "yes", "on")
# auto: fp4 into the MoE where AITER's kernel takes it, bf16 elsewhere; 0: always bf16
_PREQUANT = os.environ.get("SGLANG_HIP_DP_ROUTED_MXFP4_PREQUANT", "auto").strip().lower()
_warned: set = set()
if _ENABLED:
    logger.info(
        "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER=1: routed MXFP4 DP gather enabled "
        "(PREQUANT=%s); hooks: layer_boundary.ops.dp_gather (DeepseekV2 / GLM decoder "
        "layers) and moe_transport (DeepSeek-V4 row transport)",
        _PREQUANT,
    )


def _log_once(key: str, msg: str, *args, level=logging.WARNING) -> None:
    if key in _warned:
        return
    _warned.add(key)
    logger.log(level, msg, *args)


# The MoE whose FFN-boundary input the next layer_boundary.ops.dp_gather moves. The
# DeepseekV2 decoder layer sets it around ffn_boundary.prepare (layers run one at a
# time); dp_gather takes it, so any other gather never sees it.
_pending_moe = [None]


@contextmanager
def ffn_moe_scope(moe):
    """Around a decoder layer's ffn_boundary.prepare: offer ``moe`` (a DeepseekV2MoE,
    or None) to the attention-DP gather inside it."""
    if not _ENABLED or moe is None:
        yield
        return
    _pending_moe[0] = moe
    try:
        yield
    finally:
        left = _pending_moe[0]
        _pending_moe[0] = None
        if left is not None:
            _log_once(
                "no-dp-gather",
                "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER: an FFN boundary prepare did not go "
                "through layer_boundary.ops.dp_gather (no attention-DP gather, or another "
                "entry such as the dp_gather_sum read); that layer keeps its gather",
            )


def take_pending_moe():
    moe = _pending_moe[0]
    _pending_moe[0] = None
    return moe


def _fp4_dtype():
    return getattr(torch, "float4_e2m1fn_x2", None)


def _e8m0_dtype():
    return getattr(torch, "float8_e8m0fnu", None)


# ---------------------------------------------------------------------------
# Layout (pure Python; tests/test_fp4dispatch_cpu.py checks it)
# ---------------------------------------------------------------------------


class Layout(NamedTuple):
    rows: int  # rows per rank
    hidden: int
    topk: int
    qb: int  # fp4 bytes per row (H / 2)
    g: int  # e8m0 scale bytes per row (H / 32)
    s_off: int  # byte offsets of the planes inside one rank's chunk
    i_off: int
    w_off: int
    end: int
    chunk: int  # bytes per rank, a multiple of 16 (aiter all-gather granularity)


def layout(rows: int, hidden: int, topk: int) -> Layout:
    qb = hidden // 2
    g = hidden // _GROUP
    s_off = rows * qb
    i_off = s_off + rows * g
    w_off = i_off + rows * topk * 4
    end = w_off + rows * topk * 4
    chunk = (end + 15) // 16 * 16
    return Layout(rows, hidden, topk, qb, g, s_off, i_off, w_off, end, chunk)


def row_bytes(hidden: int, topk: int) -> int:
    """Wire bytes per row (before the per-chunk 16-byte padding)."""
    return hidden // 2 + hidden // _GROUP + 8 * topk


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _stage_meta_kernel(
    ids_src,
    w_src,
    ids_dst,
    w_dst,
    q_dst,
    s_dst,
    n_real_ptr,
    QB: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row ``row``'s topk ids / weights into their planes; a pad row (from n_real on)
    gets ids 0..K-1, zero weights and zero fp4 values / scales instead."""
    row = tl.program_id(0).to(tl.int64)
    pad = row >= tl.load(n_real_ptr).to(tl.int64)
    k = tl.arange(0, KP)
    km = k < K
    ids = tl.load(ids_src + row * K + k, mask=km, other=0)
    w = tl.load(w_src + row * K + k, mask=km, other=0.0)
    ids = tl.where(pad, k.to(ids.dtype), ids)
    w = tl.where(pad, 0.0, w)
    tl.store(ids_dst + row * K + k, ids, mask=km)
    tl.store(w_dst + row * K + k, w, mask=km)
    if pad:
        offs = tl.arange(0, BLOCK)
        zq = tl.zeros([BLOCK], dtype=tl.uint8)
        for start in tl.static_range(0, QB, BLOCK):
            tl.store(q_dst + row * QB + start + offs, zq, mask=start + offs < QB)
        gs = tl.arange(0, GP)
        tl.store(s_dst + row * G + gs, tl.zeros([GP], dtype=tl.uint8), mask=gs < G)


@triton.jit
def _unpack_fp4_kernel(
    src,
    q_out,
    s_out,
    ids_out,
    w_out,
    R,
    CHUNK,
    S_OFF,
    I_OFF,
    W_OFF,
    QB: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gathered row g (rank g // R, local row g % R): its fp4 / scale / ids / weight
    bytes into contiguous [M, H/2], [M, G], [M, K] int32 and [M, K] fp32 tensors."""
    g = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    rank = g // R
    r = g - rank * R
    base = rank * CHUNK
    in_q = offs < QB
    in_s = (offs >= QB) & (offs < QB + G)
    in_i = (offs >= QB + G) & (offs < QB + G + K4)
    in_w = (offs >= QB + G + K4) & (offs < QB + G + 2 * K4)
    src_off = tl.where(
        in_q,
        r * QB + offs,
        tl.where(
            in_s,
            S_OFF + r * G + (offs - QB),
            tl.where(
                in_i,
                I_OFF + r * K4 + (offs - QB - G),
                W_OFF + r * K4 + (offs - QB - G - K4),
            ),
        ),
    )
    v = tl.load(src + base + src_off, mask=offs < QB + G + 2 * K4, other=0)
    tl.store(q_out + g * QB + offs, v, mask=in_q)
    tl.store(s_out + g * G + (offs - QB), v, mask=in_s)
    tl.store(ids_out + g * K4 + (offs - QB - G), v, mask=in_i)
    tl.store(w_out + g * K4 + (offs - QB - G - K4), v, mask=in_w)


@triton.jit
def _unpack_bf16_kernel(
    src,
    x_out,
    ids_out,
    w_out,
    R,
    CHUNK,
    S_OFF,
    I_OFF,
    W_OFF,
    H: tl.constexpr,
    QB: tl.constexpr,
    G: tl.constexpr,
    K4: tl.constexpr,
    KP4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gathered row g dequantized to bf16 (e2m1 value x 2^(e8m0 - 127), exact), plus
    its ids / weight bytes (by the first block of the row)."""
    g = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    rank = g // R
    r = g - rank * R
    base = rank * CHUNK
    h = blk * BLOCK + tl.arange(0, BLOCK)
    hm = h < H
    byte = tl.load(src + base + r * QB + h // 2, mask=hm, other=0).to(tl.int32)
    nib = (byte >> ((h & 1) * 4)) & 15
    sb = tl.load(src + base + S_OFF + r * G + h // 32, mask=hm, other=0).to(tl.int32)
    mag = nib & 7
    e = mag >> 1
    m = (mag & 1).to(tl.float32)
    # e2m1: e == 0 -> m / 2; else (2 + m) * 2^(e - 2)
    pw = tl.where(e == 1, 0.5, tl.where(e == 2, 1.0, 2.0))
    val = tl.where(e == 0, m * 0.5, (2.0 + m) * pw)
    val = tl.where((nib & 8) != 0, -val, val)
    scale = (sb << 23).to(tl.float32, bitcast=True)
    tl.store(x_out + g * H + h, (val * scale).to(tl.bfloat16), mask=hm)
    if blk == 0:
        kb = tl.arange(0, KP4)
        ib = tl.load(src + base + I_OFF + r * K4 + kb, mask=kb < K4, other=0)
        wb = tl.load(src + base + W_OFF + r * K4 + kb, mask=kb < K4, other=0)
        tl.store(ids_out + g * K4 + kb, ib, mask=kb < K4)
        tl.store(w_out + g * K4 + kb, wb, mask=kb < K4)


# ---------------------------------------------------------------------------
# Runtime-free pieces (also driven by scripts/bench_fp4dispatch.py)
# ---------------------------------------------------------------------------


def planes(buf_u8: torch.Tensor, lay: Layout):
    """Views of one rank's chunk: (q [R, H/2] fp4x2, s [R, G] e8m0, ids [R, K] int32,
    w [R, K] fp32)."""
    r = lay.rows
    q = buf_u8[: lay.s_off].view(_fp4_dtype()).view(r, lay.qb)
    s = buf_u8[lay.s_off : lay.i_off].view(_e8m0_dtype()).view(r, lay.g)
    ids = buf_u8[lay.i_off : lay.w_off].view(torch.int32).view(r, lay.topk)
    w = buf_u8[lay.w_off : lay.end].view(torch.float32).view(r, lay.topk)
    return q, s, ids, w


def stage_rows(
    local: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    n_real: torch.Tensor,
    buf_u8: torch.Tensor,
    lay: Layout,
) -> None:
    """Quantize ``local`` (bf16 [R, H]) to MXFP4 into the chunk's first two planes, as
    AITER's MoE does (per_1x32_mx_quant_hip, unshuffled scales), then write ids /
    weights and blank the pad rows."""
    from aiter.ops.quant import dynamic_per_group_scaled_quant

    q, s, _, _ = planes(buf_u8, lay)
    dynamic_per_group_scaled_quant(q, local, s, _GROUP, shuffle_scale=False)
    q_u8 = buf_u8[: lay.s_off]
    s_u8 = buf_u8[lay.s_off : lay.i_off]
    _, _, ids_dst, w_dst = planes(buf_u8, lay)
    _stage_meta_kernel[(lay.rows,)](
        ids,
        weights,
        ids_dst,
        w_dst,
        q_u8,
        s_u8,
        n_real,
        QB=lay.qb,
        G=lay.g,
        GP=triton.next_power_of_2(lay.g),
        K=lay.topk,
        KP=triton.next_power_of_2(lay.topk),
        BLOCK=1024,
    )


def unpack_rows(gathered_u8: torch.Tensor, world: int, lay: Layout, dequant: bool):
    """(hidden, scale, ids, weights) of the gathered rows: hidden fp4x2 [M, H/2] with
    e8m0 scale [M, G], or (``dequant``) bf16 [M, H] with scale None."""
    total = world * lay.rows
    device = gathered_u8.device
    k4 = 4 * lay.topk
    g_ids = torch.empty((total, lay.topk), dtype=torch.int32, device=device)
    g_w = torch.empty((total, lay.topk), dtype=torch.float32, device=device)
    if dequant:
        block = min(1024, triton.next_power_of_2(lay.hidden))
        x = torch.empty((total, lay.hidden), dtype=torch.bfloat16, device=device)
        _unpack_bf16_kernel[(total, triton.cdiv(lay.hidden, block))](
            gathered_u8,
            x,
            g_ids.view(torch.uint8),
            g_w.view(torch.uint8),
            lay.rows,
            lay.chunk,
            lay.s_off,
            lay.i_off,
            lay.w_off,
            H=lay.hidden,
            QB=lay.qb,
            G=lay.g,
            K4=k4,
            KP4=triton.next_power_of_2(k4),
            BLOCK=block,
        )
        return x, None, g_ids, g_w
    q = torch.empty((total, lay.qb), dtype=torch.uint8, device=device)
    s = torch.empty((total, lay.g), dtype=torch.uint8, device=device)
    block = 1024
    _unpack_fp4_kernel[(total, triton.cdiv(lay.qb + lay.g + 2 * k4, block))](
        gathered_u8,
        q,
        s,
        g_ids.view(torch.uint8),
        g_w.view(torch.uint8),
        lay.rows,
        lay.chunk,
        lay.s_off,
        lay.i_off,
        lay.w_off,
        QB=lay.qb,
        G=lay.g,
        K4=k4,
        BLOCK=block,
    )
    return q.view(_fp4_dtype()), s.view(_e8m0_dtype()), g_ids, g_w


def _pipeline_key(metadata):
    def part(fn):
        kw = getattr(fn, "keywords", None) or {}
        return (getattr(fn, "func", fn), tuple(sorted(kw.items(), key=lambda kv: kv[0])))

    return (
        part(metadata.stage1),
        part(metadata.stage2),
        int(metadata.block_m),
        int(metadata.ksplit),
    )


@functools.lru_cache(maxsize=None)
def _aiter_takes_fp4(
    m: int,
    topk: int,
    w1_shape: tuple,
    w2_shape: tuple,
    is_shuffled: bool,
    opus_shuffled: bool,
    gate_up_interleave,
) -> tuple:
    """(takes_fp4, detail) for aiter's fused_moe at ``m`` tokens as the aiter runner
    calls it here (Silu, per_1x32 a4w4, gate_mode SEPARATED, no bias / mask / pads):
    True only when the bf16 call and the pre-quantized fp4 call resolve to the same two
    kernels and that pipeline quantizes before GEMM1 (``prequant``), i.e. takes fp4x2 +
    a1_scale and only sorts the scales. Anything else (the block_m 16 f16in kernels,
    MXMOE aux-sort or whole-graph pipelines, a lookup error) answers False: bf16 mode."""
    try:
        from aiter import ActivationType, QuantType, dtypes
        from aiter import fused_moe as fm
        from aiter.ops.flydsl.moe_common import GateMode

        E, model_dim, inter_dim = fm.get_inter_dim(w1_shape, w2_shape)
        g1u1 = inter_dim != w1_shape[1]
        act = ActivationType.Silu
        beta, lbeta, _ = fm._normalize_mxfp4_activation_params(act, None, None, None)

        def cfg(input_dtype, has_scale):
            return fm.get_2stage_cfgs(
                fm.get_padded_M(m),
                model_dim,
                inter_dim,
                E,
                topk,
                dtypes.bf16,
                dtypes.fp4x2,
                dtypes.fp4x2,
                QuantType.per_1x32,
                g1u1,
                act,
                False,
                0,
                0,
                is_shuffled,
                GateMode.SEPARATED,
                is_ep=False,
                has_stage1_bias=False,
                has_stage2_bias=False,
                situ_beta=beta,
                situ_linear_beta=lbeta,
                swiglu_limit=None,
                opus_weights_shuffled=opus_shuffled,
                gate_up_interleave=gate_up_interleave,
                config_file=None,
                _disable_inline_sort=False,
                _exclude_mxmoe=False,
                q_dtype_a2=None,
                input_dtype=input_dtype,
                has_stage2_scatter=False,
                has_activation_scales=has_scale,
                has_num_local_tokens=False,
                _has_input_activation_scales=has_scale,
            )

        bf = cfg(dtypes.bf16, False)
        f4 = cfg(dtypes.fp4x2, True)
        stage1_f4 = getattr(f4.stage1, "func", f4.stage1)
        if f4.full_impl is not None or f4.run_1stage or f4.output_aux:
            return False, "fp4 pipeline is whole-graph / 1-stage / aux-sort"
        if not f4.prequant or stage1_f4 is fm._mxfp4_a4w4_stage1_fw:
            return False, "fp4 pipeline does not take pre-quantized activations"
        if _pipeline_key(bf) != _pipeline_key(f4):
            return False, "bf16 input selects other kernels (inline quant)"
        return True, "fp4 kernels match the bf16 selection"
    except Exception as e:  # any lookup trouble: the always-correct bf16 mode
        return False, f"aiter config probe failed: {type(e).__name__}: {e}"


def aiter_moe_takes_fp4(m: int, w13: torch.Tensor, w2: torch.Tensor, topk: int) -> bool:
    """Whether aiter's fused_moe for ``m`` gathered tokens can take the rows as MXFP4
    (fp4 mode) rather than bf16. ``SGLANG_HIP_DP_ROUTED_MXFP4_PREQUANT=0`` forces bf16."""
    if _PREQUANT in ("0", "false", "off", "bf16"):
        return False
    s13 = bool(getattr(w13, "is_shuffled", False))
    s2 = bool(getattr(w2, "is_shuffled", False))
    ok, detail = _aiter_takes_fp4(
        int(m),
        int(topk),
        tuple(w13.shape),
        tuple(w2.shape),
        s13 or s2,
        s13 and s2,
        getattr(w13, "gate_up_interleave", None),
    )
    key = ("mode", int(m), int(topk))
    if key not in _warned:
        _warned.add(key)
        logger.info(
            "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER: %d gathered rows -> %s mode (%s)",
            m,
            "fp4" if ok else "bf16",
            detail,
        )
    return ok


# ---------------------------------------------------------------------------
# SGLang glue
# ---------------------------------------------------------------------------


class RoutedMxfp4(NamedTuple):
    # Field names shared with RoutedMxfp8 (DeepseekV2MoE._forward_routed_prequant).
    hidden_q: torch.Tensor  # [M, H/2] fp4x2, or [M, H] bf16 (scale None)
    scale: Optional[torch.Tensor]  # [M, H/32] e8m0, None in bf16 mode
    topk_output: object  # StandardTopKOutput


def _weights_are_mxfp4(experts, hidden: int) -> bool:
    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    s13 = getattr(experts, "w13_weight_scale", None)
    if w13 is None or w2 is None or s13 is None:
        return False
    fp4 = _fp4_dtype()
    return (
        w13.dim() == 3
        and w13.dtype in (torch.uint8, fp4)
        and w2.dtype in (torch.uint8, fp4)
        and w13.shape[-1] * 2 == hidden
        and s13.element_size() == 1
    )


def _skip_reason(
    moe, local: torch.Tensor, forward_batch, global_rows: int, do_shared_local: bool
) -> Optional[str]:
    """None: not ours, gather as before, no warning. "": take this path. Else the
    reason it is skipped (warned once). Every input here is the same on every rank of
    the gather (MAX_LEN: all ranks hold the same row count), so all ranks agree on the
    collective they issue."""
    if not _ENABLED:
        return None
    mode = getattr(forward_batch, "dp_padding_mode", None)
    if mode is None:
        _log_once(
            "mode-none",
            "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER: forward_batch.dp_padding_mode is None "
            "(forward mode %s); this gather keeps bf16",
            getattr(getattr(forward_batch, "forward_mode", None), "name", "?"),
        )
        return None
    if not mode.is_max_len():
        return "SUM_LEN gather (prefill / mixed batch); decode MAX_LEN only"
    from sglang.srt.layers.dp_attention import (
        get_is_extend_in_batch,
        world_dp_gather_enabled,
    )
    from sglang.srt.layers.moe import get_moe_runner_backend
    from sglang.srt.runtime_context import get_parallel

    if get_is_extend_in_batch():
        return "extend batch (prefill); decode MAX_LEN only"
    if getattr(moe, "is_nextn", False):
        return "NextN draft layer"
    if moe.shared_experts is not None and not do_shared_local:
        return (
            "a separate shared expert that does not run on the local rows "
            "(fuse it, or set SGLANG_DP_SHARED_EXPERT_LOCAL)"
        )
    parallel = get_parallel()
    if parallel.attn_tp_size != 1 or parallel.attn_cp_size > 1:
        return "attention TP / CP"
    if parallel.moe_ep_size != 1:
        return "expert parallel MoE"
    if world_dp_gather_enabled():
        return "world DP gather"
    if getattr(moe, "is_hash", False):
        return "hash-routed MoE"
    if getattr(moe.gate, "e_score_correction_bias_vl", None) is not None:
        return "vision routing bias"
    if getattr(moe, "_enable_a2a_moe", False):
        return "a2a MoE"
    backend = get_moe_runner_backend()
    if backend.is_gluon():
        return "gluon MoE backend"
    if local.dim() != 2 or local.dtype != torch.bfloat16 or local.shape[1] % 128:
        return f"local rows {tuple(local.shape)} {local.dtype}"
    experts = moe.experts
    if not getattr(experts.dispatcher, "use_aiter_moe_runner", False):
        return "MoE runner is not aiter"
    if getattr(experts, "fp8_activations", False):
        return "routed experts take MXFP8 activations (SGLANG_HIP_DP_ROUTED_MXFP8_GATHER)"
    if getattr(experts, "_dwdp_bound", False):
        return "DWDP-bound experts"
    if not _weights_are_mxfp4(experts, local.shape[1]):
        return "routed experts are not MXFP4 (W4A4)"
    cfg = getattr(experts, "moe_runner_config", None)
    if cfg is None or cfg.activation != "silu" or not cfg.is_gated:
        return "MoE activation is not gated SiLU"
    if (getattr(cfg, "swiglu_limit", None) or 0) > 0 or cfg.gemm1_alpha is not None:
        return "clamped / OAI SwiGLU MoE"
    if _fp4_dtype() is None or _e8m0_dtype() is None:
        return "torch lacks float4_e2m1fn_x2 / float8_e8m0fnu"
    if not isinstance(forward_batch.num_token_non_padded, torch.Tensor):
        return "no device num_token_non_padded"
    if local.shape[0] == 0:
        _log_once(
            "zero-rows",
            "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER: MAX_LEN gather with 0 local rows "
            "(every rank has 0); nothing to gather",
            level=logging.INFO,
        )
        return None
    if global_rows != local.shape[0] * parallel.tp_size:
        return f"global rows {global_rows} != {local.shape[0]} x {parallel.tp_size}"
    return ""


def routed_mxfp4_gather_applies(
    moe, local: torch.Tensor, forward_batch, global_rows: int, do_shared_local: bool
) -> bool:
    if not _ENABLED:
        return False
    reason = _skip_reason(moe, local, forward_batch, global_rows, do_shared_local)
    if reason:
        _log_once(reason, "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER skipped: %s", reason)
    elif reason == "":
        _log_once(
            "active",
            "SGLANG_HIP_DP_ROUTED_MXFP4_GATHER: routed MXFP4 gather active on layer %s "
            "(%d local rows x %d ranks)",
            getattr(moe, "layer_id", "?"),
            local.shape[0],
            global_rows // max(local.shape[0], 1),
            level=logging.INFO,
        )
    return reason == ""


def _smallm_glm_max_tok() -> int:
    try:
        from sglang.kernels.ops.moe.smallm_router_gfx950 import GLM_MAX_TOK

        return int(GLM_MAX_TOK)
    except Exception:
        return 0


def route_local(moe, local: torch.Tensor, global_rows: int):
    """topk ids (int32) / weights (fp32) of the local rows, from the router
    DeepseekV2MoE.forward_normal would have used on the gathered rows (the gfx950
    one-launch GLM router only where the gathered batch would have taken it)."""
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.models.deepseek_common.utils import _use_aiter_gfx95

    topk_output = None
    if _use_aiter_gfx95 and global_rows <= _smallm_glm_max_tok():
        from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe

        topk_output = deepseek_v2_hip_moe.smallm_router_topk_output(moe, local)
    if topk_output is None:
        topk_output = moe._gate_and_topk(local, None, None, False)
    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()
    ids = topk_output.topk_ids
    weights = topk_output.topk_weights
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    if weights.dtype != torch.float32:
        weights = weights.to(torch.float32)
    return ids.contiguous(), weights.contiguous()


def gather_routed_mxfp4(
    moe, local: torch.Tensor, forward_batch, input_ids: Optional[torch.Tensor]
) -> RoutedMxfp4:
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.runtime_context import get_parallel

    local = local.contiguous()
    rows, hidden = local.shape
    tp_group = get_parallel().tp_group
    world = tp_group.world_size
    total = rows * world
    ids, weights = route_local(moe, local, total)
    lay = layout(rows, hidden, ids.shape[1])
    n_real = forward_batch.num_token_non_padded

    def stage(dst: torch.Tensor, src) -> None:
        stage_rows(local, ids, weights, n_real, dst.view(torch.uint8), lay)

    # bf16 views: aiter's all-gather (and its size checks) take 2-byte elements.
    packed_local = local.new_empty((lay.chunk // 2,))
    packed = local.new_empty((world * lay.chunk // 2,))
    if not tp_group.aiter_all_gather_staged(packed, packed_local, stage):
        stage(packed_local, None)
        tp_group.all_gather_into_tensor(packed, packed_local)

    dequant = not aiter_moe_takes_fp4(
        total, moe.experts.w13_weight, moe.experts.w2_weight, ids.shape[1]
    )
    hidden_q, scale, g_ids, g_w = unpack_rows(
        packed.view(torch.uint8), world, lay, dequant
    )
    return RoutedMxfp4(
        hidden_q, scale, StandardTopKOutput(g_w, g_ids, router_logits=None)
    )


def run_fp4_experts(experts, routed: RoutedMxfp4) -> torch.Tensor:
    """FusedMoE.forward_impl for fp4x2 rows with their e8m0 scales. forward_impl itself
    slices its output to ``hidden_states.shape[-1]`` columns, which for packed fp4x2 is
    H / 2, so the fp4 rows bypass it; the aiter runner's pre-permute already hands an
    fp4x2 / e8m0 pair to fused_moe as pre-quantized activations (a1_scale, bf16 out)."""
    dispatch_output = experts.dispatcher.dispatch(
        hidden_states=routed.hidden_q, topk_output=routed.topk_output
    )
    dispatch_output = dispatch_output._replace(hidden_states_scale=routed.scale)
    combine_input = experts.run_moe_core(dispatch_output=dispatch_output)
    out = experts.dispatcher.combine(combine_input=combine_input)
    if experts.reduce_results and (experts.moe_tp_size > 1 or experts.moe_ep_size > 1):
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    return out
