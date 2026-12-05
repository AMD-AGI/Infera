# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Shared MXFP4/MXFP8 MoE and heterogeneous MoE kernel builders."""

"""MoE GEMM stage1/stage2 kernel implementations (FlyDSL MFMA FP8/FP16/FP4).

This module contains the **kernel builder code** for:
- `moe_gemm1` (stage1, with silu/swiglu activation)
- `moe_gemm2` (stage2)

It is extracted from `tests/kernels/test_moe_gemm.py` so that:
- `kernels/` holds the implementation
- `tests/` holds correctness/perf harnesses

Mixed-precision support (a_dtype x b_dtype):
- fp8 x fp8, fp8 x fp4 (A8W4 on gfx950), fp4 x fp4,
  fp16 x fp16, int8 x int4, ...

A8W4 path is selected by `a_dtype='fp8', b_dtype='fp4'` plus
`gate_mode=GateMode.INTERLEAVE` + `a_scale_one=True` in stage1.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.act import (
    SituParams,
    clamp_gate_up,
    gate_up_act,
    silu_mul_batch,
)
from aiter.ops.flydsl.kernels.kernels_common import default_f8_type
from aiter.ops.flydsl.moe_common import GateMode

from .layout_utils import crd2idx, idx2crd
from .mfma_epilogues import c_shuffle_epilog, default_epilog
from .mfma_preshuffle_pipeline import (
    _buffer_load_vec,
    buffer_copy_gmem16_dwordx4,
    lds_store_4b_xor16,
    lds_store_8b_xor16,
    lds_store_16b_xor16,
    make_preshuffle_b_layout,
    make_preshuffle_scale_layout,
    swizzle_xor16,
    tile_chunk_coord_i32,
)
from .tensor_shim import ptr_rsrc

_VALID_A_DTYPES = frozenset(("fp8", "fp16", "bf16", "int8", "fp4"))
_VALID_B_DTYPES = frozenset(("fp8", "fp16", "int8", "int4", "fp4", "mxfp4"))


def validate_moe_dtypes(a_dtype: str, b_dtype: str) -> None:
    """Validate a_dtype/b_dtype strings for mixed MoE kernels."""
    if a_dtype not in _VALID_A_DTYPES:
        raise ValueError(
            f"a_dtype must be one of {tuple(sorted(_VALID_A_DTYPES))}, got {a_dtype!r}"
        )
    if b_dtype not in _VALID_B_DTYPES:
        raise ValueError(
            f"b_dtype must be one of {tuple(sorted(_VALID_B_DTYPES))}, got {b_dtype!r}"
        )


def _barrier(vmcnt=63, lgkmcnt=63):
    """Emit s_waitcnt + s_barrier via inline asm.

    Bypasses LLVM SIInsertWaitcnts which would insert a conservative
    s_waitcnt vmcnt(0) lgkmcnt(0) before every S_BARRIER MI.
    """
    parts = []
    needs_waitcnt = vmcnt < 63 or lgkmcnt < 63
    if needs_waitcnt:
        wc = []
        if vmcnt < 63:
            wc.append(f"vmcnt({vmcnt})")
        if lgkmcnt < 63:
            wc.append(f"lgkmcnt({lgkmcnt})")
        parts.append("s_waitcnt " + " ".join(wc))
    parts.append("s_barrier")
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="\n".join(parts),
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


# HEAD generic path uses `barrier`; a16w4 uses `_barrier`.
barrier = _barrier


def _idx_to_fly_ptr(idx_val, value, alignment):
    """Build a typed global pointer with the access's proven byte alignment."""
    value_type = fx.as_ir_value(value).type
    elem_type = getattr(value_type, "element_type", value_type)
    ptr_ty = fx.PointerType.get(elem_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(idx_val))


def compile_mixed_moe_gemm1_common(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage1: bool,
    a_dtype: str = "fp8",
    b_dtype: str = "fp4",
    out_dtype: str = "f16",
    act: str = "silu",
    use_cshuffle_epilog: bool | None = None,
    enable_bias: bool = False,
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    persist_m: int = 1,
    use_async_copy: bool = False,
    waves_per_eu: int = 4,
    k_batch: int = 1,
    b_nt: int = 0,
    gate_mode: GateMode = GateMode.SEPARATED,
    a_scale_one: bool = False,
    xcd_swizzle: int = 0,
    k_wave: int = 1,
    shared_expert_id: int | None = None,
    clamp_shared: bool = True,
    v2_output_layout: bool = False,
    pad_gx_xcd: bool = True,
    clamp_gy_local: bool = True,
    pad_min_tokens: int = 0,
    a_scale_by_token: bool = False,
):
    """Compile stage1 kernel: act(X @ W_gate.T, X @ W_up.T) -> [tokens*topk, inter_dim].

    pad_gx_xcd pads grid.x to a multiple of 8 (XCDs) from pad_min_tokens tokens on
    (0: always); below it the launch and the tile mapping are the unpadded ones.

    b_nt: bits 0-7 are the w1 cache modifier; bits 8-9 pick a per-M-block policy
    (0 off; 1 cached when either sorted neighbour block has the same expert;
    2 cached when the next block has the same expert), non-temporal (bits 0-7)
    otherwise. The policy only runs on the padded (XCD-aligned) grid.
    Bit 12 pins the M-block's expert id, its sorted neighbours' ids (b_pol), the
    XCD-rotation expert id and the valid-row count to SGPRs (readfirstlane) so
    the w1 descriptor and the body branches are wave-uniform: no readfirstlane
    waterfall around the w1 loads, scalar body choice (tile_m 32 and 64).
    Bit 11 (t64x256 interleaved only) runs w1 as a three-stage register ring: the
    half computing K-tile j issues B(j + 2), so B(j + 1) stays in flight across
    the barrier; A and the scales keep their two-stage schedule."""
    b_rsrc_uniform = bool((int(b_nt) >> 12) & 1)
    b_ring3 = bool((int(b_nt) >> 11) & 1)
    if b_ring3 and not (
        tile_m == 64 and tile_n == 256 and k_wave == 1 and persist_m == 1
        and shared_expert_id is None and gate_mode is GateMode.INTERLEAVE
        and (model_dim // tile_k) % 2 == 0 and model_dim // tile_k >= 4
        and k_batch == 1 and model_dim_pad == 0
    ):
        raise ValueError("b_nt bit 11 (three-stage B ring) is for the t64x256 interleaved kw1 tile only")
    # Bit 10 (t32x128 interleaved kw1, bpol + bru2): pair mode.  The sort unit stays 32 rows,
    # the compute tile becomes 64: a leader block computes its own rows and the next block's
    # (same expert) with one pass over w1; that follower block exits.  A leader without a
    # same-expert successor masks rows 32-63 at the store.
    b_pair = bool((int(b_nt) >> 10) & 1)
    if b_pair:
        if b_ring3:
            raise ValueError("b_nt bit 10 (pair mode) and bit 11 (B ring) are exclusive")
        if not (
            tile_m == 32 and tile_n == 128 and k_wave == 1 and persist_m == 1
            and shared_expert_id is None and gate_mode is GateMode.INTERLEAVE
            and b_rsrc_uniform and ((int(b_nt) >> 8) & 0x3) != 0
        ):
            raise ValueError("b_nt bit 10 (pair mode) is for the t32x128 interleaved kw1 bpol+bru2 tile only")
        tile_m = 64
    b_pol = (int(b_nt) >> 8) & 0x3
    b_nt = int(b_nt) & 0xFF
    heterogeneous_b = shared_expert_id is not None
    if persist_m != 1 or xcd_swizzle > 0:
        pad_gx_xcd = False
    if xcd_swizzle > 0:
        # The swizzle remaps over the full padded grid_y; a clamped grid would drop tiles.
        clamp_gy_local = False
    if heterogeneous_b and shared_expert_id != experts - 1:
        raise ValueError(
            "FHMoE stage1 requires shared_expert_id == experts - 1; "
            f"got {shared_expert_id=} and {experts=}"
        )
    if heterogeneous_b and not clamp_shared and act != "silu":
        raise ValueError("clamp_shared=False is supported only with act='silu'")
    gpu_arch = get_hip_arch()

    def _al(x, a):
        return (int(x) + int(a) - 1) // int(a) * int(a)

    if a_dtype not in ("fp8", "fp4"):
        raise ValueError(f"a_dtype must be one of ('fp8','fp4'), got {a_dtype!r}")
    if b_dtype not in ("fp8", "fp4"):
        raise ValueError(f"b_dtype must be one of ('fp8','fp4'), got {b_dtype!r}")
    is_f8_a = a_dtype == "fp8"
    is_f4_a = a_dtype == "fp4"
    is_f4_b = b_dtype == "fp4"
    is_f8_b = b_dtype == "fp8"
    sort_block_m = 32 if b_pair else tile_m
    num_waves = min(4, tile_n // 32)
    # K-wave groups reduce accumulators in LDS before the epilogue.
    num_n_waves = num_waves
    num_waves_total = num_n_waves * k_wave
    # Cooperative-load strides stay within each N-wave group.
    a_load_threads = num_n_waves * 64
    total_threads = num_waves_total * 64
    pack_M = 1 if tile_m < 32 else 2
    n_per_wave = tile_n // num_waves
    pack_N = min(2, n_per_wave // 16)
    pack_K = 2
    scale_mn_pack = 2
    elem_bytes = 1
    a_elem_bytes = 1
    b_elem_bytes = 1
    tile_k_bytes = int(tile_k) * int(a_elem_bytes)
    a_elem_vec_pack = 2 if is_f4_a else 1
    cbsz = 0 if is_f8_a else 4
    blgp = 0 if is_f8_b else 4
    b_byte_div = 2 if is_f4_b else 1
    b_cells_per_ku = 2 if is_f8_b else 1

    if (tile_k_bytes % 64) != 0:
        raise ValueError(f"tile_k_bytes must be divisible by 64, got {tile_k_bytes}")

    out_s = str(out_dtype).strip().lower()
    out_is_f32 = out_s in ("f32", "fp32", "float")
    out_is_bf16 = out_s in ("bf16", "bfloat16")

    def x_elem_type():
        if is_f4_b:
            return default_f8_type() if is_f8_a else T.i8
        return default_f8_type()

    def w_elem_type():
        if is_f4_b:
            return T.i8
        return default_f8_type()

    def out_elem():
        return T.f32 if out_is_f32 else (T.bf16 if out_is_bf16 else T.f16)

    def load_bias_scalar(bias_rsrc, offset):
        return buffer_ops.buffer_load(bias_rsrc, offset, vec_width=1, dtype=T.f32)

    mock_gate_only = gate_mode is GateMode.MOCK_GATE_ONLY
    gate_up_interleave = gate_mode is GateMode.INTERLEAVE
    gate_only = gate_mode is GateMode.GATE_ONLY

    if pad_gx_xcd:
        if mock_gate_only or gate_up_interleave:
            _gx_static = (2 * inter_dim - 2 * inter_dim_pad + tile_n - 1) // tile_n
        else:
            _gx_static = (2 * inter_dim - 2 * inter_dim_pad + 2 * tile_n - 1) // tile_n // 2
        if _gx_static % 8 == 0:
            # Already XCD-aligned: the rotation is 0 and no column is padding.
            pad_gx_xcd = False
    if not pad_gx_xcd:
        pad_min_tokens = 0
        b_pol = 0

    is_splitk = k_batch > 1
    if mock_gate_only and not is_splitk:
        raise ValueError("mock_gate_only requires k_batch > 1 (split-K)")
    if is_splitk:
        k_per_batch = model_dim // k_batch
        assert (
            model_dim % k_batch == 0
        ), f"model_dim={model_dim} not divisible by k_batch={k_batch}"
        assert (
            k_per_batch % tile_k == 0
        ), f"K_per_batch={k_per_batch} not divisible by tile_k={tile_k}"

        out_dtype = "bf16"
    else:
        k_per_batch = model_dim
    k_dim = k_per_batch

    if k_wave > 1:
        if k_dim % k_wave != 0:
            raise ValueError(f"model_dim={k_dim} not divisible by k_wave={k_wave}")
        klen = k_dim // k_wave
        if klen % tile_k != 0:
            raise ValueError(f"K per group={klen} not divisible by tile_k={tile_k}")
    else:
        klen = k_dim

    bytes_x_per_tile = int(tile_m) * int(tile_k) * int(a_elem_bytes)
    # For k_wave=1 this equals total_threads (unchanged behaviour).
    if bytes_x_per_tile % a_load_threads != 0:
        raise ValueError(
            f"tile_m*tile_k*elem_bytes must be divisible by {a_load_threads}"
        )
    bytes_per_thread_x = bytes_x_per_tile // a_load_threads

    lds_stride = tile_k

    _use_cshuffle_epilog = True

    need_fp4 = out_dtype == "fp4"
    need_fp8 = out_dtype == "fp8"
    need_quant = need_fp4 or need_fp8
    need_sort = need_quant

    # By-token A scales staged in LDS: each workgroup copies its tile_m rows of
    # e8m0 scales (k_in // 32 bytes per token) once, row-contiguous, into a
    # table carved from the ping arena's occupancy padding; the K loop reads it
    # with ds_read_b64 instead of a 16-row global gather per K step.
    a_scale_by_token_lds = bool(
        a_scale_by_token and use_async_copy and persist_m == 1
        and (model_dim // 32) % 16 == 0 and model_dim_pad == 0
    )
    as_lds_chunks = (model_dim // 32) // 16
    # 176 B rows (44 dwords): the 16 rows one ds_read_b64 touches fall on
    # distinct bank pairs; 16 B aligned for the dwordx4 fill.
    as_lds_stride_dw = (as_lds_chunks * 4) + 4
    as_lds_bytes = int(tile_m) * as_lds_stride_dw * 4
    fp4q_tag = "_fp4q" if need_fp4 else ""
    fp8q_tag = "_fp8q" if need_fp8 else ""
    sort_tag = "_sort" if need_sort else ""
    async_tag = "_async" if use_async_copy else ""
    sk_tag = f"_sk{k_batch}" if is_splitk else ""
    kw_tag = f"_kw{k_wave}" if k_wave > 1 else ""
    go_tag = "_go" if mock_gate_only else ""
    gui_tag = "_gui" if gate_up_interleave else ""
    as1_tag = "_as1" if a_scale_one else ""
    if a_scale_by_token:
        as1_tag += "_atok"
        if a_scale_by_token_lds:
            as1_tag += "_lds"
    xcd_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ""
    v2out_tag = "_v2out" if v2_output_layout else ""
    # Keep the historical name for silu; swiglu/situv2 get distinct symbols so
    # they cannot alias. SiTUv2 beta values are runtime kernel arguments and
    # therefore must not be part of the on-disk symbol/cache identity.
    act_tag = "" if act == "silu" else f"_{act}"
    heterogeneous_tag = f"_shared_fp8_e{shared_expert_id}" if heterogeneous_b else ""
    # Keep the existing MXFP4/FP8 DSV4 cache identity unchanged. The no-clamp
    # tag is HY4-specific; heterogeneous MXFP8 kernels use the v35 revision.
    shared_clamp_tag = "_shared_noclamp" if heterogeneous_b and not clamp_shared else ""
    # ABI v33 adds four runtime SiTUv2 beta scalars. Heterogeneous MXFP4 keeps
    # v34; v35 identifies the MXFP8 routed/shared K-offset implementation.
    kernel_version = (
        35 if heterogeneous_b and is_f8_b else (34 if heterogeneous_b else 33)
    )
    # The w1 cache policy changes the binary: name it (default b_nt=2, no policy
    # keeps the historical symbol) so a disk-cached kernel cannot alias another.
    bnt_tag = (f"_bnt{b_nt}" if b_nt != 2 else "") + (f"_bpol{b_pol}" if b_pol else "")
    if b_rsrc_uniform:
        if tile_m not in (32, 64):
            raise ValueError(f"b_nt bit 12 (uniform w1 descriptor) is for tile_m 32/64, got {tile_m}")
        bnt_tag += "_bru2"
    if b_pair:
        bnt_tag += "_pair"
    if b_ring3:
        bnt_tag += "_b3"
    module_name = (
        f"mfma_moe1_silu_mul_a{a_dtype}_w{b_dtype}_{out_s}"
        f"_t{tile_m}x{tile_n}x{tile_k}_pm{persist_m}{fp4q_tag}{fp8q_tag}{sort_tag}{async_tag}{sk_tag}{kw_tag}{go_tag}{gui_tag}{as1_tag}{xcd_tag}{act_tag}{v2out_tag}{heterogeneous_tag}{shared_clamp_tag}{bnt_tag}_v{kernel_version}"
    ).replace("-", "_")

    cshuffle_elem_bytes = 4 if need_quant else (4 if out_is_f32 else 2)
    single_x_bytes = int(tile_m) * int(lds_stride) * int(a_elem_bytes)
    x_region_bytes = k_wave * single_x_bytes
    lds_out_bytes = (
        cshuffle_elem_bytes * int(tile_m) * int(tile_n) if _use_cshuffle_epilog else 0
    )
    lds_tid_bytes = int(tile_m) * 4
    single_x_bytes if a_elem_bytes == 1 else (single_x_bytes // 2)

    GLOBAL_ALIGN = 1024
    std_pong = max(x_region_bytes, lds_out_bytes) + lds_tid_bytes
    std_ping = x_region_bytes
    std_pong_aligned = _al(std_pong, 128)
    std_total = _al(std_pong_aligned, GLOBAL_ALIGN) + _al(std_ping, 128)
    lds_limit = {"gfx950": 163840, "gfx942": 65536}.get(gpu_arch, 0)

    split_lds_out = (
        k_wave == 1
        and lds_limit > 0
        and lds_out_bytes > 0
        and std_total > lds_limit
        and num_waves >= 2
    )

    if split_lds_out:
        half_out_bytes = cshuffle_elem_bytes * int(tile_m) * (int(tile_n) // 2)
        pong_buffer_bytes = max(single_x_bytes, half_out_bytes)
        ping_buffer_bytes = max(single_x_bytes, half_out_bytes)
    else:
        pong_buffer_bytes = max(x_region_bytes, lds_out_bytes)
        ping_buffer_bytes = x_region_bytes

    def x_lds_elem():
        return default_f8_type()

    lds_pong_offset = 0
    lds_tid_offset_pong = _al(lds_pong_offset + pong_buffer_bytes, 4)
    pong_arena_bytes = lds_tid_offset_pong + lds_tid_bytes

    lds_ping_offset = 0
    ping_arena_bytes = lds_ping_offset + ping_buffer_bytes
    lds_as_offset_ping = _al(ping_arena_bytes, 16)
    if a_scale_by_token_lds:
        ping_arena_bytes = lds_as_offset_ping + as_lds_bytes

    # Reproduce the legacy two-arena occupancy padding exactly so total LDS
    # bytes (and thus waves/EU) are unchanged after the fly-smem migration.
    pong_field_bytes = _al(pong_arena_bytes, 128)
    ping_field_bytes = _al(ping_arena_bytes, 128)
    if waves_per_eu is not None and waves_per_eu >= 1:
        total_cu_lds = 160 * 1024
        min_lds = total_cu_lds // (waves_per_eu + 1) + 1
        cur_lds = pong_field_bytes + ping_field_bytes
        if cur_lds < min_lds:
            ping_field_bytes += min_lds - cur_lds

    kpack_bytes = 16
    out_elem_bytes = 4 if out_is_f32 else 2
    w_elem_bytes = 1
    w_elem_pack = 2 if is_f4_b else 1
    w_nbytes = (experts * (2 * inter_dim) * model_dim * w_elem_bytes) // w_elem_pack
    shared_w_nbytes = (2 * inter_dim) * model_dim
    bias_nbytes = experts * (2 * inter_dim) * 4

    e_vec_s1 = min(tile_n // 32, 8)
    if need_quant:
        e_vec_s1 = max(2, e_vec_s1)
    num_threads_per_quant_blk_s1 = 32 // e_vec_s1
    shuffle_dists_s1 = []
    sh_val = 1
    while sh_val < num_threads_per_quant_blk_s1:
        shuffle_dists_s1.append(sh_val)
        sh_val *= 2
    num_shuffle_steps_s1 = len(shuffle_dists_s1)

    pipe_m_repeat = tile_m // 16
    pipe_k_unroll = tile_k_bytes // 128
    pipe_k_unroll_packed = pipe_k_unroll // pack_K
    pipe_num_acc_n = n_per_wave // 16

    pipe_a_groups = []
    for mi in range(pipe_m_repeat):
        grp = []
        for k in range(pipe_k_unroll):
            grp.append((k, mi))
            if len(grp) == 2:
                pipe_a_groups.append(grp)
                grp = []
        if grp:
            pipe_a_groups.append(grp)

    pipe_b_loads = []
    for ku in range(pipe_k_unroll):
        for ni in range(pipe_num_acc_n):
            pipe_b_loads.append(("gate", ku, ni))
            if not mock_gate_only and not gate_up_interleave:
                pipe_b_loads.append(("up", ku, ni))

    pipe_num_acc_n_packed = pipe_num_acc_n // pack_N
    pipe_all_mfma = []
    for ku128 in range(pipe_k_unroll_packed):
        for ni_packed in range(pipe_num_acc_n_packed):
            for ikxdl in range(pack_K):
                for inxdl in range(pack_N):
                    k_idx = ku128 * pack_K + ikxdl
                    ni_idx = ni_packed * pack_N + inxdl
                    pipe_all_mfma.append((k_idx, ni_idx, ikxdl, inxdl, ku128))

    pipe_mfma_per_phase = max(1, len(pipe_all_mfma) // 4)
    pipe_n_phases = len(pipe_all_mfma) // pipe_mfma_per_phase

    a_groups_per_phase = (len(pipe_a_groups) + pipe_n_phases - 1) // pipe_n_phases
    pipe_phases = []
    mfma_i = 0
    a_i = 0
    for _p in range(pipe_n_phases):
        a_reads = []
        for _ in range(a_groups_per_phase):
            if a_i < len(pipe_a_groups):
                a_reads.extend(pipe_a_groups[a_i])
                a_i += 1
        phase = {
            "mfma": pipe_all_mfma[mfma_i : mfma_i + pipe_mfma_per_phase],
            "a_reads": a_reads,
            "b_loads": [],
            "has_scale": (_p == 0),
        }
        mfma_i += pipe_mfma_per_phase
        pipe_phases.append(phase)

    bi = 0
    for _p in range(1, pipe_n_phases):
        rem_b = len(pipe_b_loads) - bi
        rem_p = pipe_n_phases - _p
        n_b = (rem_b + rem_p - 1) // rem_p if rem_p > 0 else 0
        for _ in range(n_b):
            if bi < len(pipe_b_loads):
                pipe_phases[_p]["b_loads"].append(pipe_b_loads[bi])
                bi += 1

    pp_mfma = [p["mfma"] for p in pipe_phases]
    pp_a_reads = [p["a_reads"] for p in pipe_phases]
    pp_b_loads = [p["b_loads"] for p in pipe_phases]
    pp_has_scale = [p["has_scale"] for p in pipe_phases]

    fp4_ratio = 2 if a_dtype == "fp4" else 1
    gui_ratio = 1 if gate_up_interleave else 2

    if True:

        def _emit_moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
        ):

            tokens_in = fx.Index(i32_tokens_in)
            n_in = fx.Index(i32_n_in)
            k_in = fx.Index(i32_k_in)
            size_expert_ids_in = fx.Index(i32_size_expert_ids_in)
            # Runtime clamp bound for the activation.  Host passes the configured
            # swiglu_limit (7.0 default for swiglu) or +inf to disable clamping.
            # ``-lim`` is precomputed once; ``min(x, lim) == -max(-x, -lim)`` so
            # the kernel uses only the wrapped maximumf/negation ops.
            swiglu_neg_limit = -f32_swiglu_limit

            x_elem = default_f8_type()
            f32 = T.f32
            i32 = T.i32
            i64 = T.i64
            f32_t = fx.Numeric.from_ir_type(f32)
            i32_t = fx.Numeric.from_ir_type(i32)
            i64_t = fx.Numeric.from_ir_type(i64)
            vec4_f32 = T.vec(4, f32)
            vec16_elems = 16 if a_elem_bytes == 1 else 8

            acc_init = fx.full(4, 0.0, fx.Float32).ir_value()

            c_n_total = experts * (2 * inter_dim)
            b_layout = make_preshuffle_b_layout(
                c_n=c_n_total,
                c_k=k_in // b_byte_div,
                kpack_bytes=kpack_bytes,
                elem_bytes=b_elem_bytes,
            )
            layout_b = b_layout.layout_b
            shared_c_n_total = 2 * inter_dim
            shared_b_layout = make_preshuffle_b_layout(
                c_n=shared_c_n_total,
                c_k=k_in,
                kpack_bytes=kpack_bytes,
                elem_bytes=1,
            )
            shared_layout_b = shared_b_layout.layout_b

            sorted_m = size_expert_ids_in * sort_block_m
            layout_a_scale = make_preshuffle_scale_layout(c_mn=sorted_m, c_k=model_dim)
            layout_b_scale = make_preshuffle_scale_layout(c_mn=c_n_total, c_k=model_dim)

            eff_lds_stride = lds_stride
            eff_tile_k_bytes = tile_k_bytes
            if const_expr(use_async_copy and a_elem_vec_pack > 1):
                eff_lds_stride = lds_stride // a_elem_vec_pack
                eff_tile_k_bytes = tile_k_bytes // a_elem_vec_pack

            shape_lds = fx.make_shape(tile_m, eff_lds_stride)
            stride_lds = fx.make_stride(eff_lds_stride, 1)
            layout_lds = fx.make_layout(shape_lds, stride_lds)

            tx = gpu.thread_id("x")
            by = gpu.block_id("x")
            bx_persist = gpu.block_id("y")

            if const_expr(xcd_swizzle > 0):
                num_xcds = 8
                one = 1
                tile_n_idx = tile_n
                inter_pad_idx = 2 * inter_dim_pad
                if const_expr(mock_gate_only or gate_up_interleave):
                    grid_x = (n_in - inter_pad_idx + tile_n_idx - one) // tile_n_idx
                else:
                    two = 2
                    grid_x = (
                        (n_in - inter_pad_idx + two * tile_n_idx - one)
                        // tile_n_idx
                        // two
                    )
                persist_m_idx = persist_m
                grid_y = (size_expert_ids_in + persist_m_idx - one) // persist_m_idx
                linear_id = bx_persist * grid_x + by
                num_workgroups = grid_x * grid_y
                num_xcds_idx = num_xcds
                workgroups_per_xcd = num_workgroups // num_xcds_idx
                workgroup_id = (linear_id % num_xcds_idx) * workgroups_per_xcd + (
                    linear_id // num_xcds_idx
                )
                group_m = xcd_swizzle
                workgroups_per_group = group_m * grid_x
                group_id = workgroup_id // workgroups_per_group
                first_m = group_id * group_m
                remaining_m = grid_y - first_m
                group_size_m = (fx.Index(remaining_m) < group_m).select(
                    remaining_m, group_m
                )
                workgroup_in_group = workgroup_id % workgroups_per_group
                bx_persist = first_m + (workgroup_in_group % group_size_m)
                by = workgroup_in_group // group_size_m

            # The launcher pads grid.x to a multiple of 8 (XCD count) so that the
            # same-expert M-blocks at one N-tile land on one XCD under the
            # hardware round-robin order; the padding columns exit below.
            if const_expr(pad_gx_xcd):
                if const_expr(mock_gate_only or gate_up_interleave):
                    gx_real = (
                        n_in - 2 * inter_dim_pad + tile_n - 1
                    ) // tile_n
                else:
                    gx_real = (
                        (n_in - 2 * inter_dim_pad + 2 * tile_n - 1)
                        // tile_n
                        // 2
                    )

            by_n = by * tile_n

            k_base_idx = 0
            if const_expr(is_splitk):
                bz = gpu.block_id("z")
                k_base_idx = bz * k_dim

            k_blocks16 = eff_tile_k_bytes // 16
            layout_tx_wave_lane = fx.make_layout((num_waves_total, 64), stride=(64, 1))
            layout_lane16 = fx.make_layout((4, 16), stride=(16, 1))

            lds_out_elem_type = (
                fx.Float32
                if need_quant
                else (fx.BFloat16 if out_is_bf16 else fx.Float16)
            )

            # Two independent LDS arenas (ping/pong) as separate fly-shared byte
            # fields; sub-buffers are carved by recast_iter at the same byte
            # offsets the legacy allocator used, so the layout is unchanged.
            @fx.struct
            class _MoeGemm1Smem:
                pong: fx.Array[fx.Uint8, pong_field_bytes, 16]
                ping: fx.Array[fx.Uint8, ping_field_bytes, 16]

            _lds = fx.SharedAllocator().allocate(_MoeGemm1Smem).peek()
            lds_x_pong = _lds.pong.ptr
            lds_x_ping = _lds.ping.ptr
            base_ptr_pong = lds_x_pong
            base_ptr_ping = lds_x_ping
            if _use_cshuffle_epilog:
                lds_out = fx.recast_iter(lds_out_elem_type, lds_x_pong)
                lds_out_B = (
                    fx.recast_iter(lds_out_elem_type, lds_x_ping)
                    if split_lds_out
                    else None
                )
            else:
                lds_out = None
                lds_out_B = None
            lds_tid = fx.recast_iter(fx.Int32, lds_x_pong) + fx.Int64(
                lds_tid_offset_pong // 4
            )
            lds_as = None
            if const_expr(a_scale_by_token_lds):
                lds_as = fx.recast_iter(fx.Int32, lds_x_ping) + fx.Int64(
                    lds_as_offset_ping // 4
                )

            c_a_pack = int(a_elem_vec_pack)
            c_elem_bytes = int(a_elem_bytes)

            x_nbytes_idx = (tokens_in * k_in * c_elem_bytes) // c_a_pack
            x_nbytes_i32 = fx.Int32(x_nbytes_idx)
            x_rsrc = ptr_rsrc(arg_x, x_nbytes_i32)

            shared_w_rsrc = ptr_rsrc(arg_shared_w, shared_w_nbytes)

            numids_rsrc = ptr_rsrc(arg_num_valid_ids, fx.Int32(4))
            num_valid_i32 = buffer_ops.buffer_load(
                numids_rsrc, fx.Int32(0), vec_width=1, dtype=T.i32
            )
            if const_expr(b_rsrc_uniform):
                num_valid_i32 = fx.Int32(
                    rocdl.readfirstlane(T.i32, fx.Int32(num_valid_i32))
                )

            sx_rsrc = 1
            sw_rsrc = 1
            if const_expr(not a_scale_one):
                c32 = 32
                kblk = k_in // c32
                scale_rows = (sorted_m + 31) // 32 * 32
                if const_expr(a_scale_by_token):
                    # Row-major [tokens_in, kblk] e8m0 by token id: padding ids
                    # (token == tokens_in) fall past the bound and read 0.
                    scale_rows = tokens_in
                sx_nbytes_idx = scale_rows * kblk
                sx_nbytes_i32 = fx.Int32(sx_nbytes_idx)
                sx_rsrc = ptr_rsrc(arg_scale_x, sx_nbytes_i32)

            c32 = 32
            kblk_w = k_in // c32
            mn_w = experts * (2 * inter_dim)
            sw_nbytes_idx = mn_w * kblk_w
            sw_nbytes_i32 = fx.Int32(sw_nbytes_idx)
            sw_rsrc = ptr_rsrc(arg_scale_w, sw_nbytes_i32)
            shared_scale_rows = ((2 * inter_dim + 255) // 256) * 256
            shared_scale_cols = ((model_dim // 32 + 7) // 8) * 8
            shared_sw_nbytes_i32 = fx.Int32(shared_scale_rows * shared_scale_cols)
            shared_sw_rsrc = ptr_rsrc(arg_shared_scale_w, shared_sw_nbytes_i32)

            sorted_nbytes_idx = size_expert_ids_in * (sort_block_m * 4)
            sorted_nbytes_i32 = fx.Int32(sorted_nbytes_idx)
            sorted_rsrc = ptr_rsrc(arg_sorted_token_ids, sorted_nbytes_i32)
            sorted_w_rsrc = ptr_rsrc(arg_sorted_weights, sorted_nbytes_i32)

            eid_nbytes_idx = size_expert_ids_in * 4
            eid_nbytes_i32 = fx.Int32(eid_nbytes_idx)
            expert_rsrc = ptr_rsrc(arg_expert_ids, eid_nbytes_i32)
            bias_rsrc = ptr_rsrc(arg_bias, bias_nbytes) if enable_bias else None

            if const_expr(pad_gx_xcd):
                # Rotate the row's N-columns by (expert * gx_real) mod 8 so the
                # real columns of a row cover the XCDs as if experts were laid
                # out back to back (balanced across experts), while every
                # M-block of one expert keeps column n on the same XCD.
                # Below pad_min_tokens the launcher keeps grid.x = gx_real and
                # this mapping reduces to the identity (rot 0, modulus gx_real).
                gx_launch = (gx_real + 7) // 8 * 8
                e_row = buffer_ops.buffer_load(
                    expert_rsrc, bx_persist, vec_width=1, dtype=T.i32
                )
                if const_expr(b_rsrc_uniform):
                    e_row = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(e_row)))
                rot = (fx.Index(e_row) * gx_real) % 8
                if const_expr(pad_min_tokens > 0):
                    pad_on = fx.Index(tokens_in) >= pad_min_tokens
                    rot = pad_on.select(rot, 0)
                    gx_launch = pad_on.select(gx_launch, gx_real)
                by = (by + gx_launch - rot) % gx_launch
                by_valid = fx.Int32(by) < fx.Int32(gx_real)
                by_n = by * tile_n

            # #3476: pad group-N (= inter_dim/32) up to a multiple of 8 so it
            sorted_scale_cols = ((inter_dim // 32) + 7) // 8 * 8
            sorted_scale_cols_i32 = fx.Int32(sorted_scale_cols)
            sorted_scale_rsrc = None
            if const_expr(need_sort):
                sort_rows_idx = size_expert_ids_in * sort_block_m
                sort_padded_rows = (sort_rows_idx + 255) // 256 * 256
                sort_padded_cols = ((sorted_scale_cols + 7) // 8) * 8
                sort_scale_nbytes = fx.Int32(sort_padded_rows * sort_padded_cols)
                sorted_scale_rsrc = ptr_rsrc(arg_out_scale_sorted, sort_scale_nbytes)

            PERSIST_M = persist_m
            c_pm = fx.Index(PERSIST_M)
            # Per-iteration state, rebound by _persist_iter each pass so the
            # closures below see the current iteration's values.
            bx = bx_m = bx_m_i32 = blk_valid = None
            expert_i32 = expert_idx = exp_valid = is_shared_expert = None
            reuse_b = None
            row_lim_i32 = None

            def moe_gemm1_body(shared_b: bool = False, b_cm: int = b_nt):
                body_k_base_idx = k_base_idx
                body_lds_x_pong = lds_x_pong
                body_lds_x_ping = lds_x_ping
                body_b_has_full_operand = is_f8_b or shared_b
                body_b_load_mult = 2 if body_b_has_full_operand else 1
                body_vmcnt_before_barrier = (
                    tile_m // 32 // fp4_ratio
                    + tile_n // 32 * gui_ratio * body_b_load_mult
                )
                expert_off_idx = expert_idx * (2 * inter_dim)
                if const_expr(shared_b):
                    weight_expert_off_idx = fx.Index(0)
                    weight_scale_rsrc = shared_sw_rsrc
                else:
                    weight_expert_off_idx = expert_off_idx
                    weight_scale_rsrc = sw_rsrc

                def mixed_b_mfma(
                    a128,
                    b128,
                    acc,
                    opsel_a,
                    a_scale_val,
                    opsel_b,
                    b_scale_val,
                ):
                    return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        vec4_f32,
                        [
                            a128,
                            b128,
                            acc,
                            cbsz,
                            0 if shared_b else blgp,
                            opsel_a,
                            a_scale_val,
                            opsel_b,
                            b_scale_val,
                        ],
                    )

                # per-expert 64-bit re-base: 32-bit buffer voffset overflows when w1 > 4GB
                per_expert_w_bytes = w_nbytes // experts
                w_addr_i64 = fx.Int64(fx.ptrtoint(arg_w))
                expert_byte_off = fx.Int64(expert_idx * per_expert_w_bytes)
                w_rsrc_e = buffer_ops.create_buffer_resource_from_addr(
                    (w_addr_i64 + expert_byte_off).ir_value(),
                    num_records_bytes=per_expert_w_bytes,
                )

                x_load_bytes = 16
                num_x_loads = bytes_per_thread_x // x_load_bytes
                chunk_i32 = x_load_bytes // 4

                c_k_div4 = ((k_in // c_a_pack) * int(a_elem_bytes)) // 4
                tile_k_dwords = (int(tile_k) * int(a_elem_bytes)) // (
                    4 * int(a_elem_vec_pack)
                )
                layout_x_tile_div4 = fx.make_layout(
                    (tile_m, tile_k_dwords), stride=(tile_k_dwords, 1)
                )
                c_chunk_i32 = chunk_i32
                if const_expr(k_wave > 1):
                    x_load_tid = tx % a_load_threads
                else:
                    x_load_tid = tx
                tx_i32_base = x_load_tid * c_chunk_i32

                topk_i32 = fx.Int32(topk)
                mask24 = fx.Int32(0xFFFFFF)
                tokens_i32 = fx.Int32(tokens_in)

                def x_tile_chunk_coord_i32(i: int):
                    return tile_chunk_coord_i32(
                        tx_i32_base=tx_i32_base,
                        i=i,
                        total_threads=a_load_threads,
                        layout_tile_div4=layout_x_tile_div4,
                        chunk_i32=chunk_i32,
                    )

                def load_x(idx_i32):
                    idx_elem = idx_i32 if a_elem_bytes == 1 else (idx_i32 * 2)
                    return buffer_copy_gmem16_dwordx4(
                        buffer_ops,
                        elem_type=x_elem,
                        idx_i32=idx_elem,
                        rsrc=x_rsrc,
                        vec_elems=vec16_elems,
                    )

                x_row_base_div4 = []
                x_col_local_i32 = []
                x_row_local = []

                for i in range_constexpr(num_x_loads):
                    row_local, col_local_i32 = x_tile_chunk_coord_i32(i)
                    x_row_local.append(row_local)
                    x_col_local_i32.append(col_local_i32)

                    sorted_row_i = bx_m + row_local
                    fused_i = buffer_ops.buffer_load(
                        sorted_rsrc, sorted_row_i, vec_width=1, dtype=T.i32
                    )
                    fused_u = fx.Uint32(fused_i)
                    t_i32 = fused_u & fx.Uint32(mask24)
                    s_i32 = fused_u >> 24
                    t_valid = t_i32 < fx.Uint32(tokens_i32)
                    s_valid = s_i32 < fx.Uint32(topk_i32)
                    ts_valid = t_valid & s_valid
                    t_safe = ts_valid.select(t_i32, fx.Uint32(0))

                    t_idx = fx.Index(t_safe)
                    x_row_base_div4.append(t_idx * c_k_div4)

                def load_x_tile(base_k):
                    base_k_div4 = ((base_k // c_a_pack) * int(a_elem_bytes)) // 4
                    parts = []
                    for i in range_constexpr(num_x_loads):
                        idx_i32 = x_row_base_div4[i] + base_k_div4 + x_col_local_i32[i]
                        x_vec = load_x(idx_i32)
                        parts.append(fx.Vector(x_vec).bitcast(i32_t))
                    return parts

                coord_wl = idx2crd(fx.Int32(tx), layout_tx_wave_lane)
                wave_id = coord_wl[0]
                lane_id = coord_wl[1]
                coord_l16 = idx2crd(fx.Int32(lane_id), layout_lane16)
                lane_div_16 = coord_l16[0]
                lane_mod_16 = coord_l16[1]
                row_a_lds = lane_mod_16
                col_offset_base = lane_div_16 * 16

                if const_expr(k_wave > 1):
                    wave_k_id = wave_id // num_n_waves
                    body_k_base_idx = body_k_base_idx + wave_k_id * klen
                    grp_x_bytes = wave_k_id * single_x_bytes
                    pong_off = lds_pong_offset + grp_x_bytes
                    ping_off = lds_ping_offset + grp_x_bytes
                    body_lds_x_pong = base_ptr_pong + fx.Int64(pong_off)
                    body_lds_x_ping = base_ptr_ping + fx.Int64(ping_off)
                else:
                    wave_k_id = 0

                num_acc_n = n_per_wave // 16
                c_n_per_wave = n_per_wave
                wave_n_id = wave_id % num_waves
                n_tile_base = wave_n_id * c_n_per_wave

                gate_n_intra_list = []
                gate_n_blk_list = []
                up_n_intra_list = []
                up_n_blk_list = []
                col_g_list = []
                c_n0_static = experts * (2 * inter_dim) // 16
                layout_n_blk_intra = fx.make_layout((c_n0_static, 16), stride=(16, 1))
                inter_idx = inter_dim

                for i in range_constexpr(num_acc_n):
                    offset = i * 16
                    c_offset = offset
                    if const_expr(not gate_up_interleave):
                        col_g = by_n + n_tile_base + c_offset + lane_mod_16
                        col_g_list.append(col_g)

                    global_n = by_n + n_tile_base + c_offset + lane_mod_16
                    gate_row_w = global_n
                    gate_coord = idx2crd(fx.Int32(gate_row_w), layout_n_blk_intra)
                    gate_n_blk_list.append(gate_coord[0])
                    gate_n_intra_list.append(gate_coord[1])
                    if const_expr(not mock_gate_only and not gate_up_interleave):
                        up_row_w = gate_row_w + inter_idx
                        up_coord = idx2crd(fx.Int32(up_row_w), layout_n_blk_intra)
                        up_n_blk_list.append(up_coord[0])
                        up_n_intra_list.append(up_coord[1])

                if const_expr(gate_up_interleave):
                    gui_num_acc_n_out = num_acc_n // pack_N
                    for gui_i in range_constexpr(gui_num_acc_n_out):
                        gui_offset = gui_i * 16
                        gui_c_offset = gui_offset
                        gui_col_g = (
                            (by_n + n_tile_base) // 2 + gui_c_offset + lane_mod_16
                        )
                        col_g_list.append(gui_col_g)

                m_repeat = tile_m // 16
                k_unroll = tile_k_bytes // 128
                k_unroll_packed = k_unroll // pack_K
                m_repeat_packed = m_repeat // pack_M
                num_acc_n_packed = num_acc_n // pack_N

                K_per_ku = tile_k // k_unroll
                pad_k_elems = (
                    (model_dim_pad % tile_k)
                    if (not is_splitk and model_dim_pad > 0)
                    else 0
                )
                pad_ku_skip = pad_k_elems // K_per_ku
                tail_ku = k_unroll - pad_ku_skip
                tail_ku_packed = (
                    (tail_ku + pack_K - 1) // pack_K if pad_ku_skip > 0 else None
                )

                def load_b_packs_k64(base_k, ku: int, n_blk, n_intra):
                    c64 = 64
                    c1 = 1
                    k1 = lane_div_16
                    vec_elems = kpack_bytes // int(b_elem_bytes)

                    def load_cell(rsrc, b_layout_arg, elem_type, k0):
                        coord_pack = (
                            fx.Int32(n_blk),
                            fx.Int32(k0),
                            fx.Int32(k1),
                            fx.Int32(n_intra),
                            0,
                        )
                        idx_pack = crd2idx(coord_pack, b_layout_arg)
                        b16 = _buffer_load_vec(
                            buffer_ops,
                            rsrc,
                            idx_pack,
                            elem_type=elem_type,
                            vec_elems=vec_elems,
                            elem_bytes=b_elem_bytes,
                            offset_in_bytes=(b_elem_bytes == 1),
                            cache_modifier=b_cm,
                        )
                        b_i64x2 = fx.Vector(b16).bitcast(i64_t)
                        return (
                            b_i64x2[0],
                            b_i64x2[1],
                        )

                    routed_k0_base = base_k // c64 + (ku * b_cells_per_ku)
                    if const_expr(shared_b):
                        # ``base_k`` is expressed in routed-weight storage
                        # elements. Convert it back to the logical K offset
                        # before indexing the always-FP8 shared weights.
                        shared_k0_base = (base_k * b_byte_div) // c64
                        shared_k0_base += ku * 2
                        s0, s1 = load_cell(
                            shared_w_rsrc,
                            shared_layout_b,
                            default_f8_type(),
                            shared_k0_base,
                        )
                        s2, s3 = load_cell(
                            shared_w_rsrc,
                            shared_layout_b,
                            default_f8_type(),
                            shared_k0_base + c1,
                        )
                        return s0, s1, s2, s3

                    b0, b1 = load_cell(
                        w_rsrc_e, layout_b, w_elem_type(), routed_k0_base
                    )
                    if const_expr(is_f8_b):
                        b2, b3 = load_cell(
                            w_rsrc_e,
                            layout_b,
                            w_elem_type(),
                            routed_k0_base + c1,
                        )
                        return b0, b1, b2, b3
                    return b0, b1

                def load_b_tile(base_k, ku_limit=k_unroll):
                    """Load B tiles -> (gate_b_tile, up_b_tile); up is None for
                    interleave/mock. Tile entry (packs0..3); packs2/3 fp8-B only."""
                    gate_b_tile = []
                    up_b_tile = (
                        [] if (not mock_gate_only and not gate_up_interleave) else None
                    )
                    for ku in range_constexpr(ku_limit):
                        g_packs0, g_packs1, g_packs2, g_packs3 = [], [], [], []
                        u_packs0, u_packs1, u_packs2, u_packs3 = [], [], [], []
                        for ni in range_constexpr(num_acc_n):
                            gb = load_b_packs_k64(
                                base_k, ku, gate_n_blk_list[ni], gate_n_intra_list[ni]
                            )
                            g_packs0.append(gb[0])
                            g_packs1.append(gb[1])
                            if const_expr(body_b_has_full_operand):
                                g_packs2.append(gb[2])
                                g_packs3.append(gb[3])
                            if const_expr(
                                not mock_gate_only and not gate_up_interleave
                            ):
                                ub = load_b_packs_k64(
                                    base_k, ku, up_n_blk_list[ni], up_n_intra_list[ni]
                                )
                                u_packs0.append(ub[0])
                                u_packs1.append(ub[1])
                                if const_expr(body_b_has_full_operand):
                                    u_packs2.append(ub[2])
                                    u_packs3.append(ub[3])
                        gate_b_tile.append((g_packs0, g_packs1, g_packs2, g_packs3))
                        if const_expr(not mock_gate_only and not gate_up_interleave):
                            up_b_tile.append((u_packs0, u_packs1, u_packs2, u_packs3))
                    return gate_b_tile, up_b_tile

                scale_lane_elem = (
                    lane_div_16 * layout_b_scale.stride_klane + lane_mod_16
                )

                gate_scale_bases = []
                up_scale_bases = []
                for ni in range_constexpr(num_acc_n_packed):
                    col_base = by_n + n_tile_base + (ni * 16 * pack_N)
                    gate_mni = (weight_expert_off_idx + col_base) // 32
                    gate_scale_bases.append(
                        gate_mni * layout_b_scale.stride_n0 + scale_lane_elem
                    )
                    if const_expr(not mock_gate_only and not gate_up_interleave):
                        up_mni = (weight_expert_off_idx + inter_idx + col_base) // 32
                        up_scale_bases.append(
                            up_mni * layout_b_scale.stride_n0 + scale_lane_elem
                        )

                if const_expr(not a_scale_one and not a_scale_by_token):
                    a_scale_bases = []
                    for mi in range_constexpr(m_repeat_packed):
                        a_mni = mi + bx_m // scale_mn_pack // 16
                        a_scale_bases.append(
                            a_mni * layout_a_scale.stride_n0 + scale_lane_elem
                        )
                if const_expr(a_scale_by_token):
                    # By-token A scales: lane (klane, r16) of packed row group mi
                    # needs e8m0 bytes of rows m0 = 32*mi + r16 and m1 = m0 + 16
                    # at scale columns 8*k1 + klane (kpack 0) and 8*k1 + 4 + klane
                    # (kpack 1), packed as [m0k0, m1k0, m0k1, m1k1] -- the
                    # preshuffled dword the sorted layout holds.  One 8-byte load
                    # per row covers both kpacks.
                    kblk_dw = (k_in // 32) // 4
                    a_tok_bases = []
                    for mi in range_constexpr(m_repeat_packed):
                        for mh in range_constexpr(scale_mn_pack):
                            srow = bx_m + mi * 32 + mh * 16 + lane_mod_16
                            fused_s = buffer_ops.buffer_load(
                                sorted_rsrc, srow, vec_width=1, dtype=T.i32
                            )
                            tok_s = fx.Uint32(fused_s) & fx.Uint32(mask24)
                            tok_ok = tok_s < fx.Uint32(tokens_i32)
                            tok_s = tok_ok.select(tok_s, fx.Uint32(tokens_i32))
                            a_tok_bases.append(fx.Index(tok_s) * kblk_dw)
                    a_tok_shift = fx.Uint32(fx.Int32(lane_div_16) * 8)
                    if const_expr(a_scale_by_token_lds):
                        a_tok_lds = []
                        for mi in range_constexpr(m_repeat_packed):
                            for mh in range_constexpr(scale_mn_pack):
                                lrow = fx.Int32(mi * 32 + mh * 16) + fx.Int32(
                                    lane_mod_16
                                )
                                a_tok_lds.append(lrow * as_lds_stride_dw)

                def fill_a_scale_lds_issue():
                    """Issue the row-contiguous dwordx4 loads of this tile's scales."""
                    n_items = int(tile_m) * as_lds_chunks
                    fills = []
                    for it in range_constexpr((n_items + total_threads - 1) // total_threads):
                        base = it * total_threads
                        rem = n_items - base
                        if const_expr(rem >= total_threads):
                            item = fx.Int32(tx) + fx.Int32(base)
                        else:
                            # Surplus lanes repeat an item: same data, same slot.
                            item = (fx.Int32(tx) % fx.Int32(rem)) + fx.Int32(base)
                        row = item // fx.Int32(as_lds_chunks)
                        ch = item % fx.Int32(as_lds_chunks)
                        fused_f = buffer_ops.buffer_load(
                            sorted_rsrc, fx.Index(bx_m) + fx.Index(row),
                            vec_width=1, dtype=T.i32
                        )
                        tok_f = fx.Uint32(fused_f) & fx.Uint32(mask24)
                        tok_okf = tok_f < fx.Uint32(tokens_i32)
                        tok_f = tok_okf.select(tok_f, fx.Uint32(tokens_i32))
                        v = buffer_ops.buffer_load(
                            sx_rsrc,
                            fx.Index(tok_f) * kblk_dw + fx.Index(ch) * 4,
                            vec_width=4,
                            dtype=T.i32,
                            cache_modifier=0,
                        )
                        fills.append((row * as_lds_stride_dw + ch * 4, v))
                    return fills

                def fill_a_scale_lds_store(fills):
                    for off, v in fills:
                        fx.ptr_store(fx.Vector(v), lds_as + off)

                def load_a_scale_dword(mi, k_off_dw, from_lds=True):
                    """A-scale dword (pre-rearrange) for packed row group mi at the
                    preshuffled K offset k_off_dw (dwords, a multiple of stride_k0)."""
                    if const_expr(not a_scale_by_token):
                        return buffer_ops.buffer_load(
                            sx_rsrc,
                            a_scale_bases[mi] + k_off_dw,
                            vec_width=1,
                            dtype=T.i32,
                            cache_modifier=0,
                        )
                    # k1 = k_off_dw // 64; dword offset of byte 8*k1 = 2*k1.
                    # Returned raw (one 8-byte load per row); the byte combine
                    # waits until the MFMA consumes it (a_scale_value), so the
                    # vmcnt wait it needs does not drain the B loads issued
                    # after it.
                    k_dw = k_off_dw // 32
                    raw = []
                    if const_expr(a_scale_by_token_lds and from_lds):
                        for mh in range_constexpr(scale_mn_pack):
                            raw.append(
                                fx.ptr_load(
                                    lds_as
                                    + (a_tok_lds[mi * scale_mn_pack + mh] + fx.Int32(k_dw)),
                                    result_type=fx.Vector.make_type(2, fx.Int32),
                                )
                            )
                        return tuple(raw)
                    for mh in range_constexpr(scale_mn_pack):
                        raw.append(
                            buffer_ops.buffer_load(
                                sx_rsrc,
                                a_tok_bases[mi * scale_mn_pack + mh] + k_dw,
                                vec_width=2,
                                dtype=T.i32,
                                cache_modifier=0,
                            )
                        )
                    return tuple(raw)

                def a_scale_pack(s):
                    """Tile entry for an A-scale dword (by-token: the raw loads)."""
                    if const_expr(a_scale_by_token):
                        return s
                    return fx.Vector.from_elements([s], i32_t)

                def a_scale_value(entry):
                    """The i32 scale operand the MFMA takes, from a tile entry."""
                    if const_expr(not a_scale_by_token):
                        return fx.Vector(entry)[0]
                    parts = []
                    for mh in range_constexpr(scale_mn_pack):
                        vv = fx.Vector(entry[mh])
                        lo = (fx.Uint32(vv[0]) >> a_tok_shift) & fx.Uint32(0xFF)
                        hi = (fx.Uint32(vv[1]) >> a_tok_shift) & fx.Uint32(0xFF)
                        parts.append((lo, hi))
                    (l0, h0), (l1, h1) = parts[0], parts[1]
                    r = (
                        l0
                        | (l1 << fx.Uint32(8))
                        | (h0 << fx.Uint32(16))
                        | (h1 << fx.Uint32(24))
                    )
                    return fx.Int32(r).ir_value()

                c16_idx = 16
                c2_idx = 2
                scale_mask_lo = fx.Int32(0xFF)

                m_half_idx = fx.Int32(0)
                m_half_i32 = fx.Int32(0)
                scale_shift = fx.Int32(0)
                scale_shift_hi = fx.Int32(0)
                n_half_idx = fx.Int32(0)
                n_half_i32 = fx.Int32(0)
                bscale_shift = fx.Int32(0)
                bscale_shift_hi = fx.Int32(0)
                if const_expr(pack_M < scale_mn_pack):
                    m_half_idx = (bx_m // c16_idx) % c2_idx
                    m_half_i32 = fx.Int32(m_half_idx)
                    scale_shift = m_half_i32 * 8
                    scale_shift_hi = scale_shift + 16

                if const_expr(pack_N < scale_mn_pack):
                    n_half_idx = (n_tile_base // c16_idx) % c2_idx
                    n_half_i32 = fx.Int32(n_half_idx)
                    bscale_shift = n_half_i32 * 8
                    bscale_shift_hi = bscale_shift + 16

                def rearrange_a_scale(raw_i32):
                    """Rearrange scale bytes for pack_M=1: extract m_half's k0,k1 bytes."""
                    if const_expr(pack_M >= scale_mn_pack):
                        return raw_i32
                    u = fx.Uint32(raw_i32)
                    b_k0 = (u >> scale_shift) & scale_mask_lo
                    b_k1 = (u >> scale_shift_hi) & scale_mask_lo
                    return (b_k0 | (b_k1 << fx.Uint32(8))).ir_value()

                def rearrange_b_scale(raw_i32):
                    """Rearrange scale bytes for pack_N=1: extract n_half's k0,k1 bytes."""
                    if const_expr(pack_N >= scale_mn_pack):
                        return raw_i32
                    u = fx.Uint32(raw_i32)
                    b_k0 = (u >> bscale_shift) & scale_mask_lo
                    b_k1 = (u >> bscale_shift_hi) & scale_mask_lo
                    return (b_k0 | (b_k1 << fx.Uint32(8))).ir_value()

                if const_expr(a_scale_one):
                    as1_const = fx.Int32(0x7F7F7F7F)
                    as1_vec = fx.Vector.from_elements([as1_const], i32_t)

                def prefetch_ab_scale_tile(
                    base_k, ku_packed_limit=k_unroll_packed, a_from_lds=True
                ):
                    a_scale_tile = []
                    gate_b_scale = []
                    up_b_scale = (
                        [] if (not mock_gate_only and not gate_up_interleave) else None
                    )
                    for ku in range_constexpr(ku_packed_limit):
                        k_off = (ku + base_k) * layout_b_scale.stride_k0
                        for mi in range_constexpr(m_repeat_packed):
                            if const_expr(a_scale_one):
                                a_scale_tile.append(as1_vec)
                            else:
                                s = load_a_scale_dword(mi, k_off, a_from_lds)
                                s = rearrange_a_scale(s)
                                a_scale_tile.append(a_scale_pack(s))
                        for ni in range_constexpr(num_acc_n_packed):
                            gs = buffer_ops.buffer_load(
                                weight_scale_rsrc,
                                gate_scale_bases[ni] + k_off,
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=0,
                            )
                            gs = rearrange_b_scale(gs)
                            gate_b_scale.append(fx.Vector.from_elements([gs], i32_t))
                            if const_expr(
                                not mock_gate_only and not gate_up_interleave
                            ):
                                us = buffer_ops.buffer_load(
                                    weight_scale_rsrc,
                                    up_scale_bases[ni] + k_off,
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=0,
                                )
                                us = rearrange_b_scale(us)
                                up_b_scale.append(fx.Vector.from_elements([us], i32_t))
                    return [a_scale_tile, gate_b_scale, up_b_scale]

                lds_base_zero = 0

                def store_x_tile_to_lds(vec_x_in_parts, lds_buffer):
                    for i in range_constexpr(num_x_loads):
                        row_local = x_row_local[i]
                        col_local_i32 = x_col_local_i32[i]
                        if const_expr(x_load_bytes == 16):
                            lds_store_16b_xor16(
                                lds_ptr=lds_buffer,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base_zero,
                                vec_part_i32x4=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )

                if const_expr(use_async_copy):
                    dma_bytes = 16
                    wave_size = 64
                    eff_bytes_per_buffer = (
                        int(tile_m) * int(eff_lds_stride) * int(a_elem_bytes)
                    )
                    # A-LDS buffer with a_load_threads (== total_threads at k_wave=1).
                    num_dma_loads = max(
                        1, eff_bytes_per_buffer // (a_load_threads * dma_bytes)
                    )

                    def dma_x_tile_to_lds(base_k, lds_buffer):
                        c4_idx = 4
                        base_k_div4 = ((base_k // c_a_pack) * int(elem_bytes)) // 4

                        lds_ptr_i64 = None
                        for i in range_constexpr(num_dma_loads):
                            row_local_i = x_row_local[i]
                            col_local_i32_i = x_col_local_i32[i]
                            col_local_sw = swizzle_xor16(
                                row_local_i, col_local_i32_i * c4_idx, k_blocks16
                            )
                            row_k_dw = x_row_base_div4[i] + base_k_div4
                            global_byte_idx = row_k_dw * c4_idx + col_local_sw
                            global_offset = fx.Int32(global_byte_idx)

                            if const_expr(i == 0):
                                lds_addr = fx.ptrtoint(lds_buffer) + wave_n_id * (
                                    wave_size * dma_bytes
                                )
                                lds_ptr_i64 = rocdl.readfirstlane(
                                    T.i64, fx.Int64(lds_addr)
                                )
                            else:
                                lds_ptr_i64 = lds_ptr_i64 + fx.Int64(
                                    a_load_threads * dma_bytes
                                )

                            lds_ptr = fx.to_llvm_ptr(
                                fx.inttoptr(
                                    fx.PointerType.get(T.i8, fx.AddressSpace.Shared),
                                    lds_ptr_i64,
                                )
                            )

                            rocdl.raw_ptr_buffer_load_lds(
                                x_rsrc,
                                lds_ptr,
                                fx.Int32(dma_bytes),
                                global_offset,
                                fx.Int32(0),
                                fx.Int32(0),
                                fx.Int32(0),
                            )

                    def prefetch_x_to_lds(base_k, lds_buffer):
                        dma_x_tile_to_lds(base_k, lds_buffer)

                def lds_load_packs_k64(curr_row_a_lds, col_base, lds_buffer):
                    col_base_swz_bytes = swizzle_xor16(
                        curr_row_a_lds, col_base, k_blocks16
                    )
                    col_base_swz = (
                        col_base_swz_bytes
                        if elem_bytes == 1
                        else (col_base_swz_bytes // 2)
                    )
                    idx_a16 = crd2idx(
                        [fx.Int32(curr_row_a_lds), fx.Int32(col_base_swz)], layout_lds
                    )
                    loaded_u8 = fx.ptr_load(
                        fx.recast_iter(fx.Uint8, lds_buffer) + fx.Int64(idx_a16),
                        result_type=fx.Vector.make_type(16, fx.Uint8),
                    )
                    a_i64x2 = fx.Vector(loaded_u8).bitcast(fx.Int64)
                    a0 = a_i64x2[0]
                    a1 = a_i64x2[1]
                    return a0, a1

                def prefetch_full_a_from_lds(lds_buffer, ku_limit=k_unroll):
                    """Load entire A tile from LDS into registers before compute."""
                    a_regs = []
                    for k_idx in range_constexpr(ku_limit):
                        col_base = col_offset_base + (k_idx * 128) // a_elem_vec_pack
                        for mi_idx in range_constexpr(m_repeat):
                            mi_val = mi_idx * 16
                            curr_row = row_a_lds + mi_val
                            a0, a1 = lds_load_packs_k64(curr_row, col_base, lds_buffer)
                            if const_expr(is_f8_a):
                                a2, a3 = lds_load_packs_k64(
                                    curr_row, col_base + 64, lds_buffer
                                )
                                a_regs.append((a0, a1, a2, a3))
                            else:
                                a_regs.append((a0, a1))
                    return a_regs

                def compute_tile(
                    acc_gate_in,
                    acc_up_in,
                    gate_b_tile_in,
                    up_b_tile_in,
                    a_tile_regs,
                    a_scale=None,
                    gate_b_scale=None,
                    up_b_scale=None,
                    *,
                    prefetch_epilogue=False,
                    ku_count=k_unroll,
                ):
                    gate_list = list(acc_gate_in)
                    single_b = mock_gate_only or gate_up_interleave
                    up_list = None if single_b else list(acc_up_in)
                    epilogue_pf = None
                    bias_pf = None
                    if const_expr(prefetch_epilogue):
                        if const_expr(enable_bias):
                            if const_expr(gate_up_interleave):
                                bias_pf = []
                                for ni in range_constexpr(num_acc_n):
                                    logical_col = (
                                        (by_n + n_tile_base) // 2
                                        + ((ni // 2) * 16)
                                        + lane_mod_16
                                    )
                                    up_off = inter_idx if (ni % 2 == 1) else 0
                                    bias_offset = expert_off_idx + up_off + logical_col
                                    bias_pf.append(
                                        load_bias_scalar(bias_rsrc, bias_offset)
                                    )
                            else:
                                gate_bias_pf = []
                                up_bias_pf = (
                                    [] if const_expr(not mock_gate_only) else None
                                )
                                for ni in range_constexpr(num_acc_n):
                                    global_n = (
                                        by_n + n_tile_base + (ni * 16) + lane_mod_16
                                    )
                                    gate_bias_pf.append(
                                        load_bias_scalar(
                                            bias_rsrc, expert_off_idx + global_n
                                        )
                                    )
                                    if const_expr(not mock_gate_only):
                                        up_bias_pf.append(
                                            load_bias_scalar(
                                                bias_rsrc,
                                                expert_off_idx + inter_idx + global_n,
                                            )
                                        )
                                bias_pf = (gate_bias_pf, up_bias_pf)
                        tw_pf = None
                        if const_expr(doweight_stage1):
                            tw_pf = []
                            lane_div_16_mul4_pf = lane_div_16 * 4
                            ii_idx_list_pf = list(range(4))
                            for mi in range_constexpr(m_repeat):
                                mi_base_pf = mi * 16
                                for ii in range_constexpr(4):
                                    row_off_pf = (
                                        lane_div_16_mul4_pf + ii_idx_list_pf[ii]
                                    )
                                    sorted_row_pf = bx_m + mi_base_pf + row_off_pf
                                    tw_pf.append(
                                        buffer_ops.buffer_load(
                                            sorted_w_rsrc,
                                            sorted_row_pf,
                                            vec_width=1,
                                            dtype=f32,
                                        )
                                    )
                        epilogue_pf = (None, tw_pf, bias_pf)

                    c0_i64 = fx.Int64(0)

                    def pack_i64x4_to_i32x8(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)

                    eff_packed = (ku_count + pack_K - 1) // pack_K
                    for ku128 in range_constexpr(eff_packed):
                        for ni in range_constexpr(num_acc_n_packed):
                            gate_bs_i32 = gate_b_scale[ku128 * num_acc_n_packed + ni]
                            gate_bs_val = fx.Vector(gate_bs_i32)[0]
                            if const_expr(not single_b):
                                up_bs_i32 = up_b_scale[ku128 * num_acc_n_packed + ni]
                                up_bs_val = fx.Vector(up_bs_i32)[0]
                            for ikxdl in range_constexpr(pack_K):
                                k_idx = ku128 * pack_K + ikxdl
                                if const_expr(k_idx < ku_count):
                                    gate_bp = gate_b_tile_in[k_idx]
                                    if const_expr(not single_b):
                                        up_bp = up_b_tile_in[k_idx]
                                    for inxdl in range_constexpr(pack_N):
                                        ni_idx = ni * pack_N + inxdl
                                        if const_expr(body_b_has_full_operand):
                                            gb128 = pack_i64x4_to_i32x8(
                                                gate_bp[0][ni_idx],
                                                gate_bp[1][ni_idx],
                                                gate_bp[2][ni_idx],
                                                gate_bp[3][ni_idx],
                                            )
                                        else:
                                            gb128 = pack_i64x4_to_i32x8(
                                                gate_bp[0][ni_idx],
                                                gate_bp[1][ni_idx],
                                                c0_i64,
                                                c0_i64,
                                            )
                                        if const_expr(not single_b):
                                            if const_expr(body_b_has_full_operand):
                                                ub128 = pack_i64x4_to_i32x8(
                                                    up_bp[0][ni_idx],
                                                    up_bp[1][ni_idx],
                                                    up_bp[2][ni_idx],
                                                    up_bp[3][ni_idx],
                                                )
                                            else:
                                                ub128 = pack_i64x4_to_i32x8(
                                                    up_bp[0][ni_idx],
                                                    up_bp[1][ni_idx],
                                                    c0_i64,
                                                    c0_i64,
                                                )
                                        for mi in range_constexpr(m_repeat_packed):
                                            a_scale_i32 = a_scale[
                                                ku128 * m_repeat_packed + mi
                                            ]
                                            a_scale_val = a_scale_value(a_scale_i32)
                                            for imxdl in range_constexpr(pack_M):
                                                mi_idx = mi * pack_M + imxdl
                                                a_reg_idx = k_idx * m_repeat + mi_idx
                                                if const_expr(is_f8_a):
                                                    a0, a1, a2, a3 = a_tile_regs[
                                                        a_reg_idx
                                                    ]
                                                    a128 = pack_i64x4_to_i32x8(
                                                        a0, a1, a2, a3
                                                    )
                                                else:
                                                    a0, a1 = a_tile_regs[a_reg_idx]
                                                    a128 = pack_i64x4_to_i32x8(
                                                        a0, a1, c0_i64, c0_i64
                                                    )
                                                acc_idx = mi_idx * num_acc_n + ni_idx
                                                gate_list[acc_idx] = mixed_b_mfma(
                                                    a128,
                                                    gb128,
                                                    gate_list[acc_idx],
                                                    ikxdl * pack_M + imxdl,
                                                    a_scale_val,
                                                    ikxdl * pack_N + inxdl,
                                                    gate_bs_val,
                                                )
                                                if const_expr(not single_b):
                                                    up_list[acc_idx] = mixed_b_mfma(
                                                        a128,
                                                        ub128,
                                                        up_list[acc_idx],
                                                        ikxdl * pack_M + imxdl,
                                                        a_scale_val,
                                                        ikxdl * pack_N + inxdl,
                                                        up_bs_val,
                                                    )
                    return gate_list, up_list, epilogue_pf

                def load_a_subtile(k_idx, mi_idx, lds_buffer):
                    """Load a single A sub-tile from LDS (one ds_read)."""
                    col_base = col_offset_base + (k_idx * 128) // a_elem_vec_pack
                    mi_val = mi_idx * 16
                    curr_row = row_a_lds + mi_val
                    a0, a1 = lds_load_packs_k64(curr_row, col_base, lds_buffer)
                    if const_expr(is_f8_a):
                        a2, a3 = lds_load_packs_k64(curr_row, col_base + 64, lds_buffer)
                        return (a0, a1, a2, a3)
                    else:
                        return (a0, a1)

                single_b_pipe = mock_gate_only or gate_up_interleave

                def compute_bmajor_mfma_phase(
                    all_a_tiles,
                    gate_b_single,
                    up_b_single,
                    a_scale_vals,
                    gate_bs_val,
                    up_bs_val,
                    gate_list,
                    up_list,
                    k_idx,
                    ni_idx,
                    ikxdl,
                    inxdl,
                ):
                    """B-major MFMA: fix one B (ni), cycle all A tiles (mi).

                    Packs B once and reuses across all mi iterations.
                    A tiles come from LDS (already available, no VMEM wait).

                    all_a_tiles: flat list indexed by [k*m_repeat + mi].
                    gate_b_single/up_b_single: (b0,b1) fp4 or (b0,b1,b2,b3) fp8 for
                      one ni; up is None under _single_b_pipe.
                    a_scale_vals: list of A scale scalars indexed by mi_packed.
                    """
                    c0_i64 = fx.Int64(0)

                    def pack(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)

                    def pack_b(b_single):
                        if const_expr(body_b_has_full_operand):
                            return pack(
                                b_single[0], b_single[1], b_single[2], b_single[3]
                            )
                        return pack(b_single[0], b_single[1], c0_i64, c0_i64)

                    gb128 = pack_b(gate_b_single)
                    if const_expr(not single_b_pipe):
                        ub128 = pack_b(up_b_single)

                    for mi_p in range_constexpr(m_repeat_packed):
                        a_scale_val = a_scale_vals[mi_p]
                        for imxdl in range_constexpr(pack_M):
                            mi_idx = mi_p * pack_M + imxdl
                            a_reg = all_a_tiles[k_idx * m_repeat + mi_idx]

                            if const_expr(is_f8_a):
                                a128 = pack(a_reg[0], a_reg[1], a_reg[2], a_reg[3])
                            else:
                                a128 = pack(a_reg[0], a_reg[1], c0_i64, c0_i64)

                            acc_idx = mi_idx * num_acc_n + ni_idx
                            gate_list[acc_idx] = mixed_b_mfma(
                                a128,
                                gb128,
                                gate_list[acc_idx],
                                ikxdl * pack_M + imxdl,
                                a_scale_val,
                                ikxdl * pack_N + inxdl,
                                gate_bs_val,
                            )
                            if const_expr(not single_b_pipe):
                                up_list[acc_idx] = mixed_b_mfma(
                                    a128,
                                    ub128,
                                    up_list[acc_idx],
                                    ikxdl * pack_M + imxdl,
                                    a_scale_val,
                                    ikxdl * pack_N + inxdl,
                                    up_bs_val,
                                )

                def interleaved_half(
                    lds_read,
                    lds_write,
                    next_k_dma_py,
                    next_k_load,
                    prev_a_tile,
                    prev_gate_w,
                    prev_up_w,
                    prev_a_scale,
                    prev_gate_bs,
                    prev_up_bs,
                    acc_gate,
                    acc_up,
                    b_ahead=0,
                ):
                    """One flatmm-style interleaved half-iteration (deep pipeline).

                    Generalized for arbitrary m_repeat (block_m=32, 64, ...).
                    DMA targets lds_write (OTHER buffer) while ds_read uses
                    lds_read (already DMA'd in previous half).

                    Interleaving schedule (per half):
                      Phase 0: scale VMEM + 2 ds_read(A) -> 4 MFMA(prev)
                      Phase 1..N: B VMEM(distributed) + 2 ds_read(A, if avail) -> 4 MFMA(prev)
                      Phase N+1..: remaining B VMEM -> 4 MFMA(prev)
                    """
                    abs_k = body_k_base_idx + next_k_load
                    # b_ahead > 0 (three-stage ring): B runs one tile further ahead than A and the scales.
                    bk = ((abs_k + b_ahead) if b_ahead else abs_k) // b_byte_div
                    sk = abs_k // (pack_K * 128)
                    k_off = sk * layout_b_scale.stride_k0

                    rocdl.sched_barrier(0)
                    if const_expr(heterogeneous_b and use_async_copy):
                        barrier(vmcnt=0)
                    else:
                        rocdl.s_waitcnt(body_vmcnt_before_barrier)
                        barrier()
                    rocdl.sched_barrier(0)

                    abs_k_dma = body_k_base_idx + next_k_dma_py
                    if const_expr(use_async_copy and next_k_dma_py < int(k_dim)):
                        prefetch_x_to_lds(abs_k_dma, lds_write)
                    if const_expr(not use_async_copy):
                        x_regs = load_x_tile(abs_k_dma)

                    prev_asvs = []
                    for i_as in range_constexpr(len(prev_a_scale)):
                        prev_asvs.append(a_scale_value(prev_a_scale[i_as]))
                    prev_gsv_list = []
                    for i_gs in range_constexpr(len(prev_gate_bs)):
                        prev_gsv_list.append(fx.Vector(prev_gate_bs[i_gs])[0])
                    if const_expr(not single_b_pipe):
                        prev_usv_list = []
                        for i_us in range_constexpr(len(prev_up_bs)):
                            prev_usv_list.append(fx.Vector(prev_up_bs[i_us])[0])

                    a_all = {}
                    b_gate_all = {}
                    b_up_all = {}

                    for _p in range_constexpr(pipe_n_phases):
                        if const_expr(pp_has_scale[_p]):
                            new_as_list = []
                            new_gs_list = []
                            new_us_list = [] if const_expr(not single_b_pipe) else None
                            for ku_s in range_constexpr(k_unroll_packed):
                                ku_off = k_off + ku_s * layout_b_scale.stride_k0
                                for mi_p in range_constexpr(m_repeat_packed):
                                    if const_expr(a_scale_one):
                                        new_as_list.append(as1_const)
                                    else:
                                        raw_as = load_a_scale_dword(mi_p, ku_off)
                                        new_as_list.append(rearrange_a_scale(raw_as))
                                for gs_ni in range_constexpr(num_acc_n_packed):
                                    gs_raw = buffer_ops.buffer_load(
                                        weight_scale_rsrc,
                                        gate_scale_bases[gs_ni] + ku_off,
                                        vec_width=1,
                                        dtype=T.i32,
                                        cache_modifier=0,
                                    )
                                    new_gs_list.append(rearrange_b_scale(gs_raw))
                                if const_expr(not single_b_pipe):
                                    for us_ni in range_constexpr(num_acc_n_packed):
                                        us_raw = buffer_ops.buffer_load(
                                            weight_scale_rsrc,
                                            up_scale_bases[us_ni] + ku_off,
                                            vec_width=1,
                                            dtype=T.i32,
                                            cache_modifier=0,
                                        )
                                        new_us_list.append(rearrange_b_scale(us_raw))

                        for b_j in range_constexpr(len(pp_b_loads[_p])):
                            b_type, b_ku, b_ni = pp_b_loads[_p][b_j]
                            if const_expr(b_type == "gate"):
                                b_gate_all[(b_ku, b_ni)] = load_b_packs_k64(
                                    bk,
                                    b_ku,
                                    gate_n_blk_list[b_ni],
                                    gate_n_intra_list[b_ni],
                                )
                            else:
                                b_up_all[(b_ku, b_ni)] = load_b_packs_k64(
                                    bk,
                                    b_ku,
                                    up_n_blk_list[b_ni],
                                    up_n_intra_list[b_ni],
                                )

                        rocdl.sched_barrier(0)
                        for a_j in range_constexpr(len(pp_a_reads[_p])):
                            ak, ami = pp_a_reads[_p][a_j]
                            a_all[(ak, ami)] = load_a_subtile(
                                ak,
                                ami,
                                lds_read,
                            )
                        rocdl.sched_barrier(0)

                        rocdl.s_setprio(1)
                        for m_j in range_constexpr(len(pp_mfma[_p])):
                            k_idx, ni_idx, ikxdl, inxdl, ku128 = pp_mfma[_p][m_j]
                            ni_packed_idx = ni_idx // pack_N

                            def mk_single(tile_entry, ni):
                                if const_expr(body_b_has_full_operand):
                                    return (
                                        tile_entry[0][ni],
                                        tile_entry[1][ni],
                                        tile_entry[2][ni],
                                        tile_entry[3][ni],
                                    )
                                return (tile_entry[0][ni], tile_entry[1][ni])

                            up_b_single = (
                                mk_single(prev_up_w[k_idx], ni_idx)
                                if not single_b_pipe
                                else None
                            )
                            as_off = ku128 * m_repeat_packed
                            bs_idx = ku128 * num_acc_n_packed + ni_packed_idx
                            compute_bmajor_mfma_phase(
                                prev_a_tile,
                                mk_single(prev_gate_w[k_idx], ni_idx),
                                up_b_single,
                                prev_asvs[as_off : as_off + m_repeat_packed],
                                prev_gsv_list[bs_idx],
                                (prev_usv_list[bs_idx] if not single_b_pipe else None),
                                acc_gate,
                                acc_up,
                                k_idx,
                                ni_idx,
                                ikxdl,
                                inxdl,
                            )
                        rocdl.s_setprio(0)
                        rocdl.sched_barrier(0)

                    cur_a_tile = []
                    for k in range_constexpr(k_unroll):
                        for mi in range_constexpr(m_repeat):
                            cur_a_tile.append(a_all[(k, mi)])

                    cur_gate_w = []
                    cur_up_w = None if single_b_pipe else []
                    for ku in range_constexpr(k_unroll):
                        g_packs0, g_packs1, g_packs2, g_packs3 = [], [], [], []
                        u_packs0, u_packs1, u_packs2, u_packs3 = [], [], [], []
                        for ni in range_constexpr(num_acc_n):
                            g = b_gate_all[(ku, ni)]
                            g_packs0.append(g[0])
                            g_packs1.append(g[1])
                            if const_expr(body_b_has_full_operand):
                                g_packs2.append(g[2])
                                g_packs3.append(g[3])
                            if const_expr(not single_b_pipe):
                                u = b_up_all[(ku, ni)]
                                u_packs0.append(u[0])
                                u_packs1.append(u[1])
                                if const_expr(body_b_has_full_operand):
                                    u_packs2.append(u[2])
                                    u_packs3.append(u[3])
                        cur_gate_w.append((g_packs0, g_packs1, g_packs2, g_packs3))
                        if const_expr(not single_b_pipe):
                            cur_up_w.append((u_packs0, u_packs1, u_packs2, u_packs3))

                    cur_a_scale = []
                    for i_as in range_constexpr(len(new_as_list)):
                        cur_a_scale.append(a_scale_pack(new_as_list[i_as]))
                    cur_gate_bs = []
                    for i_gs in range_constexpr(len(new_gs_list)):
                        cur_gate_bs.append(
                            fx.Vector.from_elements([new_gs_list[i_gs]], i32_t)
                        )
                    if const_expr(not single_b_pipe):
                        cur_up_bs = []
                        for i_us in range_constexpr(len(new_us_list)):
                            cur_up_bs.append(
                                fx.Vector.from_elements([new_us_list[i_us]], i32_t)
                            )
                    else:
                        cur_up_bs = None

                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs, lds_write)

                    return (
                        cur_a_tile,
                        cur_gate_w,
                        cur_up_w,
                        cur_a_scale,
                        cur_gate_bs,
                        cur_up_bs,
                        acc_gate,
                        acc_up,
                    )

                rocdl.sched_barrier(0)

                as_fills = None
                if const_expr(a_scale_by_token_lds):
                    as_fills = fill_a_scale_lds_issue()
                k0 = body_k_base_idx
                if const_expr(use_async_copy):
                    prefetch_x_to_lds(k0, body_lds_x_pong)
                else:
                    x_regs0 = load_x_tile(k0)
                    store_x_tile_to_lds(x_regs0, body_lds_x_pong)
                rocdl.sched_barrier(0)
                k0_scale = body_k_base_idx // (pack_K * 128)
                # The LDS scale table is valid only after the barrier below:
                # the first tile keeps the global gather.
                a_scale_pong, gate_bs_pong, up_bs_pong = prefetch_ab_scale_tile(
                    k0_scale, a_from_lds=False
                )
                c_tile_m_idx = tile_m
                tid_in_range = fx.Index(tx) < c_tile_m_idx

                def _tid_then():
                    tid_row = bx_m + tx
                    tid_val = buffer_ops.buffer_load(
                        sorted_rsrc, tid_row, vec_width=1, dtype=T.i32
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements([tid_val], fx.Int32),
                        lds_tid + fx.Int32(tx),
                    )

                @flyc.jit
                def _tid_dispatch():
                    if tid_in_range:
                        _tid_then()

                _tid_dispatch()

                acc_gate = [acc_init] * num_acc_n * m_repeat
                acc_up = (
                    [acc_init] * num_acc_n * m_repeat if not single_b_pipe else None
                )

                k1 = body_k_base_idx + tile_k
                rocdl.sched_barrier(0)
                if const_expr(use_async_copy):
                    prefetch_x_to_lds(k1, body_lds_x_ping)
                else:
                    x_regs_prime = load_x_tile(k1)
                    store_x_tile_to_lds(x_regs_prime, body_lds_x_ping)

                k0_b = body_k_base_idx // b_byte_div
                gate_w0, up_w0 = load_b_tile(k0_b)
                if const_expr(a_scale_by_token_lds):
                    fill_a_scale_lds_store(as_fills)
                if const_expr(use_async_copy):
                    rocdl.s_waitcnt(0)
                gpu.barrier()
                rocdl.sched_barrier(0)
                if const_expr(b_ring3):
                    # Ring: B(1) goes out before the first A reads and stays in flight.
                    gate_w1r, up_w1r = load_b_tile((body_k_base_idx + tile_k) // b_byte_div)
                    rocdl.sched_barrier(0)
                a_tile_pong = prefetch_full_a_from_lds(body_lds_x_pong)

                rocdl.sched_barrier(0)
                if const_expr(b_ring3):
                    # lgkmcnt(0) only (vmcnt 63, expcnt 7): leave B(1) outstanding.
                    rocdl.s_waitcnt(0xC07F)
                else:
                    rocdl.s_waitcnt(6)

                num_k_tiles_py = int(klen) // int(tile_k)
                odd_k_tiles = (num_k_tiles_py % 2) == 1
                tail_tiles = 1 if odd_k_tiles else 2
                k_main2_py = (num_k_tiles_py - tail_tiles) * int(tile_k)
                if const_expr(k_main2_py < 0):
                    k_main2_py = 0

                gate_w_pong = gate_w0
                up_w_pong = up_w0

                rocdl.sched_barrier(0)

                if const_expr(b_ring3):
                    # Three-stage B ring: half j computes tile j and issues B(j + 2);
                    # B(j + 1) stays in flight across the barrier.
                    ring_prev_g, ring_prev_u = gate_w0, up_w0
                    ring_mid_g, ring_mid_u = gate_w1r, up_w1r
                    a_tile_cur = a_tile_pong
                    a_scale_cur, gate_bs_cur, up_bs_cur = a_scale_pong, gate_bs_pong, up_bs_pong
                    for k_iv_py in range_constexpr(0, k_main2_py, tile_k):
                        j_even = ((k_iv_py // tile_k) % 2) == 0
                        (
                            a_tile_cur,
                            ring_new_g,
                            ring_new_u,
                            a_scale_cur,
                            gate_bs_cur,
                            up_bs_cur,
                            acc_gate,
                            acc_up,
                        ) = interleaved_half(
                            body_lds_x_ping if j_even else body_lds_x_pong,
                            body_lds_x_pong if j_even else body_lds_x_ping,
                            k_iv_py + tile_k * 2,
                            k_iv_py + tile_k,
                            a_tile_cur,
                            ring_prev_g,
                            ring_prev_u,
                            a_scale_cur,
                            gate_bs_cur,
                            up_bs_cur,
                            acc_gate,
                            acc_up,
                            b_ahead=tile_k,
                        )
                        ring_prev_g, ring_prev_u = ring_mid_g, ring_mid_u
                        ring_mid_g, ring_mid_u = ring_new_g, ring_new_u
                    a_tile_pong = a_tile_cur
                    a_scale_pong, gate_bs_pong, up_bs_pong = a_scale_cur, gate_bs_cur, up_bs_cur
                    gate_w_pong, up_w_pong = ring_prev_g, ring_prev_u
                    ring_tail_g, ring_tail_u = ring_mid_g, ring_mid_u

                if const_expr(k_main2_py > 0 and not b_ring3):
                    for k_iv_py in range_constexpr(0, k_main2_py, tile_k * 2):
                        next_k_load_1 = k_iv_py + tile_k
                        next_k_load_2 = k_iv_py + tile_k * 2
                        next_k_dma_1 = k_iv_py + tile_k * 2
                        next_k_dma_2 = k_iv_py + tile_k * 3

                        (
                            a_tile_ping,
                            gate_w_ping,
                            up_w_ping,
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                            acc_gate,
                            acc_up,
                        ) = interleaved_half(
                            body_lds_x_ping,
                            body_lds_x_pong,
                            next_k_dma_1,
                            next_k_load_1,
                            a_tile_pong,
                            gate_w_pong,
                            up_w_pong,
                            a_scale_pong,
                            gate_bs_pong,
                            up_bs_pong,
                            acc_gate,
                            acc_up,
                        )

                        (
                            a_tile_pong,
                            gate_w_pong,
                            up_w_pong,
                            a_scale_pong,
                            gate_bs_pong,
                            up_bs_pong,
                            acc_gate,
                            acc_up,
                        ) = interleaved_half(
                            body_lds_x_pong,
                            body_lds_x_ping,
                            next_k_dma_2,
                            next_k_load_2,
                            a_tile_ping,
                            gate_w_ping,
                            up_w_ping,
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                            acc_gate,
                            acc_up,
                        )

                if const_expr(odd_k_tiles):
                    acc_gate, acc_up, epilogue_pf = compute_tile(
                        acc_gate,
                        acc_up,
                        gate_w_pong,
                        up_w_pong,
                        a_tile_pong,
                        a_scale_pong,
                        gate_bs_pong,
                        up_bs_pong,
                        prefetch_epilogue=True,
                        ku_count=tail_ku if pad_ku_skip > 0 else k_unroll,
                    )
                else:
                    k_tail_rel = klen - tile_k
                    k_tail1 = body_k_base_idx + k_tail_rel
                    x_regs_ping = []
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k_tail1, body_lds_x_ping)
                    else:
                        x_regs_ping = load_x_tile(k_tail1)
                    if const_expr(pad_ku_skip > 0):
                        gate_w_ping, up_w_ping = load_b_tile(
                            k_tail1 // b_byte_div,
                            ku_limit=tail_ku,
                        )
                        (
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                        ) = prefetch_ab_scale_tile(
                            k_tail1 // (pack_K * 128),
                            ku_packed_limit=tail_ku_packed,
                        )
                    else:
                        if const_expr(b_ring3):
                            gate_w_ping, up_w_ping = ring_tail_g, ring_tail_u
                        else:
                            gate_w_ping, up_w_ping = load_b_tile(k_tail1 // b_byte_div)
                        (
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                        ) = prefetch_ab_scale_tile(k_tail1 // (pack_K * 128))
                    acc_gate, acc_up, _ = compute_tile(
                        acc_gate,
                        acc_up,
                        gate_w_pong,
                        up_w_pong,
                        a_tile_pong,
                        a_scale_pong,
                        gate_bs_pong,
                        up_bs_pong,
                    )
                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs_ping, body_lds_x_ping)
                    rocdl.s_waitcnt(0)
                    barrier()
                    if const_expr(pad_ku_skip > 0):
                        a_tile_ping = prefetch_full_a_from_lds(
                            body_lds_x_ping, ku_limit=tail_ku
                        )
                    else:
                        a_tile_ping = prefetch_full_a_from_lds(body_lds_x_ping)
                    acc_gate, acc_up, epilogue_pf = compute_tile(
                        acc_gate,
                        acc_up,
                        gate_w_ping,
                        up_w_ping,
                        a_tile_ping,
                        a_scale_ping,
                        gate_bs_ping,
                        up_bs_ping,
                        prefetch_epilogue=True,
                        ku_count=tail_ku if pad_ku_skip > 0 else k_unroll,
                    )

                bias_pf = None
                if const_expr(epilogue_pf is not None):
                    _, _, bias_pf = epilogue_pf

                activation_params = SituParams(
                    f32_situ_beta,
                    f32_situ_beta_rcp,
                    f32_situ_linear_beta,
                    f32_situ_linear_beta_rcp,
                    swiglu_neg_limit,
                )

                def activate_pair(g, u):
                    if const_expr(act == "silu"):
                        # Some models leave the dense shared expert unclamped.
                        # ``shared_b`` specializes the whole tile, so
                        # disabling the clamp here adds no per-lane divergence.
                        activation_neg_limit = (
                            fx.Float32(float("-inf"))
                            if const_expr(shared_b and not clamp_shared)
                            else swiglu_neg_limit
                        )
                        g, u = clamp_gate_up(g, u, activation_neg_limit)
                        return silu_mul_batch([g], [u])[0]
                    return gate_up_act(act, [g], [u], activation_params)[0]

                def act_vec4(gate_v4, up_v4):
                    """Dispatch activation based on `act` parameter."""
                    if const_expr(shared_b and need_fp8):
                        gate_v4 = gate_v4.to(fx.BFloat16).to(fx.Float32)
                        up_v4 = up_v4.to(fx.BFloat16).to(fx.Float32)
                    result = fx.Vector.from_elements(
                        [
                            activate_pair(fx.Vector(gate_v4)[i], fx.Vector(up_v4)[i])
                            for i in range_constexpr(4)
                        ],
                        f32_t,
                    )
                    if const_expr(shared_b and need_fp8):
                        result = result.to(fx.BFloat16).to(fx.Float32)
                    return result

                def act_elem(g, u):
                    """Scalar activation, byte-identical per-element to _act_vec4.
                    Used by the fused k-split epilogue (operates on summed f32
                    gate/up scalars in the CShuffle read phase)."""
                    if const_expr(shared_b and need_fp8):
                        g = g.to(fx.BFloat16).to(fx.Float32)
                        u = u.to(fx.BFloat16).to(fx.Float32)
                    result = activate_pair(g, u)
                    if const_expr(shared_b and need_fp8):
                        result = result.to(fx.BFloat16).to(fx.Float32)
                    return result

                kwave_fused = const_expr(
                    k_wave > 1
                    and not enable_bias
                    and not is_splitk
                    and not gate_up_interleave
                    and need_quant
                )

                if const_expr(k_wave > 1 and not kwave_fused):
                    has_up = const_expr(acc_up is not None)
                    nm = num_acc_n * m_repeat
                    grp_stride = 64 * nm
                    scr_g = fx.recast_iter(fx.Float32, base_ptr_pong)
                    if const_expr(has_up):
                        scr_u = fx.recast_iter(fx.Float32, base_ptr_ping)
                    c_gs = grp_stride
                    c4 = 4
                    c64 = 64
                    my_base = wave_id * c_gs + lane_id
                    gpu.barrier()
                    for ai in range_constexpr(nm):
                        sidx = (my_base + ai * c64) * c4
                        fx.ptr_store(fx.Vector(acc_gate[ai]), scr_g + fx.Int64(sidx))
                        if const_expr(has_up):
                            fx.ptr_store(fx.Vector(acc_up[ai]), scr_u + fx.Int64(sidx))
                    gpu.barrier()
                    for ai in range_constexpr(nm):
                        ai_off = ai * c64 + lane_id
                        gvs = []
                        uvs = []
                        for g in range_constexpr(k_wave):
                            peer = (g * num_n_waves) + wave_n_id
                            pidx = (peer * c_gs + ai_off) * c4
                            gvs.append(
                                fx.ptr_load(
                                    scr_g + fx.Int64(pidx), result_type=vec4_f32
                                ).ir_value()
                            )
                            if const_expr(has_up):
                                uvs.append(
                                    fx.ptr_load(
                                        scr_u + fx.Int64(pidx), result_type=vec4_f32
                                    ).ir_value()
                                )

                        sg = gvs[0]
                        for g in range_constexpr(1, k_wave):
                            sg = sg + gvs[g]
                        acc_gate[ai] = sg
                        if const_expr(has_up):
                            su = uvs[0]
                            for g in range_constexpr(1, k_wave):
                                su = su + uvs[g]
                            acc_up[ai] = su
                    # No trailing barrier: CShuffle's leading barrier already gates

                if const_expr(enable_bias and not is_splitk):
                    bias_up_vals = None
                    if const_expr(bias_pf is not None):
                        if const_expr(gate_up_interleave):
                            bias_gate_vals = bias_pf
                        else:
                            bias_gate_vals, bias_up_vals = bias_pf
                    else:
                        bias_gate_vals = []
                        for ni in range_constexpr(num_acc_n):
                            if const_expr(gate_up_interleave):
                                logical_col = (
                                    (by_n + n_tile_base) // 2
                                    + ((ni // 2) * 16)
                                    + lane_mod_16
                                )
                                up_off = inter_idx if (ni % 2 == 1) else 0
                                bias_off = expert_off_idx + up_off + logical_col
                            else:
                                bn = by_n + n_tile_base + (ni * 16) + lane_mod_16
                                bias_off = expert_off_idx + bn
                            bias_gate_vals.append(load_bias_scalar(bias_rsrc, bias_off))
                        if const_expr(not (mock_gate_only or gate_up_interleave)):
                            bias_up_vals = []
                            for ni in range_constexpr(num_acc_n):
                                bn = by_n + n_tile_base + (ni * 16) + lane_mod_16
                                bias_up_vals.append(
                                    load_bias_scalar(
                                        bias_rsrc, expert_off_idx + inter_idx + bn
                                    )
                                )
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(num_acc_n):
                            aidx = mi * num_acc_n + ni
                            bsplat = fx.Vector.from_elements(
                                [bias_gate_vals[ni]] * 4, f32_t
                            )
                            acc_gate[aidx] = acc_gate[aidx] + bsplat

                    if const_expr(not (mock_gate_only or gate_up_interleave)):
                        for mi in range_constexpr(m_repeat):
                            for ni in range_constexpr(num_acc_n):
                                aidx = mi * num_acc_n + ni
                                bsplat = fx.Vector.from_elements(
                                    [bias_up_vals[ni]] * 4, f32_t
                                )
                                acc_up[aidx] = acc_up[aidx] + bsplat

                if const_expr(gate_up_interleave and not is_splitk):
                    gui_out_n = num_acc_n // pack_N
                    acc = [None] * (gui_out_n * m_repeat)
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(gui_out_n):
                            g_idx = mi * num_acc_n + ni * pack_N
                            u_idx = g_idx + 1
                            out_idx = mi * gui_out_n + ni
                            acc[out_idx] = act_vec4(acc_gate[g_idx], acc_gate[u_idx])
                elif const_expr(not is_splitk and not kwave_fused):
                    acc = [None] * (int(num_acc_n) * int(m_repeat))
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(num_acc_n):
                            aidx = mi * num_acc_n + ni
                            acc[aidx] = act_vec4(acc_gate[aidx], acc_up[aidx])

                tw_pf = None
                bias_pf = None
                if const_expr(epilogue_pf is not None):
                    _, tw_pf, bias_pf = epilogue_pf

                mask24_i32 = fx.Int32(0xFFFFFF)
                topk_i32_v = topk_i32
                tokens_i32_v = tokens_i32

                out_base_i64 = fx.Int64(fx.ptrtoint(arg_out))
                out_base_idx = fx.Index(out_base_i64)

                if const_expr(lds_out is None):
                    raise RuntimeError("CShuffle epilogue requires lds_out")

                apply_weight = doweight_stage1 and not is_splitk

                def write_row_to_lds(
                    *,
                    mi: int,
                    ii: int,
                    row_in_tile,
                    row,
                    row_base_lds,
                    col_base_local,
                    num_acc_n: int,
                    lds_out,
                ):
                    if const_expr(apply_weight):
                        tw_idx = (mi * 4) + ii
                        if const_expr(tw_pf is not None):
                            tw = tw_pf[tw_idx]
                        else:
                            tw = buffer_ops.buffer_load(
                                sorted_w_rsrc, row, vec_width=1, dtype=f32
                            )
                    for ni in range_constexpr(num_acc_n):
                        col_local = col_base_local + (ni * 16)
                        acc_idx = mi * num_acc_n + ni
                        v = fx.Vector(acc[acc_idx])[ii]
                        if const_expr(apply_weight):
                            v = v * tw
                        if const_expr(need_quant):
                            lds_idx = row_base_lds + col_local
                            fx.ptr_store(
                                fx.Vector.from_elements([v], fx.Float32),
                                lds_out + fx.Int32(lds_idx),
                            )
                        else:
                            out_ty = fx.Numeric.from_ir_type(out_elem())
                            v_out = v.to(out_ty)
                            lds_idx = row_base_lds + col_local
                            out_fly_dtype = fx.BFloat16 if out_is_bf16 else fx.Float16
                            fx.ptr_store(
                                fx.Vector.from_elements([v_out], out_fly_dtype),
                                lds_out + fx.Int32(lds_idx),
                            )

                out_row_stride = (
                    inter_dim * 2 * out_elem_bytes
                    if is_splitk
                    else (
                        inter_dim // 2
                        if need_fp4
                        else (inter_dim if need_fp8 else inter_dim * out_elem_bytes)
                    )
                )

                def precompute_row(*, row_local, row):
                    fused2 = fx.ptr_load(lds_tid + fx.Int32(row_local)).ir_value()
                    row_i32 = fx.Int32(row)
                    row_valid0 = fx.Uint32(row_i32) < fx.Uint32(num_valid_i32)
                    if const_expr(b_pair):
                        # Single leaders own rows 0-31 only: rows 32-63 are the next
                        # block's, written by that block's own workgroup.
                        row_valid0 = row_valid0 & (
                            fx.Uint32(row_i32) < fx.Uint32(row_lim_i32)
                        )
                    t = fused2 & mask24_i32
                    s = fused2 >> 24
                    t_ok = fx.Uint32(t) < fx.Uint32(tokens_i32_v)
                    s_ok = fx.Uint32(s) < fx.Uint32(topk_i32_v)
                    row_valid = row_valid0 & (t_ok & s_ok)
                    t_idx = fx.Index(t)
                    s_idx = fx.Index(s)
                    ts_idx = t_idx * topk + s_idx
                    if const_expr(v2_output_layout):
                        payload_row_idx = row
                    else:
                        payload_row_idx = ts_idx
                    row_byte_base = out_base_idx + payload_row_idx * out_row_stride
                    return ((fused2, row_byte_base), row_valid)

                e_vec = e_vec_s1
                e_vec_sk = 2
                cshuffle_nlane = min(32, tile_n // e_vec)
                cshuffle_nlane_sk = min(32, tile_n // e_vec_sk)

                c0_i32 = fx.Int32(0)
                c1_i32 = fx.Int32(1)
                c2_i32 = fx.Int32(2)
                c3_i32 = fx.Int32(3)
                c4_i32 = fx.Int32(4)
                c5_i32 = fx.Int32(5)
                c15_i32 = fx.Int32(15)
                c22_i32 = fx.Int32(22)
                c23_i32 = fx.Int32(23)
                c28_i32 = fx.Int32(28)
                c31_i32 = fx.Int32(31)
                c32_i32 = fx.Int32(32)
                c64_i32 = fx.Int32(64)
                c254_i32 = fx.Int32(254)
                c256_i32 = fx.Int32(256)
                c0xFF800000_i32 = fx.Int32(0xFF800000)
                c0x400000_i32 = fx.Int32(0x400000)
                c0x7FFFFFFF_i32 = fx.Int32(0x7FFFFFFF)
                c0x80000000_i32 = fx.Int32(0x80000000)
                c0x3F800000_i32 = fx.Int32(0x3F800000)
                c0x40C00000_i32 = fx.Int32(0x40C00000)
                c0x4A800000_i32 = fx.Int32(0x4A800000)
                c0xC11FFFFF_i32 = fx.Int32(0xC11FFFFF)
                c0x7_i32 = fx.Int32(0x7)
                c0_f32 = fx.Float32(0.0)

                fp_headroom = 2 if need_fp4 else (8 if need_fp8 else 0)
                c_headroom_i32 = fx.Int32(fp_headroom)

                def f32_to_e2m1(qx_f32):
                    """Convert a scaled f32 value to fp4 (e2m1) 4-bit integer."""
                    qx = qx_f32.bitcast(fx.Int32)
                    s = qx & c0x80000000_i32
                    qx_abs = qx & c0x7FFFFFFF_i32
                    denormal_mask = fx.Uint32(qx_abs) < fx.Uint32(c0x3F800000_i32)
                    normal_mask = (fx.Uint32(qx_abs) < fx.Uint32(c0x40C00000_i32)) & (
                        fx.Uint32(qx_abs) >= fx.Uint32(c0x3F800000_i32)
                    )

                    denorm_f32 = qx_abs.bitcast(fx.Float32) + c0x4A800000_i32.bitcast(
                        fx.Float32
                    )
                    denormal_x = denorm_f32.bitcast(fx.Int32) - c0x4A800000_i32

                    mant_odd = (qx_abs >> c22_i32) & c1_i32
                    normal_x = qx_abs + c0xC11FFFFF_i32 + mant_odd
                    normal_x = normal_x >> c22_i32

                    e2m1 = normal_mask.select(normal_x, c0x7_i32)
                    e2m1 = denormal_mask.select(denormal_x, e2m1)
                    return (s >> c28_i32) | e2m1

                if const_expr(need_sort):
                    n32_sort = sorted_scale_cols_i32 * c32_i32

                sk_n_offset = [0]

                def store_pair(*, row_local, row, row_ctx, col_pair0, col_g0, frag):
                    _fused, row_byte_base = row_ctx
                    if const_expr(need_quant and not is_splitk):
                        frag_vals = []
                        for i in range_constexpr(e_vec):
                            frag_vals.append(fx.Vector(frag)[i])

                        local_max = c0_f32
                        for i in range_constexpr(e_vec):
                            abs_v = fx.math.absf(frag_vals[i])
                            local_max = fx.maximumf(local_max, abs_v)

                        for si in range_constexpr(num_shuffle_steps_s1):
                            off = fx.Int32(shuffle_dists_s1[si])
                            peer = local_max.shuffle_xor(off, c64_i32)
                            local_max = fx.maximumf(local_max, peer)

                        max_i32 = local_max.bitcast(fx.Uint32)
                        max_rounded = (max_i32 + c0x400000_i32) & fx.Uint32(
                            c0xFF800000_i32
                        )
                        exp_field = max_rounded >> c23_i32
                        e8m0_biased = fx.max(
                            fx.Int32(exp_field) - c_headroom_i32, c0_i32
                        )

                        quant_exp = c254_i32 - e8m0_biased
                        quant_scale = (quant_exp << c23_i32).bitcast(fx.Float32)

                        if const_expr(need_fp4):
                            packed_i32 = c0_i32
                            native_scale = (e8m0_biased << c23_i32).bitcast(fx.Float32)
                            for k in range_constexpr(e_vec // 2):
                                src0 = frag_vals[2 * k]
                                src1 = frag_vals[2 * k + 1]
                                packed_i32 = rocdl.cvt_scalef32_pk_fp4_f32(
                                    T.i32,
                                    fx.as_ir_value(packed_i32),
                                    src0.ir_value(),
                                    src1.ir_value(),
                                    native_scale.ir_value(),
                                    k,
                                )

                            ptr_addr_idx = row_byte_base + col_g0 // 2
                            pack_bytes = e_vec // 2
                            if const_expr(pack_bytes == 1):
                                store_val = fx.Int8(packed_i32)
                                fx.generic_store(
                                    _idx_to_fly_ptr(ptr_addr_idx, store_val, 1),
                                    store_val,
                                    nontemporal=True,
                                )
                            elif const_expr(pack_bytes == 2):
                                store_val = fx.Int16(packed_i32)
                                fx.generic_store(
                                    _idx_to_fly_ptr(ptr_addr_idx, store_val, 2),
                                    store_val,
                                    nontemporal=True,
                                )
                            else:
                                packed_raw = (
                                    packed_i32._value
                                    if hasattr(packed_i32, "_value")
                                    else packed_i32
                                )
                                fx.generic_store(
                                    _idx_to_fly_ptr(ptr_addr_idx, packed_raw, 4),
                                    packed_raw,
                                    nontemporal=True,
                                )

                        elif const_expr(need_fp8):
                            scaled_vals = []
                            for i in range_constexpr(e_vec):
                                scaled_vals.append(frag_vals[i] * quant_scale)

                            ptr_addr_idx = row_byte_base + col_g0
                            if const_expr(e_vec <= 4):
                                packed_i32 = c0_i32
                                for w in range_constexpr(e_vec // 2):
                                    packed_i32 = rocdl.cvt_pk_fp8_f32(
                                        T.i32,
                                        scaled_vals[2 * w],
                                        scaled_vals[2 * w + 1],
                                        packed_i32,
                                        w,
                                    )
                                if const_expr(e_vec == 2):
                                    store_val = fx.Int16(packed_i32)
                                    fx.generic_store(
                                        _idx_to_fly_ptr(ptr_addr_idx, store_val, 2),
                                        store_val,
                                        nontemporal=True,
                                    )
                                else:
                                    packed_raw = (
                                        packed_i32._value
                                        if hasattr(packed_i32, "_value")
                                        else packed_i32
                                    )
                                    fx.generic_store(
                                        _idx_to_fly_ptr(ptr_addr_idx, packed_raw, 4),
                                        packed_raw,
                                        nontemporal=True,
                                    )
                            else:
                                for wg in range_constexpr(e_vec // 4):
                                    b = wg * 4
                                    packed_w = c0_i32
                                    packed_w = rocdl.cvt_pk_fp8_f32(
                                        T.i32,
                                        scaled_vals[b],
                                        scaled_vals[b + 1],
                                        packed_w,
                                        0,
                                    )
                                    packed_w = rocdl.cvt_pk_fp8_f32(
                                        T.i32,
                                        scaled_vals[b + 2],
                                        scaled_vals[b + 3],
                                        packed_w,
                                        1,
                                    )
                                    word_ptr = ptr_addr_idx + (wg * 4)
                                    packed_raw = (
                                        packed_w._value
                                        if hasattr(packed_w, "_value")
                                        else packed_w
                                    )
                                    fx.generic_store(
                                        _idx_to_fly_ptr(word_ptr, packed_raw, 4),
                                        packed_raw,
                                        nontemporal=True,
                                    )

                        if const_expr(need_sort):
                            col_g0_i32 = fx.Int32(col_g0)
                            is_scale_writer = (col_g0_i32 & c31_i32) == c0_i32

                            def _scale_writer_then():
                                row_i32_s = fx.Int32(row)
                                col_s_i32 = col_g0_i32 >> c5_i32
                                d0 = row_i32_s >> c5_i32
                                d1 = (row_i32_s >> c4_i32) & c1_i32
                                d2 = row_i32_s & c15_i32
                                d3 = col_s_i32 >> c3_i32
                                d4 = (col_s_i32 >> c2_i32) & c1_i32
                                d5 = col_s_i32 & c3_i32
                                byte_off = (
                                    d0 * n32_sort
                                    + d3 * c256_i32
                                    + d5 * c64_i32
                                    + d2 * c4_i32
                                    + d4 * c2_i32
                                    + d1
                                )
                                e8m0_i8 = fx.Int8(e8m0_biased)
                                buffer_ops.buffer_store(
                                    e8m0_i8,
                                    sorted_scale_rsrc,
                                    byte_off,
                                    offset_is_bytes=True,
                                )

                            @flyc.jit
                            def _scale_writer_dispatch():
                                if is_scale_writer:
                                    _scale_writer_then()

                            _scale_writer_dispatch()
                    elif const_expr(is_splitk):
                        col_idx = col_g0 + (sk_n_offset[0])
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_vec = fx.Vector(frag)
                        fx.atomic_add(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_vec, e_vec_sk * out_elem_bytes
                            ),
                            frag_vec,
                            syncscope="agent",
                        )
                    else:
                        col_idx = col_g0
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_v = frag._value if hasattr(frag, "_value") else frag
                        fx.generic_store(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_v, e_vec * out_elem_bytes
                            ),
                            frag_v,
                            nontemporal=True,
                        )

                frag_elem = T.f32 if need_quant else (T.bf16 if out_is_bf16 else T.f16)

                if const_expr(kwave_fused):
                    slab_n = tile_m * tile_n
                    gate_slab = fx.recast_iter(fx.Float32, base_ptr_pong)
                    up_slab = fx.recast_iter(fx.Float32, base_ptr_ping)
                    c_tn = tile_n
                    c_slabn = slab_n
                    kg_base = wave_k_id * c_slabn
                    vecev_f32 = T.vec(e_vec, f32)

                    gpu.barrier()

                    def fused_write(mi, ii, row_in_tile, row):
                        rb = row_in_tile * c_tn
                        for ni in range_constexpr(num_acc_n):
                            col = n_tile_base + lane_mod_16 + (ni * 16)
                            aidx = mi * num_acc_n + ni
                            gv = fx.Vector(acc_gate[aidx])[ii]
                            uv = fx.Vector(acc_up[aidx])[ii]
                            idx = kg_base + rb + col
                            fx.ptr_store(
                                fx.Vector.from_elements([gv], fx.Float32),
                                gate_slab + fx.Int32(idx),
                            )
                            fx.ptr_store(
                                fx.Vector.from_elements([uv], fx.Float32),
                                up_slab + fx.Int32(idx),
                            )

                    default_epilog(
                        m_repeat=m_repeat,
                        lane_div_16=lane_div_16,
                        bx_m=bx_m,
                        body_row=fused_write,
                    )
                    gpu.barrier()

                    cn = int(cshuffle_nlane)
                    cm = int(total_threads) // cn
                    mreps = int(tile_m) // cm
                    nreps = int(tile_n) // (cn * int(e_vec))
                    c_cn = cn
                    c_ev = e_vec
                    m_lane = tx // c_cn
                    n_lane = tx % c_cn
                    for mr in range_constexpr(mreps):
                        _row_local = (mr * cm) + m_lane
                        row = bx_m + _row_local
                        # Unpack unconditionally (a Python `if` becomes scf.if and loses the binding).
                        rc, rp = precompute_row(row_local=_row_local, row=row)

                        def fused_read(_row_local=_row_local, row=row, rc=rc):
                            rb = _row_local * c_tn
                            for nr in range_constexpr(nreps):
                                cp0 = (nr * (cn * int(e_vec))) + n_lane * c_ev
                                base = rb + cp0
                                gsum = [None] * int(e_vec)
                                usum = [None] * int(e_vec)
                                for kg in range_constexpr(k_wave):
                                    ko = kg * c_slabn + base
                                    gvv = fx.ptr_load(
                                        gate_slab + fx.Int32(ko), result_type=vecev_f32
                                    ).ir_value()
                                    uvv = fx.ptr_load(
                                        up_slab + fx.Int32(ko), result_type=vecev_f32
                                    ).ir_value()
                                    for e in range_constexpr(int(e_vec)):
                                        ge = fx.Vector(gvv)[e]
                                        ue = fx.Vector(uvv)[e]
                                        if kg == 0:
                                            gsum[e] = ge
                                            usum[e] = ue
                                        else:
                                            gsum[e] = gsum[e] + ge
                                            usum[e] = usum[e] + ue
                                fe = [
                                    act_elem(gsum[e], usum[e])
                                    for e in range_constexpr(int(e_vec))
                                ]
                                frag = fx.Vector.from_elements(fe, f32_t)
                                store_pair(
                                    row_local=_row_local,
                                    row=row,
                                    row_ctx=rc,
                                    col_pair0=cp0,
                                    col_g0=by_n + cp0,
                                    frag=frag,
                                )

                        @flyc.jit
                        def _fused_read_dispatch(fused_read=fused_read, rp=rp):
                            if rp:
                                fused_read()

                        _fused_read_dispatch()
                elif const_expr(gate_up_interleave and not is_splitk):
                    gui_eff_n = gui_out_n
                    gui_tile_n = tile_n // 2
                    gui_cshuffle_nlane = min(32, gui_tile_n // e_vec)
                    gui_by_n = by_n // 2
                    gui_n_tile_base = n_tile_base // 2
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=gui_tile_n,
                        e_vec=e_vec,
                        cshuffle_nlane=gui_cshuffle_nlane,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=gui_eff_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=gui_by_n,
                        n_tile_base=gui_n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                    )
                elif const_expr(mock_gate_only or (gate_up_interleave and is_splitk)):
                    eff_e_vec = e_vec_sk
                    acc = acc_gate
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=eff_e_vec,
                        cshuffle_nlane=cshuffle_nlane_sk,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )
                elif const_expr(is_splitk):
                    eff_e_vec = e_vec_sk

                    acc = acc_gate
                    sk_n_offset[0] = 0
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=eff_e_vec,
                        cshuffle_nlane=cshuffle_nlane_sk,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )

                    gpu.barrier()

                    acc = acc_up
                    sk_n_offset[0] = inter_dim
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=eff_e_vec,
                        cshuffle_nlane=cshuffle_nlane_sk,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )
                else:
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=e_vec,
                        cshuffle_nlane=cshuffle_nlane,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )

            @flyc.jit
            def _gemm1_dispatch():
                if blk_valid and exp_valid:
                    if const_expr(heterogeneous_b):
                        if is_shared_expert:
                            moe_gemm1_body(shared_b=True)
                        else:
                            moe_gemm1_body(shared_b=False)
                    elif const_expr(b_pol):
                        # Same-expert neighbour block on this XCD: w1 is re-read
                        # from L2, so load it cached; otherwise stream it.
                        if reuse_b:
                            moe_gemm1_body(b_cm=0)
                        else:
                            moe_gemm1_body(b_cm=b_nt)
                    else:
                        moe_gemm1_body()

            def _persist_iter(mi_p):
                nonlocal bx, bx_m, bx_m_i32, blk_valid
                nonlocal expert_i32, expert_idx, exp_valid, is_shared_expert
                nonlocal reuse_b, row_lim_i32
                bx = bx_persist * c_pm + mi_p
                bx_m = bx * sort_block_m
                bx_m_i32 = fx.Int32(bx_m)
                blk_valid = fx.Uint32(bx_m_i32) < fx.Uint32(num_valid_i32)
                if const_expr(pad_gx_xcd):
                    blk_valid = blk_valid & by_valid
                expert_i32 = buffer_ops.buffer_load(
                    expert_rsrc, bx, vec_width=1, dtype=T.i32
                )
                if const_expr(b_rsrc_uniform):
                    # One M-block has one expert: pin it to an SGPR so the w1
                    # descriptor built from it is uniform (no waterfall loops).
                    expert_i32 = fx.Int32(
                        rocdl.readfirstlane(T.i32, fx.Int32(expert_i32))
                    )
                expert_idx = fx.Index(expert_i32)
                exp_valid = fx.Uint32(expert_i32) < fx.Uint32(experts)
                if const_expr(heterogeneous_b):
                    is_shared_expert = fx.Int32(expert_i32) == fx.Int32(
                        shared_expert_id
                    )
                if const_expr(b_pol and not heterogeneous_b):
                    e_nxt = buffer_ops.buffer_load(
                        expert_rsrc, bx + 1, vec_width=1, dtype=T.i32
                    )
                    if const_expr(b_rsrc_uniform):
                        e_nxt = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(e_nxt)))
                    nxt_m_i32 = fx.Int32((bx + 1) * sort_block_m)
                    reuse_b = (fx.Int32(e_nxt) == fx.Int32(expert_i32)) & (
                        fx.Uint32(nxt_m_i32) < fx.Uint32(num_valid_i32)
                    )
                    if const_expr(b_pair):
                        # Run rank r = consecutive same-expert predecessors, capped at 8
                        # (sorted order keeps an expert's blocks contiguous).  Pairs start at
                        # even ranks: rank-odd blocks (r < 8) are followers whose rows their
                        # predecessor computes; rank-even blocks with a same-expert successor
                        # lead a pair.  Blocks of rank >= 8 run single.
                        run_k = None
                        rank = fx.Int32(0)
                        for k in range_constexpr(1, 9):
                            has_k = fx.Int32(bx) >= fx.Int32(k)
                            e_k = buffer_ops.buffer_load(
                                expert_rsrc,
                                has_k.select(bx - k, bx),
                                vec_width=1,
                                dtype=T.i32,
                            )
                            e_k = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(e_k)))
                            same_k = (fx.Int32(e_k) == fx.Int32(expert_i32)) & has_k
                            run_k = same_k if run_k is None else (run_k & same_k)
                            rank = rank + run_k.select(fx.Int32(1), fx.Int32(0))
                        rank_even = (rank & fx.Int32(1)) == fx.Int32(0)
                        pair_lead = rank_even & (rank < fx.Int32(8)) & reuse_b
                        e_nn = buffer_ops.buffer_load(
                            expert_rsrc, bx + 2, vec_width=1, dtype=T.i32
                        )
                        e_nn = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(e_nn)))
                        nn_m_i32 = fx.Int32((bx + 2) * sort_block_m)
                        same_nn = (fx.Int32(e_nn) == fx.Int32(expert_i32)) & (
                            fx.Uint32(nn_m_i32) < fx.Uint32(num_valid_i32)
                        )
                        blk_valid = blk_valid & rank_even
                        row_lim_i32 = bx_m_i32 + pair_lead.select(
                            fx.Int32(2 * sort_block_m), fx.Int32(sort_block_m)
                        )
                        # w1 is re-read from L2 only by another block of the expert that
                        # still runs: an earlier leader (r >= 2) or, for a pair, the block
                        # two ahead; for a single block of rank 8, its successor.
                        reuse_b = (rank >= fx.Int32(2)) | pair_lead.select(same_nn, reuse_b)
                    elif const_expr(b_pol == 1):
                        has_prv = fx.Int32(bx) > fx.Int32(0)
                        e_prv = buffer_ops.buffer_load(
                            expert_rsrc,
                            has_prv.select(bx - 1, bx),
                            vec_width=1,
                            dtype=T.i32,
                        )
                        if const_expr(b_rsrc_uniform):
                            e_prv = fx.Int32(
                                rocdl.readfirstlane(T.i32, fx.Int32(e_prv))
                            )
                        same_prv = (fx.Int32(e_prv) == fx.Int32(expert_i32)) & has_prv
                        reuse_b = reuse_b | same_prv
                    if const_expr(pad_min_tokens > 0):
                        reuse_b = reuse_b & pad_on
                _gemm1_dispatch()
                gpu.barrier()

            c0_p = fx.Index(0)
            c1_p = fx.Index(1)

            @flyc.jit
            def _run_persist():
                # init=[] keeps the index-typed induction variable (scf_range),
                # matching the original scf.ForOp; the plain no-init form would
                # dispatch to an i32 counter.
                for mi_p, _ in range(c0_p, c_pm, c1_p, init=[]):
                    _persist_iter(mi_p)

            _run_persist()

    if heterogeneous_b:

        @flyc.kernel(name=module_name, known_block_size=[total_threads, 1, 1])
        def moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
        ):
            _emit_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )

    else:

        @flyc.kernel(name=module_name, known_block_size=[total_threads, 1, 1])
        def moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
        ):
            _emit_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )

    cache_tag = (
        module_name,
        a_dtype,
        b_dtype,
        out_dtype,
        tile_m,
        tile_n,
        tile_k,
        doweight_stage1,
        act,
        enable_bias,
        model_dim_pad,
        inter_dim_pad,
        use_cshuffle_epilog,
        persist_m,
        use_async_copy,
        waves_per_eu,
        k_batch,
        gate_mode,
        a_scale_one,
        xcd_swizzle,
        v2_output_layout,
        pad_gx_xcd,
        clamp_gy_local,
        pad_min_tokens,
        a_scale_by_token,
        b_nt,
        b_pol,
        ("bru2" if b_rsrc_uniform else None),
    )
    if b_pair:
        cache_tag += ("pair",)
    if b_ring3:
        cache_tag += ("b3",)
    if heterogeneous_b:
        cache_tag += (shared_expert_id,)

    def _launch_mixed_moe_gemm1(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        arg_scale_x: fx.Pointer,
        arg_scale_w: fx.Pointer,
        arg_shared_w: fx.Pointer,
        arg_shared_scale_w: fx.Pointer,
        arg_sorted_token_ids: fx.Pointer,
        arg_expert_ids: fx.Pointer,
        arg_sorted_weights: fx.Pointer,
        arg_max_token_ids: fx.Pointer,
        arg_bias: fx.Pointer,
        arg_out_scale_sorted: fx.Pointer,
        i32_tokens_in: fx.Int32,
        i32_inter_in: fx.Int32,
        i32_k_in: fx.Int32,
        i32_size_expert_ids_in: fx.Int32,
        f32_situ_beta: fx.Float32,
        f32_situ_beta_rcp: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        f32_situ_linear_beta_rcp: fx.Float32,
        f32_swiglu_limit: fx.Float32,
        stream: fx.Stream,
    ):
        _ = cache_tag
        # LDS bytes are tracked automatically by the fly SharedAllocator; no
        # manual finalize is needed.
        ctx = CompilationContext.get_current()

        inter_dim_pad_total = 2 * inter_dim_pad
        tile2_pad = 0
        if const_expr(not gate_only):
            tile_k_stage2 = tile_k // 2
            tile2_pad = (
                tile_k_stage2 - (inter_dim - inter_dim_pad) % tile_k_stage2
            ) % tile_k_stage2

        inter_in = fx.Int64(i32_inter_in)
        tile_n_index = tile_n
        if const_expr(mock_gate_only or gate_up_interleave):
            gx = (
                inter_in - inter_dim_pad_total + tile2_pad + tile_n_index - 1
            ) // tile_n_index
        else:
            gx = (
                (inter_in - inter_dim_pad_total + tile2_pad + 2 * tile_n_index - 1)
                // tile_n_index
                // 2
            )

        if const_expr(pad_gx_xcd and xcd_swizzle == 0):
            if const_expr(pad_min_tokens > 0):
                gx = (fx.Int64(i32_tokens_in) >= pad_min_tokens).select(
                    (gx + 7) // 8 * 8, gx
                )
            else:
                gx = (gx + 7) // 8 * 8

        c_pm_l = persist_m
        gy = (fx.Int64(i32_size_expert_ids_in) + c_pm_l - 1) // c_pm_l
        if const_expr(clamp_gy_local):
            # Launch only the M-blocks the sort can fill: every route plus at
            # most sort_block_m - 1 padding rows per (local) expert.  The kernel
            # argument keeps the padded size_expert_ids (it sizes buffers).
            m_bound = (
                fx.Int64(i32_tokens_in) * topk + experts * (sort_block_m - 1)
                + sort_block_m - 1
            ) // sort_block_m
            gy_bound = (m_bound + c_pm_l - 1) // c_pm_l
            gy = (gy_bound < gy).select(gy_bound, gy)

        if const_expr(heterogeneous_b):
            launcher = moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )
        else:
            launcher = moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )
        if const_expr(heterogeneous_b and waves_per_eu is not None):
            wpe = int(waves_per_eu)
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = convert_to_mlir_attr(wpe)
        launcher.launch(
            grid=(gx, gy, k_batch), block=(total_threads, 1, 1), stream=stream
        )

    if heterogeneous_b:

        @flyc.jit
        def launch_mixed_moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_max_token_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_inter_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
                stream,
            )

    else:

        @flyc.jit
        def launch_mixed_moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_max_token_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_inter_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
                stream,
            )

    return launch_mixed_moe_gemm1


def compile_mixed_moe_gemm2_common(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage2: bool,
    a_dtype: str = "fp8",
    b_dtype: str = "fp4",
    out_dtype: str = "f16",
    use_cshuffle_epilog: bool | None = None,
    accumulate: bool = True,
    enable_bias: bool = False,
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    persist_m: int = 4,
    sort_block_m: int = 0,
    waves_per_eu: int | None = None,
    use_async_copy: bool = False,
    cu_num_mul: int = 1,
    b_nt: int = 0,
    xcd_swizzle: int = 0,
    shared_expert_id: int | None = None,
    use_global_a: bool = True,
):
    """Compile stage2 kernel (moe_gemm2): A2 @ W2.T -> [tokens, model_dim], atomic-add."""
    heterogeneous_b = shared_expert_id is not None
    if heterogeneous_b and shared_expert_id != experts - 1:
        raise ValueError(
            "FHMoE stage2 requires shared_expert_id == experts - 1; "
            f"got {shared_expert_id=} and {experts=}"
        )
    del b_nt
    _sort_block_m = tile_m if sort_block_m <= 0 else sort_block_m
    if const_expr(_sort_block_m != tile_m and _sort_block_m % tile_m != 0):
        raise ValueError(
            f"sort_block_m ({_sort_block_m}) must be a multiple of tile_m ({tile_m})"
        )

    r139_xdma_first = bool(
        use_async_copy
        and tile_m == 64
        and tile_n == 128
        and tile_k == 256
        and a_dtype == "fp4"
        and b_dtype == "fp4"
        and bool(accumulate)
    )

    if const_expr(a_dtype not in ("fp8", "fp4")):
        raise ValueError(f"a_dtype must be one of ('fp8','fp4'), got {a_dtype!r}")
    if const_expr(b_dtype not in ("fp8", "fp4")):
        raise ValueError(f"b_dtype must be one of ('fp8','fp4'), got {b_dtype!r}")

    is_f8_a = a_dtype == "fp8"
    is_f4_a = a_dtype == "fp4"
    is_f4_b = b_dtype == "fp4"
    is_f8_b = b_dtype == "fp8"
    serial_shared_n = heterogeneous_b and tile_n == 256

    scale_pack_m = 2
    scale_pack_n = 2
    scale_pack_k = 2
    pack_M = min(scale_pack_m, tile_m // 16)
    pack_N = min(scale_pack_n, tile_n // 64)
    k_unroll_raw = int(tile_k) // 128
    pack_K = min(scale_pack_k, k_unroll_raw)

    elem_bytes = 1

    a_elem_bytes = 1
    b_elem_bytes = 1
    tile_k_bytes = int(tile_k) * int(a_elem_bytes)

    a_elem_vec_pack = 2 if is_f4_a else 1
    cbsz = 0 if is_f8_a else 4
    blgp = 0 if is_f8_b else 4
    b_byte_div = 2 if is_f4_b else 1
    b_cells_per_ku = 2 if is_f8_b else 1

    b_kpack_bytes_s = 16
    b_kpack_elems_s = b_kpack_bytes_s // b_elem_bytes
    b_c_k_s = inter_dim // b_byte_div
    b_c_k0_s = (b_c_k_s * b_elem_bytes) // 64
    b_stride_nlane = b_kpack_elems_s
    b_stride_klane = 16 * b_stride_nlane
    b_stride_k0 = 4 * b_stride_klane
    b_stride_n0 = b_c_k0_s * b_stride_k0
    shared_b_c_k0_s = inter_dim // 64
    shared_b_stride_n0 = shared_b_c_k0_s * b_stride_k0
    assert model_dim % 16 == 0, "model_dim must be divisible by 16"
    expert_b_stride = (model_dim // 16) * b_stride_n0

    if const_expr((tile_k_bytes % 64) != 0):
        raise ValueError(
            f"tile_k_bytes must be divisible by 64, got tile_k_bytes={tile_k_bytes} "
            f"(tile_k={tile_k}, elem_bytes={a_elem_bytes})"
        )

    out_s = str(out_dtype).strip().lower()
    if const_expr(
        out_s
        not in (
            "f16",
            "fp16",
            "half",
            "bf16",
            "bfloat16",
            "f32",
            "fp32",
            "float",
            "fp8",
        )
    ):
        raise ValueError(
            f"out_dtype must be 'f16', 'bf16', 'f32', or 'fp8', got {out_dtype!r}"
        )
    out_is_f32 = out_s in ("f32", "fp32", "float")
    need_fp8_out = out_s == "fp8"
    out_is_bf16 = out_s in ("bf16", "bfloat16") or need_fp8_out
    if const_expr(need_fp8_out and bool(accumulate)):
        raise ValueError(
            "compile_mixed_moe_gemm2 fp8 output requires accumulate=False (reduce path)"
        )
    if const_expr((not bool(accumulate)) and out_is_f32):
        raise ValueError(
            "compile_moe_gemm2(accumulate=False) only supports out_dtype in {'f16','bf16','fp8'}"
        )
    w_elem_bytes = 1
    w_elem_pack = 2 if is_f4_b else 1
    w_nbytes = (experts * model_dim * inter_dim * w_elem_bytes) // w_elem_pack
    shared_w_nbytes = model_dim * inter_dim
    # #3476: host e8m0_shuffle pads scale group-N up to a multiple of 8, i.e.
    # 128- but not 256-aligned (e.g. 384) read OOB scales -> garbage e8m0 -> NaN.
    scale_k_padded = (inter_dim + 255) // 256 * 256
    scale_kblk_padded = scale_k_padded // 32
    bias_nbytes = experts * model_dim * 4

    def x_elem_type():
        if const_expr(is_f4_b):
            return default_f8_type() if is_f8_a else T.i8
        return default_f8_type()

    def w_elem_type():
        if const_expr(is_f4_b):
            return T.i8
        return default_f8_type()

    def scale_elem_type():
        return T.i32

    total_threads = 256
    bytes_x_per_tile = int(tile_m) * int(tile_k) * int(a_elem_bytes)
    if const_expr(bytes_x_per_tile % total_threads != 0):
        raise ValueError(
            "tile_m*tile_k*elem_bytes must be divisible by "
            f"{total_threads}: tile_m={tile_m}, tile_k={tile_k}, elem_bytes={a_elem_bytes}"
        )
    bytes_per_thread_x = bytes_x_per_tile // total_threads

    lds_stride = tile_k

    if const_expr(out_is_f32):
        _use_cshuffle_epilog = bool(use_cshuffle_epilog)
        if const_expr(_use_cshuffle_epilog):
            raise ValueError(
                "out_dtype='f32' does not support CShuffle epilogue (set use_cshuffle_epilog=False)."
            )
    else:
        _use_cshuffle_epilog = True

    def out_elem():
        return T.f32 if out_is_f32 else (T.bf16 if out_is_bf16 else T.f16)

    def load_bias_scalar(bias_rsrc, offset):
        return buffer_ops.buffer_load(bias_rsrc, offset, vec_width=1, dtype=T.f32)

    epilog_tag = "cshuffle"
    persistent = persist_m <= 0
    if const_expr(not isinstance(cu_num_mul, int) or cu_num_mul < 1):
        raise ValueError(f"cu_num_mul must be int >= 1, got {cu_num_mul}")
    if const_expr(persistent):
        from aiter.jit.utils.chip_info import get_cu_num

        cu_num = get_cu_num() * int(cu_num_mul)
    else:
        cu_num = 0
    sbm_tag = "" if _sort_block_m == tile_m else f"_sbm{_sort_block_m}"
    pm_tag = f"_persist_cu{cu_num}" if persistent else f"_pm{persist_m}"
    wpe_tag = f"_w{waves_per_eu}" if waves_per_eu is not None else ""
    if const_expr(waves_per_eu is not None and not (1 <= int(waves_per_eu) <= 10)):
        raise ValueError(f"waves_per_eu must be in [1, 10] or None, got {waves_per_eu}")
    num_k_tiles_per_batch = int(inter_dim) // int(tile_k)
    async_tag = "_async" if use_async_copy else ""
    cumul_tag = f"_cumul{int(cu_num_mul)}" if int(cu_num_mul) != 1 else ""
    acc_tag = "" if accumulate else "_acc0"
    xcd_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ""
    heterogeneous_tag = f"_shared_fp8_e{shared_expert_id}" if heterogeneous_b else ""
    serial_n_tag = "_serialn128" if serial_shared_n else ""
    if heterogeneous_b and is_f8_b:
        variant_tags = (
            f"_vscale_fix3_fp4opt_v3{pm_tag}{sbm_tag}{wpe_tag}{async_tag}"
            f"{cumul_tag}{acc_tag}{xcd_tag}{heterogeneous_tag}{serial_n_tag}"
        )
    elif heterogeneous_b:
        variant_tags = (
            f"_vscale_fix3_fp4opt_v2{pm_tag}{sbm_tag}{wpe_tag}{async_tag}"
            f"{cumul_tag}{acc_tag}{xcd_tag}{heterogeneous_tag}{serial_n_tag}"
        )
    else:
        variant_tags = (
            f"_vscale_fix3_fp4opt_v1{pm_tag}{sbm_tag}{wpe_tag}{async_tag}"
            f"{cumul_tag}{xcd_tag}{acc_tag}"
        )
    variant_tags += "_aglobal" if use_global_a else "_abuffer"
    module_name = (
        f"mfma_moe2_a{a_dtype}_w{b_dtype}_{out_s}_{epilog_tag}"
        f"_t{tile_m}x{tile_n}x{tile_k}{variant_tags}"
    ).replace("-", "_")
    lds_x_bytes = 2 * int(tile_m) * int(lds_stride) * int(a_elem_bytes)
    lds_out_bytes = 2 * int(tile_m) * int(tile_n) if _use_cshuffle_epilog else 0
    lds_tid_bytes = int(tile_m) * 4
    lds_tw_bytes = (int(tile_m) * 4) if bool(doweight_stage2) else 0
    lds_total_bytes = max(lds_x_bytes, lds_out_bytes) + lds_tid_bytes + lds_tw_bytes
    lds_total_elems = lds_total_bytes if a_elem_bytes == 1 else (lds_total_bytes // 2)

    def x_lds_elem():
        return default_f8_type()

    lds_alloc_bytes = int(lds_total_elems) * int(a_elem_bytes)

    if const_expr(True):

        def _emit_moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):

            tokens_in = fx.Index(i32_tokens_in)
            n_in = fx.Index(i32_n_in)
            k_in = fx.Index(i32_k_in)
            size_expert_ids_in = fx.Index(i32_size_expert_ids_in)
            f32 = T.f32
            i32 = T.i32
            i64 = T.i64
            i32_t = fx.Numeric.from_ir_type(i32)
            i64_t = fx.Numeric.from_ir_type(i64)
            vec4_f32 = T.vec(4, f32)

            acc_init = fx.full(4, 0.0, fx.Float32).ir_value()

            topk_idx = topk
            m_in = tokens_in * topk_idx

            c_n_total = experts * model_dim
            kpack_bytes = 16
            from .layout_utils import _div_pow2, _mod_pow2

            # A&B's scale preshuffle layout.  #3476: host e8m0_shuffle pads the
            c_k_orig = scale_k_padded
            layout_a_scale = make_preshuffle_scale_layout(c_mn=m_in, c_k=c_k_orig)
            layout_b_scale = make_preshuffle_scale_layout(c_mn=c_n_total, c_k=c_k_orig)

            if const_expr(use_async_copy and a_elem_vec_pack > 1):
                eff_lds_stride = lds_stride // a_elem_vec_pack
                eff_tile_k_bytes = tile_k_bytes // a_elem_vec_pack
            else:
                eff_lds_stride = lds_stride
                eff_tile_k_bytes = tile_k_bytes

            shape_lds = fx.make_shape(tile_m, eff_lds_stride)
            stride_lds = fx.make_stride(eff_lds_stride, 1)
            layout_lds = fx.make_layout(shape_lds, stride_lds)

            tx = gpu.thread_id("x")
            by_outer = gpu.block_id("x")
            bx_persist = gpu.block_id("y")

            if const_expr(xcd_swizzle > 0):
                num_xcds = 8
                one = 1
                tile_n_idx = tile_n
                model_pad_idx = model_dim_pad
                grid_x = (n_in - model_pad_idx + tile_n_idx - one) // tile_n_idx
                if const_expr(persistent):
                    grid_y = cu_num
                else:
                    persist_m_idx = persist_m
                    grid_y = (size_expert_ids_in + persist_m_idx - one) // persist_m_idx
                linear_id = bx_persist * grid_x + by_outer
                num_workgroups = grid_x * grid_y
                num_xcds_idx = num_xcds
                workgroups_per_xcd = num_workgroups // num_xcds_idx
                workgroup_id = (linear_id % num_xcds_idx) * workgroups_per_xcd + (
                    linear_id // num_xcds_idx
                )
                group_m = xcd_swizzle
                workgroups_per_group = group_m * grid_x
                group_id = workgroup_id // workgroups_per_group
                first_m = group_id * group_m
                remaining_m = grid_y - first_m
                group_size_m = (fx.Index(remaining_m) < group_m).select(
                    remaining_m, group_m
                )
                workgroup_in_group = workgroup_id % workgroups_per_group
                bx_persist = first_m + (workgroup_in_group % group_size_m)
                by_outer = workgroup_in_group // group_size_m

            by = by_outer

            k_blocks16 = eff_tile_k_bytes // 16
            layout_tx_wave_lane = fx.make_layout((4, 64), stride=(64, 1))
            layout_lane16 = fx.make_layout((4, 16), stride=(16, 1))

            # Single LDS slab as a fly-shared byte field; the double-buffered X
            # halves (ping/pong) are addressed by an element `lds_base` offset,
            # and lds_out / lds_tid / lds_tw are carved from the same base by
            # recast_iter at the legacy byte offsets (layout unchanged).
            lds_out_fly_dtype = fx.BFloat16 if out_is_bf16 else fx.Float16
            lds_x_b = 2 * int(tile_m) * int(lds_stride) * int(a_elem_bytes)
            lds_out_b = 2 * int(tile_m) * int(tile_n) if _use_cshuffle_epilog else 0
            lds_tid_off = max(lds_x_b, lds_out_b)
            lds_tw_off = lds_tid_off + int(tile_m) * 4

            @fx.struct
            class _MoeGemm2Smem:
                slab: fx.Array[fx.Uint8, lds_alloc_bytes, 16]

            _lds = fx.SharedAllocator().allocate(_MoeGemm2Smem).peek()
            lds_x = _lds.slab.ptr
            lds_out = (
                fx.recast_iter(lds_out_fly_dtype, lds_x)
                if _use_cshuffle_epilog
                else None
            )
            lds_tid = fx.recast_iter(fx.Int32, lds_x) + fx.Int64(lds_tid_off // 4)
            lds_tw = (
                fx.recast_iter(fx.Float32, lds_x) + fx.Int64(lds_tw_off // 4)
                if doweight_stage2
                else None
            )

            c_topk = topk

            c_a_pack = int(a_elem_vec_pack)
            x_elem = default_f8_type()
            vec16_elems = 16 if a_elem_bytes == 1 else 8
            x_rsrc = None
            if const_expr(not use_global_a):
                x_rows = fx.Index(i32_x_rows)
                c_elem_bytes = int(a_elem_bytes)
                x_nbytes_idx = _div_pow2(
                    x_rows * k_in * c_elem_bytes, int(a_elem_vec_pack)
                )
                x_nbytes_i32 = fx.Int32(x_nbytes_idx)
                x_rsrc = ptr_rsrc(arg_x, x_nbytes_i32)

            w_rsrc = ptr_rsrc(arg_w, w_nbytes)
            shared_w_rsrc = ptr_rsrc(arg_shared_w, shared_w_nbytes)

            out_elem_bytes = 1 if need_fp8_out else (4 if out_is_f32 else 2)
            # fp8 route-out row = [N fp8 value bytes | N/8 e8m0 scale bytes].
            scale_bytes_per_row = (int(model_dim) // 8) if need_fp8_out else 0
            out_row_bytes_const = int(model_dim) * int(out_elem_bytes) + int(
                scale_bytes_per_row
            )
            out_nbytes_idx = tokens_in * n_in * out_elem_bytes
            if const_expr(not bool(accumulate)):
                out_nbytes_idx = tokens_in * topk_idx * n_in * out_elem_bytes
            if const_expr(need_fp8_out):
                out_nbytes_idx = tokens_in * topk_idx * out_row_bytes_const
            out_nbytes_i32 = fx.Int32(out_nbytes_idx)
            out_rsrc = ptr_rsrc(arg_out, out_nbytes_i32)

            numids_rsrc = ptr_rsrc(arg_num_valid_ids, fx.Int32(4))
            num_valid_i32 = buffer_ops.buffer_load(
                numids_rsrc, fx.Int32(0), vec_width=1, dtype=T.i32
            )
            num_valid_i32 = rocdl.ReadfirstlaneOp(T.i32, num_valid_i32).res
            num_valid_idx = fx.Index(num_valid_i32)

            if const_expr(is_f4_a or is_f8_a):
                # #3476: use 256-padded K/32 to match host scale padding.
                kblk = scale_kblk_padded
                scale_rows = (num_valid_idx + 31) // 32 * 32
                sx_nbytes_idx = scale_rows * kblk
                sx_nbytes_i32 = fx.Int32(sx_nbytes_idx)
                sx_rsrc = ptr_rsrc(arg_scale_x, sx_nbytes_i32)
            else:
                sx_nbytes_idx = (tokens_in * c_topk) * 4
                sx_nbytes_i32 = fx.Int32(sx_nbytes_idx)
                sx_rsrc = ptr_rsrc(arg_scale_x, sx_nbytes_i32)

            kblk_w = scale_kblk_padded
            mn_w = experts * model_dim
            sw_nbytes_idx = mn_w * kblk_w
            sw_nbytes_i32 = fx.Int32(sw_nbytes_idx)
            sw_rsrc = ptr_rsrc(arg_scale_w, sw_nbytes_i32)
            shared_scale_rows = ((model_dim + 255) // 256) * 256
            shared_scale_cols = ((scale_kblk_padded + 7) // 8) * 8
            shared_sw_nbytes_i32 = fx.Int32(shared_scale_rows * shared_scale_cols)
            shared_sw_rsrc = ptr_rsrc(arg_shared_scale_w, shared_sw_nbytes_i32)

            sorted_nbytes_idx = size_expert_ids_in * tile_m * 4
            sorted_nbytes_i32 = fx.Int32(sorted_nbytes_idx)
            sorted_rsrc = ptr_rsrc(arg_sorted_token_ids, sorted_nbytes_i32)
            sorted_w_rsrc = ptr_rsrc(arg_sorted_weights, sorted_nbytes_i32)

            c_sbm = _sort_block_m
            c_tm = tile_m
            c1 = 1
            sort_blocks_ub = _div_pow2(
                size_expert_ids_in * c_tm + c_sbm - c1, _sort_block_m
            )
            eid_nbytes_idx = sort_blocks_ub * 4
            eid_nbytes_i32 = fx.Int32(eid_nbytes_idx)
            expert_rsrc = ptr_rsrc(arg_expert_ids, eid_nbytes_i32)
            bias_rsrc = ptr_rsrc(arg_bias, bias_nbytes) if enable_bias else None

            c0_p = fx.Index(0)
            c1_p = fx.Index(1)

            # Loop-invariant persistent-scheduling bounds, computed once.
            if const_expr(persistent):
                c_cu = cu_num
                c_tm_p = tile_m
                total_m_tiles = (num_valid_idx + c_tm_p - c1_p) // c_tm_p
                tiles_per_block_base = total_m_tiles // c_cu
                tiles_remainder = total_m_tiles - (tiles_per_block_base * c_cu)
                has_extra_tile = fx.Index(bx_persist) < tiles_remainder
                extra_tile = has_extra_tile.select(c1_p, c0_p)
                tiles_per_block = tiles_per_block_base + extra_tile
                start_tail = has_extra_tile.select(bx_persist, tiles_remainder)
                persist_start_tile = bx_persist * tiles_per_block_base + start_tail
                init_active = fx.Boolean(True)
            else:
                c_pm = fx.Index(persist_m)
                init_prev_expert = fx.Int32(0)
                init_prev_b_base = fx.Index(0)

            # Per-iteration state, rebound by _persist_iter each pass so the
            # nested body closures see the current iteration's values.
            bx = bx_m = bx_m_i32 = blk_valid = sort_blk = None
            expert_i32 = expert_idx = exp_valid = is_shared_expert = None
            expert_b_base = first_tok = first_tid = tile_has_tokens = None
            tokens_i32_guard = m_scale_shift_i32 = None

            def moe_gemm2_then_body(
                shared_b: bool = False,
                shared_n_half: int | None = None,
            ):
                body_b_has_full_operand = is_f8_b or shared_b
                body_tile_n = tile_n // 2 if shared_n_half is not None else tile_n
                body_n_offset = (
                    shared_n_half * body_tile_n if shared_n_half is not None else 0
                )
                n_idx = model_dim
                expert_off_idx = expert_idx * n_idx
                if const_expr(shared_b):
                    weight_expert_off_idx = fx.Index(0)
                    weight_scale_rsrc = shared_sw_rsrc
                else:
                    weight_expert_off_idx = expert_off_idx
                    weight_scale_rsrc = sw_rsrc

                def mixed_b_mfma(
                    a128,
                    b128,
                    acc,
                    opsel_a,
                    a_scale_val,
                    opsel_b,
                    b_scale_val,
                ):
                    return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        vec4_f32,
                        [
                            a128,
                            b128,
                            acc,
                            cbsz,
                            0 if shared_b else blgp,
                            opsel_a,
                            a_scale_val,
                            opsel_b,
                            b_scale_val,
                        ],
                    )

                if const_expr(bytes_per_thread_x % 16 == 0):
                    x_load_bytes = 16
                elif const_expr(bytes_per_thread_x % 8 == 0):
                    x_load_bytes = 8
                elif const_expr(bytes_per_thread_x % 4 == 0):
                    x_load_bytes = 4
                else:
                    raise ValueError(
                        f"bytes_per_thread_x ({bytes_per_thread_x}) must be divisible by 4 to use the dword-indexed load mapping."
                    )
                num_x_loads = bytes_per_thread_x // x_load_bytes
                chunk_i32 = x_load_bytes // 4

                c_k_div4 = _div_pow2(
                    _div_pow2(k_in, int(a_elem_vec_pack)) * int(a_elem_bytes),
                    4,
                )
                tile_k_dwords = (int(tile_k) * int(a_elem_bytes)) // (
                    4 * int(a_elem_vec_pack)
                )
                layout_x_tile_div4 = fx.make_layout(
                    (tile_m, tile_k_dwords), stride=(tile_k_dwords, 1)
                )
                c_chunk_i32 = chunk_i32
                tx_i32_base = tx * c_chunk_i32

                topk_i32 = fx.Int32(topk)
                mask24 = fx.Int32(0xFFFFFF)
                tokens_i32 = fx.Int32(tokens_in)

                def x_tile_chunk_coord_i32(i: int):
                    return tile_chunk_coord_i32(
                        tx_i32_base=tx_i32_base,
                        i=i,
                        total_threads=total_threads,
                        layout_tile_div4=layout_x_tile_div4,
                        chunk_i32=chunk_i32,
                    )

                x_load_vec_elems = (
                    x_load_bytes if a_elem_bytes == 1 else x_load_bytes // a_elem_bytes
                )

                def load_x(idx_i32):
                    if const_expr(use_global_a):
                        # Gather rows can span more than a 4 GiB buffer resource.
                        # Invalid routes already use row 0; K loads stay within a row.
                        ptr_type = fx.PointerType.get(
                            T.i32, address_space=fx.AddressSpace.Global, alignment=4
                        )
                        return fx.ptr_load(
                            fx.recast_iter(ptr_type, arg_x) + fx.Int64(idx_i32),
                            result_type=fx.Vector.make_type(chunk_i32, fx.Int32),
                        )
                    else:
                        # The 16B path uses element offsets; 8B/4B use bytes.
                        if const_expr(x_load_bytes == 16):
                            idx_elem = idx_i32 if a_elem_bytes == 1 else (idx_i32 * 2)
                            return buffer_copy_gmem16_dwordx4(
                                buffer_ops,
                                elem_type=x_elem,
                                idx_i32=idx_elem,
                                rsrc=x_rsrc,
                                vec_elems=vec16_elems,
                            )
                        idx_bytes = idx_i32 * 4
                        return _buffer_load_vec(
                            buffer_ops,
                            x_rsrc,
                            idx_bytes,
                            elem_type=x_elem,
                            vec_elems=x_load_vec_elems,
                            elem_bytes=a_elem_bytes,
                            offset_in_bytes=True,
                        )

                if const_expr(use_async_copy and a_elem_vec_pack > 1):
                    dma_bytes_pre = 16
                    eff_bytes_pre = (
                        int(tile_m) * int(eff_lds_stride) * int(a_elem_bytes)
                    )
                    num_x_addr_loads = max(
                        1, eff_bytes_pre // (total_threads * dma_bytes_pre)
                    )
                else:
                    num_x_addr_loads = num_x_loads
                x_row_base_div4 = []
                x_col_local_i32 = []
                x_row_local = []
                for i in range_constexpr(num_x_loads):
                    row_local, col_local_i32 = x_tile_chunk_coord_i32(i)
                    x_row_local.append(row_local)
                    x_col_local_i32.append(col_local_i32)

                    if const_expr(i < num_x_addr_loads):
                        sorted_row_i = bx_m + row_local
                        fused_i = buffer_ops.buffer_load(
                            sorted_rsrc, sorted_row_i, vec_width=1, dtype=T.i32
                        )
                        fused_u = fx.Uint32(fused_i)
                        t_i32 = fused_u & fx.Uint32(mask24)
                        s_i32 = fused_u >> 24

                        t_valid = t_i32 < fx.Uint32(tokens_i32)
                        s_valid = s_i32 < fx.Uint32(topk_i32)
                        ts_valid = t_valid & s_valid
                        t_safe = ts_valid.select(t_i32, fx.Uint32(0))
                        s_safe = ts_valid.select(s_i32, fx.Uint32(0))
                        row_ts_i32 = t_safe * fx.Uint32(topk_i32) + s_safe
                        row_ts_idx = fx.Index(row_ts_i32)

                        x_row_base_div4.append(row_ts_idx * c_k_div4)
                    else:
                        x_row_base_div4.append(fx.Index(0))

                def load_x_tile(base_k):
                    base_k_div4 = _div_pow2(
                        _div_pow2(base_k, int(a_elem_vec_pack)) * int(a_elem_bytes),
                        4,
                    )
                    parts = []
                    for i in range_constexpr(num_x_loads):
                        idx_i32 = x_row_base_div4[i] + base_k_div4 + x_col_local_i32[i]
                        x_vec = load_x(idx_i32)
                        parts.append(fx.Vector(x_vec).bitcast(i32_t))
                    return parts

                coord_wl = idx2crd(fx.Int32(tx), layout_tx_wave_lane)
                wave_id = coord_wl[0]
                lane_id = coord_wl[1]
                coord_l16 = idx2crd(fx.Int32(lane_id), layout_lane16)
                lane_div_16 = coord_l16[0]
                lane_mod_16 = coord_l16[1]

                row_a_lds = lane_mod_16

                col_offset_base = lane_div_16 * 16

                num_waves = 4
                body_n_per_wave = body_tile_n // num_waves
                body_num_acc_n = body_n_per_wave // 16
                c_n_per_wave = body_n_per_wave
                wave_mod_4 = _mod_pow2(wave_id, 4)
                n_tile_base = wave_mod_4 * c_n_per_wave

                body_by_n = by * tile_n + body_n_offset

                if const_expr(pack_N < scale_pack_n):
                    global_n_base = expert_off_idx + body_by_n + n_tile_base
                    n_off = _mod_pow2(_div_pow2(global_n_base, 16), scale_pack_n)
                    n_scale_shift_i32 = fx.Int32(n_off * 8)
                else:
                    n_scale_shift_i32 = None
                n_intra_list = [None] * body_num_acc_n
                n_blk_list = [None] * body_num_acc_n
                for i in range_constexpr(body_num_acc_n):
                    offset = i * 16
                    c_offset = offset
                    global_n = body_by_n + n_tile_base + c_offset + lane_mod_16
                    n_blk_list[i] = _div_pow2(global_n, 16)
                    n_intra_list[i] = _mod_pow2(global_n, 16)

                m_repeat = tile_m // 16
                k_unroll = tile_k_bytes // 128

                k_unroll_packed = k_unroll // pack_K
                m_repeat_packed = m_repeat // pack_M
                num_acc_n_packed = body_num_acc_n // pack_N

                def load_b_packs_k64(
                    base_k, ku: int, ni: int, *, n_blk_p=None, n_intra_p=None
                ):
                    """Load one B MFMA k-step.

                    fp4: single 16B load -> 2x i64 (lower MFMA half).
                    fp8: two adjacent k0 cells (32B) -> 4x i64 (full operand).

                    `n_blk_p` / `n_intra_p` allow callers to override the per-N
                    list. When ``None`` we fall back to the body-level defaults
                    (``n_blk_list`` / ``n_intra_list``).
                    """
                    blk = n_blk_p if n_blk_p is not None else n_blk_list
                    intra = n_intra_p if n_intra_p is not None else n_intra_list
                    routed_k0_base = _div_pow2(base_k, 64) + (ku * b_cells_per_ku)
                    k1 = lane_div_16
                    vec_elems = kpack_bytes // int(b_elem_bytes)

                    def load_cell(rsrc, expert_base, stride_n0, elem_type, k0):
                        idx_pack = (
                            expert_base
                            + blk[ni] * stride_n0
                            + k0 * b_stride_k0
                            + k1 * b_stride_klane
                            + intra[ni] * b_stride_nlane
                        )
                        b16 = _buffer_load_vec(
                            buffer_ops,
                            rsrc,
                            idx_pack,
                            elem_type=elem_type,
                            vec_elems=vec_elems,
                            elem_bytes=b_elem_bytes,
                            offset_in_bytes=(b_elem_bytes == 1),
                        )
                        b_i64x2 = fx.Vector(b16).bitcast(i64_t)
                        return (
                            b_i64x2[0],
                            b_i64x2[1],
                        )

                    if const_expr(shared_b):
                        # ``base_k`` uses the routed-weight storage width;
                        # recover the logical K offset for FP8 shared weights.
                        shared_k0_base = _div_pow2(base_k * b_byte_div, 64)
                        shared_k0_base += ku * 2
                        s0, s1 = load_cell(
                            shared_w_rsrc,
                            fx.Index(0),
                            shared_b_stride_n0,
                            default_f8_type(),
                            shared_k0_base,
                        )
                        s2, s3 = load_cell(
                            shared_w_rsrc,
                            fx.Index(0),
                            shared_b_stride_n0,
                            default_f8_type(),
                            shared_k0_base + 1,
                        )
                        return s0, s1, s2, s3

                    b0, b1 = load_cell(
                        w_rsrc,
                        expert_b_base,
                        b_stride_n0,
                        w_elem_type(),
                        routed_k0_base,
                    )
                    if const_expr(is_f8_b):
                        b2, b3 = load_cell(
                            w_rsrc,
                            expert_b_base,
                            b_stride_n0,
                            w_elem_type(),
                            routed_k0_base + 1,
                        )
                        return b0, b1, b2, b3
                    return b0, b1

                def accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p):
                    """Append one ku's (p0..p3) N-packs to b_tile (p2/p3 fp8-B only)."""
                    packs0, packs1, packs2, packs3 = [], [], [], []
                    for ni in range_constexpr(body_num_acc_n):
                        b = load_b_packs_k64(
                            base_k,
                            ku,
                            ni,
                            n_blk_p=n_blk_p,
                            n_intra_p=n_intra_p,
                        )
                        packs0.append(b[0])
                        packs1.append(b[1])
                        if const_expr(body_b_has_full_operand):
                            packs2.append(b[2])
                            packs3.append(b[3])
                    b_tile.append((packs0, packs1, packs2, packs3))

                def load_b_tile(base_k, *, n_blk_p=None, n_intra_p=None):
                    b_tile = []
                    for ku in range_constexpr(k_unroll):
                        accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p)
                    return b_tile

                b_split_enabled = k_unroll >= 2
                is_prefill_shape = (
                    int(tile_m) == 64
                    and int(body_tile_n) == 128
                    and int(tile_k) == 256
                    and bool(use_async_copy)
                    and a_elem_vec_pack > 1
                )
                if const_expr(b_split_enabled and is_prefill_shape and k_unroll >= 4):
                    b_split_ku = k_unroll - 1
                else:
                    b_split_ku = k_unroll // 2 if b_split_enabled else k_unroll

                def load_b_tile_lo(base_k, *, n_blk_p=None, n_intra_p=None):
                    """Load first half of B tile (ku < _b_split_ku)."""
                    b_tile = []
                    for ku in range_constexpr(b_split_ku):
                        accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p)
                    return b_tile

                def load_b_tile_hi(base_k, *, n_blk_p=None, n_intra_p=None):
                    """Load second half of B tile (ku >= _b_split_ku)."""
                    b_tile = []
                    for ku in range_constexpr(b_split_ku, k_unroll):
                        accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p)
                    return b_tile

                def load_scale(arg_scale, rsrc, scale_info, ku, mni):
                    k_lane = lane_div_16
                    n_lane = lane_mod_16
                    idx_pack = (
                        mni * scale_info.stride_n0
                        + ku * scale_info.stride_k0
                        + k_lane * scale_info.stride_klane
                        + n_lane
                    )
                    s = buffer_ops.buffer_load(rsrc, idx_pack, vec_width=1, dtype=T.i32)
                    return fx.Vector.from_elements([s], i32_t)

                def apply_k_shift(scale_vec, k_shift_bits):
                    if const_expr(k_shift_bits > 0):
                        val = fx.Vector(scale_vec)[0]
                        val = (fx.Uint32(val) >> fx.Uint32(k_shift_bits)).ir_value()
                        return fx.Vector.from_elements([val], i32_t)
                    return scale_vec

                def load_b_scale_tile(base_k, k_shift_bits=0, *, by_n_p=None):
                    """Load B-scale tile.

                    `by_n_p` overrides the body-default `by_n`.
                    """
                    byn = by_n_p if by_n_p is not None else body_by_n
                    b_scale_tile = []
                    for ku in range_constexpr(k_unroll_packed):
                        for ni in range_constexpr(num_acc_n_packed):
                            scale = load_scale(
                                arg_scale_w,
                                weight_scale_rsrc,
                                layout_b_scale,
                                ku + base_k,
                                ni
                                + _div_pow2(
                                    _div_pow2(
                                        weight_expert_off_idx + byn + n_tile_base,
                                        scale_pack_n,
                                    ),
                                    16,
                                ),
                            )
                            scale = apply_k_shift(scale, k_shift_bits)
                            b_scale_tile.append(scale)
                    return b_scale_tile

                def load_a_scale_tile(base_k, k_shift_bits=0):
                    a_scale_tile = []
                    for ku in range_constexpr(k_unroll_packed):
                        for mi in range_constexpr(m_repeat_packed):
                            scale = load_scale(
                                arg_scale_x,
                                sx_rsrc,
                                layout_a_scale,
                                ku + base_k,
                                mi + _div_pow2(_div_pow2(bx_m, scale_pack_m), 16),
                            )
                            scale = apply_k_shift(scale, k_shift_bits)
                            a_scale_tile.append(scale)
                    return a_scale_tile

                def prefetch_ab_scale_tile(base_k, k_shift_bits=0, *, by_n_p=None):
                    return [
                        load_a_scale_tile(base_k, k_shift_bits),
                        load_b_scale_tile(base_k, k_shift_bits, by_n_p=by_n_p),
                    ]

                def store_x_tile_to_lds(vec_x_in_parts, lds_base):
                    for i in range_constexpr(num_x_loads):
                        row_local = x_row_local[i]
                        col_local_i32 = x_col_local_i32[i]
                        if const_expr(x_load_bytes == 16):
                            lds_store_16b_xor16(
                                lds_ptr=lds_x,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base,
                                vec_part_i32x4=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )
                        elif const_expr(x_load_bytes == 8):
                            lds_store_8b_xor16(
                                lds_ptr=lds_x,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base,
                                vec_part_i32x2=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )
                        else:
                            lds_store_4b_xor16(
                                lds_ptr=lds_x,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base,
                                vec_part_i32x1=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )

                if const_expr(use_async_copy):
                    dma_bytes = 16
                    wave_size = 64
                    eff_bytes_per_buffer = (
                        int(tile_m) * int(eff_lds_stride) * int(a_elem_bytes)
                    )
                    num_dma_loads = max(
                        1, eff_bytes_per_buffer // (total_threads * dma_bytes)
                    )
                    c_a_elem_bytes_dma = int(a_elem_bytes)
                    c_wave_dma_bytes = wave_size * dma_bytes

                    def dma_x_tile_to_lds(base_k, lds_base):
                        c4_idx = 4
                        base_k_div4 = ((base_k // c_a_pack) * int(elem_bytes)) // 4

                        lds_ptr_i64 = None
                        for i in range_constexpr(num_dma_loads):
                            row_local_i = x_row_local[i]
                            col_local_i32_i = x_col_local_i32[i]
                            col_local_sw = swizzle_xor16(
                                row_local_i, col_local_i32_i * c4_idx, k_blocks16
                            )
                            row_k_dw = x_row_base_div4[i] + base_k_div4
                            global_byte_idx = row_k_dw * c4_idx + col_local_sw
                            if const_expr(use_global_a):
                                src = fx.recast_iter(fx.Uint8, arg_x) + fx.Int64(
                                    global_byte_idx
                                )
                                # global_load_lds needs each lane's explicit LDS address.
                                dst = lds_x + fx.Int64(
                                    lds_base * c_a_elem_bytes_dma
                                    + (tx + i * total_threads) * dma_bytes
                                )
                                rocdl.global_load_lds(
                                    fx.to_llvm_ptr(src),
                                    fx.to_llvm_ptr(dst),
                                    dma_bytes,
                                    0,
                                )
                            else:
                                global_offset = fx.Int32(global_byte_idx)

                                if const_expr(i == 0):
                                    lds_addr = (
                                        fx.ptrtoint(lds_x)
                                        + lds_base * c_a_elem_bytes_dma
                                        + wave_id * c_wave_dma_bytes
                                    )
                                    lds_ptr_i64 = rocdl.readfirstlane(
                                        T.i64, fx.Int64(lds_addr)
                                    )
                                else:
                                    lds_ptr_i64 = lds_ptr_i64 + fx.Int64(
                                        total_threads * dma_bytes
                                    )

                                lds_ptr = fx.to_llvm_ptr(
                                    fx.inttoptr(
                                        fx.PointerType.get(
                                            T.i8, fx.AddressSpace.Shared
                                        ),
                                        lds_ptr_i64,
                                    )
                                )

                                rocdl.raw_ptr_buffer_load_lds(
                                    x_rsrc,
                                    lds_ptr,
                                    fx.Int32(dma_bytes),
                                    global_offset,
                                    fx.Int32(0),
                                    fx.Int32(0),
                                    fx.Int32(0),
                                )

                    def prefetch_x_to_lds(base_k, lds_base):
                        dma_x_tile_to_lds(base_k, lds_base)

                def lds_load_packs_k64(curr_row_a_lds, col_base, lds_base):
                    col_base_swz_bytes = swizzle_xor16(
                        curr_row_a_lds, col_base, k_blocks16
                    )
                    col_base_swz = (
                        col_base_swz_bytes
                        if elem_bytes == 1
                        else (col_base_swz_bytes // 2)
                    )
                    idx_a16 = crd2idx(
                        [fx.Int32(curr_row_a_lds), fx.Int32(col_base_swz)], layout_lds
                    )
                    idx_a16 = idx_a16 + lds_base
                    loaded_u8 = fx.ptr_load(
                        fx.recast_iter(fx.Uint8, lds_x) + fx.Int64(idx_a16),
                        result_type=fx.Vector.make_type(16, fx.Uint8),
                    )
                    a_i64x2 = fx.Vector(loaded_u8).bitcast(fx.Int64)
                    a0 = a_i64x2[0]
                    a1 = a_i64x2[1]
                    return a0, a1

                def compute_tile(
                    acc_in,
                    b_tile_in,
                    lds_base,
                    a_scale=None,
                    b_scale=None,
                    *,
                    prefetch_epilogue: bool = False,
                    a0_prefetch=None,
                    a1_prefetch=None,
                    b_hi_loader=None,
                    n_scale_shift_p=None,
                    ku_count=None,
                ):
                    nss = (
                        n_scale_shift_p
                        if n_scale_shift_p is not None
                        else n_scale_shift_i32
                    )
                    # PR3117 stage2 NaN fix: restrict the MFMA K-loop to the valid
                    # to mfma_scale, eliminating 0*NaN propagation into the output.
                    ku_loop = k_unroll if ku_count is None else ku_count
                    if const_expr(b_hi_loader is not None):
                        b_tile_full = [None] * k_unroll
                        for i in range_constexpr(b_split_ku):
                            b_tile_full[i] = b_tile_in[i]
                    else:
                        b_tile_full = b_tile_in
                    acc_list = list(acc_in)
                    epilogue_pf = None
                    bias = None
                    if const_expr(prefetch_epilogue):
                        if const_expr(enable_bias):
                            bias = []
                            for ni in range_constexpr(body_num_acc_n):
                                global_n = (
                                    body_by_n + n_tile_base + ni * 16 + lane_mod_16
                                )
                                bias_offset = expert_off_idx + global_n
                                bias.append(load_bias_scalar(bias_rsrc, bias_offset))
                        tw_pf = None
                        if const_expr(doweight_stage2):
                            tw_pf = []
                            lane_div_16_mul4_pf = lane_div_16 * 4
                            T.vec(4, f32)
                            if const_expr(lds_tw is not None):
                                for mi in range_constexpr(m_repeat):
                                    mi_base_pf = mi * 16
                                    lds_row_pf = mi_base_pf + lane_div_16_mul4_pf
                                    tw_v4 = fx.ptr_load(
                                        lds_tw + fx.Int32(lds_row_pf),
                                        result_type=fx.Vector.make_type(4, fx.Float32),
                                    ).ir_value()
                                    for ii in range_constexpr(4):
                                        tw_pf.append(fx.Vector(tw_v4)[ii])
                            else:
                                for mi in range_constexpr(m_repeat):
                                    mi_base_pf = mi * 16
                                    base_row_pf = (
                                        bx_m + mi_base_pf + lane_div_16_mul4_pf
                                    )
                                    tw_v4 = buffer_ops.buffer_load(
                                        sorted_w_rsrc,
                                        base_row_pf,
                                        vec_width=4,
                                        dtype=f32,
                                    )
                                    for ii in range_constexpr(4):
                                        tw_pf.append(fx.Vector(tw_v4)[ii])
                        epilogue_pf = (None, tw_pf, bias)

                    c0_i64 = fx.Int64(0)

                    def pack_i64x4_to_i32x8(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)

                    pack_K_shift = (pack_K - 1).bit_length()
                    pack_K_mask = pack_K - 1

                    xdl_arb_hint = (
                        int(tile_m) == 64
                        and int(body_tile_n) == 128
                        and int(tile_k) == 256
                        and bool(use_async_copy)
                        and a_elem_vec_pack > 1
                    )
                    if const_expr(xdl_arb_hint):
                        rocdl.disable_xdl_arb_stall()

                    if const_expr(b_hi_loader is not None):
                        b_hi = b_hi_loader()
                        for bhi_i in range_constexpr(len(b_hi)):
                            b_tile_full[b_split_ku + bhi_i] = b_hi[bhi_i]

                    rocdl.s_setprio(1)

                    for k_idx in range_constexpr(ku_loop):
                        ku128 = k_idx >> pack_K_shift
                        ikxdl = k_idx & pack_K_mask

                        b_packs = b_tile_full[k_idx]
                        b_packs0 = b_packs[0]
                        b_packs1 = b_packs[1]
                        if const_expr(body_b_has_full_operand):
                            b_packs2 = b_packs[2]
                            b_packs3 = b_packs[3]

                        col_base = col_offset_base + (k_idx * 128) // a_elem_vec_pack

                        for mi in range_constexpr(m_repeat_packed):
                            a_scale_i32 = a_scale[ku128 * m_repeat_packed + mi]
                            a_scale_val = fx.Vector(a_scale_i32)[0]
                            if const_expr(m_scale_shift_i32 is not None):
                                a_scale_val = (
                                    fx.Uint32(a_scale_val)
                                    >> fx.Uint32(m_scale_shift_i32)
                                ).ir_value()
                            a128_list = [None] * pack_M
                            for imxdl in range_constexpr(pack_M):
                                col_base0 = col_base
                                mi_idx = mi * pack_M + imxdl
                                mi_val = mi_idx * 16
                                curr_row_a_lds = row_a_lds + mi_val

                                if const_expr(
                                    (a0_prefetch is not None)
                                    and (k_idx == 0)
                                    and (mi_idx == 0)
                                ):
                                    a0, a1 = a0_prefetch
                                elif const_expr(
                                    (a1_prefetch is not None)
                                    and (k_idx == 1)
                                    and (mi_idx == 0)
                                ):
                                    a0, a1 = a1_prefetch
                                else:
                                    a0, a1 = lds_load_packs_k64(
                                        curr_row_a_lds, col_base0, lds_base
                                    )

                                if const_expr(is_f8_a):
                                    col_base1 = col_base + 64
                                    a2, a3 = lds_load_packs_k64(
                                        curr_row_a_lds, col_base1, lds_base
                                    )
                                    a128_list[imxdl] = pack_i64x4_to_i32x8(
                                        a0, a1, a2, a3
                                    )
                                else:
                                    a128_list[imxdl] = pack_i64x4_to_i32x8(
                                        a0, a1, c0_i64, c0_i64
                                    )

                            for ni in range_constexpr(num_acc_n_packed):
                                b_scale_i32 = b_scale[ku128 * num_acc_n_packed + ni]
                                b_scale_val = fx.Vector(b_scale_i32)[0]
                                if const_expr(nss is not None):
                                    b_scale_val = (
                                        fx.Uint32(b_scale_val) >> fx.Uint32(nss)
                                    ).ir_value()

                                b128_list = [None] * pack_N
                                for inxdl in range_constexpr(pack_N):
                                    ni_idx = ni * pack_N + inxdl
                                    if const_expr(body_b_has_full_operand):
                                        b128_list[inxdl] = pack_i64x4_to_i32x8(
                                            b_packs0[ni_idx],
                                            b_packs1[ni_idx],
                                            b_packs2[ni_idx],
                                            b_packs3[ni_idx],
                                        )
                                    else:
                                        b128_list[inxdl] = pack_i64x4_to_i32x8(
                                            b_packs0[ni_idx],
                                            b_packs1[ni_idx],
                                            c0_i64,
                                            c0_i64,
                                        )

                                for imxdl in range_constexpr(pack_M):
                                    mi_idx = mi * pack_M + imxdl
                                    a128 = a128_list[imxdl]

                                    for inxdl in range_constexpr(pack_N):
                                        ni_idx = ni * pack_N + inxdl

                                        b128 = b128_list[inxdl]

                                        acc_idx = mi_idx * body_num_acc_n + ni_idx
                                        acc_list[acc_idx] = mixed_b_mfma(
                                            a128,
                                            b128,
                                            acc_list[acc_idx],
                                            ikxdl * scale_pack_m + imxdl,
                                            a_scale_val,
                                            ikxdl * scale_pack_n + inxdl,
                                            b_scale_val,
                                        )

                    return acc_list, epilogue_pf

                lds_tile_elems = tile_m * lds_stride
                lds_base_cur = fx.Index(0)
                lds_base_nxt = lds_tile_elems

                rocdl.sched_barrier(0)

                def hot_loop_scheduler():
                    mfma_group = body_num_acc_n
                    mfma_total = (k_unroll * 2) * m_repeat * mfma_group
                    mfma_per_iter = 2 * mfma_group
                    sche_iters = (
                        0 if mfma_per_iter == 0 else (mfma_total // mfma_per_iter)
                    )

                    rocdl.sched_dsrd(2)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    if const_expr(body_num_acc_n < 4):
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(1)
                        if const_expr(tile_m == 16):
                            rocdl.sched_vmem(1)
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(1)
                        if const_expr(tile_m == 16):
                            rocdl.sched_vmem(1)
                        rocdl.sched_mfma(1)

                    if const_expr(use_async_copy):
                        dswr_tail = 0
                    else:
                        dswr_tail = num_x_loads
                        if const_expr(dswr_tail > sche_iters):
                            dswr_tail = sche_iters
                    dswr_start = sche_iters - dswr_tail

                    for sche_i in range_constexpr(sche_iters):
                        rocdl.sched_vmem(1)
                        rocdl.sched_mfma(mfma_group)
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(mfma_group)
                        if const_expr(dswr_tail > 0 and sche_i >= dswr_start - 1):
                            rocdl.sched_dswr(1)

                    rocdl.sched_barrier(0)

                def k_shift_bits(k_py):
                    if const_expr(pack_K >= scale_pack_k):
                        return 0
                    return ((k_py // 128) % scale_pack_k) * scale_pack_m * 8

                def k_base(k_py):
                    return k_py // scale_pack_k // 128

                row_stride_bytes_pre = int(model_dim) * int(out_elem_bytes)
                use_buf_atomic_pre = bool(accumulate) and (
                    row_stride_bytes_pre <= 16384
                )
                c_tile_m_idx = tile_m
                tid_in_range = fx.Index(tx) < c_tile_m_idx
                r216_defer_tid = bool(
                    r139_xdma_first
                    and use_async_copy
                    and int(tile_m) == 64
                    and int(body_tile_n) == 128
                    and int(tile_k) == 256
                )

                def emit_tid_lds_prologue():
                    def _tid_then():
                        tid_row = bx_m + tx
                        tid_val = buffer_ops.buffer_load(
                            sorted_rsrc, tid_row, vec_width=1, dtype=T.i32
                        )
                        if const_expr(doweight_stage2):
                            tw_val_m = buffer_ops.buffer_load(
                                sorted_w_rsrc, tid_row, vec_width=1, dtype=f32
                            )
                        if const_expr(use_buf_atomic_pre):
                            t_pre = tid_val & fx.Int32(0xFFFFFF)
                            s_pre = fx.Uint32(tid_val) >> 24
                            row_byte_off = t_pre * fx.Int32(row_stride_bytes_pre)
                            global_row_i32 = fx.Int32(tid_row)
                            valid = (
                                (fx.Uint32(global_row_i32) < fx.Uint32(num_valid_i32))
                                & (fx.Uint32(t_pre) < fx.Uint32(tokens_i32_guard))
                                & (s_pre < fx.Uint32(topk))
                            )
                            # OOB under the output < 4 GiB - 1 MiB contract.
                            # Reserve 64 KiB for columns without uint32 wrap.
                            stored_val = valid.select(
                                fx.Int32(row_byte_off), fx.Int32(0xFFFF0000)
                            )
                        else:
                            stored_val = tid_val
                        fx.ptr_store(
                            fx.Vector.from_elements([stored_val], fx.Int32),
                            lds_tid + fx.Int32(tx),
                        )
                        if const_expr(doweight_stage2):
                            fx.ptr_store(
                                fx.Vector.from_elements([tw_val_m], fx.Float32),
                                lds_tw + fx.Int32(tx),
                            )

                    @flyc.jit
                    def _tid_dispatch():
                        if tid_in_range:
                            _tid_then()

                    _tid_dispatch()

                if const_expr(not r216_defer_tid):
                    emit_tid_lds_prologue()

                k0 = fx.Index(0)
                k0_bk = k0
                if const_expr(r139_xdma_first):
                    prefetch_x_to_lds(k0, lds_base_cur)
                    rocdl.sched_barrier(0)
                if const_expr(b_split_enabled):
                    b_cur = load_b_tile_lo(k0_bk)
                else:
                    b_cur = load_b_tile(k0_bk)
                a_scale_pong, b_scale_pong = prefetch_ab_scale_tile(
                    k_base(0), k_shift_bits(0)
                )
                rocdl.sched_barrier(0)
                if const_expr(not r139_xdma_first):
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k0, lds_base_cur)
                    else:
                        x_regs0 = load_x_tile(k0)
                        store_x_tile_to_lds(x_regs0, lds_base_cur)
                elif const_expr(not use_async_copy):
                    x_regs0 = load_x_tile(k0)
                    store_x_tile_to_lds(x_regs0, lds_base_cur)
                if const_expr(r216_defer_tid):
                    emit_tid_lds_prologue()
                    rocdl.sched_barrier(0)
                gpu.barrier()

                acc = [acc_init] * body_num_acc_n * m_repeat
                lds_base_pong = lds_base_cur
                lds_base_ping = lds_base_nxt

                a0_prefetch_pong = lds_load_packs_k64(
                    row_a_lds, col_offset_base, lds_base_pong
                )
                a1_col_base = col_offset_base + 128 // a_elem_vec_pack
                a1_prefetch_pong = (
                    lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_pong)
                    if pack_K >= 2
                    else None
                )

                num_k_tiles_py = num_k_tiles_per_batch
                odd_k_tiles = (num_k_tiles_py % 2) == 1
                tail_tiles = 1 if odd_k_tiles else 2
                k_main2_py = (num_k_tiles_py - tail_tiles) * int(tile_k)
                if const_expr(k_main2_py < 0):
                    k_main2_py = 0

                # uninitialized -> feeding them to mfma_scale yields NaN.  Skip
                K_per_ku_s2 = int(tile_k) // int(k_unroll)
                pad_ku_skip_s2 = (
                    min(int(k_unroll), int(inter_dim_pad) // K_per_ku_s2)
                    if inter_dim_pad > 0
                    else 0
                )
                tail_ku_s2 = int(k_unroll) - pad_ku_skip_s2

                c2_tile_k = tile_k * 2
                b_pong = b_cur
                k0_pong_bk = k0_bk

                # would create a region whose internal SSA values cannot be used
                def make_b_hi_loader(base_k):
                    """Create a b_hi_loader callable for a given base_k."""
                    return lambda bk=base_k: load_b_tile_hi(bk)

                if const_expr(k_main2_py > 0):
                    for k_iv_py in range_constexpr(0, k_main2_py, tile_k * 2):
                        k_iv = fx.Index(k_iv_py)
                        next_k1 = k_iv + tile_k
                        next_k1_py = k_iv_py + tile_k
                        next_k1_bk = next_k1 // b_byte_div
                        if const_expr(use_async_copy):
                            prefetch_x_to_lds(next_k1, lds_base_ping)
                        else:
                            x_regs_ping = load_x_tile(next_k1)
                        a_scale_ping, b_scale_ping = prefetch_ab_scale_tile(
                            k_base(next_k1_py), k_shift_bits(next_k1_py)
                        )
                        b_ping_lo = (
                            load_b_tile_lo(next_k1_bk)
                            if b_split_enabled
                            else load_b_tile(next_k1_bk)
                        )

                        acc, _ = compute_tile(
                            acc,
                            b_pong,
                            lds_base_pong,
                            a_scale_pong,
                            b_scale_pong,
                            a0_prefetch=a0_prefetch_pong,
                            a1_prefetch=a1_prefetch_pong,
                            b_hi_loader=(
                                make_b_hi_loader(k0_pong_bk)
                                if b_split_enabled
                                else None
                            ),
                        )
                        if const_expr(not use_async_copy):
                            store_x_tile_to_lds(x_regs_ping, lds_base_ping)
                        gpu.barrier()

                        a0_prefetch_ping = lds_load_packs_k64(
                            row_a_lds, col_offset_base, lds_base_ping
                        )
                        a1_prefetch_ping = (
                            lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_ping)
                            if pack_K >= 2
                            else None
                        )

                        next_k2 = k_iv + c2_tile_k
                        next_k2_py = k_iv_py + tile_k * 2
                        next_k2_bk = next_k2 // b_byte_div
                        if const_expr(use_async_copy):
                            prefetch_x_to_lds(next_k2, lds_base_pong)
                        else:
                            x_regs_pong = load_x_tile(next_k2)
                        a_scale_pong, b_scale_pong = prefetch_ab_scale_tile(
                            k_base(next_k2_py), k_shift_bits(next_k2_py)
                        )
                        b_pong = (
                            load_b_tile_lo(next_k2_bk)
                            if b_split_enabled
                            else load_b_tile(next_k2_bk)
                        )

                        acc, _ = compute_tile(
                            acc,
                            b_ping_lo,
                            lds_base_ping,
                            a_scale_ping,
                            b_scale_ping,
                            a0_prefetch=a0_prefetch_ping,
                            a1_prefetch=a1_prefetch_ping,
                            b_hi_loader=(
                                make_b_hi_loader(next_k1_bk)
                                if b_split_enabled
                                else None
                            ),
                        )
                        k0_pong_bk = next_k2_bk
                        if const_expr(not use_async_copy):
                            store_x_tile_to_lds(x_regs_pong, lds_base_pong)
                        gpu.barrier()

                        a0_prefetch_pong = lds_load_packs_k64(
                            row_a_lds, col_offset_base, lds_base_pong
                        )
                        a1_prefetch_pong = (
                            lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_pong)
                            if pack_K >= 2
                            else None
                        )

                if const_expr(odd_k_tiles):
                    acc, epilogue_pf = compute_tile(
                        acc,
                        b_pong,
                        lds_base_pong,
                        a_scale_pong,
                        b_scale_pong,
                        a0_prefetch=a0_prefetch_pong,
                        a1_prefetch=a1_prefetch_pong,
                        prefetch_epilogue=True,
                        ku_count=tail_ku_s2,
                        b_hi_loader=(
                            make_b_hi_loader(k0_pong_bk) if b_split_enabled else None
                        ),
                    )

                else:
                    k_tail1 = (k_in + tile_k - 1) // tile_k * tile_k - tile_k
                    k_tail1_py = (
                        int(inter_dim) + tile_k - 1
                    ) // tile_k * tile_k - tile_k
                    k_tail1_bk = k_tail1 // b_byte_div
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k_tail1, lds_base_ping)
                    else:
                        x_regs_ping = load_x_tile(k_tail1)
                    b_ping_lo = (
                        load_b_tile_lo(k_tail1_bk)
                        if b_split_enabled
                        else load_b_tile(k_tail1_bk)
                    )
                    a_scale_ping, b_scale_ping = prefetch_ab_scale_tile(
                        k_base(k_tail1_py), k_shift_bits(k_tail1_py)
                    )

                    acc, _ = compute_tile(
                        acc,
                        b_pong,
                        lds_base_pong,
                        a_scale_pong,
                        b_scale_pong,
                        a0_prefetch=a0_prefetch_pong,
                        a1_prefetch=a1_prefetch_pong,
                        b_hi_loader=(
                            make_b_hi_loader(k0_pong_bk) if b_split_enabled else None
                        ),
                    )

                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs_ping, lds_base_ping)
                    gpu.barrier()

                    a0_prefetch_ping = lds_load_packs_k64(
                        row_a_lds, col_offset_base, lds_base_ping
                    )
                    a1_prefetch_ping = (
                        lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_ping)
                        if pack_K >= 2
                        else None
                    )
                    acc, epilogue_pf = compute_tile(
                        acc,
                        b_ping_lo,
                        lds_base_ping,
                        a_scale_ping,
                        b_scale_ping,
                        a0_prefetch=a0_prefetch_ping,
                        a1_prefetch=a1_prefetch_ping,
                        prefetch_epilogue=True,
                        ku_count=tail_ku_s2,
                        b_hi_loader=(
                            make_b_hi_loader(k_tail1_bk) if b_split_enabled else None
                        ),
                    )

                tw_pf = None
                bias_pf = None
                if const_expr(epilogue_pf is not None):
                    _, tw_pf, bias_pf = epilogue_pf

                mask24_i32 = fx.Int32(0xFFFFFF)
                topk_i32_v = topk_i32

                zero_i32 = fx.Int32(0)

                def atomic_add_f16x2(val_f16x2, byte_off_i32):
                    rocdl.raw_ptr_buffer_atomic_fadd(
                        val_f16x2,
                        out_rsrc,
                        byte_off_i32,
                        zero_i32,
                        zero_i32,
                    )

                if const_expr(lds_out is None):
                    raise RuntimeError(
                        "FLIR_MOE_STAGE2_CSHUFFLE=1 but lds_out is not allocated/aliased."
                    )

                out_base_i64 = fx.Int64(fx.ptrtoint(arg_out))
                out_base_idx = fx.Index(out_base_i64)

                def write_row_to_lds(
                    *,
                    mi: int,
                    ii: int,
                    row_in_tile,
                    row,
                    row_base_lds,
                    col_base_local,
                    num_acc_n: int,
                    lds_out,
                ):
                    if const_expr(doweight_stage2):
                        tw_idx = (mi * 4) + ii
                        if const_expr(tw_pf is not None):
                            tw = tw_pf[tw_idx]
                        else:
                            tw = buffer_ops.buffer_load(
                                sorted_w_rsrc, row, vec_width=1, dtype=f32
                            )

                    for ni in range_constexpr(num_acc_n):
                        col_local = col_base_local + (ni * 16)
                        acc_idx = mi * num_acc_n + ni
                        v = fx.Vector(acc[acc_idx])[ii]
                        if const_expr(enable_bias):
                            v = v + bias_pf[ni]

                        if const_expr(doweight_stage2):
                            v = v * tw
                        out_ty = fx.Numeric.from_ir_type(out_elem())
                        v_out = v.to(out_ty)

                        lds_idx = row_base_lds + col_local
                        out_fly_dtype = fx.BFloat16 if out_is_bf16 else fx.Float16
                        fx.ptr_store(
                            fx.Vector.from_elements([v_out], out_fly_dtype),
                            lds_out + fx.Int32(lds_idx),
                        )

                row_stride_bytes_py = int(model_dim) * int(out_elem_bytes)
                use_buf_atomic = bool(accumulate) and (row_stride_bytes_py <= 16384)
                out_elem_bytes_i32 = (
                    fx.Int32(int(out_elem_bytes)) if use_buf_atomic else None
                )

                def precompute_row(*, row_local, row):
                    if const_expr(use_buf_atomic):
                        row_byte_off_i32 = fx.ptr_load(
                            lds_tid + fx.Int32(row_local)
                        ).ir_value()
                        return (
                            (None, None, row_byte_off_i32),
                            None,
                        )
                    fused2 = fx.ptr_load(lds_tid + fx.Int32(row_local)).ir_value()
                    row_i32 = fx.Int32(row)
                    row_valid0 = fx.Uint32(row_i32) < fx.Uint32(num_valid_i32)
                    t = fused2 & mask24_i32
                    s = fused2 >> 24
                    t_ok = fx.Uint32(t) < fx.Uint32(tokens_i32)
                    s_ok = fx.Uint32(s) < fx.Uint32(topk_i32_v)
                    row_valid = (row_valid0 & (t_ok & s_ok)).ir_value()
                    t_idx = fx.Index(t)
                    s_idx = fx.Index(s)
                    ts_idx = t_idx * topk + s_idx
                    if const_expr(accumulate):
                        row_byte_base = out_base_idx + t_idx * (
                            model_dim * out_elem_bytes
                        )
                    elif const_expr(need_fp8_out):
                        row_byte_base = out_base_idx + ts_idx * out_row_bytes_const
                    else:
                        row_byte_base = out_base_idx + ts_idx * (
                            model_dim * out_elem_bytes
                        )
                    row_byte_off_i32 = None
                    return ((fused2, row_byte_base, row_byte_off_i32), row_valid)

                def store_pair(*, row_local, row, row_ctx, col_pair0, col_g0, frag):
                    _fused, row_byte_base, row_byte_off_i32 = row_ctx
                    if const_expr(need_fp8_out):
                        # frag is vector<e_vec x f32>; e_vec==8 == one opus
                        # 8-col MXFP8 group. Quantize to e4m3 + one e8m0 byte.
                        c0_i32_q = fx.Int32(0)
                        c1_i32_q = fx.Int32(1)
                        c7_i32_q = fx.Int32(7)
                        c23_i32_q = fx.Int32(23)
                        c254_i32_q = fx.Int32(254)
                        c255_i32_q = fx.Int32(0xFF)
                        c0_f32_q = fx.Float32(0.0)
                        frag_vec = fx.Vector(frag)
                        frag_vals = []
                        for i in range_constexpr(e_vec):
                            frag_vals.append(frag_vec[i].to(fx.Float32))
                        local_max = c0_f32_q
                        for i in range_constexpr(e_vec):
                            local_max = fx.max(local_max, abs(frag_vals[i]))
                        # opus: E = bf16/f32 biased exp(amax) - 7, clamp E>=1,
                        # E=0 when amax==0. scale byte = E; dequant = fp8*2^(E-127).
                        amax_bits = local_max.bitcast(fx.Int32)
                        ax_e = (amax_bits >> c23_i32_q) & c255_i32_q
                        E = ax_e - c7_i32_q
                        E = (E > c1_i32_q).select(E, c1_i32_q)
                        E = (amax_bits == c0_i32_q).select(c0_i32_q, E)
                        quant_scale = ((c254_i32_q - E) << c23_i32_q).bitcast(
                            fx.Float32
                        )
                        scaled_vals = []
                        for i in range_constexpr(e_vec):
                            scaled_vals.append(frag_vals[i] * quant_scale)
                        ptr_addr_idx = row_byte_base + col_g0
                        for wg in range_constexpr(e_vec // 4):
                            b = wg * 4
                            packed_w = c0_i32_q
                            packed_w = rocdl.cvt_pk_fp8_f32(
                                T.i32, scaled_vals[b], scaled_vals[b + 1], packed_w, 0
                            )
                            packed_w = rocdl.cvt_pk_fp8_f32(
                                T.i32,
                                scaled_vals[b + 2],
                                scaled_vals[b + 3],
                                packed_w,
                                1,
                            )
                            word_ptr = ptr_addr_idx + (wg * 4)
                            packed_raw = (
                                packed_w._value
                                if hasattr(packed_w, "_value")
                                else packed_w
                            )
                            fx.generic_store(
                                _idx_to_fly_ptr(word_ptr, packed_raw, 4),
                                packed_raw,
                                nontemporal=True,
                            )
                        # e8m0 scale byte at [model_dim + col_g0/8].
                        scale_byte_idx = row_byte_base + model_dim + (col_g0 // 8)
                        e8m0_raw = fx.Int8(E).ir_value()
                        fx.generic_store(
                            _idx_to_fly_ptr(scale_byte_idx, e8m0_raw, 1),
                            e8m0_raw,
                            nontemporal=True,
                        )
                    elif const_expr(not bool(accumulate)):
                        col_idx = col_g0
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_v = frag._value if hasattr(frag, "_value") else frag
                        fx.generic_store(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_v, e_vec * out_elem_bytes
                            ),
                            frag_v,
                            nontemporal=True,
                        )
                    elif const_expr(use_buf_atomic):
                        col_i32 = fx.Int32(col_g0)
                        col_byte_off_i32 = col_i32 * out_elem_bytes_i32
                        byte_off_i32 = row_byte_off_i32 + col_byte_off_i32
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            frag,
                            out_rsrc,
                            byte_off_i32,
                            zero_i32,
                            zero_i32,
                        )
                    else:
                        col_idx = col_g0
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_vec = fx.Vector(frag)
                        fx.atomic_add(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_vec, e_vec * out_elem_bytes
                            ),
                            frag_vec,
                            syncscope="agent",
                        )

                e_vec = 2 if accumulate else min(body_tile_n // 32, 8)
                rocdl.s_setprio(3)
                c_shuffle_epilog(
                    tile_m=tile_m,
                    tile_n=body_tile_n,
                    e_vec=e_vec,
                    m_repeat=m_repeat,
                    num_acc_n=body_num_acc_n,
                    tx=tx,
                    lane_div_16=lane_div_16,
                    lane_mod_16=lane_mod_16,
                    bx_m=bx_m,
                    by_n=body_by_n,
                    n_tile_base=n_tile_base,
                    lds_out=lds_out,
                    frag_elem_type=(T.bf16 if out_is_bf16 else T.f16),
                    write_row_to_lds=write_row_to_lds,
                    precompute_row=precompute_row,
                    store_pair=store_pair,
                )
                rocdl.s_setprio(0)

            def emit_moe_gemm2_body():
                if const_expr(heterogeneous_b):

                    def _fmt_then():
                        if const_expr(serial_shared_n):
                            moe_gemm2_then_body(shared_b=True, shared_n_half=0)
                            rocdl.s_waitcnt(0)
                            barrier(vmcnt=0, lgkmcnt=0)
                            moe_gemm2_then_body(shared_b=True, shared_n_half=1)
                        else:
                            moe_gemm2_then_body(shared_b=True)

                    @flyc.jit
                    def _fmt_dispatch():
                        if fx.Boolean(is_shared_expert):
                            _fmt_then()
                        else:
                            moe_gemm2_then_body(shared_b=False)

                    _fmt_dispatch()
                else:
                    moe_gemm2_then_body()

            def _persist_setup(mi_p, prev_expert_i32=None, prev_expert_b_base=None):
                nonlocal bx, bx_m, bx_m_i32, blk_valid, sort_blk
                nonlocal expert_i32, expert_idx, exp_valid, is_shared_expert
                nonlocal expert_b_base, first_tok, first_tid, tile_has_tokens
                nonlocal tokens_i32_guard, m_scale_shift_i32
                if const_expr(persistent):
                    bx = persist_start_tile + mi_p
                else:
                    bx = bx_persist * persist_m + mi_p
                bx_m = bx * tile_m
                bx_m_i32 = fx.Int32(bx_m)
                blk_valid = fx.Uint32(bx_m_i32) < fx.Uint32(num_valid_i32)
                sort_blk = _div_pow2(bx_m, _sort_block_m)
                expert_i32 = buffer_ops.buffer_load(
                    expert_rsrc, sort_blk, vec_width=1, dtype=T.i32
                )
                expert_idx = fx.Index(expert_i32)
                exp_valid = fx.Uint32(expert_i32) < fx.Uint32(experts)
                if const_expr(heterogeneous_b):
                    is_shared_expert = fx.Int32(expert_i32) == fx.Int32(
                        shared_expert_id
                    )
                if const_expr(persistent):
                    expert_b_base = expert_idx * expert_b_stride
                else:
                    delta_expert = fx.Int32(expert_i32) - fx.Int32(prev_expert_i32)
                    delta_expert_idx = fx.Index(delta_expert)
                    delta_b = delta_expert_idx * expert_b_stride
                    expert_b_base = prev_expert_b_base + delta_b
                first_tok = buffer_ops.buffer_load(
                    sorted_rsrc, bx_m, vec_width=1, dtype=T.i32
                )
                first_tid = fx.Int32(first_tok) & 0xFFFFFF
                tokens_i32_guard = fx.Int32(tokens_in)
                tile_has_tokens = fx.Uint32(first_tid) < fx.Uint32(tokens_i32_guard)
                if const_expr(pack_M < scale_pack_m):
                    m_off = _mod_pow2(_div_pow2(bx_m, 16), scale_pack_m)
                    m_scale_shift_i32 = fx.Int32(m_off * 8)
                else:
                    m_scale_shift_i32 = None

            # The persistent variant carries "still active"; the other carries the
            # previous expert and its B base, to rebase by the expert delta.
            if const_expr(persistent):
                loop_end, loop_init = tiles_per_block, [init_active]
            else:
                loop_end, loop_init = c_pm, [init_prev_expert, init_prev_b_base]

            def _persist_iter(mi_p, state):
                _persist_setup(mi_p, *([] if persistent else [state[0], state[1]]))
                if const_expr(persistent):
                    cur_active = fx.Boolean(state[0]) & blk_valid
                    guard = cur_active & (exp_valid & tile_has_tokens)
                else:
                    guard = blk_valid & (exp_valid & tile_has_tokens)

                @flyc.jit
                def _gemm2_valid_dispatch():
                    if guard:
                        emit_moe_gemm2_body()

                _gemm2_valid_dispatch()
                gpu.barrier()
                return [cur_active] if persistent else [expert_i32, expert_b_base]

            @flyc.jit
            def _run_persist():
                for mi_p, state in range(c0_p, loop_end, c1_p, init=loop_init):
                    yield _persist_iter(mi_p, state)

            _run_persist()

    if heterogeneous_b:

        @flyc.kernel(name=module_name)
        def moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            _emit_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )

    else:

        @flyc.kernel(name=module_name)
        def moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            _emit_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )

    cache_tag = (
        module_name,
        a_dtype,
        b_dtype,
        out_dtype,
        tile_m,
        tile_n,
        tile_k,
        doweight_stage2,
        accumulate,
        enable_bias,
        model_dim_pad,
        inter_dim_pad,
        use_cshuffle_epilog,
        persist_m,
        _sort_block_m,
        cu_num if persistent else 0,
        waves_per_eu,
        use_async_copy,
        use_global_a,
        xcd_swizzle,
    )
    if heterogeneous_b:
        cache_tag += (shared_expert_id,)

    def _launch_mixed_moe_gemm2(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        arg_scale_x: fx.Pointer,
        arg_scale_w: fx.Pointer,
        arg_shared_w: fx.Pointer,
        arg_shared_scale_w: fx.Pointer,
        arg_sorted_token_ids: fx.Pointer,
        arg_expert_ids: fx.Pointer,
        arg_sorted_weights: fx.Pointer,
        arg_num_valid_ids: fx.Pointer,
        arg_bias: fx.Pointer,
        i32_tokens_in: fx.Int32,
        i32_x_rows: fx.Int32,
        i32_n_in: fx.Int32,
        i32_k_in: fx.Int32,
        i32_size_expert_ids_in: fx.Int32,
        stream: fx.Stream,
    ):
        _ = cache_tag
        # LDS bytes are tracked automatically by the fly SharedAllocator; no
        # manual finalize is needed.
        ctx = CompilationContext.get_current()

        n_in = fx.Int64(i32_n_in)
        tile_n_idx = tile_n
        model_dim_pad_idx = model_dim_pad
        gx = (n_in - model_dim_pad_idx + tile_n_idx - 1) // tile_n_idx
        if const_expr(persistent):
            gy = cu_num
        else:
            c_pm_l = persist_m
            gy = (fx.Int64(i32_size_expert_ids_in) + c_pm_l - 1) // c_pm_l

        if const_expr(heterogeneous_b):
            launcher = moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )
        else:
            launcher = moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )
        if const_expr(waves_per_eu is not None):
            wpe = int(waves_per_eu)
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = convert_to_mlir_attr(wpe)
        launcher.launch(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    if heterogeneous_b:

        @flyc.jit
        def launch_mixed_moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                stream,
            )

    else:

        @flyc.jit
        def launch_mixed_moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                stream,
            )

    return launch_mixed_moe_gemm2


# ---------------------------------------------------------------------------
# DSv4.1 EP decode: one-launch routing sort + moe_buf zeroing.
# Workgroup 0 sorts every route of the call in LDS with a per-local-expert token
# bitmask (an expert x token bit is set by LDS OR, which is order-independent;
# a route's slot is the popcount of the bits below it, so no atomic hands out a
# position); workgroups 1.. zero moe_buf with 16-byte stores. The outputs match
# the Opus / FlyDSL counting sorts: per local expert (ascending global id) its
# routes in ascending token order, packed (slot << 24) | token, each expert padded
# to the unit with (topk << 24) | M and weight 0; one local expert id per unit
# block; num_valid_ids = [padded rows, M]. Every region is written by one writer.
# ---------------------------------------------------------------------------
_DSV41_SORT_BLOCK = 1024

import functools as _functools  # noqa: E402


def dsv41_sort_zero_quant_groups(tokens: int, model_dim: int, cap: int = 160) -> int:
    """Quant workgroups of the folded prologue: one thread per 1x32 group, at most `cap` workgroups (grid-strided)."""
    return max(1, min((tokens * (model_dim // 32) + _DSV41_SORT_BLOCK - 1) // _DSV41_SORT_BLOCK, cap))


@_functools.cache
def compile_dsv41_sort_zero(*, n_global_experts: int, n_local_experts: int, topk: int, tokens: int,
                            unit: int, model_dim: int = 0, n_quant: int = 0, fast_head: bool = False):
    """model_dim / n_quant > 0 add the MXFP8 activation quant as workgroups 1..n_quant (the zeroing moves behind
    them): byte-identical to per_1x32_mx_quant_hip(bf16 -> fp8 e4m3fn, e8m0 scales, shuffle=False) on gfx950 --
    amax floored at 1e-10, scale = RoundUp(amax / 448) as a power of two, x / scale clamped to +-448, RNE convert.
    fast_head: the sort runs three workgroup barriers instead of six -- the global -> local expert id from per-wave
    ballots of the mask held in SGPRs (no LDS table), per-expert counts from LDS atomics during the bitmask pass,
    the word scan in segments sized to the words per expert, and the block prefix in one wave. Same bytes out."""
    from flydsl.compiler.ast_rewriter import ASTRewriter
    _ast_transform = ASTRewriter.transform
    from .moe_sorting_kernel import (
        DPP_BANK_MASK, DPP_ROW_MASK, _allwave_inclusive_prefix_sum, _buf_iter, _dpp_intra_wave_prefix_sum, _gld,
        _gst, _lds_load_raw, _lds_store_raw, _unwrap_val,
    )

    def _seg_inclusive_scan(val, lane, seg):
        """Inclusive prefix sum within each `seg`-lane segment of a wave (seg a power of two <= 32)."""
        if seg >= 32:
            return _seg32_inclusive_scan(val, lane)
        zero_raw = _unwrap_val(fx.Int32(0))
        ls = lane & fx.Int32(seg - 1)
        shift = 1
        while shift < seg:
            remote = rocdl.update_dpp(T.i32, zero_raw, _unwrap_val(val), 0x110 + shift, DPP_ROW_MASK, DPP_BANK_MASK,
                                      True)
            val = (ls >= fx.Int32(shift)).select(val + fx.Int32(remote), val)
            shift *= 2
        return val

    def _seg32_inclusive_scan(val, lane):
        """Inclusive prefix sum within each 32-lane half of a wave (DPP rows of 16, then one bpermute)."""
        zero_raw = _unwrap_val(fx.Int32(0))
        l16 = lane & fx.Int32(15)
        for shift in (1, 2, 4, 8):
            remote = rocdl.update_dpp(T.i32, zero_raw, _unwrap_val(val), 0x110 + shift, DPP_ROW_MASK, DPP_BANK_MASK,
                                      True)
            val = (l16 >= fx.Int32(shift)).select(val + fx.Int32(remote), val)
        src = (lane & fx.Int32(0x30)) - fx.Int32(1)
        remote16 = rocdl.ds_bpermute(T.i32, src * fx.Int32(4), val)
        return ((lane & fx.Int32(31)) >= fx.Int32(16)).select(val + fx.Int32(remote16), val)

    BLK = _DSV41_SORT_BLOCK
    WARP = 64
    NWAVES = BLK // WARP
    EG = n_global_experts
    EL = n_local_experts
    NW = (tokens + 31) // 32          # bitmask words per local expert
    assert EG <= BLK and NW <= 32 and EL <= BLK
    MAXB = (tokens + unit - 1) // unit  # blocks one expert can need (one route per token per expert)
    ROUTES = tokens * topk

    @fx.struct
    class SortStorage:
        bm: fx.Array[fx.Int32, EL * NW, 16]
        wpre: fx.Array[fx.Int32, EL * NW, 16]
        cnt: fx.Array[fx.Int32, EL, 16]
        bpre: fx.Array[fx.Int32, EL, 16]
        lidtab: fx.Array[fx.Int32, EG, 16]
        scratch: fx.Array[fx.Int32, BLK // 64, 16]
        scratch2: fx.Array[fx.Int32, BLK // 64, 16]

    @_ast_transform
    def _zero_body(bid, tid, base, moe_buf_it, i32_moe_buf_elems, c0, c1, oob):
        total_v4 = i32_moe_buf_elems >> 2
        stride = (gpu.grid_dim.x - base) * fx.Int32(BLK)
        gid = (bid - base) * fx.Int32(BLK) + tid
        niters = (total_v4 + stride - c1) // stride
        zv4 = fx.full(4, 0, fx.Int32)
        for _z in range(c0, niters, c1):
            idx = gid + fx.Int32(_z) * stride
            fx.ptr_store(zv4, moe_buf_it + fx.Int64((idx < total_v4).select(idx * fx.Int32(4), oob)))

    NQ = n_quant
    QG = tokens * (model_dim // 32)    # 1x32 groups
    QSTRIDE = NQ * BLK
    QITERS = (QG + QSTRIDE - 1) // QSTRIDE if NQ else 0

    @_ast_transform
    def _quant_body(bid, tid, hid_t, a1_t, a1s_t, c0, c1, oob):
        hid_it = _buf_iter(hid_t)     # bf16 pairs as i32
        a1_it = _buf_iter(a1_t)       # fp8 quads as i32
        a1s_it = _buf_iter(a1s_t)     # e8m0 bytes
        v4i32 = T.vec(4, T.i32)
        m_lo = fx.Int32(0x7FFF0000 | 0xFFFF)  # abs mask
        hi_mask = fx.Int32(-65536)            # 0xFFFF0000
        c16 = fx.Int32(16)
        c23 = fx.Int32(23)
        f_floor = fx.Float32(1e-10)
        f_inv448 = fx.Float32(1.0 / 448.0)
        f_hi = fx.Float32(448.0)
        f_lo = fx.Float32(-448.0)
        g0 = (bid - c1) * fx.Int32(BLK) + tid
        for it in range_constexpr(QITERS):
            g = g0 + fx.Int32(it * QSTRIDE)
            gv = g < fx.Int32(QG)
            gc = gv.select(g, c0)       # tail lanes re-read group 0 and store nothing
            base = gc * fx.Int32(16)
            words = []
            for q in range_constexpr(4):
                v = fx.Vector(fx.ptr_load(hid_it + fx.Int64(base + fx.Int32(q * 4)), v4i32))
                for j in range_constexpr(4):
                    words.append(v[j])
            vals = []
            amax_bits = fx.Int32(0)
            for w in words:
                lo = w << c16
                hi = w & hi_mask
                vals.append(lo.bitcast(fx.Float32))
                vals.append(hi.bitcast(fx.Float32))
                # |x| of a non-NaN float orders as its bit pattern.
                amax_bits = fx.max(amax_bits, fx.max(lo & m_lo, hi & m_lo))
            amax = fx.maxnumf(amax_bits.bitcast(fx.Float32), f_floor)
            u = (amax * f_inv448).bitcast(fx.Int32)
            ex = (u >> c23) & fx.Int32(0xFF)
            bump = ((u & fx.Int32(0x7FFFFF)) != c0) & (ex < fx.Int32(0xFF))
            ex = ex + bump.select(c1, c0)
            inv = ((fx.Int32(254) - ex) << c23).bitcast(fx.Float32)
            obase = gc * fx.Int32(8)
            packed = []
            for k in range_constexpr(8):
                pw = c0
                for h in range_constexpr(2):
                    a = fx.minnumf(fx.maxnumf(vals[4 * k + 2 * h] * inv, f_lo), f_hi)
                    b = fx.minnumf(fx.maxnumf(vals[4 * k + 2 * h + 1] * inv, f_lo), f_hi)
                    pw = rocdl.cvt_pk_fp8_f32(T.i32, a, b, pw, h)
                packed.append(pw)
            v0 = fx.Vector.from_elements([packed[j] for j in range_constexpr(4)], fx.Int32)
            v1 = fx.Vector.from_elements([packed[4 + j] for j in range_constexpr(4)], fx.Int32)
            sb = fx.Int8(ex)
            if gv:
                fx.ptr_store(v0, a1_it + fx.Int64(obase))
                fx.ptr_store(v1, a1_it + fx.Int64(obase + fx.Int32(4)))
                _gst(a1s_it, sb, gc)

    @flyc.kernel(known_block_size=[BLK, 1, 1])
    def dsv41_sort_zero_quant_kernel(
        topk_ids_t: fx.Tensor,
        topk_w_t: fx.Tensor,
        sorted_ids_t: fx.Tensor,
        sorted_w_t: fx.Tensor,
        sorted_e_t: fx.Tensor,
        nvalid_t: fx.Tensor,
        moe_buf_t: fx.Tensor,
        mask_t: fx.Tensor,
        i32_moe_buf_elems: fx.Int32,
        hid_t: fx.Tensor,
        a1_t: fx.Tensor,
        a1s_t: fx.Tensor,
    ):
        bid = gpu.block_idx.x
        tid = gpu.thread_idx.x
        c0 = fx.Int32(0)
        c1 = fx.Int32(1)
        oob = fx.Int32(0x7FFFFFFF)
        moe_buf_it = _buf_iter(moe_buf_t)
        if bid > fx.Int32(NQ):
            _zero_body(bid, tid, fx.Int32(NQ + 1), moe_buf_it, i32_moe_buf_elems, c0, c1, oob)
        if (bid != c0) & (bid <= fx.Int32(NQ)):
            _quant_body(bid, tid, hid_t, a1_t, a1s_t, c0, c1, oob)
        if bid == c0:
            _sort_body(tid, topk_ids_t, topk_w_t, sorted_ids_t, sorted_w_t, sorted_e_t, nvalid_t, mask_t, c0, c1,
                       oob)

    @flyc.kernel(known_block_size=[BLK, 1, 1])
    def dsv41_sort_zero_kernel(
        topk_ids_t: fx.Tensor,
        topk_w_t: fx.Tensor,
        sorted_ids_t: fx.Tensor,
        sorted_w_t: fx.Tensor,
        sorted_e_t: fx.Tensor,
        nvalid_t: fx.Tensor,
        moe_buf_t: fx.Tensor,
        mask_t: fx.Tensor,
        i32_moe_buf_elems: fx.Int32,
    ):
        bid = gpu.block_idx.x
        tid = gpu.thread_idx.x
        c0 = fx.Int32(0)
        c1 = fx.Int32(1)
        oob = fx.Int32(0x7FFFFFFF)
        moe_buf_it = _buf_iter(moe_buf_t)

        if bid != c0:
            _zero_body(bid, tid, c1, moe_buf_it, i32_moe_buf_elems, c0, c1, oob)

        if bid == c0:
            _sort_body(tid, topk_ids_t, topk_w_t, sorted_ids_t, sorted_w_t, sorted_e_t, nvalid_t, mask_t, c0, c1,
                       oob)

    @_ast_transform
    def _sort_body(tid, topk_ids_t, topk_w_t, sorted_ids_t, sorted_w_t, sorted_e_t, nvalid_t, mask_t, c0, c1, oob):
        if True:
            ids_it = _buf_iter(topk_ids_t)
            w_it = _buf_iter(topk_w_t)
            sid_it = _buf_iter(sorted_ids_t)
            sw_it = _buf_iter(sorted_w_t)
            se_it = _buf_iter(sorted_e_t)
            nv_it = _buf_iter(nvalid_t)
            mask_it = _buf_iter(mask_t)
            lds = fx.SharedAllocator().allocate(SortStorage).peek()
            bm = lds.bm.ptr
            wpre = lds.wpre.ptr
            cnt = lds.cnt.ptr
            bpre = lds.bpre.ptr
            lidtab = lds.lidtab.ptr
            scratch = lds.scratch.ptr
            scratch2 = lds.scratch2.ptr
            lane = tid % fx.Int32(WARP)
            wave = tid // fx.Int32(WARP)

            # Route loads first: they are independent of every LDS phase below.
            r_eid = []
            r_w = []
            for i in range_constexpr(0, ROUTES, BLK):
                ridx = fx.Int32(i) + tid
                rv = ridx < fx.Int32(ROUTES)
                r_eid.append(_gld(ids_it, rv.select(ridx, oob)))
                r_w.append(_gld(w_it, rv.select(ridx, oob)))
            m_vals = [_gld(mask_it, (tid < fx.Int32(EG)).select(tid, oob))]

            for i in range_constexpr(0, EL * NW, BLK):
                idx = fx.Int32(i) + tid
                _lds_store_raw(bm, c0, (idx < fx.Int32(EL * NW)).select(idx, c0))
            # Global -> local expert id: inclusive prefix of the mask over the global ids (one per thread).
            g_on = (tid < fx.Int32(EG)) & (m_vals[0] != c0)
            _, g_incl = _allwave_inclusive_prefix_sum(g_on.select(c1, c0), lane, wave, scratch, NWAVES, WARP)
            if tid < fx.Int32(EG):
                _lds_store_raw(lidtab, g_on.select(g_incl - c1, fx.Int32(-1)), tid)
            gpu.barrier()

            r_loc = []
            r_lid = []
            for j, i in enumerate(range(0, ROUTES, BLK)):
                ridx = fx.Int32(i) + tid
                eid = r_eid[j]
                inr = (ridx < fx.Int32(ROUTES)) & (eid >= c0) & (eid < fx.Int32(EG))
                lid = _lds_load_raw(lidtab, inr.select(eid, c0))
                on = inr & (lid >= c0) & (lid < fx.Int32(EL))
                lid = on.select(lid, c0)
                t = ridx // fx.Int32(topk)
                # Only routes to a local expert issue the LDS atomic: an off lane OR-ing 0 into word 0 changes no
                # bit but made every non-local route (~3/4 of them) contend on one LDS address (~4 us at R960).
                if on:
                    fx.atomic_or(bm + fx.Int64(lid * fx.Int32(NW) + (t >> fx.Int32(5))), c1 << (t & fx.Int32(31)),
                                 syncscope="workgroup")
                r_loc.append(on)
                r_lid.append(lid)
            gpu.barrier()

            # Per-expert word prefix: one 32-lane segment per expert (NW <= 32 words), segmented DPP scan.
            lane32 = lane & fx.Int32(31)
            for i in range_constexpr(0, EL * 32, BLK):
                idx = fx.Int32(i) + tid
                e = idx >> fx.Int32(5)
                wv = (idx < fx.Int32(EL * 32)) & (lane32 < fx.Int32(NW))
                widx = wv.select(e * fx.Int32(NW) + lane32, c0)
                pc = wv.select(fx.ctpop(_lds_load_raw(bm, widx)), c0)
                inc = _seg32_inclusive_scan(pc, lane)
                if wv:
                    _lds_store_raw(wpre, inc - pc, widx)
                if (idx < fx.Int32(EL * 32)) & (lane32 == fx.Int32(31)):
                    _lds_store_raw(cnt, inc, e)
            gpu.barrier()

            e_on = tid < fx.Int32(EL)
            nb_t = e_on.select((_lds_load_raw(cnt, e_on.select(tid, c0)) + fx.Int32(unit - 1)) // fx.Int32(unit), c0)
            _, b_incl = _allwave_inclusive_prefix_sum(nb_t, lane, wave, scratch2, NWAVES, WARP)
            if e_on:
                _lds_store_raw(bpre, b_incl - nb_t, tid)
            if tid == fx.Int32(EL - 1):
                _gst(nv_it, b_incl * fx.Int32(unit), c0)
                _gst(nv_it, fx.Int32(tokens), c1)
            gpu.barrier()

            for j, i in enumerate(range(0, ROUTES, BLK)):
                ridx = fx.Int32(i) + tid
                on = r_loc[j]
                lid = r_lid[j]
                t = ridx // fx.Int32(topk)
                s = ridx - t * fx.Int32(topk)
                wd = lid * fx.Int32(NW) + (t >> fx.Int32(5))
                word = _lds_load_raw(bm, wd)
                below = fx.ctpop(word & ((c1 << (t & fx.Int32(31))) - c1))
                pos = _lds_load_raw(bpre, lid) * fx.Int32(unit) + _lds_load_raw(wpre, wd) + below
                if on:
                    _gst(sid_it, (s << fx.Int32(24)) | t, pos)
                    _gst(sw_it, r_w[j], pos)

            sentinel = fx.Int32((topk << 24) | tokens)
            for i in range_constexpr(0, EL * unit, BLK):
                idx = fx.Int32(i) + tid
                v = idx < fx.Int32(EL * unit)
                e = v.select(idx // fx.Int32(unit), c0)
                jj = idx - e * fx.Int32(unit)
                ce = _lds_load_raw(cnt, e)
                padded = (ce + fx.Int32(unit - 1)) // fx.Int32(unit) * fx.Int32(unit)
                slot = _lds_load_raw(bpre, e) * fx.Int32(unit) + ce + jj
                if v & (ce + jj < padded):
                    _gst(sid_it, sentinel, slot)
                    _gst(sw_it, c0, slot)

            for i in range_constexpr(0, EL * MAXB, BLK):
                idx = fx.Int32(i) + tid
                v = idx < fx.Int32(EL * MAXB)
                e = v.select(idx // fx.Int32(MAXB), c0)
                k = idx - e * fx.Int32(MAXB)
                nb = (_lds_load_raw(cnt, e) + fx.Int32(unit - 1)) // fx.Int32(unit)
                spos = (v & (k < nb)).select(_lds_load_raw(bpre, e) + k, oob)
                _gst(se_it, e, spos)

    CH = (EG + WARP - 1) // WARP                         # 64-expert mask chunks, one ballot each
    SEG = 1 << max(NW - 1, 0).bit_length()               # word-scan segment: next power of two >= NW
    SEG_SH = SEG.bit_length() - 1
    NEPL = (EL + WARP - 1) // WARP                        # experts per lane in the one-wave block prefix
    assert NEPL <= 2 and SEG <= 32

    @_ast_transform
    def _sort_body_fast(tid, topk_ids_t, topk_w_t, sorted_ids_t, sorted_w_t, sorted_e_t, nvalid_t, mask_t, c0, c1,
                        oob):
        if True:
            ids_it = _buf_iter(topk_ids_t)
            w_it = _buf_iter(topk_w_t)
            sid_it = _buf_iter(sorted_ids_t)
            sw_it = _buf_iter(sorted_w_t)
            se_it = _buf_iter(sorted_e_t)
            nv_it = _buf_iter(nvalid_t)
            mask_it = _buf_iter(mask_t)
            lds = fx.SharedAllocator().allocate(SortStorage).peek()
            bm = lds.bm.ptr
            wpre = lds.wpre.ptr
            cnt = lds.cnt.ptr
            bpre = lds.bpre.ptr
            lane = tid % fx.Int32(WARP)
            wave = tid // fx.Int32(WARP)

            r_eid = []
            r_w = []
            for i in range_constexpr(0, ROUTES, BLK):
                ridx = fx.Int32(i) + tid
                rv = ridx < fx.Int32(ROUTES)
                r_eid.append(_gld(ids_it, rv.select(ridx, oob)))
                r_w.append(_gld(w_it, rv.select(ridx, oob)))
            m_ch = []
            for c in range_constexpr(CH):
                gi = fx.Int32(c * WARP) + lane
                m_ch.append(_gld(mask_it, (gi < fx.Int32(EG)).select(gi, oob)))

            for i in range_constexpr(0, EL * NW, BLK):
                idx = fx.Int32(i) + tid
                _lds_store_raw(bm, c0, (idx < fx.Int32(EL * NW)).select(idx, c0))
            if tid < fx.Int32(EL):
                _lds_store_raw(cnt, c0, tid)
            # The local id of global expert g is the number of local experts below g: every wave holds the whole
            # mask as CH 64-bit ballots (wave-uniform), so the lookup needs neither an LDS table nor a barrier.
            bal = []
            for c in range_constexpr(CH):
                bal.append(fx.Int64(rocdl.ballot(T.i64, m_ch[c] != c0)))
            gpu.barrier()

            one64 = fx.Int64(1)
            r_loc = []
            r_lid = []
            for j, i in enumerate(range(0, ROUTES, BLK)):
                ridx = fx.Int32(i) + tid
                eid = r_eid[j]
                inr = (ridx < fx.Int32(ROUTES)) & (eid >= c0) & (eid < fx.Int32(EG))
                ge = inr.select(eid, c0)
                ch = ge >> fx.Int32(6)
                word = bal[0]
                base = c0
                acc = c0
                for c in range_constexpr(1, CH):
                    acc = acc + fx.Int32(fx.ctpop(bal[c - 1]))
                    sel = ch == fx.Int32(c)
                    word = sel.select(bal[c], word)
                    base = sel.select(acc, base)
                bit = fx.Int64(ge & fx.Int32(63))
                lid = base + fx.Int32(fx.ctpop(word & ((one64 << bit) - one64)))
                on = inr & (((word >> bit) & one64) != fx.Int64(0)) & (lid < fx.Int32(EL))
                lid = on.select(lid, c0)
                t = ridx // fx.Int32(topk)
                if on:
                    fx.atomic_or(bm + fx.Int64(lid * fx.Int32(NW) + (t >> fx.Int32(5))), c1 << (t & fx.Int32(31)),
                                 syncscope="workgroup")
                    fx.atomic_add(cnt + fx.Int64(lid), c1, syncscope="workgroup")
                r_loc.append(on)
                r_lid.append(lid)
            gpu.barrier()

            # Word prefix within each expert (segments of SEG lanes; nothing to scan with one word per expert).
            if const_expr(NW > 1):
                lseg = lane & fx.Int32(SEG - 1)
                for i in range_constexpr(0, EL * SEG, BLK):
                    idx = fx.Int32(i) + tid
                    e = idx >> fx.Int32(SEG_SH)
                    wv = (idx < fx.Int32(EL * SEG)) & (lseg < fx.Int32(NW))
                    widx = wv.select(e * fx.Int32(NW) + lseg, c0)
                    pc = wv.select(fx.ctpop(_lds_load_raw(bm, widx)), c0)
                    inc = _seg_inclusive_scan(pc, lane, SEG)
                    if wv:
                        _lds_store_raw(wpre, inc - pc, widx)
            # Block prefix over the experts in wave 0 (NEPL consecutive experts per lane).
            if wave == c0:
                eb = lane * fx.Int32(NEPL)
                nbs = []
                vs = []
                tot = c0
                for q in range_constexpr(NEPL):
                    eq = eb + fx.Int32(q)
                    vq = eq < fx.Int32(EL)
                    nq = vq.select((_lds_load_raw(cnt, vq.select(eq, c0)) + fx.Int32(unit - 1)) // fx.Int32(unit),
                                   c0)
                    nbs.append(nq)
                    vs.append(vq)
                    tot = tot + nq
                incl = _dpp_intra_wave_prefix_sum(tot, lane, WARP)
                run = incl - tot
                for q in range_constexpr(NEPL):
                    if vs[q]:
                        _lds_store_raw(bpre, run, eb + fx.Int32(q))
                    run = run + nbs[q]
                if lane == fx.Int32(WARP - 1):
                    _gst(nv_it, incl * fx.Int32(unit), c0)
                    _gst(nv_it, fx.Int32(tokens), c1)
            gpu.barrier()

            for j, i in enumerate(range(0, ROUTES, BLK)):
                ridx = fx.Int32(i) + tid
                on = r_loc[j]
                lid = r_lid[j]
                t = ridx // fx.Int32(topk)
                s = ridx - t * fx.Int32(topk)
                wd = lid * fx.Int32(NW) + (t >> fx.Int32(5))
                word = _lds_load_raw(bm, wd)
                below = fx.ctpop(word & ((c1 << (t & fx.Int32(31))) - c1))
                pos = _lds_load_raw(bpre, lid) * fx.Int32(unit) + below
                if const_expr(NW > 1):
                    pos = pos + _lds_load_raw(wpre, wd)
                if on:
                    _gst(sid_it, (s << fx.Int32(24)) | t, pos)
                    _gst(sw_it, r_w[j], pos)

            sentinel = fx.Int32((topk << 24) | tokens)
            for i in range_constexpr(0, EL * unit, BLK):
                idx = fx.Int32(i) + tid
                v = idx < fx.Int32(EL * unit)
                e = v.select(idx // fx.Int32(unit), c0)
                jj = idx - e * fx.Int32(unit)
                ce = _lds_load_raw(cnt, e)
                padded = (ce + fx.Int32(unit - 1)) // fx.Int32(unit) * fx.Int32(unit)
                slot = _lds_load_raw(bpre, e) * fx.Int32(unit) + ce + jj
                if v & (ce + jj < padded):
                    _gst(sid_it, sentinel, slot)
                    _gst(sw_it, c0, slot)

            for i in range_constexpr(0, EL * MAXB, BLK):
                idx = fx.Int32(i) + tid
                v = idx < fx.Int32(EL * MAXB)
                e = v.select(idx // fx.Int32(MAXB), c0)
                k = idx - e * fx.Int32(MAXB)
                nb = (_lds_load_raw(cnt, e) + fx.Int32(unit - 1)) // fx.Int32(unit)
                spos = (v & (k < nb)).select(_lds_load_raw(bpre, e) + k, oob)
                _gst(se_it, e, spos)

    if fast_head:
        _sort_body = _sort_body_fast  # noqa: F811

    @flyc.jit
    def launch_dsv41_sort_zero(
        topk_ids_t: fx.Tensor,
        topk_w_t: fx.Tensor,
        sorted_ids_t: fx.Tensor,
        sorted_w_t: fx.Tensor,
        sorted_e_t: fx.Tensor,
        nvalid_t: fx.Tensor,
        moe_buf_t: fx.Tensor,
        mask_t: fx.Tensor,
        i32_moe_buf_elems: fx.Int32,
        n_grid: fx.Int32,
        stream: fx.Stream = None,
    ):
        stream = stream if stream is not None else fx.Stream(None)
        dsv41_sort_zero_kernel(
            topk_ids_t, topk_w_t, sorted_ids_t, sorted_w_t, sorted_e_t, nvalid_t, moe_buf_t, mask_t,
            i32_moe_buf_elems,
        ).launch(grid=(n_grid, 1, 1), block=(BLK, 1, 1), stream=stream)

    @flyc.jit
    def launch_dsv41_sort_zero_quant(
        topk_ids_t: fx.Tensor,
        topk_w_t: fx.Tensor,
        sorted_ids_t: fx.Tensor,
        sorted_w_t: fx.Tensor,
        sorted_e_t: fx.Tensor,
        nvalid_t: fx.Tensor,
        moe_buf_t: fx.Tensor,
        mask_t: fx.Tensor,
        i32_moe_buf_elems: fx.Int32,
        hid_t: fx.Tensor,
        a1_t: fx.Tensor,
        a1s_t: fx.Tensor,
        n_grid: fx.Int32,
        stream: fx.Stream = None,
    ):
        stream = stream if stream is not None else fx.Stream(None)
        dsv41_sort_zero_quant_kernel(
            topk_ids_t, topk_w_t, sorted_ids_t, sorted_w_t, sorted_e_t, nvalid_t, moe_buf_t, mask_t,
            i32_moe_buf_elems, hid_t, a1_t, a1s_t,
        ).launch(grid=(n_grid, 1, 1), block=(BLK, 1, 1), stream=stream)

    return launch_dsv41_sort_zero_quant if NQ else launch_dsv41_sort_zero
