# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""HIP delayed Mega-mHC with BF16 or fused MXFP8 output in a single launch."""

import os
import threading
from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor

from aiter.jit.core import compile_ops
from aiter.jit.utils.chip_info import get_gfx_runtime

__all__ = ["MegaMHCWorkspace", "mega_mhc", "mega_mhc_shuffle_fn", "prepare_mega_mhc"]


_STREAM_HIDDEN_SIZES = (5120, 7168)

_STREAM_VARIANTS = (
    "decode4",
    "decode_small",
    "decode8",
    "small16",
    "small128",
    "small",
    "mid256",
    "mid384",
    "mid512",
    "mid1024",
    "mid2048",
    "large",
    "tail",
    "generic",
    # gfx1250: IDs 14.. select the kernels in csrc/kernels/mega_mhc_gfx1250.cu.
    "gfx1250_split32",
    "gfx1250_split16",
    "gfx1250_split8",
    "gfx1250_split4",
    "gfx1250_split2",
    "gfx1250_large",
)

_DISTRIBUTED_VARIANTS = frozenset(
    (
        "decode_small",
        "decode4",
        "decode8",
        "small",
        "small16",
        "small128",
        "mid256",
        "mid384",
        "mid512",
        "mid1024",
        "mid2048",
        "gfx1250_split32",
        "gfx1250_split16",
        "gfx1250_split8",
        "gfx1250_split4",
        "gfx1250_split2",
    )
)

# Counters carry generation tags and partials are compact [split, T, 32].
# gfx1250_large uses them for the split tiles of a partial final CU round.
_TAGGED_VARIANTS = _DISTRIBUTED_VARIANTS | {"gfx1250_large"}

# Largest split first; each token tile and split gets its own CU.
_GFX1250_SPLITS = (32, 16, 8, 4, 2)


def _select_stream_variant(tokens, hidden=5120):
    if tokens == 0:
        return "generic", 1
    if tokens == 4:
        return "decode4", 32
    if tokens < 4:
        return "decode_small", 32
    if tokens <= 8:
        return "decode8", 32
    if tokens == 16:
        return "small16", 32
    if tokens == 128:
        return "small128", 32
    if tokens <= 128:
        return "small", 32
    for limit, split in ((256, 16), (384, 10), (512, 8), (1024, 4), (2048, 2)):
        if tokens <= limit:
            if limit == 384 and hidden != 5120:
                split = 8
            return f"mid{limit}", split
    if tokens == 4160:
        return "tail", 1
    return "large", 1


def _select_gfx1250_variant(tokens, cu):
    if tokens == 0:
        return "generic", 1
    blocks = (tokens + 15) // 16
    for split in _GFX1250_SPLITS:
        if blocks * split <= cu:
            return f"gfx1250_split{split}", split
    return "gfx1250_large", 1


def mega_mhc_shuffle_fn(fn):
    """[H/32, stream, operand, lane, 8] BF16; the last operand packs hi/lo.

    The first 16 projection rows use two operands; rows 16..23 use the two
    halves of one operand. This reduces four MFMA instructions to three.
    """
    if not fn.is_cuda or fn.dtype != torch.float32 or fn.ndim != 2:
        raise ValueError("fn must be a GPU FP32 matrix")
    if fn.shape[0] != 24 or fn.shape[1] % 128 or not fn.is_contiguous():
        raise ValueError("fn must be contiguous (24, 4*H), H divisible by 32")
    with torch.no_grad():
        hidden = fn.shape[1] // 4
        hi = fn.to(torch.bfloat16)
        lo = (fn - hi.float()).to(torch.bfloat16)
        hi = hi.view(24, 4, hidden)
        lo = lo.view(24, 4, hidden)
        operands = torch.stack([hi[:16], lo[:16], torch.cat([hi[16:], lo[16:]])])
        return (
            operands.view(3, 16, 4, hidden // 32, 4, 8)
            .permute(3, 2, 0, 4, 1, 5)
            .contiguous()
            .view(torch.int32)
        )


@cache
def _native_launcher(hidden):
    # Fixed names share the same JSON recipes between JIT and wheel prebuilds.
    suffix = f"h{hidden}" if hidden else "generic"

    def launch(
        residual_out: Tensor,
        post_out: Tensor,
        comb_out: Tensor,
        layer_input: Tensor,
        quant_out: Tensor,
        quant_scale: Tensor,
        next_pre: Tensor,
        residual: Tensor,
        fn_packed: Tensor,
        hc_scale: Tensor,
        hc_base: Tensor,
        pre_mix: Tensor,
        sublayer_out: Tensor,
        post_mix: Tensor,
        comb_mix: Tensor,
        norm_weight: Tensor,
        partials: Tensor,
        counters: Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult: float,
        norm_eps: float,
        sinkhorn_repeat: int,
        split_k: int,
        has_post: bool,
        identity_pre: bool,
        variant: int,
        mxfp8: bool,
        res_preshuffle: bool,
        scale_row_major: bool,
    ) -> None: ...

    launch.__name__ = f"_mega_mhc_stream_{suffix}"
    launch.__qualname__ = launch.__name__
    return compile_ops(
        f"module_mega_mhc_stream_{suffix}",
        fc_name="mega_mhc_bf16",
        develop=True,
    )(launch)


@dataclass(frozen=True)
class MegaMHCWorkspace:
    """Scratch and dispatch configuration for one shape on one device/stream.

    Contains no weights; serial calls with different packs can share it.
    Explicitly prepared workspaces own private buffers. Keep them alive for any
    graph capturing them and reuse only on their preparation device/stream.
    For automatic tuning, split_k records scratch capacity: post kernels may
    use fewer splits. The same workspace supports both post and no-post calls.
    """

    partials: Tensor
    counters: Tensor
    tokens: int
    hidden: int
    split_k: int
    stream: int
    variant: str = "generic"
    generic_partials: Tensor | None = None
    generic_counters: Tensor | None = None


def _require_tensor(x, name, shape, dtype, device):
    if not isinstance(x, Tensor) or x.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if x.dtype != dtype or x.device != device or not x.is_contiguous():
        raise ValueError(f"{name} must be contiguous {dtype} on {device}")


class _Scratch:
    """Weight-independent scratch shared by serial calls on one device/stream.

    Kernels re-arm counters themselves. Only allocation/growth clears them.
    Keep replaced buffers alive for captured graphs; geometric growth bounds
    retained storage. Graphs using the same scratch must also replay serially.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.buffers = {}
        self.retired = []

    def get(self, device, n_partials, n_counters):
        key = (device, torch.cuda.current_stream(device).cuda_stream)
        with self.lock:
            part, cnt = self.buffers.get(key, (None, None))
            grow_part = part is None or part.numel() < n_partials
            grow_cnt = cnt is None or cnt.shape[1] < n_counters
            if (grow_part or grow_cnt) and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Warm up Mega-MHC scratch on the capture stream before capture"
                )
            if grow_part:
                capacity = max(n_partials, 32 if part is None else 2 * part.numel())
                if part is not None:
                    self.retired.append(part)
                part = torch.empty(capacity, device=device, dtype=torch.float32)
            if grow_cnt:
                capacity = max(n_counters, 32 if cnt is None else 2 * cnt.shape[1])
                if cnt is not None:
                    self.retired.append(cnt)
                # Generic and generation-tagged protocols need separate counters.
                cnt = torch.zeros((2, capacity), device=device, dtype=torch.int32)
            self.buffers[key] = (part, cnt)
            return part[:n_partials], cnt[0, :n_counters], cnt[1, :n_counters]


_SCRATCH = _Scratch()


def prepare_mega_mhc(
    device: torch.device,
    tokens: int,
    hidden: int,
    *,
    split_k: int | None = None,
):
    """Prepare private scratch from dimensions on the current stream of device.

    H=5120/7168 on gfx950 and gfx1250 uses the tuned stream kernels.
    Explicit split_k, other H and gfx942 select the portable generic kernel
    with the same weight layout. The workspace also supports non-default
    Sinkhorn repeats via the generic path. It never receives or stores
    weights. Prepare before graph capture; pass the packed weight separately
    to each mega_mhc call.
    """
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare_mega_mhc must run before graph capture")
        return _prepare_scratch(device, tokens, hidden, split_k, reuse_scratch=False)


def _prepare_scratch(device, tokens, hidden, split_k=None, *, reuse_scratch=True):
    """Select the kernel and obtain its buffers from dimensions only."""
    if (
        not isinstance(tokens, int)
        or tokens < 0
        or tokens > (2**31 - 1) // 32
        or not 0 < hidden <= 65536
        or hidden % 32
    ):
        raise ValueError("unsupported T or H")
    with torch.cuda.device(device):
        arch = get_gfx_runtime()
        if arch not in ("gfx950", "gfx942", "gfx1250"):
            raise RuntimeError(
                f"mega_mhc requires gfx950, gfx942 or gfx1250, got {arch}"
            )
        blocks = (tokens + 15) // 16
        cu = torch.cuda.get_device_properties(device).multi_processor_count
        if arch == "gfx950" and hidden in _STREAM_HIDDEN_SIZES:
            variant, selected_split = _select_stream_variant(tokens, hidden)
        elif arch == "gfx1250" and hidden in _STREAM_HIDDEN_SIZES:
            variant, selected_split = _select_gfx1250_variant(tokens, cu)
        else:
            variant = "generic"
            selected_split = max(
                k
                for k in range(1, 21)
                if hidden % (32 * k) == 0 and (k == 1 or max(blocks, 1) * k <= cu)
            )
        if split_k is not None:
            variant, selected_split = "generic", split_k
        distributed = variant in _DISTRIBUTED_VARIANTS
        masked = any(
            os.environ.get(name) is not None
            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
        )
        if distributed and (masked or (arch != "gfx1250" and cu < 256)):
            variant, selected_split, distributed = "generic", 1, False
        tagged = variant in _TAGGED_VARIANTS
        split_k = selected_split
        if (
            not isinstance(split_k, int)
            or not 1 <= split_k <= 32
            or hidden % (32 * split_k)
        ):
            raise ValueError("split_k must be 1..32 and H divisible by 32*split_k")
        # The distributed kernels have a bounded wait and handoff path;
        # still keep the tuned grid at no more than one WG per CU.
        if distributed and (
            blocks * split_k > cu
            if arch == "gfx1250"
            else ((blocks + 7) // 8) * split_k > 32
        ):
            raise ValueError("distributed split grid exceeds one workgroup per CU")
        if reuse_scratch:
            storage, generic_counters, distributed_counters = _SCRATCH.get(
                device, split_k * blocks * 16 * 32, blocks * 32
            )
            generic_partials = storage.view(split_k, blocks, 16, 32)
            counters = distributed_counters if tagged else generic_counters
        else:
            generic_partials = torch.empty(
                (split_k, blocks, 16, 32), device=device, dtype=torch.float32
            )
            # Initialize both protocols in one operation for a private workspace.
            counter_storage = torch.zeros(
                (2 if tagged else 1, blocks * 32),
                device=device,
                dtype=torch.int32,
            )
            counters = counter_storage[0]
            generic_counters = counter_storage[1] if tagged else counters
        partials = (
            generic_partials.view(-1)[: split_k * tokens * 32]
            if tagged
            else generic_partials
        )
        return MegaMHCWorkspace(
            partials,
            counters,
            tokens,
            hidden,
            split_k,
            torch.cuda.current_stream(device).cuda_stream,
            variant,
            generic_partials,
            generic_counters,
        )


def _counter_state_ok(workspace):
    """Synchronizing diagnostic for tests; never call during graph capture."""
    counters = workspace.counters
    if workspace.variant in _TAGGED_VARIANTS:
        counters = counters.view(-1, 32)
        generation = (counters[:, 0].to(torch.int64) & 0xFFFFFFFF) >> 8
        idle = (
            not bool((counters[:, 0] & 255).count_nonzero().item())
            and not bool(counters[:, 2].count_nonzero().item())
            and torch.equal(counters[:, 3].to(torch.int64), generation)
            and not bool(counters[:, 4:].count_nonzero().item())
        )
    else:
        idle = not bool(counters.count_nonzero().item())
    return idle and (
        workspace.generic_counters is None
        or not bool(workspace.generic_counters.count_nonzero().item())
    )


def mega_mhc(
    residual: Tensor,
    fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Tensor | None,
    sublayer_out: Tensor | None = None,
    post_layer_mix: Tensor | None = None,
    comb_res_mix: Tensor | None = None,
    norm_weight: Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    residual_out: Tensor | None = None,
    workspace: MegaMHCWorkspace | None = None,
    w_preshuffle_bf16: bool = False,
    out_dtype: str = "bf16",
    res_preshuffle: bool = False,
    scale_row_major: bool = False,
    norm_out: Tensor | None = None,
):
    """Delayed post/pre/RMSNorm seam, returning (R, post, comb, norm, next_pre).

    Same BF16 semantics as mhc_fused_post_pre_delayed_rmsnorm. pre_mix=None
    specializes to stream 0; sublayer_out=None skips post-mix. RMS/gates and
    MFMA accumulation use FP32; activation/weight operands use BF16 hi/lo.

    Pack fn once after loading with mega_mhc_shuffle_fn and pass
    w_preshuffle_bf16=True. The wrapper reuses weight-independent scratch per
    device/stream and launches one HIP kernel after warmup. Warm up on the
    capture stream with sufficient scratch capacity before graph capture.
    Calls and graphs sharing that scratch must execute serially. The read-only
    pack can be shared across streams after the loading stream has finished.
    Pass an explicit workspace to own private scratch instead. Raw FP32 fn is
    not accepted; w_preshuffle_bf16 must be True, with or without a workspace.
    H=5120/7168 on gfx950 and gfx1250 uses stream dispatch for Sinkhorn=20;
    other positive repeat counts use the generic stream kernel with the same
    pack.

    out_dtype="mxfp8" (gfx950 and gfx1250) returns (norm, q, e8m0) in place of
    norm: the BF16 norm (T, H), float8_e4m3fn q (T, H) and uint8 E8M0 exponent
    bytes, one per group of 32 columns. The call is the same on both
    architectures. The exponent bytes use the layout of each architecture's
    MXFP8 GEMM:

    * gfx950: (T, H/32), row-major.
    * gfx1250: (pad32(T), H/32) in the gfx1250 MXFP8 GEMM A-scale layout, that
      is the bytes of aiter.ops.shuffle.shuffle_mxfp8fp4_scale. Padding rows
      hold 0x7F. H must be divisible by 128.

    scale_row_major=True makes gfx1250 write the gfx950 layout, (T, H/32)
    row-major with no padding rows, for consumers that read row-major A-scales,
    such as the group32 GEMM with 32x32 weight scales. gfx950 already writes it.

    Quantization uses the rounded BF16 norm and group32 power-of-two scales,
    ceil_pow2(max(amax, 1e-10) / 448), matching FlyDSL Mega-MHC. Reinterpret
    the scale bytes with .view(torch.float8_e8m0fnu) for consumers that require
    E8M0. The same workspace supports both output modes, including graph replay.

    res_preshuffle=True (gfx1250 only): residual and the returned residual are
    in the aiter.ops.mhc.mhc_res_shuffle layout with ks=32, that is
    resS[k // 32][stream][token][k % 32] in the same (T, 4, H) shape.
    sublayer_out and the layer input stay plain.

    norm_out: optional preallocated contiguous (T, H) bf16 tensor the norm is
    written into instead of a fresh allocation.
    """
    assert w_preshuffle_bf16, "mega_mhc requires w_preshuffle_bf16=True"
    if not residual.is_cuda or residual.ndim != 3 or residual.shape[1] != 4:
        raise ValueError("residual must be a GPU (T, 4, H) tensor")
    t, _, h = residual.shape
    device = residual.device
    if out_dtype not in ("bf16", "mxfp8"):
        raise ValueError("out_dtype must be 'bf16' or 'mxfp8'")
    _require_tensor(residual, "residual", (t, 4, h), torch.bfloat16, device)
    _require_tensor(fn, "fn", (h // 32, 4, 3, 4, 16, 4), torch.int32, device)
    _require_tensor(hc_scale, "hc_scale", (3,), torch.float32, device)
    _require_tensor(hc_base, "hc_base", (24,), torch.float32, device)
    _require_tensor(norm_weight, "norm_weight", (h,), torch.bfloat16, device)
    if h <= 0 or h % 32 or h > 65536:
        raise ValueError("H must be a positive multiple of 32, at most 65536")
    if pre_mix is not None:
        _require_tensor(pre_mix, "pre_mix", (t, 4), torch.float32, device)
    has_post = sublayer_out is not None
    if has_post:
        _require_tensor(sublayer_out, "sublayer_out", (t, h), torch.bfloat16, device)
        if post_layer_mix is None or post_layer_mix.shape not in ((t, 4), (t, 4, 1)):
            raise ValueError("post_layer_mix must be (T, 4) or (T, 4, 1)")
        _require_tensor(
            post_layer_mix,
            "post_layer_mix",
            post_layer_mix.shape,
            torch.float32,
            device,
        )
        _require_tensor(comb_res_mix, "comb_res_mix", (t, 4, 4), torch.float32, device)
        if residual_out is None:
            residual_out = torch.empty_like(residual)
        _require_tensor(
            residual_out, "residual_out", residual.shape, torch.bfloat16, device
        )
        if (
            t
            and residual_out.untyped_storage().data_ptr()
            == residual.untyped_storage().data_ptr()
        ):
            raise ValueError("residual_out must not share storage with residual")
    else:
        if (
            residual_out is not None
            or post_layer_mix is not None
            or comb_res_mix is not None
        ):
            raise ValueError(
                "no_post requires residual_out/post_layer_mix/comb_res_mix=None"
            )
        residual_out = residual
    with torch.cuda.device(device):
        arch = get_gfx_runtime()
        if out_dtype == "mxfp8" and arch not in ("gfx950", "gfx1250"):
            raise RuntimeError("Mega-MHC mxfp8 requires gfx950 or gfx1250")
        if out_dtype == "mxfp8" and arch == "gfx1250" and h % 128:
            raise ValueError("Mega-MHC mxfp8 on gfx1250 requires H divisible by 128")
        if res_preshuffle and arch != "gfx1250":
            raise RuntimeError("Mega-MHC res_preshuffle requires gfx1250")
        if workspace is None:
            scratch = _prepare_scratch(device, t, h)
        else:
            if workspace.partials.device != device or (
                workspace.tokens,
                workspace.hidden,
            ) != (t, h):
                raise ValueError("workspace must match residual device and (T, H)")
            if workspace.stream != torch.cuda.current_stream(device).cuda_stream:
                raise ValueError("prepare a separate workspace on the current stream")
            scratch = workspace
        post_out = torch.empty((t, 4, 1), device=device, dtype=torch.float32)
        comb_out = torch.empty((t, 4, 4), device=device, dtype=torch.float32)
        if norm_out is None:
            norm = torch.empty((t, h), device=device, dtype=torch.bfloat16)
        else:
            _require_tensor(norm_out, "norm_out", (t, h), torch.bfloat16, device)
            norm = norm_out
        next_pre = torch.empty((t, 4), device=device, dtype=torch.float32)
        dummy = hc_base
        quant_out, quant_scale = dummy, dummy
        layer_input = norm
        if out_dtype == "mxfp8":
            quant_out = torch.empty((t, h), device=device, dtype=torch.float8_e4m3fn)
            # gfx1250 pads rows to 32 for the m32k4 GEMM A-scale layout.
            m32k4 = arch == "gfx1250" and not scale_row_major
            scale_rows = (t + 31) // 32 * 32 if m32k4 else t
            quant_scale = torch.empty(
                (scale_rows, h // 32), device=device, dtype=torch.uint8
            )
            layer_input = (norm, quant_out, quant_scale)
        partials, counters = scratch.partials, scratch.counters
        variant = scratch.variant
        if sinkhorn_repeat != 20:
            variant = "generic"
            partials, counters = (
                scratch.generic_partials,
                scratch.generic_counters,
            )
        launch = _native_launcher(h if h in _STREAM_HIDDEN_SIZES else 0)
        launch(
            residual_out,
            post_out,
            comb_out,
            norm,
            quant_out,
            quant_scale,
            next_pre,
            residual,
            fn,
            hc_scale,
            hc_base,
            pre_mix if pre_mix is not None else dummy,
            sublayer_out if has_post else residual,
            post_layer_mix if has_post else dummy,
            comb_res_mix if has_post else dummy,
            norm_weight,
            partials,
            counters,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            norm_eps,
            sinkhorn_repeat,
            scratch.split_k,
            has_post,
            pre_mix is None,
            _STREAM_VARIANTS.index(variant),
            out_dtype == "mxfp8",
            res_preshuffle,
            scale_row_major,
        )
    return residual_out, post_out, comb_out, layer_input, next_pre


OUT_DTYPE = 'bf16'


# ----- entry point (kf workset): vllm rocm_aiter_ops._mega_mhc_seam, @9c1d45c2 vllm/_aiter_ops.py:5604-5670 -----
_PACKED = {}
_SIDE = None

_W = {}


def _weights(path):
    # Real layer-20 hc weights of DeepSeek-V4.1-Flash (workset data/), loaded once per process and cached: production
    # holds them resident, and random fp32 weights give logits ~1000x too large (saturated gates, ill-conditioned Sinkhorn).
    if path not in _W:
        import torch as _t
        d = _t.load(path, map_location="cuda")
        _W[path] = (d["fn"].contiguous(), d["scale"].contiguous(), d["base"].contiguous(), d["norm_weight"].contiguous())
    return _W[path]


def _pack(big, small):
    # One bf16 tensor for the SNR gate: the big outputs as they are, each small fp32 output scaled by sqrt(numel ratio)
    # so its energy matches the big ones (an error in the 16-wide comb_mix must not drown in the 20480-wide residual).
    import torch as _t
    n = big[0].numel()
    return _t.cat([b.reshape(-1) for b in big] + [(x.float() * ((n / x.numel()) ** 0.5)).to(_t.bfloat16).reshape(-1) for x in small])


# The harness execs this baseline from the Definition string, and Triton's @jit needs its kernels in a real file
# (inspect.getsource). The two small packing kernels are therefore written to a temp file once and imported; when this
# module itself is a file (Forge's engine checkout) the same path works unchanged.
_TAIL_SRC = r'''
import triton
import triton.language as tl


@triton.jit
def _pack_tail_kernel(post, comb, nxt, out, T4, s0, s1, s2, BLOCK: tl.constexpr):
    # The bf16 tail of _pack in one launch: [post * s0 | comb * s1 | next_pre * s2], fp32 multiply, one RTNE cast.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m0 = i < T4
    m1 = (i >= T4) & (i < 5 * T4)
    m2 = (i >= 5 * T4) & (i < 6 * T4)
    a = tl.load(post + i, mask=m0, other=0.0)
    b = tl.load(comb + tl.maximum(i - T4, 0), mask=m1, other=0.0)
    c = tl.load(nxt + tl.maximum(i - 5 * T4, 0), mask=m2, other=0.0)
    v = tl.where(m0, a * s0, tl.where(m1, b * s1, c * s2))
    tl.store(out + i, v.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=i < 6 * T4)


@triton.jit
def _mxfp8_pack_kernel(q, post, comb, nxt, sc, out_q, out_tail, NQ, T4, NS, s0, s1, s2, s3,
                       QBLOCK: tl.constexpr, TBLOCK: tl.constexpr):
    # mxfp8 epilogue of _pack in one launch: q (fp8 e4m3 -> bf16, exact) and the bf16 tail
    # [post * s0 | comb * s1 | next_pre * s2 | e8m0 byte * s3], fp32 multiply, one RTNE cast.
    pid = tl.program_id(0)
    nqp = tl.cdiv(NQ, QBLOCK)
    if pid < nqp:
        iq = pid * QBLOCK + tl.arange(0, QBLOCK)
        mq = iq < NQ
        vq = tl.load(q + iq, mask=mq, other=0.0)
        tl.store(out_q + iq, vq.to(tl.bfloat16), mask=mq)
    else:
        i = (pid - nqp) * TBLOCK + tl.arange(0, TBLOCK)
        m0 = i < T4
        m1 = (i >= T4) & (i < 5 * T4)
        m2 = (i >= 5 * T4) & (i < 6 * T4)
        m3 = (i >= 6 * T4) & (i < 6 * T4 + NS)
        a = tl.load(post + i, mask=m0, other=0.0)
        b = tl.load(comb + tl.maximum(i - T4, 0), mask=m1, other=0.0)
        c = tl.load(nxt + tl.maximum(i - 5 * T4, 0), mask=m2, other=0.0)
        d = tl.load(sc + tl.maximum(i - 6 * T4, 0), mask=m3, other=0).to(tl.float32)
        v = tl.where(m0, a * s0, tl.where(m1, b * s1, tl.where(m2, c * s2, d * s3)))
        tl.store(out_tail + i, v.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=i < 6 * T4 + NS)
'''


def _load_tail_kernels():
    import hashlib, importlib.util, os, tempfile
    d = os.path.join(tempfile.gettempdir(), "mhc_ws_tail_kernels")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "tail_%s.py" % hashlib.sha1(_TAIL_SRC.encode()).hexdigest()[:16])
    if not os.path.exists(path):
        tmp = path + ".%d.tmp" % os.getpid()
        with open(tmp, "w") as f:
            f.write(_TAIL_SRC)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location("mhc_ws_tail_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._pack_tail_kernel, mod._mxfp8_pack_kernel


_pack_tail_kernel, _mxfp8_pack_kernel = _load_tail_kernels()
import triton

# ----- single-dispatch BF16 seam: a patched build of the HIP Mega-MHC that also writes the packed bf16 tail -----
# The stock kernel stores post/comb/next_pre in fp32 and a second launch scales and casts them into the packed
# buffer. The patched build stores, from the same registers in the distributed (mid256/mid384) gate lanes,
# bf16_rtne(post * s0 | comb * s1 | next_pre * s2) into packed[n + T*H :] (passed in the unused bf16-mode
# quant_scale slot), next to the unchanged fp32 stores. s0 = s2 = sqrt(H), s1 = sqrt(H/4) (sqrt of the numel ratio
# n / numel, which depends on H only), rounded to fp32 exactly as the Triton tail received them: one fp32 multiply,
# one RTNE cast, so the bytes match the two-launch path.
_FUSED_VARIANTS = frozenset(("mid256", "mid384"))
_P1A_FINISHER_ORDER = True
_P1B_DEFER_HANDOFF = True
_P2_FN_HI_ONLY = True
_P3_SELF_SERVE_RSTD = True
_P4_SINKHORN_DPP_ADD = True
_P6_MID384_CHUNKS2 = True


def _f32_literal(x):
    import struct
    return struct.unpack("f", struct.pack("f", x))[0].hex() + "f"


def _replace_once(src, old, new, start=0):
    # The anchor must occur exactly once in src[start:].
    at = src.find(old, start)
    if at < 0 or src.find(old, at + 1) >= 0:
        raise RuntimeError(f"mega_mhc fork: patch anchor not unique/found: {old[:60]!r}")
    return src[:at] + new + src[at + len(old):]


def _finisher_order(src, start):
    # distributed_tiles finisher: the generation bump that releases the waiting splits already precedes the gates,
    # so only the finisher's own work order is changed. Inputs that do not depend on the split reduction (its
    # norm_weight columns, hc_scale and hc_base) are loaded before the main loop, and the finisher writes its own
    # normalized columns before the 20-step Sinkhorn, whose latency then covers the store drain. Same values, same
    # arithmetic: outputs are bitwise unchanged.
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new):
        at = s.find(old, start)
        if at < 0 or at >= end or 0 <= s.find(old, at + 1) < end:
            raise RuntimeError(f"mega_mhc fork: finisher anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    edits = [
        ("    f32x4 stream_acc[ACC_STREAMS][2] = {};\n",
         "    constexpr int MHC_NSTRIDE = (256 / STREAMS) * 8;\n"
         "    constexpr int MHC_NITERS  = (BM * (hidden / (split_k * GROUPS)) + MHC_NSTRIDE - 1) / MHC_NSTRIDE;\n"
         "    // Uneven column split: waves 0 and 4 own the extra columns. Move the gate lanes to waves 1..4 and\n"
         "    // group 1's extra columns to wave 7, so no wave runs both the extra columns and Sinkhorn.\n"
         "    constexpr int MHC_G0      = THREADS >= 512 && STREAMS == 1 &&\n"
         "                                (BM * (hidden / (split_k * GROUPS))) % MHC_NSTRIDE ? 64 : 0;\n"
         "    const int mhc_nt          = (tid + (wg ? MHC_G0 : 0)) % (256 / STREAMS);\n"
         "    bf16x8 mhc_w[MHC_NITERS];\n"
         "#pragma unroll\n"
         "    for(int j = 0; j < MHC_NITERS; ++j)\n"
         "    {\n"
         "        const int i = mhc_nt * 8 + j * MHC_NSTRIDE;\n"
         "        mhc_w[j] = load_vector_nbytes<bf16, 8, 16>(\n"
         "            g_weight, begin + (i < active_rows * hidden_part ? i % hidden_part : 0));\n"
         "    }\n"
         "    const int mhc_gl     = (tid % 16) ^ ((tid & 4) ? 3 : 0) ^ ((tid & 8) ? 4 : 0);\n"
         "    const float mhc_hs0  = hc_scale[0], mhc_hs1 = hc_scale[1], mhc_hs2 = hc_scale[2];\n"
         "    const float mhc_hb0  = hc_base[mhc_gl], mhc_hb1 = hc_base[4 + mhc_gl],\n"
         "                mhc_hb2  = hc_base[8 + mhc_gl];\n"
         "    f32x4 stream_acc[ACC_STREAMS][2] = {};\n"),
        ("        for(int i = (tid % (256 / STREAMS)) * 8; i < active_rows * hidden_part;\n"
         "            i += (256 / STREAMS) * 8)\n"
         "        {\n"
         "            const int r = i / hidden_part, col = i % hidden_part;\n"
         "            bf16x8 x = *reinterpret_cast<const bf16x8*>(&staged_x[wg][r][col]);\n"
         "            bf16x8 w = load_vector_nbytes<bf16, 8, 16>(g_weight, begin + col);\n"
         "            bf16x8 out;\n",
         "#pragma unroll\n"
         "        for(int j = 0; j < MHC_NITERS; ++j)\n"
         "        {\n"
         "            const int i = mhc_nt * 8 + j * MHC_NSTRIDE;\n"
         "            if(i >= active_rows * hidden_part)\n"
         "                continue;\n"
         "            const int r = i / hidden_part, col = i % hidden_part;\n"
         "            bf16x8 x = *reinterpret_cast<const bf16x8*>(&staged_x[wg][r][col]);\n"
         "            bf16x8 w = mhc_w[j];\n"
         "            bf16x8 out;\n"),
        ("    __syncthreads();\n\n    if(tid < active_rows * 16)\n    {\n"
         "        // One 16-lane subgroup per token; a larger M tile uses two gate batches.\n"
         "        const int gate_row   = tid / 16;\n",
         "    __syncthreads();\n\n    normalize_own_columns();\n"
         "    if(static_cast<unsigned>(tid - MHC_G0) < static_cast<unsigned>(active_rows * 16))\n    {\n"
         "        // One 16-lane subgroup per token; a larger M tile uses two gate batches.\n"
         "        const int gate_row   = (tid - MHC_G0) / 16;\n"),
        ("\n    normalize_own_columns();\n    if(handed_mask != 0)", "\n    if(handed_mask != 0)"),
        ("total[gate_row][gate_lane] * inv * hc_scale[0] + hc_base[gate_lane];",
         "total[gate_row][gate_lane] * inv * mhc_hs0 + mhc_hb0;"),
        ("total[gate_row][4 + gate_lane] * inv * hc_scale[1] + hc_base[4 + gate_lane];",
         "total[gate_row][4 + gate_lane] * inv * mhc_hs1 + mhc_hb1;"),
        ("total[gate_row][8 + gate_lane] * inv * hc_scale[2] + hc_base[8 + gate_lane];",
         "total[gate_row][8 + gate_lane] * inv * mhc_hs2 + mhc_hb2;"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    return src


def _fn_hi_only(src, start):
    # Phase-A projection on the bf16 high part of fn only. The fused (mid256/mid384, one stream per wave) build drops
    # the low-part operand of projection rows 0..15 (its load and its MFMA) and loads the packed rows 16..23 operand
    # on its hi lanes (A row = lane % 16 < 8) only; the lo lanes read zero (out-of-range offset), so the existing
    # col j + col j+8 fold adds an exact +0. fn's lo part is ~2^-9 of hi; the tail (post/comb/next_pre) moves from
    # fp32-accurate projection logits to bf16-weight logits. Outputs equal the stock build fed a zero-lo pack.
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new):
        at = s.find(old, start)
        if at < 0 or at >= end or 0 <= s.find(old, at + 1) < end:
            raise RuntimeError(f"mega_mhc fork: hi-only anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    edits = [
        ("                for(int op = 0; op < 3; ++op)\n"
         "                {\n"
         "                    const int off =\n"
         "                        ((((k / BK + c) * 4 + wave * STREAMS + st) * 3 + op) * 64 + lane) * 8;\n"
         "                    fn[st][c][op] = load_vector_nbytes<bf16, 8, 16>(\n"
         "                        g_fn, LOCAL_STREAMS || k + c * BK < begin + hidden_part ? off : DEAD);\n"
         "                }\n",
         "                for(int op = 0; op < 3; ++op)\n"
         "                {\n"
         "                    if constexpr(!LOCAL_STREAMS)\n"
         "                        if(op == 1)\n"
         "                        {\n"
         "                            fn[st][c][op] = bf16x8{};\n"
         "                            continue;\n"
         "                        }\n"
         "                    const int off =\n"
         "                        ((((k / BK + c) * 4 + wave * STREAMS + st) * 3 + op) * 64 + lane) * 8;\n"
         "                    const bool mhc_lo = !LOCAL_STREAMS && op == 2 && lane % 16 >= 8;\n"
         "                    fn[st][c][op] = load_vector_nbytes<bf16, 8, 16>(\n"
         "                        g_fn, (LOCAL_STREAMS || k + c * BK < begin + hidden_part) && !mhc_lo ? off : DEAD);\n"
         "                }\n"),
        ("                stream_acc[LOCAL_STREAMS ? 0 : st][0] = opus::mfma_f32_16x16x32_bf16{}(\n"
         "                    fn[st][c][1], mr, stream_acc[LOCAL_STREAMS ? 0 : st][0]);\n",
         "                if constexpr(LOCAL_STREAMS)\n"
         "                    stream_acc[LOCAL_STREAMS ? 0 : st][0] = opus::mfma_f32_16x16x32_bf16{}(\n"
         "                        fn[st][c][1], mr, stream_acc[LOCAL_STREAMS ? 0 : st][0]);\n"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    return src


def _defer_handoff_snapshot(src, start):
    # The finisher issues the generation bump right behind the hand-off swap instead of after the swap's return,
    # and consumes the returned hand-off mask only after its own normalize and Sinkhorn, so that round trip no
    # longer sits before the waiters' release or the finisher's tail. Swap and a late waiter's hand-off CAS target one word, so they stay ordered: either
    # the snapshot carries the handed bit, or the CAS sees the new generation and the waiter takes the bump path.
    # A waiter that sees the bump never touches that word. Same values, same arithmetic: outputs are unchanged.
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new):
        at = s.find(old, start)
        if at < 0 or at >= end or 0 <= s.find(old, at + 1) < end:
            raise RuntimeError(f"mega_mhc fork: hand-off anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    edits = [
        ("    if(tid == 0)\n"
         "    {\n"
         "        __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");\n"
         "        const unsigned next_gen = ((last >> 8) + 1u) & 0xFFFFFFu;\n",
         "    unsigned long long mhc_snapshot = 0;\n"
         "    if(tid == 0)\n"
         "    {\n"
         "        __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");\n"
         "        const unsigned next_gen = ((last >> 8) + 1u) & 0xFFFFFFu;\n"),
        ("        const auto snapshot = __hip_atomic_exchange(slot,",
         "        mhc_snapshot = __hip_atomic_exchange(slot,"),
        ("        handed_mask         = static_cast<unsigned>(snapshot);\n", ""),
        ("    }\n    __syncthreads();\n\n    normalize_own_columns();\n", "    }\n\n    normalize_own_columns();\n"),
        ("\n    if(handed_mask != 0)",
         "\n    if(tid == 0)\n"
         "    {\n"
         "        // Keep both returned halves allocated until here: a register reused under the in-flight swap would\n"
         "        // force its vmcnt wait back in front of the bump.\n"
         "        asm volatile(\"\" : \"+v\"(mhc_snapshot));\n"
         "        handed_mask = static_cast<unsigned>(mhc_snapshot);\n"
         "    }\n"
         "    __syncthreads();\n"
         "    if(handed_mask != 0)"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    return src


def _self_serve_rstd(src, start):
    # Waiting splits compute the collapse rstd themselves instead of reading it back from the finisher. A waiter
    # leaves its poll as soon as the arrival count reaches split_k (or the generation moved), then reads slot 25 of
    # every split's partials for its row, in the finisher's order (group g = s % G, splits ascending within a group,
    # then the finisher's combine), and applies the same rsqrt. Same publication as the finisher's own reads: every
    # split drained its partials (vmcnt(0) + barrier) before its arrival add, and the reads bypass L1 in the shared
    # L2. Nothing writes partials during the launch any more, so the finisher drops its rstd store. The bounded
    # wait, hand-off CAS and window-closed spin are unchanged. Same values, same arithmetic: outputs are bitwise
    # unchanged.
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new):
        at = s.find(old, start)
        if at < 0 or at >= end or 0 <= s.find(old, at + 1) < end:
            raise RuntimeError(f"mega_mhc fork: self-serve anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    edits = [
        ("                    if((value >> 8) != (last >> 8))\n"
         "                        break;\n",
         "                    if((value >> 8) != (last >> 8) ||\n"
         "                       (value & 255u) == static_cast<unsigned>(split_k))\n"
         "                        break;\n"),
        ("                ready = (value >> 8) != (last >> 8);\n",
         "                ready = (value >> 8) != (last >> 8) ||\n"
         "                        (value & 255u) == static_cast<unsigned>(split_k);\n"),
        ("                        // It publishes rstd next; retain our own LDS payload.\n",
         "                        // Every split has arrived; retain our own LDS payload.\n"),
        ("                total[tid][25] =\n"
         "                    load_vector_nbytes<float, 1, 4, 3>(g_ready, token_block * BM * SLOTS + tid)[0];\n",
         "                constexpr int MHC_FG =\n"
         "                    C::decode_rows == 4 ? 8 : C::decode_rows == 8 ? 4 : 2 * C::groups;\n"
         "                constexpr int MHC_FS = MHC_FG * C::prefetch;\n"
         "                float mhc_acc[MHC_FG];\n"
         "#pragma unroll\n"
         "                for(int g = 0; g < MHC_FG; ++g)\n"
         "                    mhc_acc[g] = 0.0f;\n"
         "#pragma unroll\n"
         "                for(int s0 = 0; s0 < split_k; s0 += MHC_FS)\n"
         "                {\n"
         "                    float mhc_p[MHC_FS];\n"
         "#pragma unroll\n"
         "                    for(int j = 0; j < MHC_FS; ++j)\n"
         "                    {\n"
         "                        const int off = s0 + j < split_k && tid < tile_rows\n"
         "                                            ? ((s0 + j) * tokens + tile_token) * SLOTS + tid * SLOTS + 25\n"
         "                                            : (1 << 29);\n"
         "                        mhc_p[j] = load_vector_nbytes<float, 1, 4, 1>(g_ready, off)[0];\n"
         "                    }\n"
         "                    __builtin_amdgcn_sched_barrier(0);\n"
         "#pragma unroll\n"
         "                    for(int j = 0; j < MHC_FS; ++j)\n"
         "                        mhc_acc[j % MHC_FG] = mhc_opaque(mhc_acc[j % MHC_FG] + mhc_p[j]);\n"
         "                }\n"
         "                float x;\n"
         "                if constexpr(MHC_FG == 4)\n"
         "                    x = mhc_opaque(mhc_opaque(mhc_acc[0] + mhc_acc[1]) + mhc_opaque(mhc_acc[2] + mhc_acc[3]));\n"
         "                else if constexpr(MHC_FG == 2)\n"
         "                    x = mhc_opaque(mhc_acc[0] + mhc_acc[1]);\n"
         "                else\n"
         "                {\n"
         "                    x = 0.0f;\n"
         "#pragma unroll\n"
         "                    for(int g = 0; g < MHC_FG; ++g)\n"
         "                        x = mhc_opaque(x + mhc_acc[g]);\n"
         "                }\n"
         "                total[tid][25] = tid < tile_rows ? rsqrtf(x * (1.0f / hidden) + norm_eps) : x;\n"),
        ("            // All partial reads completed before split 0 is reused for rstd.\n", ""),
        ("                partials[token_block * BM * SLOTS + i / SLOTS] = combined[1];\n", ""),
        ("    // Every publisher waits for its store before the workgroup barrier;\n"
         "    // thread 0 advances the generation only after all rstd stores complete.\n",
         "    // The barrier publishes total[] in LDS; no global store is pending here.\n"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    return src


def _sinkhorn_dpp_add(src, start):
    # The 20-step Sinkhorn on the finisher's gate waves is a serial chain and ends the launch. Each lane-pair sum
    # x + xor(x) becomes one v_add_f32_dpp (bound_ctrl, full masks: every source lane is in its row, so no lane
    # reads the bound value) instead of v_mov_b32_dpp + v_add, and each rescaled c is kept a rounded fp32 value
    # (mhc_opaque) so the compiler cannot contract c * r + xor(c * r) into an FMA that keeps the DPP move alive.
    # Same summation order as the source; the only change is that the rescaled c is rounded before it is summed,
    # as the source's expression says.
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new):
        at = s.find(old, start)
        if at < 0 or at >= end or 0 <= s.find(old, at + 1) < end:
            raise RuntimeError(f"mega_mhc fork: sinkhorn anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    edits = [
        ("        c   = c * __builtin_amdgcn_rcpf(sum) + sinkhorn_eps;\n"
         "        sum = c + gate_xor<4>(c);\n"
         "        sum += gate_xor<8>(sum);\n"
         "        c *= __builtin_amdgcn_rcpf(sum + sinkhorn_eps);\n"
         "#pragma unroll\n"
         "        for(int it = 1; it < sinkhorn_repeat; ++it)\n"
         "        {\n"
         "            sum = c + gate_xor<1>(c);\n"
         "            sum += gate_xor<2>(sum);\n"
         "            c *= __builtin_amdgcn_rcpf(sum + sinkhorn_eps);\n"
         "            sum = c + gate_xor<4>(c);\n"
         "            sum += gate_xor<8>(sum);\n"
         "            c *= __builtin_amdgcn_rcpf(sum + sinkhorn_eps);\n"
         "        }\n",
         "        c   = c * __builtin_amdgcn_rcpf(sum) + sinkhorn_eps;\n"
         "        sum = mhc_xadd<8>(mhc_xadd<4>(c));\n"
         "        c   = mhc_opaque(c * __builtin_amdgcn_rcpf(sum + sinkhorn_eps));\n"
         "#pragma unroll\n"
         "        for(int it = 1; it < sinkhorn_repeat; ++it)\n"
         "        {\n"
         "            sum = mhc_xadd<2>(mhc_xadd<1>(c));\n"
         "            c   = mhc_opaque(c * __builtin_amdgcn_rcpf(sum + sinkhorn_eps));\n"
         "            sum = mhc_xadd<8>(mhc_xadd<4>(c));\n"
         "            c   = mhc_opaque(c * __builtin_amdgcn_rcpf(sum + sinkhorn_eps));\n"
         "        }\n"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    return src


def _fork_source(src, hidden):
    s0 = _f32_literal(float(hidden) ** 0.5)
    s1 = _f32_literal(float(hidden / 4) ** 0.5)
    helpers = (
        "namespace aiter {\n"
        "__device__ __forceinline__ unsigned short mhc_rtne_bf16(float v)\n"
        "{\n"
        "    asm volatile(\"\" : \"+v\"(v));\n"
        "    const unsigned u = __float_as_uint(v);\n"
        "    return static_cast<unsigned short>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n"
        "}\n"
        "__device__ __forceinline__ float mhc_opaque(float v)\n"
        "{\n"
        "    asm volatile(\"\" : \"+v\"(v));\n"
        "    return v;\n"
        "}\n"
        "// x + x[lane ^ OFF] in the permuted 4x4 gate layout (gate_xor's controls), as one DPP add.\n"
        "template <int OFF>\n"
        "__device__ __forceinline__ float mhc_xadd(float x)\n"
        "{\n"
        "    constexpr int ctrl = OFF == 1 ? 0xb1 : OFF == 2 ? 0x4e : OFF == 4 ? 0x141 : 0x140;\n"
        "    return x + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), ctrl, 15, 15, true));\n"
        "}\n"
        f"constexpr float MHC_S0 = {s0}, MHC_S1 = {s1};\n"
        "} // namespace aiter\n"
    )
    src = _replace_once(src, "namespace aiter {\n// The normalization layouts", helpers +
                        "namespace aiter {\n// The normalization layouts")
    start = src.find("void distributed_tiles(")
    if start < 0:
        raise RuntimeError("mega_mhc fork: distributed_tiles not found")
    src = _replace_once(
        src,
        "            next_pre[gate_token * 4 + gate_lane] =\n"
        "                __builtin_amdgcn_rcpf(1.0f + __expf(-p)) + pre_eps;\n"
        "            post_out[gate_token * 4 + gate_lane] =\n"
        "                post_mult * __builtin_amdgcn_rcpf(1.0f + __expf(-q));\n",
        "            const float np_v = mhc_opaque(__builtin_amdgcn_rcpf(1.0f + __expf(-p)) + pre_eps);\n"
        "            const float po_v = mhc_opaque(post_mult * __builtin_amdgcn_rcpf(1.0f + __expf(-q)));\n"
        "            if constexpr(MXFP8)\n"
        "            {\n"
        "                next_pre[gate_token * 4 + gate_lane] = np_v;\n"
        "                post_out[gate_token * 4 + gate_lane] = po_v;\n"
        "            }\n"
        "            else\n"
        "            {\n"
        "                unsigned short* tail = reinterpret_cast<unsigned short*>(quant_scale);\n"
        "                tail[gate_token * 4 + gate_lane] = mhc_rtne_bf16(po_v * MHC_S0);\n"
        "                tail[20LL * tokens + gate_token * 4 + gate_lane] = mhc_rtne_bf16(np_v * MHC_S0);\n"
        "            }\n",
        start)
    src = _replace_once(
        src,
        "        if(gate_token < tokens)\n"
        "            comb_out[gate_token * 16 + gate_lane] = c;\n",
        "        if(gate_token < tokens)\n"
        "        {\n"
        "            c = mhc_opaque(c);\n"
        "            if constexpr(MXFP8)\n"
        "                comb_out[gate_token * 16 + gate_lane] = c;\n"
        "            else\n"
        "                (reinterpret_cast<unsigned short*>(quant_scale) + 4LL * tokens)[gate_token * 16 + gate_lane] =\n"
        "                    mhc_rtne_bf16(c * MHC_S1);\n"
        "        }\n",
        start)
    if _P1A_FINISHER_ORDER:
        src = _finisher_order(src, start)
    if _P2_FN_HI_ONLY:
        src = _fn_hi_only(src, start)
    if _P1B_DEFER_HANDOFF:
        src = _defer_handoff_snapshot(src, start)
    if _P3_SELF_SERVE_RSTD:
        src = _self_serve_rstd(src, start)
    if _P4_SINKHORN_DPP_ADD:
        src = _sinkhorn_dpp_add(src, start)
    if _P6_MID384_CHUNKS2:
        # mid384 (257..384 tokens): stream each 256-column slice as 4 iterations of 2 segment chunks (64 columns,
        # rows 0-7 and 8-15) instead of 2 iterations of 4, with a 2-chunk LDS tile. The smaller tile issues its
        # first MFMA/collapse sooner and the next-tile prefetch overlaps more of the loop.
        src = _replace_once(src, "    {10, 4, 2, 4, 0, 0, 4, true},     //  7 mid384\n",
                            "    {10, 2, 2, 2, 0, 0, 4, true},     //  7 mid384\n")
        # mid256 (129..256 tokens): stream each 160-column slice as 5 single-chunk (32-column) iterations instead
        # of one 5-chunk pass, so loads of the next chunk overlap the current one's math. The LDS tile keeps 2
        # chunks: lds_col's XOR swizzle spans 8 groups of 8 columns (64), so a 1-chunk tile would alias rows.
        src = _replace_once(src, "    {16, 5, 2, 6, 0, 0, 4, false},    //  6 mid256\n",
                            "    {16, 1, 2, 2, 0, 0, 4, false},    //  6 mid256\n")
    return src


@cache
def _fused_launcher(hidden):
    import hashlib
    from aiter.jit import core as _jc

    base = f"module_mega_mhc_stream_h{hidden}"
    orig = os.path.join(_jc.AITER_CSRC_DIR, "kernels", "mega_mhc.cu")
    with open(orig) as f:
        src = _fork_source(f.read(), hidden)
    digest = hashlib.sha256(src.encode()).hexdigest()[:12]
    md_name = f"module_mega_mhc_bf16tail_h{hidden}_{digest}"
    src_dir = os.path.join(_jc.get_user_jit_dir(), f"{md_name}_src")
    path = os.path.join(src_dir, "mega_mhc.cu")
    if not os.path.isfile(path):
        os.makedirs(src_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)
    srcs = [os.path.join(_jc.AITER_CSRC_DIR, "pybind", "mega_mhc_pybind.cu"), path,
            os.path.join(_jc.AITER_CSRC_DIR, "kernels", "mega_mhc_gfx1250.cu")]
    build = {"md_name": md_name, "srcs": srcs}

    def launch(
        residual_out: Tensor, post_out: Tensor, comb_out: Tensor, layer_input: Tensor, quant_out: Tensor,
        quant_scale: Tensor, next_pre: Tensor, residual: Tensor, fn_packed: Tensor, hc_scale: Tensor,
        hc_base: Tensor, pre_mix: Tensor, sublayer_out: Tensor, post_mix: Tensor, comb_mix: Tensor,
        norm_weight: Tensor, partials: Tensor, counters: Tensor, rms_eps: float, hc_pre_eps: float,
        hc_sinkhorn_eps: float, hc_post_mult: float, norm_eps: float, sinkhorn_repeat: int, split_k: int,
        has_post: bool, identity_pre: bool, variant: int, mxfp8: bool, res_preshuffle: bool,
        scale_row_major: bool,
    ) -> None: ...

    # The op name carries the digest: compile_ops keys its op on the name.
    launch.__name__ = f"_mega_mhc_bf16tail_h{hidden}_{digest}"
    launch.__qualname__ = launch.__name__
    return compile_ops(base, fc_name="mega_mhc_bf16", gen_func=lambda *a, **k: dict(build),
                       develop=True)(launch)


# Per-H result of the first fused call (True: built and launched; False: use the two-launch path).
_FUSED_STATE = {}


@cache
def _fused_available(hidden):
    # Fail closed: a missing or non-unique patch anchor raises while the fork text is built; the seam then
    # takes the stock two-launch path instead of failing the call.
    try:
        return _fused_launcher(hidden)
    except Exception:
        return None


def _fused_ok(residual, H, sinkhorn_repeat, pre_mix, sublayer_out, post_layer_mix, comb_res_mix):
    # The patched kernel covers the gfx950 H=5120 distributed post path with Sinkhorn=20 and plain inputs only.
    dev = residual.device
    return (
        H == 5120 and sinkhorn_repeat == 20 and get_gfx_runtime() == "gfx950"
        and residual.dtype == torch.bfloat16 and residual.is_contiguous()
        and isinstance(pre_mix, Tensor) and pre_mix.dtype == torch.float32 and pre_mix.is_contiguous()
        and pre_mix.shape == (residual.shape[0], 4) and pre_mix.device == dev
        and isinstance(sublayer_out, Tensor) and sublayer_out.dtype == torch.bfloat16
        and sublayer_out.is_contiguous() and sublayer_out.shape == (residual.shape[0], H)
        and isinstance(post_layer_mix, Tensor) and post_layer_mix.dtype == torch.float32
        and post_layer_mix.is_contiguous() and post_layer_mix.numel() == 4 * residual.shape[0]
        and isinstance(comb_res_mix, Tensor) and comb_res_mix.dtype == torch.float32
        and comb_res_mix.is_contiguous() and comb_res_mix.shape == (residual.shape[0], 4, 4)
    )


def _run_fused(residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
               rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps):
    # One dispatch writing every packed segment: [residual | norm | post | comb | next_pre]. Returns None (nothing
    # launched) when the shape does not select a distributed variant or the first build/launch fails.
    global _SIDE
    fused = _fused_available(residual.shape[2])
    if fused is None:
        return None
    T, hc, H = residual.shape
    if _SIDE is None:
        _SIDE = torch.cuda.Stream()
    main = torch.cuda.current_stream()
    with torch.cuda.stream(_SIDE):
        scratch = _prepare_scratch(residual.device, T, H)
    if scratch.variant not in _FUSED_VARIANTS:
        return None
    dev = residual.device
    n = T * hc * H
    TH = T * H
    packed = torch.empty(n + TH + 24 * T, dtype=torch.bfloat16, device=dev)
    with torch.cuda.stream(_SIDE):
        post_out = torch.empty((T, 4, 1), device=dev, dtype=torch.float32)
        comb_out = torch.empty((T, 4, 4), device=dev, dtype=torch.float32)
        next_out = torch.empty((T, 4), device=dev, dtype=torch.float32)
        args = (
            packed[:n].view(T, hc, H), post_out, comb_out, packed[n:n + TH].view(T, H), hc_base,
            packed[n + TH:], next_out, residual, _packed(fn), hc_scale, hc_base, pre_mix, sublayer_out,
            post_layer_mix, comb_res_mix, norm_weight, scratch.partials, scratch.counters, rms_eps, hc_eps,
            hc_eps, hc_post_mult_value, norm_eps, sinkhorn_repeat, scratch.split_k, True, False,
            _STREAM_VARIANTS.index(scratch.variant), False, False, False)
    _SIDE.wait_stream(main)
    with torch.cuda.stream(_SIDE):
        if _FUSED_STATE.get(H):
            fused(*args)
        else:
            # First fused call for this H (eager: scratch growth already forbids capture here) builds the fork
            # with hipcc; on a build or load failure fall back to the two-launch path, which rewrites every segment.
            try:
                fused(*args)
                _FUSED_STATE[H] = True
            except Exception:
                _FUSED_STATE[H] = False
                return None
    main.wait_stream(_SIDE)
    return packed


def _packed(fn):
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _PACKED:  # production packs once at weight load (mega_mhc_pack_fn)
        _PACKED[key] = mega_mhc_shuffle_fn(fn)
    return _PACKED[key]


def run(residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps, **_):
    fn, hc_scale, hc_base, norm_weight = _weights(weights)
    T, hc, H = residual.shape
    bf16_out = OUT_DTYPE == "bf16"
    if bf16_out and _fused_ok(residual, H, sinkhorn_repeat, pre_mix, sublayer_out, post_layer_mix,
                              comb_res_mix) and _FUSED_STATE.get(H) is not False:
        out = _run_fused(residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix,
                         comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps)
        if out is not None:
            return out
    # Zero-copy pack: the kernel writes residual_out and norm straight into the packed buffer, and one small
    # Triton launch writes the rest (same layout and arithmetic as _pack):
    # bf16: [residual | norm | post | comb | next_pre]; mxfp8: [residual | norm | q | post | comb | next_pre | e8m0].
    n = T * hc * H
    TH = T * H
    NS = T * (H // 32)
    extra = 24 * T if bf16_out else TH + 24 * T + NS
    packed = torch.empty(n + TH + extra, dtype=torch.bfloat16, device=residual.device)
    residual_out = packed[:n].view(T, hc, H)
    norm_out = packed[n:n + TH].view(T, H)
    # Mega-MHC scratch is per stream and cannot be allocated while capturing (vLLM warms it on its capture stream,
    # mega_mhc_prepare_stream). The harness captures on a fresh stream, so the call is pinned to one side stream that
    # the first eager call warms, with fork/join events — what vLLM's MHCOverlapStream does inside its graphs.
    global _SIDE
    if _SIDE is None:
        _SIDE = torch.cuda.Stream()
    main = torch.cuda.current_stream()
    _SIDE.wait_stream(main)
    with torch.cuda.stream(_SIDE):
        _, post_mix, comb_mix, layer_input, next_pre = mega_mhc(
            residual, _packed(fn), hc_scale, hc_base, rms_eps, hc_eps, hc_eps, hc_post_mult_value,
            sinkhorn_repeat, pre_mix, norm_weight=norm_weight, norm_eps=norm_eps, w_preshuffle_bf16=True,
            out_dtype=OUT_DTYPE, scale_row_major=OUT_DTYPE == "mxfp8", sublayer_out=sublayer_out,
            post_layer_mix=post_layer_mix, comb_res_mix=comb_res_mix, residual_out=residual_out, norm_out=norm_out)
        if bf16_out:
            T4 = post_mix.numel()
            _pack_tail_kernel[(triton.cdiv(6 * T4, 1024),)](
                post_mix, comb_mix, next_pre, packed[n + T * H:], T4,
                float((n / post_mix.numel()) ** 0.5), float((n / comb_mix.numel()) ** 0.5),
                float((n / next_pre.numel()) ** 0.5), BLOCK=1024, num_warps=4)
        else:
            _, q, s = layer_input
            T4 = post_mix.numel()
            assert q.is_contiguous() and s.is_contiguous() and q.numel() == TH and s.numel() == NS
            tail_len = 6 * T4 + NS
            _mxfp8_pack_kernel[(triton.cdiv(TH, 4096) + triton.cdiv(tail_len, 1024),)](
                q, post_mix, comb_mix, next_pre, s.view(torch.uint8), packed[n + TH:n + 2 * TH],
                packed[n + 2 * TH:], TH, T4, NS,
                float((n / T4) ** 0.5), float((n / comb_mix.numel()) ** 0.5),
                float((n / next_pre.numel()) ** 0.5), float((n / s.numel()) ** 0.5),
                QBLOCK=4096, TBLOCK=1024, num_warps=4)
    main.wait_stream(_SIDE)
    return packed
