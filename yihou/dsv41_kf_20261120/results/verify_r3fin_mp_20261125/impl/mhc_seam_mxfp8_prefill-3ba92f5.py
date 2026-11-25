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


OUT_DTYPE = 'mxfp8'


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


# Kernels of the hybrid path (a few ragged tokens after whole HIP CU rounds): the remainder's mix runs in Triton
# before the HIP head launch, and one epilogue launch finishes both the remainder (gates, Sinkhorn, RMSNorm, MXFP8)
# and the head's pack. Loaded from a file of their own like the tail kernels above.
_HYB_SRC = r'''
import triton
import triton.language as tl


@triton.jit
def _rcp(x):
    return tl.extra.libdevice.fast_dividef(1.0, x)


@triton.jit
def _tail_mix_kernel(res, sub, pre, post, comb, w64, rout, xout, part, sxx, T, H: tl.constexpr, HS: tl.constexpr,
                     S: tl.constexpr, BT: tl.constexpr):
    # Post mix of BT remainder tokens over one HS-column slice: residual_out rows, the bf16 layer input x (norm
    # slot, normalized later in place), and the slice's projection partials [comb 16 | pre 4 | post 4 | sum R^2 |
    # sum x^2] from bf16 R x (fn hi | fn lo) on the matrix cores. Every partial slot has exactly one writer.
    # 1-D grid of G*S programs. Ids equal mod 8 share an XCD, so the remap hands each XCD a contiguous run of the
    # slice-major order (whole column slices x every token group): a slice's fn rows stay in one XCD's L2. A
    # bijection for any G*S.
    pid = tl.program_id(0)
    G = tl.num_programs(0) // S
    N = G * S
    xcd = pid % 8
    local = xcd * (N // 8) + tl.minimum(xcd, N % 8) + pid // 8
    pid_s = local // G
    pid_g = local % G
    cc = tl.arange(0, HS)
    h = pid_s * HS + cc
    n64 = tl.arange(0, 64)
    nn = tl.arange(0, 32)
    w0 = tl.load(w64 + (0 * H + h)[:, None] * 64 + n64[None, :])
    w1 = tl.load(w64 + (1 * H + h)[:, None] * 64 + n64[None, :])
    w2 = tl.load(w64 + (2 * H + h)[:, None] * 64 + n64[None, :])
    w3 = tl.load(w64 + (3 * H + h)[:, None] * 64 + n64[None, :])
    t = pid_g * BT + tl.arange(0, BT)
    mt = t < T
    t64 = t.to(tl.int64)
    m2 = mt[:, None]
    rrow = res + t64[:, None] * (4 * H) + h[None, :]
    r0 = tl.load(rrow, mask=m2, other=0.0).to(tl.float32)
    r1 = tl.load(rrow + H, mask=m2, other=0.0).to(tl.float32)
    r2 = tl.load(rrow + 2 * H, mask=m2, other=0.0).to(tl.float32)
    r3 = tl.load(rrow + 3 * H, mask=m2, other=0.0).to(tl.float32)
    sv = tl.load(sub + t64[:, None] * H + h[None, :], mask=m2, other=0.0).to(tl.float32)
    orow = rout + t64[:, None] * (4 * H) + h[None, :]
    acc = tl.zeros((BT, 64), dtype=tl.float32)
    x = tl.zeros((BT, HS), dtype=tl.float32)
    sr2 = tl.zeros((BT,), dtype=tl.float32)
    # All per-token coefficients load before the first store: loads and stores share vmcnt on gfx950, so a
    # coefficient load issued after a store would wait for that store to drain.
    cb = comb + t64 * 16
    c00 = tl.load(cb + 0, mask=mt, other=0.0)[:, None]
    c01 = tl.load(cb + 1, mask=mt, other=0.0)[:, None]
    c02 = tl.load(cb + 2, mask=mt, other=0.0)[:, None]
    c03 = tl.load(cb + 3, mask=mt, other=0.0)[:, None]
    c10 = tl.load(cb + 4, mask=mt, other=0.0)[:, None]
    c11 = tl.load(cb + 5, mask=mt, other=0.0)[:, None]
    c12 = tl.load(cb + 6, mask=mt, other=0.0)[:, None]
    c13 = tl.load(cb + 7, mask=mt, other=0.0)[:, None]
    c20 = tl.load(cb + 8, mask=mt, other=0.0)[:, None]
    c21 = tl.load(cb + 9, mask=mt, other=0.0)[:, None]
    c22 = tl.load(cb + 10, mask=mt, other=0.0)[:, None]
    c23 = tl.load(cb + 11, mask=mt, other=0.0)[:, None]
    c30 = tl.load(cb + 12, mask=mt, other=0.0)[:, None]
    c31 = tl.load(cb + 13, mask=mt, other=0.0)[:, None]
    c32 = tl.load(cb + 14, mask=mt, other=0.0)[:, None]
    c33 = tl.load(cb + 15, mask=mt, other=0.0)[:, None]
    p0 = tl.load(post + t64 * 4 + 0, mask=mt, other=0.0)[:, None]
    p1 = tl.load(post + t64 * 4 + 1, mask=mt, other=0.0)[:, None]
    p2 = tl.load(post + t64 * 4 + 2, mask=mt, other=0.0)[:, None]
    p3 = tl.load(post + t64 * 4 + 3, mask=mt, other=0.0)[:, None]
    q0 = tl.load(pre + t64 * 4 + 0, mask=mt, other=0.0)[:, None]
    q1 = tl.load(pre + t64 * 4 + 1, mask=mt, other=0.0)[:, None]
    q2 = tl.load(pre + t64 * 4 + 2, mask=mt, other=0.0)[:, None]
    q3 = tl.load(pre + t64 * 4 + 3, mask=mt, other=0.0)[:, None]
    for j in tl.static_range(4):
        if j == 0:
            rb = (c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3 + p0 * sv).to(tl.bfloat16)
            qj = q0
        elif j == 1:
            rb = (c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3 + p1 * sv).to(tl.bfloat16)
            qj = q1
        elif j == 2:
            rb = (c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3 + p2 * sv).to(tl.bfloat16)
            qj = q2
        else:
            rb = (c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3 + p3 * sv).to(tl.bfloat16)
            qj = q3
        tl.store(orow + j * H, rb, mask=m2)
        rf = rb.to(tl.float32)
        sr2 += tl.sum(rf * rf, axis=1)
        x += qj * rf
        if j == 0:
            acc = tl.dot(rb, w0, acc)
        elif j == 1:
            acc = tl.dot(rb, w1, acc)
        elif j == 2:
            acc = tl.dot(rb, w2, acc)
        else:
            acc = tl.dot(rb, w3, acc)
    xb = x.to(tl.bfloat16)
    tl.store(xout + t64[:, None] * H + h[None, :], xb, mask=m2)
    xf = xb.to(tl.float32)
    sx2 = tl.sum(xf * xf, axis=1)
    a32 = tl.sum(tl.reshape(acc, (BT, 2, 32)), axis=1)
    a32 = tl.where(nn[None, :] == 24, sr2[:, None], a32)
    a32 = tl.where(nn[None, :] == 25, sx2[:, None], a32)
    tl.store(part + (t64 * S + pid_s)[:, None] * 32 + nn[None, :], a32, mask=m2)
    tl.store(sxx + t64 * S + pid_s, sx2, mask=mt)


@triton.jit
def _tail_gate(pid, part, hc_scale, hc_base, post_o, comb_o, pre_o, T, S, rms_eps, pre_eps, sk_eps,
               post_mult, repeat, s0, s1, s2, H: tl.constexpr, BTG: tl.constexpr, SB: tl.constexpr):
    # Fixed-order sum of the slice partials, then gates and Sinkhorn of BTG remainder tokens -> bf16 packed slots.
    t = pid * BTG + tl.arange(0, BTG)
    mt = t < T
    t64 = t.to(tl.int64)
    k4 = tl.arange(0, 4)
    m4 = mt[:, None]
    m44 = mt[:, None, None]
    acc = tl.zeros((BTG, 32), dtype=tl.float32)
    sv = tl.arange(0, SB)
    nn = tl.arange(0, 32)
    for sb in range(0, S, SB):
        ms = (sb + sv) < S
        po = part + (t64 * S * 32)[:, None, None] + ((sb + sv) * 32)[None, :, None] + nn[None, None, :]
        acc += tl.sum(tl.load(po, mask=mt[:, None, None] & ms[None, :, None], other=0.0), axis=1)
    lo16, hi16 = tl.split(tl.permute(tl.reshape(acc, (BTG, 2, 16)), (0, 2, 1)))
    lc = tl.reshape(lo16, (BTG, 4, 4))
    g4 = tl.reshape(hi16, (BTG, 4, 4))
    lp = tl.sum(tl.where(k4[None, :, None] == 0, g4, 0.0), axis=1)
    lq = tl.sum(tl.where(k4[None, :, None] == 1, g4, 0.0), axis=1)
    r2 = tl.sum(tl.sum(tl.where((k4[:, None] == 2) & (k4[None, :] == 0), g4, 0.0), axis=2), axis=1)
    rr = tl.rsqrt(r2 / (4 * H) + rms_eps)
    sc0 = tl.load(hc_scale)
    sc1 = tl.load(hc_scale + 1)
    sc2 = tl.load(hc_scale + 2)
    b_pre = tl.load(hc_base + k4)
    b_post = tl.load(hc_base + 4 + k4)
    b_comb = tl.load(hc_base + 8 + (k4 * 4)[:, None] + k4[None, :])
    pre_v = tl.sigmoid((lp * rr[:, None]) * sc0 + b_pre[None, :]) + pre_eps
    post_v = tl.sigmoid((lq * rr[:, None]) * sc1 + b_post[None, :]) * post_mult
    cl = (lc * rr[:, None, None]) * sc2 + b_comb[None, :, :]
    cm = tl.max(cl, axis=2)
    ce = tl.exp(cl - cm[:, :, None])
    cv = ce / tl.sum(ce, axis=2)[:, :, None] + sk_eps
    cv = cv * _rcp(tl.sum(cv, axis=1) + sk_eps)[:, None, :]
    for _ in range(repeat - 1):
        cv = cv * _rcp(tl.sum(cv, axis=2) + sk_eps)[:, :, None]
        cv = cv * _rcp(tl.sum(cv, axis=1) + sk_eps)[:, None, :]
    tl.store(post_o + (t64 * 4)[:, None] + k4[None, :], (post_v * s0).to(tl.bfloat16), mask=m4)
    o_comb = comb_o + (t64 * 16)[:, None, None] + (k4 * 4)[None, :, None] + k4[None, None, :]
    tl.store(o_comb, (cv * s1).to(tl.bfloat16), mask=m44)
    tl.store(pre_o + (t64 * 4)[:, None] + k4[None, :], (pre_v * s2).to(tl.bfloat16), mask=m4)


@triton.jit
def _tail_norm(q, sxx, nw, xo_b, qo_b, sc_o, T, S, norm_eps, s3, H: tl.constexpr,
               BTN: tl.constexpr, CN: tl.constexpr, SP: tl.constexpr):
    # RMSNorm (in place in the norm slot) and group-32 MXFP8 of BTN remainder tokens over CN columns:
    # scale ceil_pow2(max(amax, 1e-10) / 448) from exponent bits, q stored as bf16, e8m0 byte * s3 as bf16.
    NC: tl.constexpr = H // CN
    tb = q // NC
    cbk = q % NC
    t = tb * BTN + tl.arange(0, BTN)
    mt = t < T
    t64 = t.to(tl.int64)
    sv = tl.arange(0, SP)
    x2 = tl.sum(tl.load(sxx + sv[:, None] + (t64 * S)[None, :], mask=(sv < S)[:, None] & mt[None, :],
                        other=0.0), axis=0)
    r = tl.rsqrt(x2 / H + norm_eps)
    h = cbk * CN + tl.arange(0, CN)
    m2 = mt[:, None]
    xo = xo_b + t64[:, None] * H + h[None, :]
    x = tl.load(xo, mask=m2, other=0.0).to(tl.float32)
    w = tl.load(nw + h).to(tl.float32)
    yb = ((x * r[:, None]) * w[None, :]).to(tl.bfloat16)
    tl.store(xo, yb, mask=m2)
    y3 = tl.reshape(yb.to(tl.float32), (BTN, CN // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(y3), axis=2), 1e-10)
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    sb = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    sb = tl.minimum(tl.maximum(sb, 0), 254)
    rescale = ((254 - sb) << 23).to(tl.float32, bitcast=True)
    qv = (y3 * rescale[:, :, None]).to(tl.float8e4nv).to(tl.float32).to(tl.bfloat16)
    tl.store(qo_b + t64[:, None] * H + h[None, :], tl.reshape(qv, (BTN, CN)), mask=m2)
    g = cbk * (CN // 32) + tl.arange(0, CN // 32)
    so = sc_o + t64[:, None] * (H // 32) + g[None, :]
    tl.store(so, (sb.to(tl.float32) * s3).to(tl.bfloat16), mask=m2)


@triton.jit
def _hyb_head_q(pid, q, q_out, NQ, BQ: tl.constexpr):
    iq = pid.to(tl.int64) * BQ + tl.arange(0, BQ)
    mq = iq < NQ
    xq = tl.load(q + iq, mask=mq)
    tl.store(q_out + iq, xq.to(tl.float32).to(tl.bfloat16), mask=mq)


@triton.jit
def _hyb_head_sc(pid, sc, sc_out, NS, s3, BS: tl.constexpr):
    js = pid * BS + tl.arange(0, BS)
    ms = js < NS
    xs = tl.load(sc + js, mask=ms, other=0)
    vs = xs.to(tl.float32) * s3
    tl.store(sc_out + js, vs.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=ms)


@triton.jit
def _hyb_head_small(pid, post, comb, nxt, post_o, comb_o, pre_o, T4, s0, s1, s2, BT: tl.constexpr):
    i = pid * BT + tl.arange(0, BT)
    m0 = i < T4
    m1 = (i >= T4) & (i < 5 * T4)
    m2 = (i >= 5 * T4) & (i < 6 * T4)
    a = tl.load(post + i, mask=m0, other=0.0)
    b = tl.load(comb + tl.maximum(i - T4, 0), mask=m1, other=0.0)
    c = tl.load(nxt + tl.maximum(i - 5 * T4, 0), mask=m2, other=0.0)
    tl.store(post_o + i, (a * s0).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m0)
    tl.store(comb_o + tl.maximum(i - T4, 0), (b * s1).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m1)
    tl.store(pre_o + tl.maximum(i - 5 * T4, 0), (c * s2).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m2)


@triton.jit
def _hyb_epilogue_kernel(part, sxx, hc_scale, hc_base, nw, t_post, t_comb, t_pre, t_x, t_q, t_sc,
                         q, q_out, sc, sc_out, post, comb, nxt, h_post, h_comb, h_pre,
                         Tt, S, G, GN, NQ, NS, T4, PQ, PS, rms_eps, pre_eps, sk_eps, post_mult, norm_eps, repeat,
                         s0, s1, s2, s3, H: tl.constexpr, BTG: tl.constexpr, BTN: tl.constexpr, CN: tl.constexpr,
                         SB: tl.constexpr, SP: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr, BT: tl.constexpr):
    # One launch after the HIP head and the remainder mix, roles by program id:
    #   [0, G)        remainder gates + Sinkhorn -> bf16 post*s0 | comb*s1 | next_pre*s2 of the remainder rows
    #   [G, G+GN)     remainder RMSNorm (in place) + group-32 MXFP8 -> q as bf16, e8m0 * s3 as bf16
    #   [.., +PQ)     head q fp8 -> bf16
    #   [.., +PS)     head e8m0 bytes * s3 -> bf16
    #   [.., ...)     head post/comb/next_pre * s -> bf16, each on its own segment base
    pid = tl.program_id(0)
    if pid < G:
        _tail_gate(pid, part, hc_scale, hc_base, t_post, t_comb, t_pre, Tt, S, rms_eps, pre_eps, sk_eps,
                   post_mult, repeat, s0, s1, s2, H, BTG, SB)
    elif pid < G + GN:
        _tail_norm(pid - G, sxx, nw, t_x, t_q, t_sc, Tt, S, norm_eps, s3, H, BTN, CN, SP)
    else:
        p = pid - G - GN
        if p < PQ:
            _hyb_head_q(p, q, q_out, NQ, BQ)
        elif p < PQ + PS:
            _hyb_head_sc(p - PQ, sc, sc_out, NS, s3, BS)
        else:
            _hyb_head_small(p - PQ - PS, post, comb, nxt, h_post, h_comb, h_pre, T4, s0, s1, s2, BT)
'''


def _load_hyb_kernels():
    import hashlib, importlib.util, os, tempfile
    d = os.path.join(tempfile.gettempdir(), "mhc_ws_hyb_kernels")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "hyb_%s.py" % hashlib.sha1(_HYB_SRC.encode()).hexdigest()[:16])
    if not os.path.exists(path):
        tmp = path + ".%d.tmp" % os.getpid()
        with open(tmp, "w") as f:
            f.write(_HYB_SRC)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location("mhc_ws_hyb_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._tail_mix_kernel, mod._hyb_epilogue_kernel


_tail_mix_kernel, _hyb_epilogue_kernel = _load_hyb_kernels()


# Kernels of the two-launch Triton seam (T up to _T_SEAM): a column-slice-major mix that writes residual_out, the
# bf16 layer input and fixed-slot projection partials, then one launch for gates + Sinkhorn and RMSNorm + MXFP8.
# Loaded from a file of their own like the kernels above.
_SEAM_SRC = r'''
import triton
import triton.language as tl


@triton.jit
def _rcp(x):
    return tl.extra.libdevice.fast_dividef(1.0, x)


@triton.jit
def _seam_mix_kernel(res, sub, pre, post, comb, w64, out, part, sxx, T, TPB, H: tl.constexpr, HS: tl.constexpr,
                     S: tl.constexpr, BT: tl.constexpr):
    # Program (g, s) owns columns [s*HS, (s+1)*HS) of every stream, keeps that slice of fn (bf16 hi|lo, (HS, 64)
    # per stream) in registers, and walks token blocks of [g*TPB, (g+1)*TPB). Per block:
    #   R_j = bf16(sum_i comb[t,i,j] res_i + post[t,j] sub)  -> out[:n] (residual_out)
    #   x   = bf16(sum_j pre[t,j] R_j)                        -> norm slot (finished in place by launch B)
    #   part[t, s] = [R @ fn^T (24, reordered) | sum R^2 | sum x^2 | 0...], sxx[t, s] = sum x^2
    # Every partial slot has exactly one writer; launch B reduces them in a fixed order.
    # 1-D grid of G*S programs; ids equal mod 8 share an XCD, so each XCD gets a contiguous run of the slice-major
    # order and its fn slices stay in that XCD's L2. A bijection.
    pid = tl.program_id(0)
    G = tl.num_programs(0) // S
    N = G * S
    xcd = pid % 8
    local = xcd * (N // 8) + tl.minimum(xcd, N % 8) + pid // 8
    pid_s = local // G
    pid_g = local % G
    cc = tl.arange(0, HS)
    h = pid_s * HS + cc
    n64 = tl.arange(0, 64)
    nn = tl.arange(0, 32)
    w0 = tl.load(w64 + (0 * H + h)[:, None] * 64 + n64[None, :])
    w1 = tl.load(w64 + (1 * H + h)[:, None] * 64 + n64[None, :])
    w2 = tl.load(w64 + (2 * H + h)[:, None] * 64 + n64[None, :])
    w3 = tl.load(w64 + (3 * H + h)[:, None] * 64 + n64[None, :])
    T64 = T.to(tl.int64)
    t_lo = pid_g * TPB
    t_hi = tl.minimum(t_lo + TPB, T)
    for tb in range(t_lo, t_hi, BT):
        t = tb + tl.arange(0, BT)
        mt = t < t_hi
        t64 = t.to(tl.int64)
        m2 = mt[:, None]
        # All per-token coefficients load before this block's first store: loads and stores share vmcnt, so a
        # coefficient load issued after a store would wait for that store to drain.
        cb = comb + t64 * 16
        c00 = tl.load(cb + 0, mask=mt, other=0.0)[:, None]
        c01 = tl.load(cb + 1, mask=mt, other=0.0)[:, None]
        c02 = tl.load(cb + 2, mask=mt, other=0.0)[:, None]
        c03 = tl.load(cb + 3, mask=mt, other=0.0)[:, None]
        c10 = tl.load(cb + 4, mask=mt, other=0.0)[:, None]
        c11 = tl.load(cb + 5, mask=mt, other=0.0)[:, None]
        c12 = tl.load(cb + 6, mask=mt, other=0.0)[:, None]
        c13 = tl.load(cb + 7, mask=mt, other=0.0)[:, None]
        c20 = tl.load(cb + 8, mask=mt, other=0.0)[:, None]
        c21 = tl.load(cb + 9, mask=mt, other=0.0)[:, None]
        c22 = tl.load(cb + 10, mask=mt, other=0.0)[:, None]
        c23 = tl.load(cb + 11, mask=mt, other=0.0)[:, None]
        c30 = tl.load(cb + 12, mask=mt, other=0.0)[:, None]
        c31 = tl.load(cb + 13, mask=mt, other=0.0)[:, None]
        c32 = tl.load(cb + 14, mask=mt, other=0.0)[:, None]
        c33 = tl.load(cb + 15, mask=mt, other=0.0)[:, None]
        p0 = tl.load(post + t64 * 4 + 0, mask=mt, other=0.0)[:, None]
        p1 = tl.load(post + t64 * 4 + 1, mask=mt, other=0.0)[:, None]
        p2 = tl.load(post + t64 * 4 + 2, mask=mt, other=0.0)[:, None]
        p3 = tl.load(post + t64 * 4 + 3, mask=mt, other=0.0)[:, None]
        q0 = tl.load(pre + t64 * 4 + 0, mask=mt, other=0.0)[:, None]
        q1 = tl.load(pre + t64 * 4 + 1, mask=mt, other=0.0)[:, None]
        q2 = tl.load(pre + t64 * 4 + 2, mask=mt, other=0.0)[:, None]
        q3 = tl.load(pre + t64 * 4 + 3, mask=mt, other=0.0)[:, None]
        rrow = res + t64[:, None] * (4 * H) + h[None, :]
        r0 = tl.load(rrow, mask=m2, other=0.0).to(tl.float32)
        r1 = tl.load(rrow + H, mask=m2, other=0.0).to(tl.float32)
        r2 = tl.load(rrow + 2 * H, mask=m2, other=0.0).to(tl.float32)
        r3 = tl.load(rrow + 3 * H, mask=m2, other=0.0).to(tl.float32)
        sv = tl.load(sub + t64[:, None] * H + h[None, :], mask=m2, other=0.0).to(tl.float32)
        orow = out + t64[:, None] * (4 * H) + h[None, :]
        acc = tl.zeros((BT, 64), dtype=tl.float32)
        x = tl.zeros((BT, HS), dtype=tl.float32)
        sr2 = tl.zeros((BT,), dtype=tl.float32)
        for j in tl.static_range(4):
            if j == 0:
                rb = (c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3 + p0 * sv).to(tl.bfloat16)
                qj = q0
            elif j == 1:
                rb = (c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3 + p1 * sv).to(tl.bfloat16)
                qj = q1
            elif j == 2:
                rb = (c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3 + p2 * sv).to(tl.bfloat16)
                qj = q2
            else:
                rb = (c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3 + p3 * sv).to(tl.bfloat16)
                qj = q3
            tl.store(orow + j * H, rb, mask=m2)
            rf = rb.to(tl.float32)
            sr2 += tl.sum(rf * rf, axis=1)
            x += qj * rf
            if j == 0:
                acc = tl.dot(rb, w0, acc)
            elif j == 1:
                acc = tl.dot(rb, w1, acc)
            elif j == 2:
                acc = tl.dot(rb, w2, acc)
            else:
                acc = tl.dot(rb, w3, acc)
        xb = x.to(tl.bfloat16)
        tl.store(out + T64 * (4 * H) + t64[:, None] * H + h[None, :], xb, mask=m2)
        xf = xb.to(tl.float32)
        sx2 = tl.sum(xf * xf, axis=1)
        a32 = tl.sum(tl.reshape(acc, (BT, 2, 32)), axis=1)
        a32 = tl.where(nn[None, :] == 24, sr2[:, None], a32)
        a32 = tl.where(nn[None, :] == 25, sx2[:, None], a32)
        tl.store(part + (t64 * S + pid_s)[:, None] * 32 + nn[None, :], a32, mask=m2)
        tl.store(sxx + t64 * S + pid_s, sx2, mask=mt)


@triton.jit
def _seam_gate_part(pid, part, hc_scale, hc_base, out, T, T64, S, small, rms_eps, pre_eps, sk_eps,
                    post_mult, repeat, s0, s1, s2, H: tl.constexpr, BTG: tl.constexpr, SB: tl.constexpr):
    t = pid * BTG + tl.arange(0, BTG)
    mt = t < T
    t64 = t.to(tl.int64)
    k4 = tl.arange(0, 4)
    m4 = mt[:, None]
    m44 = mt[:, None, None]
    acc = tl.zeros((BTG, 32), dtype=tl.float32)
    sv = tl.arange(0, SB)
    nn = tl.arange(0, 32)
    for sb in range(0, S, SB):
        ms = (sb + sv) < S
        po = part + (t64 * S * 32)[:, None, None] + ((sb + sv) * 32)[None, :, None] + nn[None, None, :]
        acc += tl.sum(tl.load(po, mask=mt[:, None, None] & ms[None, :, None], other=0.0), axis=1)
    # Partial row: [comb 4x4 | pre 4 | post 4 | sum R^2 | sum x^2 | 0 x 6].
    lo16, hi16 = tl.split(tl.permute(tl.reshape(acc, (BTG, 2, 16)), (0, 2, 1)))
    lc = tl.reshape(lo16, (BTG, 4, 4))
    g4 = tl.reshape(hi16, (BTG, 4, 4))
    lp = tl.sum(tl.where(k4[None, :, None] == 0, g4, 0.0), axis=1)
    lq = tl.sum(tl.where(k4[None, :, None] == 1, g4, 0.0), axis=1)
    r2 = tl.sum(tl.sum(tl.where((k4[:, None] == 2) & (k4[None, :] == 0), g4, 0.0), axis=2), axis=1)
    rr = tl.rsqrt(r2 / (4 * H) + rms_eps)
    sc0 = tl.load(hc_scale)
    sc1 = tl.load(hc_scale + 1)
    sc2 = tl.load(hc_scale + 2)
    b_pre = tl.load(hc_base + k4)
    b_post = tl.load(hc_base + 4 + k4)
    b_comb = tl.load(hc_base + 8 + (k4 * 4)[:, None] + k4[None, :])
    pre_v = tl.sigmoid((lp * rr[:, None]) * sc0 + b_pre[None, :]) + pre_eps
    post_v = tl.sigmoid((lq * rr[:, None]) * sc1 + b_post[None, :]) * post_mult
    cl = (lc * rr[:, None, None]) * sc2 + b_comb[None, :, :]
    cm = tl.max(cl, axis=2)
    ce = tl.exp(cl - cm[:, :, None])
    cv = ce / tl.sum(ce, axis=2)[:, :, None] + sk_eps
    cv = cv * _rcp(tl.sum(cv, axis=1) + sk_eps)[:, None, :]
    for _ in range(repeat - 1):
        cv = cv * _rcp(tl.sum(cv, axis=2) + sk_eps)[:, :, None]
        cv = cv * _rcp(tl.sum(cv, axis=1) + sk_eps)[:, None, :]
    o_post = out + small + (t64 * 4)[:, None] + k4[None, :]
    tl.store(o_post, (post_v * s0).to(tl.bfloat16), mask=m4)
    o_comb = out + small + 4 * T64 + (t64 * 16)[:, None, None] + (k4 * 4)[None, :, None] + k4[None, None, :]
    tl.store(o_comb, (cv * s1).to(tl.bfloat16), mask=m44)
    o_pre = out + small + 20 * T64 + (t64 * 4)[:, None] + k4[None, :]
    tl.store(o_pre, (pre_v * s2).to(tl.bfloat16), mask=m4)


@triton.jit
def _seam_norm_part(q, sxx, nw, out, T, T64, S, n, small, norm_eps, s3, H: tl.constexpr,
                    BTN: tl.constexpr, CN: tl.constexpr, SP: tl.constexpr):
    NC: tl.constexpr = H // CN
    tb = q // NC
    cbk = q % NC
    t = tb * BTN + tl.arange(0, BTN)
    mt = t < T
    t64 = t.to(tl.int64)
    sv = tl.arange(0, SP)
    x2 = tl.sum(tl.load(sxx + sv[:, None] + (t64 * S)[None, :], mask=(sv < S)[:, None] & mt[None, :],
                        other=0.0), axis=0)
    r = tl.rsqrt(x2 / H + norm_eps)
    h = cbk * CN + tl.arange(0, CN)
    m2 = mt[:, None]
    xo = out + n + t64[:, None] * H + h[None, :]
    x = tl.load(xo, mask=m2, other=0.0).to(tl.float32)
    w = tl.load(nw + h).to(tl.float32)
    yb = ((x * r[:, None]) * w[None, :]).to(tl.bfloat16)
    tl.store(xo, yb, mask=m2)
    y3 = tl.reshape(yb.to(tl.float32), (BTN, CN // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(y3), axis=2), 1e-10)
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    sb = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    sb = tl.minimum(tl.maximum(sb, 0), 254)
    rescale = ((254 - sb) << 23).to(tl.float32, bitcast=True)
    qv = (y3 * rescale[:, :, None]).to(tl.float8e4nv).to(tl.float32).to(tl.bfloat16)
    tl.store(xo + T64 * H, tl.reshape(qv, (BTN, CN)), mask=m2)
    g = cbk * (CN // 32) + tl.arange(0, CN // 32)
    so = out + small + 24 * T64 + t64[:, None] * (H // 32) + g[None, :]
    tl.store(so, (sb.to(tl.float32) * s3).to(tl.bfloat16), mask=m2)


@triton.jit
def _seam_out_kernel(part, sxx, hc_scale, hc_base, nw, out, T, S, G, rms_eps, pre_eps, sk_eps, post_mult,
                     norm_eps, repeat, s0, s1, s2, s3, H: tl.constexpr, BTG: tl.constexpr, BTN: tl.constexpr,
                     CN: tl.constexpr, SB: tl.constexpr, SP: tl.constexpr):
    # Programs [0, G): gates + Sinkhorn of BTG tokens from the fixed-order sum of the slice partials -> bf16
    # [post*s0 | comb*s1 | next_pre*s2]. Programs [G, ...): RMSNorm of the bf16 layer input in the norm slot (in
    # place), group-32 MXFP8 -> q as bf16 and e8m0 bytes * s3 as bf16.
    pid = tl.program_id(0)
    T64 = T.to(tl.int64)
    n = T64 * (4 * H)
    small = n + 2 * T64 * H
    if pid < G:
        _seam_gate_part(pid, part, hc_scale, hc_base, out, T, T64, S, small, rms_eps, pre_eps, sk_eps,
                        post_mult, repeat, s0, s1, s2, H, BTG, SB)
    else:
        _seam_norm_part(pid - G, sxx, nw, out, T, T64, S, n, small, norm_eps, s3, H, BTN, CN, SP)
'''


def _load_seam_kernels():
    import hashlib, importlib.util, os, tempfile
    d = os.path.join(tempfile.gettempdir(), "mhc_ws_seam_kernels")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "seam_%s.py" % hashlib.sha1(_SEAM_SRC.encode()).hexdigest()[:16])
    if not os.path.exists(path):
        tmp = path + ".%d.tmp" % os.getpid()
        with open(tmp, "w") as f:
            f.write(_SEAM_SRC)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location("mhc_ws_seam_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._seam_mix_kernel, mod._seam_out_kernel


_seam_mix_kernel, _seam_out_kernel = _load_seam_kernels()

# Triton seam (two launches, no counters) serves T up to this bound; above it the HIP stream kernels win.
_T_SEAM = 2048
# Mix: 64-column slices, 16-token blocks, 2 waves per program (230 VGPRs, no scratch, 2 waves per SIMD).
_SEAM_HS, _SEAM_BT, _SEAM_WARPS_A = 64, 16, 2
_SEAM_BTG, _SEAM_BTN, _SEAM_CN, _SEAM_WARPS_B = 8, 4, 1024, 4
# Mix programs resident per CU (one resident round of G*S programs).
_SEAM_PROGS_PER_CU = 4


@cache
def _cu_count(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


@cache
def _seam_tpb(T, S, idx):
    # Token groups: as many as fit one resident round of G*S programs (T=1280, H=5120: 12 groups of 112 tokens,
    # 960 programs).
    g = max(1, min(triton.cdiv(T, _SEAM_BT), (_cu_count(idx) * _SEAM_PROGS_PER_CU) // S))
    return triton.cdiv(triton.cdiv(T, g), _SEAM_BT) * _SEAM_BT


def _seam_ok(T, hc, H, residual, pre_mix, sublayer_out, post_layer_mix, comb_res_mix, sinkhorn_repeat):
    return (
        OUT_DTYPE == "mxfp8" and hc == 4 and sinkhorn_repeat == 20 and 0 < T <= _T_SEAM
        and H % _SEAM_HS == 0 and H % _SEAM_CN == 0 and get_gfx_runtime() == "gfx950"
        and residual.dtype == torch.bfloat16 and sublayer_out is not None and sublayer_out.dtype == torch.bfloat16
        and all(x is not None and x.dtype == torch.float32 for x in (pre_mix, post_layer_mix, comb_res_mix))
        and all(x.is_contiguous() and x.shape[0] == T
                for x in (residual, pre_mix, sublayer_out, post_layer_mix, comb_res_mix))
    )


def _seam_launch(packed, residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix,
                 comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps):
    # Writes every packed segment for every t < T: residual_out and the norm-slot x (launch A); post, comb,
    # next_pre, normalised x, q and e8m0 (launch B). Layout [residual | norm | q | post | comb | next_pre | e8m0].
    T, hc, H = residual.shape
    n = T * hc * H
    NS = T * (H // 32)
    dev = residual.device
    HS, BT = _SEAM_HS, _SEAM_BT
    S = H // HS
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    TPB = _seam_tpb(T, S, idx)
    w64 = _tail_fn_hilo(fn)
    part = torch.empty((T, S, 32), dtype=torch.float32, device=dev)
    sxx = torch.empty((T, S), dtype=torch.float32, device=dev)
    _seam_mix_kernel[(triton.cdiv(T, TPB) * S,)](
        residual, sublayer_out, pre_mix, post_layer_mix.reshape(T, 4), comb_res_mix, w64, packed, part, sxx, T, TPB,
        H=H, HS=HS, S=S, BT=BT, num_warps=_SEAM_WARPS_A)
    BTG, BTN, CN = _SEAM_BTG, _SEAM_BTN, _SEAM_CN
    G = triton.cdiv(T, BTG)
    _seam_out_kernel[(G + triton.cdiv(T, BTN) * (H // CN),)](
        part, sxx, hc_scale, hc_base, norm_weight, packed, T, S, G, rms_eps, hc_eps, hc_eps, hc_post_mult_value,
        norm_eps, sinkhorn_repeat,
        float((n / (4 * T)) ** 0.5), float((n / (16 * T)) ** 0.5), float((n / (4 * T)) ** 0.5),
        float((n / NS) ** 0.5), H=H, BTG=BTG, BTN=BTN, CN=CN, SB=16, SP=triton.next_power_of_2(S),
        num_warps=_SEAM_WARPS_B)

_TAIL_HILO = {}


def _tail_fn_hilo(fn):
    # fn (24, 4H) fp32 -> (4H, 64) bf16: columns 0..23 hold bf16(fn)^T, 32..55 the bf16 residual, projection rows
    # reordered to [comb (16) | pre (4) | post (4)] so the gate programs split the partial row in halves. Built on
    # the eager first call per weight (production packs at weight load, like _packed).
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _TAIL_HILO:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up the Mega-MHC hybrid path before graph capture")
        hi = fn.to(torch.bfloat16)
        lo = (fn - hi.float()).to(torch.bfloat16)
        order = list(range(8, 24)) + list(range(0, 8))
        w = torch.zeros((fn.shape[1], 64), dtype=torch.bfloat16, device=fn.device)
        w[:, :24] = hi[order].t()
        w[:, 32:56] = lo[order].t()
        _TAIL_HILO[key] = w.contiguous()
    return _TAIL_HILO[key]


def _whole_round_split(t, h, arch, sinkhorn_repeat):
    """Token count of a whole-round HIP head launch, or None.

    When T leaves a sparse last round of 256 CUs (16 tokens per workgroup), the
    `large` kernel runs the whole rounds and the few left-over tokens go elsewhere.
    """
    if arch != "gfx950" or h not in _STREAM_HIDDEN_SIZES or sinkhorn_repeat != 20:
        return None
    if t <= 4096 or t == 4160:
        return None
    blocks = (t + 15) // 16
    if not 0 < blocks % 256 < 240:
        return None
    head = (blocks // 256) * 256 * 16
    if not 0 < t - head <= 2048:
        return None
    return head


# Hybrid path bound: remainders of at most this many tokens go to Triton (the HIP `small` launch on them is pure
# latency); larger remainders keep the HIP `_cuts` split.
_HYB_MAX_TAIL = 32
# Remainder mix: 16-token blocks of 16 columns, one wave per program (a full 16-row MFMA tile, and enough programs
# to cover the device at a few tokens). One gate program per remainder token.
_HYB_HS, _HYB_BT, _HYB_WARPS_A = 16, 16, 1
_HYB_BTG = 1


def _hybrid(packed, r0, residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix,
            comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps):
    T, hc, H = residual.shape
    n = T * hc * H
    TH = T * H
    small = n + 2 * TH
    Tt = T - r0
    dev = residual.device
    HS, BT = _HYB_HS, _HYB_BT
    S = H // HS
    post_layer_mix = post_layer_mix.reshape(T, 4)
    part = torch.empty((Tt, S, 32), dtype=torch.float32, device=dev)
    sxx = torch.empty((Tt, S), dtype=torch.float32, device=dev)
    # The remainder mix reads nothing the head writes; it goes first so the epilogue's remainder roles find it done.
    _tail_mix_kernel[(triton.cdiv(Tt, BT) * S,)](
        residual[r0:], sublayer_out[r0:], pre_mix[r0:], post_layer_mix[r0:], comb_res_mix[r0:],
        _tail_fn_hilo(fn), packed[r0 * hc * H:], packed[n + r0 * H:], part, sxx, Tt,
        H=H, HS=HS, S=S, BT=BT, num_warps=_HYB_WARPS_A)
    post_mix, comb_mix, next_pre, (_, q, s) = _split_seam(
        residual[:r0], _packed(fn), hc_scale, hc_base, pre_mix[:r0], sublayer_out[:r0], post_layer_mix[:r0],
        comb_res_mix[:r0], norm_weight, packed[:n].view(T, hc, H)[:r0], packed[n:n + TH].view(T, H)[:r0],
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps, ())
    NQ, NS, T4 = r0 * H, r0 * (H // 32), 4 * r0
    BQ, BS, BTE = 8192, 8192, 2048
    PQ, PS = triton.cdiv(NQ, BQ), triton.cdiv(NS, BS)
    BTG, BTN, CN = _HYB_BTG, 4, 1024
    G, GN = triton.cdiv(Tt, BTG), triton.cdiv(Tt, BTN) * (H // CN)
    # Scales of _pack from the full-T segment sizes (the same constants as the single-launch path).
    s0 = float((n / (4 * T)) ** 0.5)
    s1 = float((n / (16 * T)) ** 0.5)
    s3 = float((n / (T * (H // 32))) ** 0.5)
    sc0 = small + 24 * T
    # The gate role sums every slice's partial in one masked pass (no serial loop over slice blocks).
    SP = triton.next_power_of_2(S)
    _hyb_epilogue_kernel[(G + GN + PQ + PS + triton.cdiv(6 * T4, BTE),)](
        part, sxx, hc_scale, hc_base, norm_weight,
        packed[small + 4 * r0:], packed[small + 4 * T + 16 * r0:], packed[small + 20 * T + 4 * r0:],
        packed[n + r0 * H:], packed[n + TH + r0 * H:], packed[sc0 + NS:],
        q, packed[n + TH:], s.view(torch.uint8), packed[sc0:], post_mix, comb_mix, next_pre,
        packed[small:], packed[small + 4 * T:], packed[small + 20 * T:],
        Tt, S, G, GN, NQ, NS, T4, PQ, PS, rms_eps, hc_eps, hc_eps, hc_post_mult_value, norm_eps, sinkhorn_repeat,
        s0, s1, s0, s3, H=H, BTG=BTG, BTN=BTN, CN=CN, SB=SP, SP=SP, BQ=BQ, BS=BS, BT=BTE,
        num_warps=8)

def _packed(fn):
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _PACKED:  # production packs once at weight load (mega_mhc_pack_fn)
        _PACKED[key] = mega_mhc_shuffle_fn(fn)
    return _PACKED[key]


@cache
def _cuts(T):
    """Token cuts that make each HIP launch whole 256-CU rounds (16 tokens per workgroup).

    A ragged last round of the single-launch `large` kernel idles most CUs; cutting the
    whole rounds off into their own launch leaves only the remainder ragged. Every row is a
    multiple of 16 B at H=5120, so any token cut keeps slice bases aligned. Depends on T
    only, so every call (eager warmup and graph capture) issues the same sequence.
    """
    blocks = (T + 15) // 16
    r = blocks % 256
    if blocks > 256 and r and r < 240 and T != 4160:  # 4160 has its own in-kernel `tail` variant
        return (T - (blocks // 256) * 4096,)  # ragged remainder first, then the whole rounds
    if 1024 < T <= 1280:  # mid2048 split-2 underfills; mid1024 + mid256 fill the CUs
        return (1024,)
    return ()


def _split_seam(residual, fn_packed, hc_scale, hc_base, pre_mix, sublayer_out, post_layer_mix,
                comb_res_mix, norm_weight, residual_out, norm_out, rms_eps, hc_eps,
                hc_post_mult_value, sinkhorn_repeat, norm_eps, cuts):
    T, _, H = residual.shape
    dev = residual.device
    post = torch.empty((T, 4, 1), device=dev, dtype=torch.float32)
    comb = torch.empty((T, 4, 4), device=dev, dtype=torch.float32)
    nxt = torch.empty((T, 4), device=dev, dtype=torch.float32)
    q = torch.empty((T, H), device=dev, dtype=torch.float8_e4m3fn)
    sc = torch.empty((T, H // 32), device=dev, dtype=torch.uint8)
    launch = _native_launcher(H)
    with torch.cuda.device(dev):
        for a, b in zip((0,) + cuts, cuts + (T,)):
            s = _prepare_scratch(dev, b - a, H)
            launch(
                residual_out[a:b], post[a:b], comb[a:b], norm_out[a:b], q[a:b], sc[a:b], nxt[a:b],
                residual[a:b], fn_packed, hc_scale, hc_base, pre_mix[a:b], sublayer_out[a:b],
                post_layer_mix[a:b], comb_res_mix[a:b], norm_weight, s.partials, s.counters,
                rms_eps, hc_eps, hc_eps, hc_post_mult_value, norm_eps, sinkhorn_repeat,
                s.split_k, True, False, _STREAM_VARIANTS.index(s.variant), True, False, True)
    return post, comb, nxt, (norm_out, q, sc)


def run(residual, weights, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
        rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps, **_):
    fn, hc_scale, hc_base, norm_weight = _weights(weights)
    T, hc, H = residual.shape
    bf16_out = OUT_DTYPE == "bf16"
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
    if _seam_ok(T, hc, H, residual, pre_mix, sublayer_out, post_layer_mix, comb_res_mix, sinkhorn_repeat):
        # Two Triton launches on the current stream: no HIP scratch, no side stream.
        _seam_launch(packed, residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix,
                     comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps)
        return packed
    # Mega-MHC scratch is per stream and cannot be allocated while capturing (vLLM warms it on its capture stream,
    # mega_mhc_prepare_stream). The harness captures on a fresh stream, so the call is pinned to one side stream that
    # the first eager call warms, with fork/join events — what vLLM's MHCOverlapStream does inside its graphs.
    global _SIDE
    if _SIDE is None:
        _SIDE = torch.cuda.Stream()
    main = torch.cuda.current_stream()
    _SIDE.wait_stream(main)
    seam_ok = (
        OUT_DTYPE == "mxfp8" and hc == 4 and sinkhorn_repeat == 20
        and get_gfx_runtime() == "gfx950"
        and residual.dtype == torch.bfloat16
        and all(x is not None and x.is_contiguous() and x.shape[0] == T
                for x in (residual, pre_mix, sublayer_out, post_layer_mix, comb_res_mix))
    )
    hyb = None
    if (seam_ok and H % 1024 == 0 and sublayer_out.dtype == torch.bfloat16
            and pre_mix.dtype == post_layer_mix.dtype == comb_res_mix.dtype == torch.float32):
        hyb = _whole_round_split(T, H, "gfx950", sinkhorn_repeat)
        if hyb is not None and not 0 < T - hyb <= _HYB_MAX_TAIL:
            hyb = None
    if hyb is not None:
        with torch.cuda.stream(_SIDE):
            _hybrid(packed, hyb, residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out,
                    post_layer_mix, comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps)
        main.wait_stream(_SIDE)
        return packed
    cuts = _cuts(T)
    split = cuts and H == 5120 and seam_ok
    with torch.cuda.stream(_SIDE):
        if split:
            post_mix, comb_mix, next_pre, layer_input = _split_seam(
                residual, _packed(fn), hc_scale, hc_base, pre_mix, sublayer_out, post_layer_mix,
                comb_res_mix, norm_weight, residual_out, norm_out, rms_eps, hc_eps,
                hc_post_mult_value, sinkhorn_repeat, norm_eps, cuts)
        else:
            _, post_mix, comb_mix, layer_input, next_pre = mega_mhc(
                residual, _packed(fn), hc_scale, hc_base, rms_eps, hc_eps, hc_eps, hc_post_mult_value,
                sinkhorn_repeat, pre_mix, norm_weight=norm_weight, norm_eps=norm_eps, w_preshuffle_bf16=True,
                out_dtype=OUT_DTYPE, scale_row_major=OUT_DTYPE == "mxfp8", sublayer_out=sublayer_out,
                post_layer_mix=post_layer_mix, comb_res_mix=comb_res_mix, residual_out=residual_out,
                norm_out=norm_out)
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
