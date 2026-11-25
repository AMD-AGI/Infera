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


def _prepare_scratch(device, tokens, hidden, split_k=None, *, reuse_scratch=True, fused=False):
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
        # The fused fork (flat XCD layout) runs mid256 at _MID256_FUSED_SPLIT while blocks * split fits the CUs;
        # past that it takes the fused mid384 kernel. Other callers keep the stock selection.
        flat = fused and arch == "gfx950" and hidden == 5120 and variant in _FUSED_VARIANTS
        if flat and variant == "mid256" and _MID256_FUSED_SPLIT != 16:
            if blocks * _MID256_FUSED_SPLIT <= cu:
                selected_split = _MID256_FUSED_SPLIT
            else:
                variant, selected_split = "mid384", 10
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
            if arch == "gfx1250" or flat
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

# ----- single-dispatch MXFP8 seam: a patched build of the HIP Mega-MHC that writes the packed bf16 layout -----
# The stock kernel stores fp8 q and uint8 E8M0 bytes, and a second launch converts them (and scales post/comb/
# next_pre) into the packed bf16 buffer. The patched build stores, from the same registers:
#   * q as bf16(fp8 code) (exact) into packed[n+TH : n+2TH] (passed as quant_out),
#   * the E8M0 byte as bf16_rtne(byte * s3) into packed[n+2TH+24T :] (passed as quant_scale),
#   * bf16_rtne(post * s0 | comb * s1 | next_pre * s2) into the 24T words just before it (the gate lanes, in the
#     distributed kernels), next to the unchanged fp32 stores.
# s0..s3 = sqrt(numel ratio) depend on H only (sqrt(H), sqrt(H/4), sqrt(H), sqrt(128)), rounded to fp32 exactly as
# the Triton pack received them; one fp32 multiply, one RTNE cast, so the bytes match the two-launch path.
_FUSED_VARIANTS = frozenset(("mid256", "mid384"))


def _f32_literal(x):
    import struct
    return struct.unpack("f", struct.pack("f", x))[0].hex() + "f"


def _replace_once(src, old, new, start=0):
    # The anchor must occur exactly once in src[start:], whatever start is.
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
         "    // Finisher role split (fused mid variants): after the reduction barrier the 4 gate waves run only\n"
         "    // the gates and Sinkhorn, and the 4 other waves normalize all of the workgroup's columns.\n"
         "    constexpr bool MHC_ROLES = (VARIANT == 6 || VARIANT == 7) && split_k > 1 && THREADS == 512 &&\n"
         "                               STREAMS == 1 && C::decode_rows == 0 && GROUPS == 2 &&\n"
         "                               (hidden / (split_k * GROUPS)) % 32 == 0;\n"
         "    float mhc_hs0 = 0.0f, mhc_hs1 = 0.0f, mhc_hs2 = 0.0f, mhc_hb0 = 0.0f, mhc_hb1 = 0.0f, mhc_hb2 = 0.0f;\n"
         "    auto mhc_load_hc = [&]() {\n"
         "        mhc_hs0 = hc_scale[0], mhc_hs1 = hc_scale[1], mhc_hs2 = hc_scale[2];\n"
         "        mhc_hb0 = hc_base[mhc_gl], mhc_hb1 = hc_base[4 + mhc_gl], mhc_hb2 = hc_base[8 + mhc_gl];\n"
         "    };\n"
         "    if constexpr(!MHC_ROLES)\n"
         "        mhc_load_hc();\n"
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
        # Early release: every split published its partials before arriving, so a waiter can compute its own rstd
        # from them (same loads, same summation order and the same rsqrt expression as the finisher, so the same
        # bits). The finisher bumps the generation as soon as it is the last arrival, before its reduction, and
        # no longer stores rstd, waits vmcnt(0) or takes the extra barrier on its way to the gates.
        ("    // Kernel ordering prevents the next generation",
         "    constexpr int MHC_RG = C::decode_rows == 4 ? 8 : C::decode_rows == 8 ? 4 : 2 * C::groups;\n"
         "    static_assert(MHC_RG == 2 || MHC_RG == 4 || MHC_RG == 8);\n"
         "    auto mhc_rstd = [&](float x) { return rsqrtf(x * (1.0f / hidden) + norm_eps); };\n"
         "    auto mhc_row_rstd = [&](int r) {\n"
         "        auto g_rp = opus::make_gmem<float>(\n"
         "            partials, static_cast<size_t>(split_k) * tokens * SLOTS * sizeof(float));\n"
         "        float p[split_k];\n"
         "#pragma unroll\n"
         "        for(int s = 0; s < split_k; ++s)\n"
         "            p[s] = load_vector_nbytes<float, 1, 4, 1>(\n"
         "                g_rp, r < tile_rows ? (s * tokens + tile_token + r) * SLOTS + 25 : (1 << 29))[0];\n"
         "        float grp[MHC_RG];\n"
         "#pragma unroll\n"
         "        for(int g = 0; g < MHC_RG; ++g)\n"
         "        {\n"
         "            grp[g] = 0.0f;\n"
         "#pragma unroll\n"
         "            for(int s = g; s < split_k; s += MHC_RG)\n"
         "                grp[g] += p[s];\n"
         "        }\n"
         "        float x;\n"
         "        if constexpr(MHC_RG == 8)\n"
         "        {\n"
         "            x = 0.0f;\n"
         "#pragma unroll\n"
         "            for(int g = 0; g < 8; ++g)\n"
         "                x += grp[g];\n"
         "        }\n"
         "        else if constexpr(MHC_RG == 4)\n"
         "            x = (grp[0] + grp[1]) + (grp[2] + grp[3]);\n"
         "        else\n"
         "            x = grp[0] + grp[1];\n"
         "        return mhc_rstd(x);\n"
         "    };\n"
         # Vector v of the non-gate rank k: group v / VPG, element (v % VPG) * 8 of that group's BM x HP block.
         # A lane quad holds 4 consecutive vectors (32 elements of one row), as the MXFP8 quad amax needs.
         "    constexpr int MHC_NG     = GROUPS;\n"
         "    constexpr int MHC_HP     = hidden / (split_k * MHC_NG);\n"
         "    constexpr int MHC_VPG    = BM * MHC_HP / 8;\n"
         "    constexpr int MHC_FITERS = MHC_ROLES ? (MHC_NG * MHC_VPG + 255) / 256 : 1;\n"
         "    const int mhc_k          = (tid + 256 - MHC_G0) % 512;\n"
         "    bf16x8 mhc_wf[MHC_FITERS];\n"
         # Role-split finisher: the gate waves gather the split partials of their own rows, so the
         # reduction needs one workgroup barrier instead of two.
         "    static_assert(!MHC_ROLES || (MHC_RG == 4 && BM == 16 && SLOTS == 32));\n"
         "    unsigned mhc_snap = 0;\n"
         "    auto mhc_load_all_weights = [&]() {\n"
         "        if constexpr(MHC_ROLES)\n"
         "        {\n"
         "#pragma unroll\n"
         "            for(int m = 0; m < MHC_FITERS; ++m)\n"
         "            {\n"
         "                const int v = mhc_k + 256 * m;\n"
         "                if(v >= MHC_NG * MHC_VPG)\n"
         "                    continue;\n"
         "                const int g = v / MHC_VPG, col = ((v % MHC_VPG) * 8) % MHC_HP;\n"
         "                mhc_wf[m] = load_vector_nbytes<bf16, 8, 16>(g_weight, (split * MHC_NG + g) * MHC_HP + col);\n"
         "            }\n"
         "        }\n"
         "    };\n"
         "    auto normalize_all_columns = [&]() {\n"
         "        if constexpr(MHC_ROLES)\n"
         "        {\n"
         "            constexpr int norm_store_policy = C::split == 2 ? GROUP_NT : RT;\n"
         "#pragma unroll\n"
         "            for(int m = 0; m < MHC_FITERS; ++m)\n"
         "            {\n"
         "                const int v = mhc_k + 256 * m;\n"
         "                if(v >= MHC_NG * MHC_VPG)\n"
         "                    continue;\n"
         "                const int g = v / MHC_VPG, i = (v % MHC_VPG) * 8;\n"
         "                if(i >= active_rows * hidden_part)\n"
         "                    continue;\n"
         "                const int r = i / MHC_HP, col = i % MHC_HP;\n"
         "                const int bg = (split * MHC_NG + g) * MHC_HP;\n"
         "                bf16x8 x = *reinterpret_cast<const bf16x8*>(&staged_x[g][r][col]);\n"
         "                bf16x8 w = mhc_wf[m];\n"
         "                bf16x8 out;\n"
         "#pragma unroll\n"
         "                for(int e = 0; e < 8; ++e)\n"
         "                    out[e] = opus::fp32_to_bf16(static_cast<float>(x[e]) * total[r][25] *\n"
         "                                                static_cast<float>(w[e]));\n"
         "                store_vector_nbytes<bf16, bf16, 8, 16, norm_store_policy>(\n"
         "                    g_norm, out, r * hidden + bg + col);\n"
         "                quant.store(out, r * hidden + bg + col);\n"
         "            }\n"
         "        }\n"
         "    };\n"
         "    // Kernel ordering prevents the next generation"),
        # A waiter only needs every split's partials, which are published once the arrival bits reach split_k:
        # it leaves the spin then, without waiting for the finisher's generation bump.
        ("                    if((value >> 8) != (last >> 8))\n                        break;\n",
         "                    if((value >> 8) != (last >> 8) || (value & 255u) == static_cast<unsigned>(split_k))\n"
         "                        break;\n"),
        ("                ready = (value >> 8) != (last >> 8);\n",
         "                ready = (value >> 8) != (last >> 8) || (value & 255u) == static_cast<unsigned>(split_k);\n"),
        ("                total[tid][25] =\n"
         "                    load_vector_nbytes<float, 1, 4, 3>(g_ready, token_block * BM * SLOTS + tid)[0];",
         "                (void)g_ready;\n"
         "                total[tid][25] = mhc_row_rstd(tid);"),
        ("        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n"
         "        auto g_part = opus::make_gmem<float>(",
         "        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n"
         "        if(tid == 0)\n"
         "        {\n"
         "            const unsigned next_gen = ((last >> 8) + 1u) & 0xFFFFFFu;\n"
         "            auto* slot = reinterpret_cast<unsigned long long*>(counters + token_block * 32 + 2);\n"
         "            mhc_snap   = static_cast<unsigned>(__hip_atomic_exchange(\n"
         "                slot, static_cast<unsigned long long>(next_gen) << 32, __ATOMIC_RELAXED,\n"
         "                __HIP_MEMORY_SCOPE_AGENT));\n"
         "            __hip_atomic_fetch_add(counters + token_block * 32,\n"
         "                                   256u - static_cast<unsigned>(split_k),\n"
         "                                   __ATOMIC_RELAXED,\n"
         "                                   __HIP_MEMORY_SCOPE_AGENT);\n"
         "        }\n"
         "        if constexpr(MHC_ROLES)\n"
         "        {\n"
         "            const unsigned mhc_gw = static_cast<unsigned>(wid - MHC_G0 / 64);\n"
         "            if(mhc_gw < 4u)\n"
         "            {\n"
         # A gate wave owns rows 4*gw .. 4*gw+3, 16 lanes per row. Lane (q = j & 7, h = j >> 3) loads slots
         # 4q..4q+3 of the splits s = h, h+2, ...: ga sums s = h mod 4 and gb s = h+2 mod 4, each from +0 in
         # ascending s, exactly the finisher's per-group sums (a masked split read +0 there, an exact add).
         # row_ror:8 swaps the h = 0 / h = 1 halves, so the h = 0 lane forms (g0 + g1) + (g2 + g3) as before.
         # Chunk 7 (slots 28..31) is never read.
         "                mhc_load_hc();\n"
         "                auto g_gp = opus::make_gmem<float>(\n"
         "                    partials, static_cast<size_t>(split_k) * tokens * SLOTS * sizeof(float));\n"
         "                const int g_row = 4 * static_cast<int>(mhc_gw) + lane / 16;\n"
         "                const int g_q = lane & 7, g_h = (lane >> 3) & 1;\n"
         "                const bool g_ok = g_q < 7 && g_row < tile_rows;\n"
         "                constexpr int MHC_NP = (split_k + 1) / 2;\n"
         "                f32x4 gp[MHC_NP];\n"
         "#pragma unroll\n"
         "                for(int u = 0; u < MHC_NP; ++u)\n"
         "                {\n"
         "                    const int s = g_h + 2 * u;\n"
         "                    gp[u] = load_vector_nbytes<float, 4, 16, 1>(\n"
         "                        g_gp, s < split_k && g_ok ? (s * tokens + tile_token + g_row) * SLOTS + 4 * g_q\n"
         "                                                  : (1 << 29));\n"
         "                }\n"
         "                __builtin_amdgcn_sched_barrier(0);\n"
         "                f32x4 ga = {}, gb = {};\n"
         "#pragma unroll\n"
         "                for(int u = 0; u < MHC_NP; ++u)\n"
         "                {\n"
         "                    if(u % 2 == 0)\n"
         "                        ga += gp[u];\n"
         "                    else\n"
         "                        gb += gp[u];\n"
         "                }\n"
         "                f32x4 oa, ob;\n"
         "#pragma unroll\n"
         "                for(int e = 0; e < 4; ++e)\n"
         "                {\n"
         "                    oa[e] = __int_as_float(\n"
         "                        __builtin_amdgcn_update_dpp(0, __float_as_int(ga[e]), 0x128, 15, 15, true));\n"
         "                    ob[e] = __int_as_float(\n"
         "                        __builtin_amdgcn_update_dpp(0, __float_as_int(gb[e]), 0x128, 15, 15, true));\n"
         "                }\n"
         "                f32x4 combined = (ga + oa) + (gb + ob);\n"
         "                if(g_q == 6 && g_row < tile_rows)\n"
         "                {\n"
         "                    combined[0] = rsqrtf(combined[0] * (1.0f / (4 * hidden)) + rms_eps);\n"
         "                    combined[1] = mhc_rstd(combined[1]);\n"
         "                }\n"
         "                if(g_h == 0 && g_q < 7)\n"
         "                    *reinterpret_cast<f32x4*>(&total[g_row][4 * g_q]) = combined;\n"
         "            }\n"
         "            else\n"
         "                mhc_load_all_weights();\n"
         "            if(tid == 0)\n"
         "                handed_mask = mhc_snap;\n"
         "        }\n"
         "        else\n"
         "        {\n"
         "        auto g_part = opus::make_gmem<float>("),
        ("            *reinterpret_cast<f32x4*>(&total[i / SLOTS][i % SLOTS]) = combined;\n        }\n",
         "            *reinterpret_cast<f32x4*>(&total[i / SLOTS][i % SLOTS]) = combined;\n        }\n        }\n"),
        ("        __syncthreads();\n        if(group == 0)\n",
         "        if(tid == 0)\n"
         "            handed_mask = mhc_snap;\n"
         "        __syncthreads();\n        if(group == 0)\n"),
        ("                combined[1] = rsqrtf(combined[1] * (1.0f / hidden) + norm_eps);\n"
         "                partials[token_block * BM * SLOTS + i / SLOTS] = combined[1];\n",
         "                combined[1] = mhc_rstd(combined[1]);\n"),
        ("    asm volatile(\"s_waitcnt vmcnt(0)\" ::: \"memory\");\n    __syncthreads();\n    if(tid == 0)\n    {\n"
         "        __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");\n        const unsigned next_gen",
         "    if(split_k == 1)\n    {\n"
         "    asm volatile(\"s_waitcnt vmcnt(0)\" ::: \"memory\");\n    __syncthreads();\n    if(tid == 0)\n    {\n"
         "        __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");\n        const unsigned next_gen"),
        ("    __syncthreads();\n\n    if(tid < active_rows * 16)\n    {\n"
         "        // One 16-lane subgroup per token; a larger M tile uses two gate batches.\n"
         "        const int gate_row   = tid / 16;\n",
         "    }\n    __syncthreads();\n\n"
         "    if constexpr(MHC_ROLES)\n"
         "    {\n"
         "        if(static_cast<unsigned>(wid - MHC_G0 / 64) >= 4u)\n"
         "            normalize_all_columns();\n"
         "    }\n"
         "    else\n"
         "        normalize_own_columns();\n"
         "    if(static_cast<unsigned>(tid - MHC_G0) < static_cast<unsigned>(active_rows * 16))\n    {\n"
         "        // The serial Sinkhorn chain gets issue priority over the normalizing wave on its SIMD.\n"
         "        if constexpr(MHC_ROLES)\n"
         "            __builtin_amdgcn_s_setprio(3);\n"
         "        // One 16-lane subgroup per token; a larger M tile uses two gate batches.\n"
         "        const int gate_row   = (tid - MHC_G0) / 16;\n"),
        ("\n    normalize_own_columns();\n    if(handed_mask != 0)",
         "\n    if constexpr(MHC_ROLES)\n        __builtin_amdgcn_s_setprio(0);\n    if(handed_mask != 0)"),
        ("total[gate_row][gate_lane] * inv * hc_scale[0] + hc_base[gate_lane];",
         "total[gate_row][gate_lane] * inv * mhc_hs0 + mhc_hb0;"),
        ("total[gate_row][4 + gate_lane] * inv * hc_scale[1] + hc_base[4 + gate_lane];",
         "total[gate_row][4 + gate_lane] * inv * mhc_hs1 + mhc_hb1;"),
        ("total[gate_row][8 + gate_lane] * inv * hc_scale[2] + hc_base[8 + gate_lane];",
         "total[gate_row][8 + gate_lane] * inv * mhc_hs2 + mhc_hb2;"),
        ("        float mx  = fmaxf(c, gate_xor<1>(c));\n"
         "        mx        = fmaxf(mx, gate_xor<2>(mx));\n"
         "        c         = __expf(c - mx);\n"
         "        float sum = c + gate_xor<1>(c);\n"
         "        sum += gate_xor<2>(sum);\n"
         "        c   = c * __builtin_amdgcn_rcpf(sum) + sinkhorn_eps;\n"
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
         "            sum += gate_xor<8>(sum);\n",
         "        float mx  = fmaxf(c, mhc_xor_bc<1>(c));\n"
         "        mx        = fmaxf(mx, mhc_xor_bc<2>(mx));\n"
         "        c         = __expf(c - mx);\n"
         "        float sum = c + mhc_xor_bc<1>(c);\n"
         "        sum += mhc_xor_bc<2>(sum);\n"
         "        c   = c * __builtin_amdgcn_rcpf(sum) + sinkhorn_eps;\n"
         "        sum = c + mhc_xor_bc<4>(c);\n"
         "        sum += mhc_xor_bc<8>(sum);\n"
         "        c *= __builtin_amdgcn_rcpf(sum + sinkhorn_eps);\n"
         "#pragma unroll\n"
         "        for(int it = 1; it < sinkhorn_repeat; ++it)\n"
         "        {\n"
         "            sum = c + mhc_xor_bc<1>(c);\n"
         "            sum += mhc_xor_bc<2>(sum);\n"
         "            c *= __builtin_amdgcn_rcpf(sum + sinkhorn_eps);\n"
         "            sum = c + mhc_xor_bc<4>(c);\n"
         "            sum += mhc_xor_bc<8>(sum);\n"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    return src


def _main_loop_order(src, start):
    # distributed_tiles main loop, fused mid variants with more than one K step (mid384): the next step's fn
    # operands are loaded during this step's post-mix, after the old_r barrier, instead of at the next step's top,
    # so their issue and latency overlap the post-mix VALU work. Same addresses, same MFMA operands in the same
    # order: outputs are bitwise unchanged. Single-step variants (mid256) compile as before.
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new):
        at = s.find(old, start)
        if at < 0 or at >= end or 0 <= s.find(old, at + 1) < end:
            raise RuntimeError(f"mega_mhc fork: main loop anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    fn_load = (
        "        bf16x8 fn[STREAMS][NC][3];\n"
        "#pragma unroll\n"
        "        for(int st = 0; st < STREAMS; ++st)\n"
        "#pragma unroll\n"
        "            for(int c = 0; c < (LOCAL_STREAMS ? 1 : NC); ++c)\n"
        "#pragma unroll\n"
        "                for(int op = 0; op < 3; ++op)\n"
        "                {\n"
        "                    const int off =\n"
        "                        ((((k / BK + c) * 4 + wave * STREAMS + st) * 3 + op) * 64 + lane) * 8;\n"
        "                    fn[st][c][op] = load_vector_nbytes<bf16, 8, 16>(\n"
        "                        g_fn, LOCAL_STREAMS || k + c * BK < begin + hidden_part ? off : DEAD);\n"
        "                }\n"
        "        __builtin_amdgcn_sched_barrier(0);\n"
    )
    edits = [
        ("    Tile current{};\n"
         "    if constexpr(!LOCAL_STREAMS)\n"
         "        current = load_tile(begin);\n",
         "    Tile current{};\n"
         "    if constexpr(!LOCAL_STREAMS)\n"
         "        current = load_tile(begin);\n"
         "    constexpr int MHC_HPART = hidden / (split_k * GROUPS);\n"
         "    constexpr bool MHC_FNPF = (VARIANT == 6 || VARIANT == 7) && STREAMS == 1 && !LOCAL_STREAMS &&\n"
         "                              HAS_POST && MHC_HPART > NC * BK;\n"
         "    bf16x8 mhc_fn_pf[MHC_FNPF ? NC : 1][3];\n"),
        (fn_load,
         "        bf16x8 fn[STREAMS][NC][3];\n"
         "        if(!MHC_FNPF || ki == 0)\n"
         "        {\n"
         + fn_load.split("\n", 1)[1] +
         "        }\n"
         "        else\n"
         "        {\n"
         "#pragma unroll\n"
         "            for(int c = 0; c < NC; ++c)\n"
         "#pragma unroll\n"
         "                for(int op = 0; op < 3; ++op)\n"
         "                    fn[0][c][op] = mhc_fn_pf[MHC_FNPF ? c : 0][op];\n"
         "        }\n"),
        ("                            &old_r[wg][h][tile_row(c)][lds_col(tile_row(c), tile_col(c))]);\n",
         "                            &old_r[wg][h][tile_row(c)][lds_col(tile_row(c), tile_col(c))]);\n"
         "                if constexpr(MHC_FNPF)\n"
         "                {\n"
         "                    if(ki + NC * BK < MHC_HPART)\n"
         "                    {\n"
         "                        const int kn = k + NC * BK;\n"
         "#pragma unroll\n"
         "                        for(int op = 0; op < 3; ++op)\n"
         "                        {\n"
         "                            const int off = ((((kn / BK + c) * 4 + wave) * 3 + op) * 64 + lane) * 8;\n"
         "                            mhc_fn_pf[c][op] = load_vector_nbytes<bf16, 8, 16>(\n"
         "                                g_fn, ki + NC * BK + c * BK < MHC_HPART ? off : DEAD);\n"
         "                        }\n"
         "                    }\n"
         "                }\n"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    return src


# Second fn chunk issue point of the four-stream mid384 loop: 0 at its MFMA, 1 after the post-mix, 2 at the loop top
# (2 spills). Residual/sublayer tile load cache policy for that layout: 0 (the stock four-stream layout uses 2, nt).
_MHC_LSPF = 1
_MHC_LSAUX = 0


def _local_streams(src, start):
    # mid384 (ID 7, H=5120, post): four residual streams per wave (the stock LOCAL_STREAMS layout of mid2048).
    # With split 10 and 8 single-wave groups each wave owns 64 columns x 16 rows x 4 streams, one K step: the
    # post-mix and collapse stay in registers, old_r and every main-loop workgroup barrier disappear, and only the
    # wave-local new_r transpose for the MFMA B operand remains. The residual tile is issued before the fn loads
    # (VM returns in issue order), and the second fn chunk is issued by MHC_LSPF: 0 at its MFMA (stock), 1 after
    # the post-mix, 2 at the loop top. Projection sums are regrouped (fp32, fixed order, deterministic).
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new):
        at = s.find(old, start)
        if at < 0 or at >= end or 0 <= s.find(old, at + 1) < end:
            raise RuntimeError(f"mega_mhc fork: local stream anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    src = _replace_once(
        src,
        "        : POST && ID == 10 && H <= 5120 ? Options{2, 2, 2, 2, 0, 0, 5, true}\n",
        "        : POST && ID == 10 && H <= 5120 ? Options{2, 2, 2, 2, 0, 0, 5, true}\n"
        "        : POST && ID == 7 && H == 5120  ? Options{10, 2, 2, 2, 0, 0, 4, true}\n")
    src = _replace_once(
        src,
        "    static constexpr int streams_per_wave = POST && ID == 10 && H <= 5120 ? 4 : 1;\n",
        "    static constexpr int streams_per_wave =\n"
        "        POST && ((ID == 10 && H <= 5120) || (ID == 7 && H == 5120)) ? 4 : 1;\n")
    start = src.find("void distributed_tiles(")
    end = src.find("\ntemplate <int H,", start)
    edits = [
        # Gate inputs of the four-stream layout: 16-byte buffer loads (out-of-range rows read 0, as the guarded
        # scalar loads left them), with no branch, so no vmcnt wait lands ahead of the residual tile loads.
        ("    float post[ROW_GROUPS][STREAMS] = {}, comb[ROW_GROUPS][STREAMS][4] = {},\n"
         "          pre[ROW_GROUPS][4] = {};\n"
         "#pragma unroll\n"
         "    for(int c = 0; c < ROW_GROUPS; ++c)\n"
         "    {\n"
         "        const int tok = token + c * 8;\n"
         "        if(tok < tokens)\n",
         "    float post[ROW_GROUPS][STREAMS] = {}, comb[ROW_GROUPS][STREAMS][4] = {},\n"
         "          pre[ROW_GROUPS][4] = {};\n"
         "    constexpr bool MHC_LSG = VARIANT == 7 && STREAMS == 4 && HAS_POST;\n"
         "    if constexpr(MHC_LSG)\n"
         "    {\n"
         "        auto g_pm = opus::make_gmem<float>(const_cast<float*>(post_mix), tokens * 4 * sizeof(float));\n"
         "        auto g_cm = opus::make_gmem<float>(const_cast<float*>(comb_mix), tokens * 16 * sizeof(float));\n"
         "        auto g_qm = opus::make_gmem<float>(const_cast<float*>(pre_mix), tokens * 4 * sizeof(float));\n"
         "#pragma unroll\n"
         "        for(int c = 0; c < ROW_GROUPS; ++c)\n"
         "        {\n"
         "            const int tok = token + c * 8;\n"
         "            const bool ok = tok < tokens;\n"
         "            const auto pv = load_vector_nbytes<float, 4, 16>(g_pm, ok ? tok * 4 : (1 << 29));\n"
         "#pragma unroll\n"
         "            for(int st = 0; st < 4; ++st)\n"
         "                post[c][st] = pv[st];\n"
         "#pragma unroll\n"
         "            for(int h = 0; h < 4; ++h)\n"
         "            {\n"
         "                const auto cv = load_vector_nbytes<float, 4, 16>(g_cm, ok ? tok * 16 + h * 4 : (1 << 29));\n"
         "#pragma unroll\n"
         "                for(int st = 0; st < 4; ++st)\n"
         "                    comb[c][st][h] = cv[st];\n"
         "            }\n"
         "            if constexpr(!IDENTITY_PRE)\n"
         "            {\n"
         "                const auto qv = load_vector_nbytes<float, 4, 16>(g_qm, ok ? tok * 4 : (1 << 29));\n"
         "#pragma unroll\n"
         "                for(int h = 0; h < 4; ++h)\n"
         "                    pre[c][h] = qv[h];\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "#pragma unroll\n"
         "    for(int c = 0; c < ROW_GROUPS; ++c)\n"
         "    {\n"
         "        const int tok = token + c * 8;\n"
         "        if(!MHC_LSG && tok < tokens)\n"),
        ("                               STREAMS == 1 && C::decode_rows == 0 && GROUPS == 2 &&\n",
         "                               (STREAMS == 1 || LOCAL_STREAMS) && C::decode_rows == 0 &&\n"
         "                               C::groups == 2 &&\n"),
        ("    Tile current{};\n"
         "    if constexpr(!LOCAL_STREAMS)\n"
         "        current = load_tile(begin);\n"
         "    constexpr int MHC_HPART = hidden / (split_k * GROUPS);\n",
         "    Tile current{};\n"
         "    constexpr int MHC_HPART = hidden / (split_k * GROUPS);\n"
         "    constexpr bool MHC_LS1  = VARIANT == 7 && LOCAL_STREAMS && HAS_POST && MHC_HPART == NC * BK;\n"
         f"    constexpr int MHC_LSPF  = MHC_LS1 ? {_MHC_LSPF} : 0;\n"
         "    if constexpr(!LOCAL_STREAMS || MHC_LS1)\n"
         "        current = load_tile(begin);\n"),
        ("            for(int c = 0; c < (LOCAL_STREAMS ? 1 : NC); ++c)\n",
         "            for(int c = 0; c < (LOCAL_STREAMS && MHC_LSPF != 2 ? 1 : NC); ++c)\n"),
        ("        if constexpr(LOCAL_STREAMS)\n"
         "            current = load_tile(k);\n",
         "        if constexpr(LOCAL_STREAMS && !MHC_LS1)\n"
         "            current = load_tile(k);\n"),
        ("        if constexpr(LOCAL_STREAMS)\n"
         "            __builtin_amdgcn_wave_barrier();\n"
         "        else if constexpr(ELEMENT_LAYOUT)\n",
         "        if constexpr(MHC_LSPF == 1)\n"
         "        {\n"
         "#pragma unroll\n"
         "            for(int st = 0; st < STREAMS; ++st)\n"
         "#pragma unroll\n"
         "                for(int c = 1; c < NC; ++c)\n"
         "#pragma unroll\n"
         "                    for(int op = 0; op < 3; ++op)\n"
         "                        fn[st][c][op] = load_vector_nbytes<bf16, 8, 16>(\n"
         "                            g_fn, ((((k / BK + c) * 4 + st) * 3 + op) * 64 + lane) * 8);\n"
         "            __builtin_amdgcn_sched_barrier(0);\n"
         "        }\n"
         "        if constexpr(LOCAL_STREAMS)\n"
         "            __builtin_amdgcn_wave_barrier();\n"
         "        else if constexpr(ELEMENT_LAYOUT)\n"),
        ("                if constexpr(LOCAL_STREAMS)\n"
         "                    if(c > 0)\n",
         "                if constexpr(LOCAL_STREAMS && MHC_LSPF == 0)\n"
         "                    if(c > 0)\n"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    aux = "                tile.r[st][c] = load_vector_nbytes<bf16, 8, 16, (STREAMS > 1 ? 2 : 0)>(\n"
    src, grow = sub(src, aux, aux.replace("(STREAMS > 1 ? 2 : 0)", f"(STREAMS > 1 ? (VARIANT == 7 ? {_MHC_LSAUX} : 2) : 0)"))
    end += grow
    aux = "                tile.x[c] = load_vector_nbytes<bf16, 8, 16, (STREAMS > 1 ? 2 : 0)>(\n"
    src, grow = sub(src, aux, aux.replace("(STREAMS > 1 ? 2 : 0)", f"(STREAMS > 1 ? (VARIANT == 7 ? {_MHC_LSAUX} : 2) : 0)"))
    return src


def _xcd_publish(src, start):
    # Fused mid variants (6, 7): splits are laid out flat across the 8 XCDs (workgroup b runs on XCD b % 8), so
    # an XCD's workgroups share one or two fn split slices instead of each XCD fetching all of fn. The split
    # rendezvous then crosses XCDs: partials are stored and read with device-scope (sc1) accesses; the existing
    # vmcnt(0) -> barrier -> agent counter RMW order publishes them. Reduction order is unchanged: bitwise outputs.
    end = src.find("\ntemplate <int H,", start)
    if end < 0:
        raise RuntimeError("mega_mhc fork: end of distributed_tiles not found")

    def sub(s, old, new, lo=start, hi=None):
        hi = end if hi is None else hi
        at = s.find(old, lo)
        if at < 0 or at >= hi or 0 <= s.find(old, at + 1) < hi:
            raise RuntimeError(f"mega_mhc fork: xcd anchor not unique/found: {old[:60]!r}")
        return s[:at] + new + s[at + len(old):], len(new) - len(old)

    edits = [
        ("    const int token_block_arg =\n"
         "        split_k > 1 ? (blockIdx.x / 8 / split_k) * 8 + blockIdx.x % 8 : blockIdx.x;\n"
         "    if(token_block_arg * BM >= tokens)\n"
         "        return;\n",
         "    constexpr bool MHC_FLAT = (VARIANT == 6 || VARIANT == 7) && split_k > 1;\n"
         # Workgroups of an XCD are b % 8 == x; XCD x takes the contiguous (split, block) range
         # [x * per_xcd, (x + 1) * per_xcd). Must match the grid in the launch macro.
         "    const int mhc_nblk      = (tokens + BM - 1) / BM;\n"
         "    const int mhc_pxcd      = (mhc_nblk * split_k + 7) / 8;\n"
         "    const int mhc_L         = (blockIdx.x % 8) * mhc_pxcd + blockIdx.x / 8;\n"
         "    const int token_block_arg =\n"
         "        MHC_FLAT ? mhc_L % mhc_nblk\n"
         "                 : split_k > 1 ? (blockIdx.x / 8 / split_k) * 8 + blockIdx.x % 8 : blockIdx.x;\n"
         "    if(MHC_FLAT ? mhc_L >= mhc_nblk * split_k : token_block_arg * BM >= tokens)\n"
         "        return;\n"),
        ("    const int split               = split_k > 1 ? (blockIdx.x / 8) % split_k : 0;\n",
         "    const int split               = MHC_FLAT ? mhc_L / mhc_nblk : split_k > 1 ? (blockIdx.x / 8) % split_k : 0;\n"),
        ("                partials[(static_cast<int64_t>(split) * tokens + tile_token) * SLOTS + i] = v;\n",
         "            {\n"
         "                float* mhc_pp = &partials[(static_cast<int64_t>(split) * tokens + tile_token) * SLOTS + i];\n"
         "                if constexpr(MHC_FLAT)\n"
         "                    __hip_atomic_store(mhc_pp, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);\n"
         "                else\n"
         "                    *mhc_pp = v;\n"
         "            }\n"),
        ("            p[s] = load_vector_nbytes<float, 1, 4, 1>(\n"
         "                g_rp, r < tile_rows ? (s * tokens + tile_token + r) * SLOTS + 25 : (1 << 29))[0];\n",
         "            p[s] = load_vector_nbytes<float, 1, 4, MHC_FLAT ? 16 : 1>(\n"
         "                g_rp, r < tile_rows ? (s * tokens + tile_token + r) * SLOTS + 25 : (1 << 29))[0];\n"),
        ("                    gp[u] = load_vector_nbytes<float, 4, 16, 1>(\n"
         "                        g_gp, s < split_k && g_ok",
         "                    gp[u] = load_vector_nbytes<float, 4, 16, MHC_FLAT ? 16 : 1>(\n"
         "                        g_gp, s < split_k && g_ok"),
        ("        // Same-XCD publication: writer completion precedes the counter;\n"
         "        // readers bypass L1 for partial/collapse data in the shared L2.\n",
         "        // Writer completion precedes the counter; readers bypass L1 (same-XCD layouts) or,\n"
         "        // for the flat fused layouts, read the device-scope (sc1) partials past the XCD's L2.\n"),
    ]
    for old, new in edits:
        src, grow = sub(src, old, new)
        end += grow
    grid = "                : KERNEL_SPLIT(POST) > 1 ? ((blocks + 7) / 8) * 8 * KERNEL_SPLIT(POST) \\\n"
    src, _ = sub(src, grid,
                 "                : KERNEL_SPLIT(POST) > 1                                     \\\n"
                 "                    ? ((VARIANT == 6 || VARIANT == 7)                        \\\n"
                 "                           ? ((blocks * KERNEL_SPLIT(POST) + 7) / 8) * 8     \\\n"
                 "                           : ((blocks + 7) / 8) * 8 * KERNEL_SPLIT(POST))    \\\n",
                 lo=end, hi=len(src))
    return src


# Split count of the fused mid256 kernel (ID 6). Under the flat XCD mapping the grid limit is blocks * split <= 256
# CUs, not ((blocks + 7) / 8) * split <= 32, so T <= 192 runs 20 splits (one 256-column K step per workgroup);
# 16 keeps the stock row.
_MID256_FUSED_SPLIT = 20


def _mid256_split(src):
    if _MID256_FUSED_SPLIT == 16:
        return src
    assert _MID256_FUSED_SPLIT == 20
    # 5120 % (20 * 2 groups * 4 chunks * 32) == 0: one K step; hidden_part 128 keeps the finisher role split.
    src = _replace_once(src, "{16, 5, 2, 6, 0, 0, 4, false},    //  6 mid256",
                        "{20, 4, 2, 4, 0, 0, 4, false},    //  6 mid256")
    src = _replace_once(
        src,
        'AITER_CHECK(((blocks + 7) / 8) * split_k <= 32, "distributed grid exceeds one WG per CU");',
        "AITER_CHECK((VARIANT == 6 || VARIANT == 7) ? blocks * split_k <= 256\n"
        "                                                   : ((blocks + 7) / 8) * split_k <= 32,\n"
        '                    "distributed grid exceeds one WG per CU");')
    return src


def _fork_source(src, hidden):
    s0 = _f32_literal(float(hidden) ** 0.5)
    s1 = _f32_literal(float(hidden / 4) ** 0.5)
    s3 = _f32_literal(128.0 ** 0.5)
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
        # gate_xor with bound_ctrl: these in-row patterns read a valid lane everywhere, so the value is unchanged,
        # and old = 0 with bound_ctrl lets the DPP combiner fold the move into the consuming add/max.
        "template <int OFF>\n"
        "__device__ __forceinline__ float mhc_xor_bc(float x)\n"
        "{\n"
        "    static_assert(OFF == 1 || OFF == 2 || OFF == 4 || OFF == 8);\n"
        "    constexpr int ctrl = OFF == 1 ? 0xb1 : OFF == 2 ? 0x4e : OFF == 4 ? 0x141 : 0x140;\n"
        "    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), ctrl, 15, 15, true));\n"
        "}\n"
        "__device__ __forceinline__ unsigned mhc_fp8_bf16(unsigned c)\n"
        "{\n"
        "    const unsigned e = (c >> 3) & 15u, m = c & 7u;\n"
        "    const unsigned sub = __float_as_uint(static_cast<float>(m) * 0.001953125f) >> 16;\n"
        "    return ((c & 0x80u) << 8) | (e ? (((e + 120u) << 7) | (m << 4)) : sub);\n"
        "}\n"
        f"constexpr float MHC_S0 = {s0}, MHC_S1 = {s1}, MHC_S3 = {s3};\n"
        "} // namespace aiter\n"
    )
    src = _replace_once(src, "namespace aiter {\n// The normalization layouts", helpers +
                        "namespace aiter {\n// The normalization layouts")
    src = _replace_once(
        src,
        "          elements(count)\n    {\n    }",
        "          elements(count),\n"
        "          qb(reinterpret_cast<unsigned short*>(q) + (MXFP8 ? base : 0)),\n"
        "          eb(reinterpret_cast<unsigned short*>(e) + (MXFP8 ? base / 32 : 0))\n    {\n    }")
    src = _replace_once(src, "    int elements;\n", "    int elements;\n    unsigned short* qb;\n    unsigned short* eb;\n")
    a_tok = "            const auto bytes = __builtin_bit_cast(opus::vector_t<uint8_t, 8>, packed);"
    b_tok = "scales, e, i % 32 == 0 ? i / 32 : elements / 32);"
    a = src.find(a_tok)
    b = src.find(b_tok, a) if a >= 0 else -1
    if a < 0 or b < 0 or src.find(a_tok, a + 1) >= 0 or src.find(b_tok, b + 1) >= 0:
        raise RuntimeError("mega_mhc fork: quant store anchor not unique/found")
    store = (
        "            if(i < elements)\n"
        "            {\n"
        "                opus::vector_t<unsigned, 4> outw;\n"
        "#pragma unroll\n"
        "                for(int d = 0; d < 2; ++d)\n"
        "                {\n"
        "                    const unsigned w = packed[d];\n"
        # gfx950's packed e4m3fn -> bf16 convert (scale 2^0) is exact and branch-free; word_sel picks bytes 0-1 / 2-3.
        # Guarded: on other targets the unscaled converts decode e4m3fnuz, so they take the software decode.
        "#if defined(__gfx950__)\n"
        "                    outw[2 * d]     = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w, 1.0f, false));\n"
        "                    outw[2 * d + 1] = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w, 1.0f, true));\n"
        "#else\n"
        "                    outw[2 * d]     = mhc_fp8_bf16(w & 255u) | (mhc_fp8_bf16((w >> 8) & 255u) << 16);\n"
        "                    outw[2 * d + 1] = mhc_fp8_bf16((w >> 16) & 255u) | (mhc_fp8_bf16(w >> 24) << 16);\n"
        "#endif\n"
        "                }\n"
        "                *reinterpret_cast<opus::vector_t<unsigned, 4>*>(qb + i) = outw;\n"
        "                if(i % 32 == 0)\n"
        "                    eb[i / 32] = mhc_rtne_bf16(static_cast<float>(exponent) * MHC_S3);\n"
        "            }"
    )
    src = src[:a] + store + src[b + len(b_tok):]
    # Post-mix of the fused variants (mid256 = 6, mid384 = 7): packed FP32 (v_pk_mul/v_pk_fma) as VARIANT 3-5 use.
    # Each element keeps x*post then the four FMAs in order, so outputs are bitwise unchanged.
    src = _replace_once(
        src,
        "                    if constexpr(STREAMS == 2 || (LOCAL_STREAMS && IDENTITY_PRE) ||\n"
        "                                 (VARIANT >= 3 && VARIANT <= 5))\n",
        "                    if constexpr(STREAMS == 2 || (LOCAL_STREAMS && IDENTITY_PRE) ||\n"
        "                                 (VARIANT >= 3 && VARIANT <= 7))\n")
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
        "            next_pre[gate_token * 4 + gate_lane] = np_v;\n"
        "            post_out[gate_token * 4 + gate_lane] = po_v;\n"
        "            if constexpr(MXFP8)\n"
        "            {\n"
        "                unsigned short* tail = reinterpret_cast<unsigned short*>(quant_scale) - 24LL * tokens;\n"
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
        "            comb_out[gate_token * 16 + gate_lane] = c;\n"
        "            if constexpr(MXFP8)\n"
        "                (reinterpret_cast<unsigned short*>(quant_scale) - 20LL * tokens)[gate_token * 16 + gate_lane] =\n"
        "                    mhc_rtne_bf16(c * MHC_S1);\n"
        "        }\n",
        start)
    src = _finisher_order(src, start)
    src = _main_loop_order(src, start)
    src = _local_streams(src, start)
    start = src.find("void distributed_tiles(")
    src = _xcd_publish(src, start)
    src = _mid256_split(src)
    src = _replace_once(src, 'check_tensor(quant_out, residual, AITER_DTYPE_fp8, t * h, "quant_out");',
                        'check_tensor(quant_out, residual, AITER_DTYPE_bf16, t * h, "quant_out");')
    src = _replace_once(src, 'check_tensor(quant_scale, residual, AITER_DTYPE_u8, t * h / 32, "quant_scale");',
                        'check_tensor(quant_scale, residual, AITER_DTYPE_bf16, t * h / 32, "quant_scale");')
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
    md_name = f"module_mega_mhc_packed_h{hidden}_{digest}"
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

    # The op name carries the digest: compile_ops keys its op on the name, so two fork texts in one process
    # must not resolve to the module built first.
    launch.__name__ = f"_mega_mhc_packed_h{hidden}_{digest}"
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

def _packed(fn):
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _PACKED:  # production packs once at weight load (mega_mhc_pack_fn)
        _PACKED[key] = mega_mhc_shuffle_fn(fn)
    return _PACKED[key]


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
    # Mega-MHC scratch is per stream and cannot be allocated while capturing (vLLM warms it on its capture stream,
    # mega_mhc_prepare_stream). The harness captures on a fresh stream, so the call is pinned to one side stream that
    # the first eager call warms, with fork/join events — what vLLM's MHCOverlapStream does inside its graphs.
    global _SIDE
    if _SIDE is None:
        _SIDE = torch.cuda.Stream()
    main = torch.cuda.current_stream()
    _SIDE.wait_stream(main)
    fused = None
    if not bf16_out and _fused_ok(residual, H, sinkhorn_repeat, pre_mix, sublayer_out, post_layer_mix,
                                  comb_res_mix) and _FUSED_STATE.get(H) is not False:
        fused = _fused_available(H)
    if fused is not None:
        with torch.cuda.stream(_SIDE):
            scratch = _prepare_scratch(residual.device, T, H, fused=True)
            if scratch.variant in _FUSED_VARIANTS:
                dev = residual.device
                post_out = torch.empty((T, 4, 1), device=dev, dtype=torch.float32)
                comb_out = torch.empty((T, 4, 4), device=dev, dtype=torch.float32)
                next_out = torch.empty((T, 4), device=dev, dtype=torch.float32)
                args = (
                    residual_out, post_out, comb_out, norm_out, packed[n + TH:n + 2 * TH].view(T, H),
                    packed[n + 2 * TH + 24 * T:].view(T, H // 32), next_out, residual, _packed(fn), hc_scale,
                    hc_base, pre_mix, sublayer_out, post_layer_mix, comb_res_mix, norm_weight,
                    scratch.partials, scratch.counters, rms_eps, hc_eps, hc_eps, hc_post_mult_value, norm_eps,
                    sinkhorn_repeat, scratch.split_k, True, False, _STREAM_VARIANTS.index(scratch.variant),
                    True, False, True)
                if _FUSED_STATE.get(H):
                    fused(*args)
                    main.wait_stream(_SIDE)
                    return packed
                # First fused call for this H (eager: scratch growth already forbids capture here) builds the
                # fork with hipcc; on a build or load failure fall through to the two-launch path, which rewrites
                # every output segment.
                try:
                    fused(*args)
                    _FUSED_STATE[H] = True
                except Exception:
                    _FUSED_STATE[H] = False
                else:
                    main.wait_stream(_SIDE)
                    return packed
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
