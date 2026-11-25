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
    post_mix_out: Tensor | None = None,
    comb_mix_out: Tensor | None = None,
    next_pre_out: Tensor | None = None,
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
        if post_mix_out is None:
            post_out = torch.empty((t, 4, 1), device=device, dtype=torch.float32)
        else:
            _require_tensor(post_mix_out, "post_mix_out", (t, 4, 1), torch.float32, device)
            post_out = post_mix_out
        if comb_mix_out is None:
            comb_out = torch.empty((t, 4, 4), device=device, dtype=torch.float32)
        else:
            _require_tensor(comb_mix_out, "comb_mix_out", (t, 4, 4), torch.float32, device)
            comb_out = comb_mix_out
        if norm_out is None:
            norm = torch.empty((t, h), device=device, dtype=torch.bfloat16)
        else:
            _require_tensor(norm_out, "norm_out", (t, h), torch.bfloat16, device)
            norm = norm_out
        if next_pre_out is None:
            next_pre = torch.empty((t, 4), device=device, dtype=torch.float32)
        else:
            _require_tensor(next_pre_out, "next_pre_out", (t, 4), torch.float32, device)
            next_pre = next_pre_out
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
from triton.language.extra.hip import libdevice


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


@triton.jit
def _mix_stream(xv, r0, r1, r2, r3, p, c0, c1, c2, c3):
    # HIP order: v = x * post; v = fma(r_h, comb[h, st], v) for h = 0..3; one RTNE cast.
    v = xv * p[:, None]
    v = tl.fma(r0, c0[:, None], v)
    v = tl.fma(r1, c1[:, None], v)
    v = tl.fma(r2, c2[:, None], v)
    v = tl.fma(r3, c3[:, None], v)
    return v.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _seam_stream_t1280_kernel(res, x, post, comb, pre, fcat, rout, nout, part, T,
                              H: tl.constexpr, BT: tl.constexpr, S: tl.constexpr, BK: tl.constexpr):
    # Same outputs and partials [S, T, 32] as _seam_stream_kernel, for 128-byte row chunks (BK = 64 bf16): fn as
    # fcat [4, H, 64] bf16 (cols 0..31 hi, 32..63 lo), one [BT, BK] x [BK, 64] dot per stream, hi + lo folded once.
    pid = tl.program_id(0)
    s = pid % S
    tile = pid // S
    rows = tile * BT + tl.arange(0, BT)
    rm = rows < T
    rows64 = rows.to(tl.int64)
    p0 = tl.load(post + rows * 4 + 0, mask=rm, other=0.0)
    p1 = tl.load(post + rows * 4 + 1, mask=rm, other=0.0)
    p2 = tl.load(post + rows * 4 + 2, mask=rm, other=0.0)
    p3 = tl.load(post + rows * 4 + 3, mask=rm, other=0.0)
    c00 = tl.load(comb + rows * 16 + 0, mask=rm, other=0.0)
    c01 = tl.load(comb + rows * 16 + 1, mask=rm, other=0.0)
    c02 = tl.load(comb + rows * 16 + 2, mask=rm, other=0.0)
    c03 = tl.load(comb + rows * 16 + 3, mask=rm, other=0.0)
    c10 = tl.load(comb + rows * 16 + 4, mask=rm, other=0.0)
    c11 = tl.load(comb + rows * 16 + 5, mask=rm, other=0.0)
    c12 = tl.load(comb + rows * 16 + 6, mask=rm, other=0.0)
    c13 = tl.load(comb + rows * 16 + 7, mask=rm, other=0.0)
    c20 = tl.load(comb + rows * 16 + 8, mask=rm, other=0.0)
    c21 = tl.load(comb + rows * 16 + 9, mask=rm, other=0.0)
    c22 = tl.load(comb + rows * 16 + 10, mask=rm, other=0.0)
    c23 = tl.load(comb + rows * 16 + 11, mask=rm, other=0.0)
    c30 = tl.load(comb + rows * 16 + 12, mask=rm, other=0.0)
    c31 = tl.load(comb + rows * 16 + 13, mask=rm, other=0.0)
    c32 = tl.load(comb + rows * 16 + 14, mask=rm, other=0.0)
    c33 = tl.load(comb + rows * 16 + 15, mask=rm, other=0.0)
    q0 = tl.load(pre + rows * 4 + 0, mask=rm, other=0.0)
    q1 = tl.load(pre + rows * 4 + 1, mask=rm, other=0.0)
    q2 = tl.load(pre + rows * 4 + 2, mask=rm, other=0.0)
    q3 = tl.load(pre + rows * 4 + 3, mask=rm, other=0.0)
    cols = tl.arange(0, BK)
    n64 = tl.arange(0, 64)
    n32 = tl.arange(0, 32)
    acc = tl.zeros([BT, 64], dtype=tl.float32)
    sqr = tl.zeros([BT, BK], dtype=tl.float32)
    sqc = tl.zeros([BT, BK], dtype=tl.float32)
    HS: tl.constexpr = H // S
    m2 = rm[:, None]
    rbase = rows64[:, None] * (4 * H)
    xbase = rows64[:, None] * H
    fofs = cols[:, None] * 64 + n64[None, :]
    for kk in range(0, HS, BK):
        k0 = s * HS + kk
        kc = k0 + cols[None, :]
        xv = tl.load(x + xbase + kc, mask=m2, other=0.0).to(tl.float32)
        r0 = tl.load(res + rbase + kc, mask=m2, other=0.0).to(tl.float32)
        r1 = tl.load(res + rbase + H + kc, mask=m2, other=0.0).to(tl.float32)
        r2 = tl.load(res + rbase + 2 * H + kc, mask=m2, other=0.0).to(tl.float32)
        r3 = tl.load(res + rbase + 3 * H + kc, mask=m2, other=0.0).to(tl.float32)
        n0 = _mix_stream(xv, r0, r1, r2, r3, p0, c00, c10, c20, c30)
        n1 = _mix_stream(xv, r0, r1, r2, r3, p1, c01, c11, c21, c31)
        n2 = _mix_stream(xv, r0, r1, r2, r3, p2, c02, c12, c22, c32)
        n3 = _mix_stream(xv, r0, r1, r2, r3, p3, c03, c13, c23, c33)
        tl.store(rout + rbase + kc, n0, mask=m2)
        tl.store(rout + rbase + H + kc, n1, mask=m2)
        tl.store(rout + rbase + 2 * H + kc, n2, mask=m2)
        tl.store(rout + rbase + 3 * H + kc, n3, mask=m2)
        f0 = n0.to(tl.float32)
        f1 = n1.to(tl.float32)
        f2 = n2.to(tl.float32)
        f3 = n3.to(tl.float32)
        sqr += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3
        cv = f0 * q0[:, None]
        cv = tl.fma(f1, q1[:, None], cv)
        cv = tl.fma(f2, q2[:, None], cv)
        cv = tl.fma(f3, q3[:, None], cv)
        cb = cv.to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(nout + xbase + kc, cb, mask=m2)
        cf = cb.to(tl.float32)
        sqc += cf * cf
        fb = k0 * 64 + fofs
        acc = tl.dot(n0, tl.load(fcat + fb), acc)
        acc = tl.dot(n1, tl.load(fcat + H * 64 + fb), acc)
        acc = tl.dot(n2, tl.load(fcat + 2 * H * 64 + fb), acc)
        acc = tl.dot(n3, tl.load(fcat + 3 * H * 64 + fb), acc)
    h, l = tl.split(tl.permute(tl.reshape(acc, [BT, 2, 32]), [0, 2, 1]))
    out = h + l
    sr = tl.sum(sqr, axis=1)
    sc = tl.sum(sqc, axis=1)
    out = tl.where(n32[None, :] == 24, sr[:, None], out)
    out = tl.where(n32[None, :] == 25, sc[:, None], out)
    po = part + s * T * 32 + rows[:, None] * 32 + n32[None, :]
    tl.store(po, out, mask=m2)


@triton.jit
def _seam_stream_kernel(res, x, post, comb, pre, fhi, flo, rout, nout, part, T,
                        H: tl.constexpr, BT: tl.constexpr, S: tl.constexpr, BK: tl.constexpr,
                        CM: tl.constexpr):
    # Split-H streaming pass of the seam: post-mix, rounded residual, rounded (unnormalized) collapse,
    # and per-split fp32 partials [S, T, 32]: cols 0..23 projection (fn hi + lo), col 24 sum r'^2,
    # col 25 sum collapse^2. pid % S picks the H slice so each XCD reads a fixed eighth of fn.
    pid = tl.program_id(0)
    s = pid % S
    tile = pid // S
    rows = tile * BT + tl.arange(0, BT)
    rm = rows < T
    rows64 = rows.to(tl.int64)
    p0 = tl.load(post + rows * 4 + 0, mask=rm, other=0.0)
    p1 = tl.load(post + rows * 4 + 1, mask=rm, other=0.0)
    p2 = tl.load(post + rows * 4 + 2, mask=rm, other=0.0)
    p3 = tl.load(post + rows * 4 + 3, mask=rm, other=0.0)
    # comb[t, h, st] at t*16 + h*4 + st
    c00 = tl.load(comb + rows * 16 + 0, mask=rm, other=0.0)
    c01 = tl.load(comb + rows * 16 + 1, mask=rm, other=0.0)
    c02 = tl.load(comb + rows * 16 + 2, mask=rm, other=0.0)
    c03 = tl.load(comb + rows * 16 + 3, mask=rm, other=0.0)
    c10 = tl.load(comb + rows * 16 + 4, mask=rm, other=0.0)
    c11 = tl.load(comb + rows * 16 + 5, mask=rm, other=0.0)
    c12 = tl.load(comb + rows * 16 + 6, mask=rm, other=0.0)
    c13 = tl.load(comb + rows * 16 + 7, mask=rm, other=0.0)
    c20 = tl.load(comb + rows * 16 + 8, mask=rm, other=0.0)
    c21 = tl.load(comb + rows * 16 + 9, mask=rm, other=0.0)
    c22 = tl.load(comb + rows * 16 + 10, mask=rm, other=0.0)
    c23 = tl.load(comb + rows * 16 + 11, mask=rm, other=0.0)
    c30 = tl.load(comb + rows * 16 + 12, mask=rm, other=0.0)
    c31 = tl.load(comb + rows * 16 + 13, mask=rm, other=0.0)
    c32 = tl.load(comb + rows * 16 + 14, mask=rm, other=0.0)
    c33 = tl.load(comb + rows * 16 + 15, mask=rm, other=0.0)
    q0 = tl.load(pre + rows * 4 + 0, mask=rm, other=0.0)
    q1 = tl.load(pre + rows * 4 + 1, mask=rm, other=0.0)
    q2 = tl.load(pre + rows * 4 + 2, mask=rm, other=0.0)
    q3 = tl.load(pre + rows * 4 + 3, mask=rm, other=0.0)
    cols = tl.arange(0, BK)
    n32 = tl.arange(0, 32)
    acc = tl.zeros([BT, 32], dtype=tl.float32)
    sqr = tl.zeros([BT, BK], dtype=tl.float32)
    sqc = tl.zeros([BT, BK], dtype=tl.float32)
    HS: tl.constexpr = H // S
    m2 = rm[:, None]
    rbase = rows64[:, None] * (4 * H)
    xbase = rows64[:, None] * H
    fofs = cols[:, None] * 32 + n32[None, :]
    for kk in range(0, HS, BK):
        k0 = s * HS + kk
        kc = k0 + cols[None, :]
        xv = tl.load(x + xbase + kc, mask=m2, other=0.0, cache_modifier=CM).to(tl.float32)
        r0 = tl.load(res + rbase + kc, mask=m2, other=0.0, cache_modifier=CM).to(tl.float32)
        r1 = tl.load(res + rbase + H + kc, mask=m2, other=0.0, cache_modifier=CM).to(tl.float32)
        r2 = tl.load(res + rbase + 2 * H + kc, mask=m2, other=0.0, cache_modifier=CM).to(tl.float32)
        r3 = tl.load(res + rbase + 3 * H + kc, mask=m2, other=0.0, cache_modifier=CM).to(tl.float32)
        n0 = _mix_stream(xv, r0, r1, r2, r3, p0, c00, c10, c20, c30)
        n1 = _mix_stream(xv, r0, r1, r2, r3, p1, c01, c11, c21, c31)
        n2 = _mix_stream(xv, r0, r1, r2, r3, p2, c02, c12, c22, c32)
        n3 = _mix_stream(xv, r0, r1, r2, r3, p3, c03, c13, c23, c33)
        tl.store(rout + rbase + kc, n0, mask=m2)
        tl.store(rout + rbase + H + kc, n1, mask=m2)
        tl.store(rout + rbase + 2 * H + kc, n2, mask=m2)
        tl.store(rout + rbase + 3 * H + kc, n3, mask=m2)
        f0 = n0.to(tl.float32)
        f1 = n1.to(tl.float32)
        f2 = n2.to(tl.float32)
        f3 = n3.to(tl.float32)
        sqr += f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3
        cv = f0 * q0[:, None]
        cv = tl.fma(f1, q1[:, None], cv)
        cv = tl.fma(f2, q2[:, None], cv)
        cv = tl.fma(f3, q3[:, None], cv)
        cb = cv.to(tl.bfloat16, fp_downcast_rounding="rtne")
        tl.store(nout + xbase + kc, cb, mask=m2)
        cf = cb.to(tl.float32)
        sqc += cf * cf
        fb = k0 * 32 + fofs
        acc = tl.dot(n0, tl.load(fhi + fb), acc)
        acc = tl.dot(n0, tl.load(flo + fb), acc)
        acc = tl.dot(n1, tl.load(fhi + H * 32 + fb), acc)
        acc = tl.dot(n1, tl.load(flo + H * 32 + fb), acc)
        acc = tl.dot(n2, tl.load(fhi + 2 * H * 32 + fb), acc)
        acc = tl.dot(n2, tl.load(flo + 2 * H * 32 + fb), acc)
        acc = tl.dot(n3, tl.load(fhi + 3 * H * 32 + fb), acc)
        acc = tl.dot(n3, tl.load(flo + 3 * H * 32 + fb), acc)
    sr = tl.sum(sqr, axis=1)
    sc = tl.sum(sqc, axis=1)
    acc = tl.where(n32[None, :] == 24, sr[:, None], acc)
    acc = tl.where(n32[None, :] == 25, sc[:, None], acc)
    po = part + s * T * 32 + rows[:, None] * 32 + n32[None, :]
    tl.store(po, acc, mask=m2)


@triton.jit
def _seam_finish_kernel(part, scale, base, w, nout, tail, T, n_gate,
                        rms_eps, pre_eps, sk_eps, post_mult, norm_eps, s0, s1, s2,
                        H: tl.constexpr, S: tl.constexpr, BTB: tl.constexpr,
                        BTR: tl.constexpr, BH: tl.constexpr, REPEAT: tl.constexpr):
    # Fixed-order fold of the split partials. Programs [0, n_gate) run the gates and Sinkhorn and
    # write the bf16 packed tail; the rest rescale a (token tile, H slice) of the norm in place.
    pid = tl.program_id(0)
    if pid < n_gate:
        t = pid * BTB + tl.arange(0, BTB)
        tm = t < T
        j4 = tl.arange(0, 4)
        m4 = tm[:, None]
        tt = t[:, None, None]
        ii = j4[None, :, None]
        jj = j4[None, None, :]
        m44 = tt < T
        pp = tl.zeros([BTB, 4], dtype=tl.float32)
        qq = tl.zeros([BTB, 4], dtype=tl.float32)
        cc = tl.zeros([BTB, 4, 4], dtype=tl.float32)
        sq = tl.zeros([BTB], dtype=tl.float32)
        for s in tl.static_range(S):
            pb = part + s * T * 32
            pp += tl.load(pb + t[:, None] * 32 + j4[None, :], mask=m4, other=0.0)
            qq += tl.load(pb + t[:, None] * 32 + 4 + j4[None, :], mask=m4, other=0.0)
            cc += tl.load(pb + tt * 32 + 8 + ii * 4 + jj, mask=m44, other=0.0)
            sq += tl.load(pb + t * 32 + 24, mask=tm, other=0.0)
        inv = tl.rsqrt(sq * (1.0 / (4 * H)) + rms_eps)
        sc0 = tl.load(scale + 0)
        sc1 = tl.load(scale + 1)
        sc2 = tl.load(scale + 2)
        bp = tl.load(base + j4)
        bq = tl.load(base + 4 + j4)
        bc = tl.load(base + 8 + ii * 4 + jj)
        p = pp * inv[:, None] * sc0 + bp[None, :]
        q = qq * inv[:, None] * sc1 + bq[None, :]
        nxt = libdevice.fast_dividef(1.0, 1.0 + libdevice.fast_expf(-p)) + pre_eps
        pst = post_mult * libdevice.fast_dividef(1.0, 1.0 + libdevice.fast_expf(-q))
        c = cc * inv[:, None, None] * sc2 + bc
        mx = tl.max(c, axis=2)
        c = libdevice.fast_expf(c - mx[:, :, None])
        rs = tl.sum(c, axis=2)
        c = c * libdevice.fast_dividef(1.0, rs)[:, :, None] + sk_eps
        cs = tl.sum(c, axis=1)
        c = c * libdevice.fast_dividef(1.0, cs + sk_eps)[:, None, :]
        for it in tl.static_range(REPEAT - 1):
            rs = tl.sum(c, axis=2)
            c = c * libdevice.fast_dividef(1.0, rs + sk_eps)[:, :, None]
            cs = tl.sum(c, axis=1)
            c = c * libdevice.fast_dividef(1.0, cs + sk_eps)[:, None, :]
        T4 = 4 * T
        tl.store(tail + t[:, None] * 4 + j4[None, :],
                 (pst * s0).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m4)
        tl.store(tail + T4 + tt * 16 + ii * 4 + jj,
                 (c * s1).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m44)
        tl.store(tail + 5 * T4 + t[:, None] * 4 + j4[None, :],
                 (nxt * s2).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m4)
    else:
        rq = pid - n_gate
        NH: tl.constexpr = H // BH
        rtile = rq // NH
        hs = rq % NH
        tr = rtile * BTR + tl.arange(0, BTR)
        trm = tr < T
        sqn = tl.zeros([BTR], dtype=tl.float32)
        for s in tl.static_range(S):
            sqn += tl.load(part + s * T * 32 + tr * 32 + 25, mask=trm, other=0.0)
        rstd = tl.rsqrt(sqn * (1.0 / H) + norm_eps)
        k = hs * BH + tl.arange(0, BH)
        wv = tl.load(w + k).to(tl.float32)
        ofs = tr.to(tl.int64)[:, None] * H + k[None, :]
        mr = trm[:, None]
        xv = tl.load(nout + ofs, mask=mr, other=0.0).to(tl.float32)
        o = (xv * rstd[:, None]) * wv[None, :]
        tl.store(nout + ofs, o.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mr)


@triton.jit
def _seam_finish_rem_kernel(part, scale, base, w, nout, tail, mix, R, TT, t0, n_gate, n_res,
                            rms_eps, pre_eps, sk_eps, post_mult, norm_eps, s0, s1, s2,
                            H: tl.constexpr, S: tl.constexpr, BTB: tl.constexpr, BTR: tl.constexpr,
                            BH: tl.constexpr, PB: tl.constexpr, REPEAT: tl.constexpr, SP: tl.constexpr):
    # Finish of a remainder slice [t0, t0 + R) of a T = TT call: programs [0, n_gate) run the gates and Sinkhorn of
    # the slice into rows t0.. of the full-T bf16 tail, [n_gate, n_gate + n_res) rescale the slice's norm, and the
    # rest pack the fp32 mix [post | comb | next_pre] of rows [0, t0) (laid out per t0 rows) into the same tail.
    pid = tl.program_id(0)
    if pid < n_gate:
        t = pid * BTB + tl.arange(0, BTB)
        tm = t < R
        j4 = tl.arange(0, 4)
        m4 = tm[:, None]
        tt = t[:, None, None]
        ii = j4[None, :, None]
        jj = j4[None, None, :]
        m44 = tt < R
        # Split fold across lanes: one [BTB, SP, 32] tile (splits padded to a power of two), reduced over the splits
        # in a fixed tree order, then the needed columns picked out exactly (x + 0 = x).
        sv = tl.arange(0, SP)
        n32 = tl.arange(0, 32)
        pofs = sv[None, :, None] * (R * 32) + t[:, None, None] * 32 + n32[None, None, :]
        pm = (sv[None, :, None] < S) & (t[:, None, None] < R)
        acc = tl.sum(tl.load(part + pofs, mask=pm, other=0.0), axis=1)
        pp = tl.sum(tl.where(n32[None, None, :] == j4[None, :, None], acc[:, None, :], 0.0), axis=2)
        qq = tl.sum(tl.where(n32[None, None, :] == 4 + j4[None, :, None], acc[:, None, :], 0.0), axis=2)
        sq = tl.sum(tl.where(n32[None, :] == 24, acc, 0.0), axis=1)
        cc = tl.reshape(tl.sum(tl.where(n32[None, None, :] == 8 + tl.arange(0, 16)[None, :, None],
                                        acc[:, None, :], 0.0), axis=2), [BTB, 4, 4])
        inv = tl.rsqrt(sq * (1.0 / (4 * H)) + rms_eps)
        sc0 = tl.load(scale + 0)
        sc1 = tl.load(scale + 1)
        sc2 = tl.load(scale + 2)
        bp = tl.load(base + j4)
        bq = tl.load(base + 4 + j4)
        bc = tl.load(base + 8 + ii * 4 + jj)
        p = pp * inv[:, None] * sc0 + bp[None, :]
        q = qq * inv[:, None] * sc1 + bq[None, :]
        nxt = libdevice.fast_dividef(1.0, 1.0 + libdevice.fast_expf(-p)) + pre_eps
        pst = post_mult * libdevice.fast_dividef(1.0, 1.0 + libdevice.fast_expf(-q))
        c = cc * inv[:, None, None] * sc2 + bc
        mx = tl.max(c, axis=2)
        c = libdevice.fast_expf(c - mx[:, :, None])
        rs = tl.sum(c, axis=2)
        c = c * libdevice.fast_dividef(1.0, rs)[:, :, None] + sk_eps
        cs = tl.sum(c, axis=1)
        c = c * libdevice.fast_dividef(1.0, cs + sk_eps)[:, None, :]
        for it in tl.static_range(REPEAT - 1):
            rs = tl.sum(c, axis=2)
            c = c * libdevice.fast_dividef(1.0, rs + sk_eps)[:, :, None]
            cs = tl.sum(c, axis=1)
            c = c * libdevice.fast_dividef(1.0, cs + sk_eps)[:, None, :]
        TF = 4 * TT
        tg = t0 + t
        tg3 = t0 + tt
        tl.store(tail + tg[:, None] * 4 + j4[None, :],
                 (pst * s0).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m4)
        tl.store(tail + TF + tg3 * 16 + ii * 4 + jj,
                 (c * s1).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m44)
        tl.store(tail + 5 * TF + tg[:, None] * 4 + j4[None, :],
                 (nxt * s2).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=m4)
    elif pid < n_gate + n_res:
        rq = pid - n_gate
        NH: tl.constexpr = H // BH
        rtile = rq // NH
        hs = rq % NH
        tr = rtile * BTR + tl.arange(0, BTR)
        trm = tr < R
        svr = tl.arange(0, SP)
        sqn = tl.sum(tl.load(part + svr[None, :] * (R * 32) + tr[:, None] * 32 + 25,
                             mask=(svr[None, :] < S) & trm[:, None], other=0.0), axis=1)
        rstd = tl.rsqrt(sqn * (1.0 / H) + norm_eps)
        k = hs * BH + tl.arange(0, BH)
        wv = tl.load(w + k).to(tl.float32)
        ofs = tr.to(tl.int64)[:, None] * H + k[None, :]
        mr = trm[:, None]
        xv = tl.load(nout + ofs, mask=mr, other=0.0).to(tl.float32)
        o = (xv * rstd[:, None]) * wv[None, :]
        tl.store(nout + ofs, o.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mr)
    else:
        # mix index i: [0, 4 t0) post, [4 t0, 20 t0) comb, [20 t0, 24 t0) next_pre; tail is laid out per TT rows.
        ip = (pid - n_gate - n_res) * PB + tl.arange(0, PB)
        mp = ip < 24 * t0
        vp = tl.load(mix + ip, mask=mp, other=0.0)
        seg0 = ip < 4 * t0
        seg1 = ip < 20 * t0
        dst = tl.where(seg0, ip, tl.where(seg1, 4 * TT + (ip - 4 * t0), 20 * TT + (ip - 20 * t0)))
        sp = tl.where(seg0, s0, tl.where(seg1, s1, s2))
        tl.store(tail + dst, (vp * sp).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mp)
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
    globals()["_seam_stream_t1280_kernel"] = mod._seam_stream_t1280_kernel
    return (mod._pack_tail_kernel, mod._mxfp8_pack_kernel, mod._seam_stream_kernel, mod._seam_finish_kernel,
            mod._seam_finish_rem_kernel)


(_pack_tail_kernel, _mxfp8_pack_kernel, _seam_stream_kernel, _seam_finish_kernel,
 _seam_finish_rem_kernel) = _load_tail_kernels()
import triton

@cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _packed(fn):
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _PACKED:  # production packs once at weight load (mega_mhc_pack_fn)
        _PACKED[key] = mega_mhc_shuffle_fn(fn)
    return _PACKED[key]


_FNT = {}


def _fn_split(fn, H):
    # fn (24, 4H) fp32 -> K-major bf16 hi/lo [4, H, 32] (rows 24..31 zero), same hi/lo split as mega_mhc_shuffle_fn.
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _FNT:
        with torch.no_grad():
            hi = fn.to(torch.bfloat16)
            lo = (fn - hi.float()).to(torch.bfloat16)
            out = []
            for a in (hi, lo):
                t = torch.zeros((4, H, 32), dtype=torch.bfloat16, device=fn.device)
                t[:, :, :24] = a.view(24, 4, H).permute(1, 2, 0)
                out.append(t.contiguous())
        _FNT[key] = tuple(out)
    return _FNT[key]


# Launch configuration of the Triton seam (T in (1024, 1280], H = 5120; slower than HIP at T = 2048), measured under graph replay at T = 1280.
# The stream keys here are unused by that route (it reads _T1280_STREAM_CFG below). Finish: 8 tokens per gate program, (4 tokens x 1024 columns) per rescale program, 2 warps.
_SEAM_CFG = dict(BT=32, S=16, BK=32, WARPS=2, STAGES=2, BTB=8, BTR=4, BH=1024, FWARPS=2)
# Stream pass of the T in (1024, 1280] route, measured under graph replay at T = 1280: 32-token tiles x 10 H slices
# (400 programs), 64-column (128-byte) row chunks, 4 warps, 2 pipeline stages, 16x16 MFMA instructions.
_T1280_STREAM_CFG = dict(BT=32, S=10, BK=64, WARPS=4, STAGES=2, NK=16)

_FNC = {}


def _fn_pack_cat(fn, H):
    # fn (24, 4H) fp32 -> bf16 [4, H, 64]: cols 0..31 the hi split, 32..63 the lo split of _fn_split (24..31 zero).
    key = (fn.data_ptr(), tuple(fn.shape))
    if key not in _FNC:
        fhi, flo = _fn_split(fn, H)
        _FNC[key] = torch.cat([fhi, flo], dim=2).contiguous()
    return _FNC[key]


def _seam_triton(residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
                 rms_eps, hc_eps, hc_post_mult_value, norm_eps, residual_out, norm_out, tail, n):
    T, _, H = residual.shape
    c = _SEAM_CFG
    BTB, BTR, BH, FW = c["BTB"], c["BTR"], c["BH"], c["FWARPS"]
    sc = _T1280_STREAM_CFG
    BT, S, BK, WARPS, STAGES = sc["BT"], sc["S"], sc["BK"], sc["WARPS"], sc["STAGES"]
    fcat = _fn_pack_cat(fn, H)
    part = torch.empty((S, T, 32), dtype=torch.float32, device=residual.device)
    tiles = triton.cdiv(T, BT)
    _seam_stream_t1280_kernel[(tiles * S,)](
        residual, sublayer_out, post_layer_mix, comb_res_mix, pre_mix, fcat, residual_out, norm_out, part, T,
        H=H, BT=BT, S=S, BK=BK, num_warps=WARPS, num_stages=STAGES, matrix_instr_nonkdim=sc["NK"])
    n_gate = triton.cdiv(T, BTB)
    n_res = triton.cdiv(T, BTR) * (H // BH)
    T4 = 4 * T
    _seam_finish_kernel[(n_gate + n_res,)](
        part, hc_scale, hc_base, norm_weight, norm_out, tail, T, n_gate,
        float(rms_eps), float(hc_eps), float(hc_eps), float(hc_post_mult_value), float(norm_eps),
        float((n / T4) ** 0.5), float((n / (16 * T)) ** 0.5), float((n / T4) ** 0.5),
        H=H, S=S, BTB=BTB, BTR=BTR, BH=BH, REPEAT=20, num_warps=FW)


# Remainder route (T just past whole 16-token CU rounds, H = 5120), measured under graph replay at T = 4121:
# stream pass 16-token tiles x 40 H slices (80 programs), 32-column chunks, 2 warps, 3 stages; finish 2 tokens per
# gate program, (4 tokens x 1024 columns) per rescale program, 1024 mix values per pack program, 1 warp.
_REM_CFG = dict(BT=16, S=40, BK=32, WARPS=2, STAGES=3, BTB=1, BTR=4, BH=1024, FWARPS=1, PB=1024)
_REM_MAX = 32  # largest remainder (tokens) routed to the Triton remainder pass


def _rem_split(T, device):
    # Same whole-round prefix as the HIP tail split in run(): T0 = 16 * CUs * whole rounds of 16-token blocks.
    cu = _cu_count(device)
    blocks = (T + 15) // 16
    rem = blocks % cu
    if blocks <= cu or T == 4160 or not 1 <= rem <= cu // 2:
        return T
    return 16 * cu * (blocks // cu)


def _rem_route(residual, pre_mix, sublayer_out, post_layer_mix, comb_res_mix, sinkhorn_repeat, T, H):
    if sublayer_out is None or pre_mix is None or sinkhorn_repeat != 20 or H != 5120:
        return False
    T0 = _rem_split(T, residual.device)
    c = _REM_CFG
    return (0 < T - T0 <= _REM_MAX and H % (c["S"] * c["BK"]) == 0 and residual.is_contiguous()
            and sublayer_out.is_contiguous() and post_layer_mix.is_contiguous()
            and comb_res_mix.is_contiguous() and pre_mix.is_contiguous())


def _seam_remainder(residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix,
                    comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps, residual_out,
                    norm_out, tail, n):
    # HIP whole-round prefix [0, T0) + Triton split-H stream and finish on the remainder [T0, T); the finish also
    # packs the HIP piece's fp32 mix into the bf16 tail, so the call is three launches.
    T, _, H = residual.shape
    dev = residual.device
    T0 = _rem_split(T, dev)
    R = T - T0
    c = _REM_CFG
    BT, S, BK, WARPS, STAGES = c["BT"], c["S"], c["BK"], c["WARPS"], c["STAGES"]
    BTB, BTR, BH, FW, PB = c["BTB"], c["BTR"], c["BH"], c["FWARPS"], c["PB"]
    mix = torch.empty(24 * T0, dtype=torch.float32, device=dev)
    mega_mhc(
        residual[:T0], _packed(fn), hc_scale, hc_base, rms_eps, hc_eps, hc_eps, hc_post_mult_value,
        sinkhorn_repeat, pre_mix[:T0], norm_weight=norm_weight, norm_eps=norm_eps, w_preshuffle_bf16=True,
        out_dtype=OUT_DTYPE, scale_row_major=False, sublayer_out=sublayer_out[:T0],
        post_layer_mix=post_layer_mix[:T0], comb_res_mix=comb_res_mix[:T0], residual_out=residual_out[:T0],
        norm_out=norm_out[:T0], post_mix_out=mix[:4 * T0].view(T0, 4, 1),
        comb_mix_out=mix[4 * T0:20 * T0].view(T0, 4, 4), next_pre_out=mix[20 * T0:].view(T0, 4))
    fhi, flo = _fn_split(fn, H)
    part = torch.empty((S, R, 32), dtype=torch.float32, device=dev)
    _seam_stream_kernel[(triton.cdiv(R, BT) * S,)](
        residual[T0:], sublayer_out[T0:], post_layer_mix[T0:], comb_res_mix[T0:], pre_mix[T0:], fhi, flo,
        residual_out[T0:], norm_out[T0:], part, R,
        H=H, BT=BT, S=S, BK=BK, CM="", num_warps=WARPS, num_stages=STAGES)
    n_gate = triton.cdiv(R, BTB)
    n_res = triton.cdiv(R, BTR) * (H // BH)
    n_pack = triton.cdiv(24 * T0, PB)
    T4 = 4 * T
    _seam_finish_rem_kernel[(n_gate + n_res + n_pack,)](
        part, hc_scale, hc_base, norm_weight, norm_out[T0:], tail, mix, R, T, T0, n_gate, n_res,
        float(rms_eps), float(hc_eps), float(hc_eps), float(hc_post_mult_value), float(norm_eps),
        float((n / T4) ** 0.5), float((n / (16 * T)) ** 0.5), float((n / T4) ** 0.5),
        H=H, S=S, BTB=BTB, BTR=BTR, BH=BH, PB=PB, REPEAT=20, SP=triton.next_power_of_2(S), num_warps=FW)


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
    with torch.cuda.stream(_SIDE):
        if (bf16_out and sublayer_out is not None and pre_mix is not None and sinkhorn_repeat == 20
                and H == 5120 and 1024 < T <= 1280
                and H % (_T1280_STREAM_CFG["S"] * _T1280_STREAM_CFG["BK"]) == 0):
            _seam_triton(residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix,
                         comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, norm_eps, residual_out, norm_out,
                         packed[n + TH:], n)
        elif bf16_out and _rem_route(residual, pre_mix, sublayer_out, post_layer_mix, comb_res_mix,
                                     sinkhorn_repeat, T, H):
            _seam_remainder(residual, fn, hc_scale, hc_base, norm_weight, pre_mix, sublayer_out, post_layer_mix,
                            comb_res_mix, rms_eps, hc_eps, hc_post_mult_value, sinkhorn_repeat, norm_eps,
                            residual_out, norm_out, packed[n + TH:], n)
        elif bf16_out:
            # Tail split: a T whose 16-token blocks overrun whole rounds of CUs by a small remainder runs as a
            # whole-round prefix plus a small remainder launch, each a full dispatch round by itself, instead of one
            # ragged launch. Both pieces write slices of the same packed buffer and of one fp32 mix buffer laid
            # out [post | comb | next_pre], which the single tail launch then scales and casts over the full T.
            cu = _cu_count(residual.device)
            blocks = (T + 15) // 16
            rem = blocks % cu
            split_ok = (sublayer_out is not None and sinkhorn_repeat == 20 and H in _STREAM_HIDDEN_SIZES
                        and T != 4160 and blocks > cu and 1 <= rem <= cu // 2)
            T0 = 16 * cu * (blocks // cu) if split_ok else T
            pieces = ((0, T0), (T0, T)) if T0 < T else ((0, T),)
            mix = torch.empty(24 * T, dtype=torch.float32, device=residual.device)
            post_f = mix[:4 * T].view(T, 4, 1)
            comb_f = mix[4 * T:20 * T].view(T, 4, 4)
            nxt_f = mix[20 * T:].view(T, 4)
            fnp = _packed(fn)
            for a, b in pieces:
                mega_mhc(
                    residual[a:b], fnp, hc_scale, hc_base, rms_eps, hc_eps, hc_eps, hc_post_mult_value,
                    sinkhorn_repeat, pre_mix[a:b] if pre_mix is not None else None, norm_weight=norm_weight,
                    norm_eps=norm_eps, w_preshuffle_bf16=True, out_dtype=OUT_DTYPE, scale_row_major=False,
                    sublayer_out=sublayer_out[a:b] if sublayer_out is not None else None,
                    post_layer_mix=post_layer_mix[a:b] if post_layer_mix is not None else None,
                    comb_res_mix=comb_res_mix[a:b] if comb_res_mix is not None else None,
                    residual_out=residual_out[a:b],
                    norm_out=norm_out[a:b], post_mix_out=post_f[a:b], comb_mix_out=comb_f[a:b],
                    next_pre_out=nxt_f[a:b])
            T4 = 4 * T
            _pack_tail_kernel[(triton.cdiv(6 * T4, 512),)](
                post_f, comb_f, nxt_f, packed[n + T * H:], T4,
                float((n / T4) ** 0.5), float((n / (16 * T)) ** 0.5),
                float((n / T4) ** 0.5), BLOCK=512, num_warps=4)
        else:
            _, post_mix, comb_mix, layer_input, next_pre = mega_mhc(
                residual, _packed(fn), hc_scale, hc_base, rms_eps, hc_eps, hc_eps, hc_post_mult_value,
                sinkhorn_repeat, pre_mix, norm_weight=norm_weight, norm_eps=norm_eps, w_preshuffle_bf16=True,
                out_dtype=OUT_DTYPE, scale_row_major=OUT_DTYPE == "mxfp8", sublayer_out=sublayer_out,
                post_layer_mix=post_layer_mix, comb_res_mix=comb_res_mix, residual_out=residual_out,
                norm_out=norm_out)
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
