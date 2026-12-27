"""Decode MoE dispatch as an MXFP4 all-gather, expanded to MXFP8 after the gather for the tuned a8w4 experts, also
inside CUDA graphs (12-04, crusoe; analysis/d-step-breakdown.zh-CN.md candidate #4).

d_fp8_dispatch (the current decode path) all-gathers MXFP8 activations: 5,120 B fp8 + 160 B E8M0 (+ 48 B topk) per
token, ~130 us per MoE layer on one xGMI link (~41 GB/s), fully exposed, ~11.7 ms/step together with fp8_combine_g.
Here prepare() quantizes the LOCAL rows to MXFP4 (2,560 B fp4x2 + the same 160 B E8M0: 2,768 B/token with topk,
-48% AG bytes), all-gathers the packed bytes (bf16 views, as d_fp8_dispatch), and expands every gathered FP4 code to
the FP8 e4m3fn byte of the same value (one Triton kernel, a 16-entry code map: E2M1 0, 0.5, 1, 1.5, 2, 3, 4, 6 are all
exact in e4m3fn) keeping the E8M0 scales as they are. The experts get (M, H) fp8 + (M, H/32) e8m0 exactly as from
d_fp8_dispatch and take aiter's "MXFP8 dispatch passthrough" branch: same tuned a8w4 FlyDSL rows (flydsl_moe1_afp8_wfp4
.../ flydsl_moe2_..._afp8_wfp4_...), no aiter activation quant, only the scale sort.

Why not a4w4 experts (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 + fp4 passthrough as on P): that env changes the weight
shuffle (gate SEPARATED) for the whole engine, so it cannot fall back per call, and aiter's tuned a4w4 rows for the
decode shape (E384 top6 5120x1152) are slower where decode runs: tuner us 2048 tok 660 / 4096 tok 855 vs the a8w4
4096-bucket row's ~706 us/layer measured in the k93 trace at ~2,070 gathered tokens (+~150 us x 40 layers would eat the
whole AG gain); <= 512 tokens its BM16 rows read bf16 only. scripts/d_fp4_dispatch_test.py times both.

Numerics: the GEMM1 activations become the MXFP4 values (as on P, rel. error ~0.147 vs ~0.03 for MXFP8) -> gsm8k gate.
The quant is row-local, so the gathered bytes equal quant(gathered bf16) exactly, both ranks see the same values and
eager and graph replays agree bitwise. Quant: instr/mxfp4_quant_rt.py (aiter's Triton dynamic_mxfp4_quant with the row
count as a runtime argument, what P's p_fp4_passthrough uses; VPD_D_FP4_DISPATCH_QUANT=hip -> aiter
per_1x32_mx_quant_hip fp4x2 instead).

Capture-safe: token split from dp_metadata as Python ints (identical on both ranks, DP pads both to the graph size),
no host syncs, scratch from the caching allocator / graph pool, only shape-static Python branches, Triton kernels.

Layered on d_fp8_dispatch (requires VPD_D_FP8_DISPATCH=1 in the same process; it is the fallback): this module wraps
d_fp8_dispatch._patch, keeps the stock prepare for the FP4 gather and hands every call it does not take to
d_fp8_dispatch's prepare (which in turn falls back to the stock bf16 path). Per call the FP4 path is taken when
d_fp8_dispatch's conditions hold (2-rank AgRsAll2AllManager group, AiterMxfp4Experts a8w4 w4a16 SiLU, no static a1
scale, bf16 input, hidden % 64 == 0, defer_input_quant, no LoRA / router weight on input, local rows == dp_metadata's)
and tokens over both ranks >= max(VPD_D_FP4_DISPATCH_MIN_TOKENS (256), VPD_D_FP8_DISPATCH_MIN_TOKENS,
AITER_BF16_FP8_MOE_BOUND) and (if VPD_D_FP4_DISPATCH_EXPERTS="384,..." is set) the layer's global expert count is
listed (e.g. 384 = target model only, DSpark draft MoE E128 stays MXFP8). Never on the prefill engine (a4w4 experts fail
d_fp8_dispatch's experts check). Loaded through d_fp4_dispatch.pth; does nothing unless VPD_D_FP4_DISPATCH=1.
Log: one "[d_fp4_dispatch] patched" line per process, the first calls, and counters (fp4 / delegated calls; Python calls
= eager steps + graph captures) at call counts 1, 100, 10^4, 10^6 and at exit.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_D_FP4_DISPATCH") == "1"
_MIN = int(os.environ.get("VPD_D_FP4_DISPATCH_MIN_TOKENS", "256"))
_QUANT = os.environ.get("VPD_D_FP4_DISPATCH_QUANT", "triton")
_EXPERTS = frozenset(int(e) for e in os.environ.get("VPD_D_FP4_DISPATCH_EXPERTS", "").replace(",", " ").split())
_ENABLED = True  # test hook: False -> every call delegated to d_fp8_dispatch
_TARGET = "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep"
_G = 32
_tls = threading.local()
_st = {"n_fp4": 0, "n_d8": 0, "logged": 0, "skip": 0, "stock_prepare": None, "patched": False}
_k = {}


def _log(msg):
    sys.stderr.write(f"[d_fp4_dispatch] pid {os.getpid()}: {msg}\n")


def _counters(where):
    _log(f"counters ({where}): fp4 calls {_st['n_fp4']}, delegated to d_fp8_dispatch {_st['n_d8']}")


def _expand_kernel():
    if "expand" not in _k:
        import triton
        import triton.language as tl

        @triton.jit
        def _fp4x2_to_fp8_kernel(q_ptr, o_ptr, ncols, q_stride, o_stride, BLOCK: tl.constexpr):
            # one output byte per lane: element j of the row is nibble (j & 1) of packed byte j >> 1 (low nibble first)
            row = tl.program_id(0).to(tl.int64)
            j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = j < ncols
            b = tl.load(q_ptr + row * q_stride + (j >> 1), mask=m, other=0).to(tl.int32)
            nib = (b >> ((j & 1) * 4)) & 0xF
            mag = nib & 7
            # E2M1 magnitude code -> e4m3fn byte of the same value: 0 -> 0x00, 0.5 -> 0x30, 1/1.5/2/3/4/6 -> 0x30 + 4*code
            code = tl.where(mag == 0, 0, tl.where(mag == 1, 0x30, 0x30 + 4 * mag))
            code = code | tl.where(mag != 0, (nib & 8) << 4, 0)  # sign; -0 -> +0
            tl.store(o_ptr + row * o_stride + j, code.to(tl.uint8), mask=m)

        _k["expand"] = _fp4x2_to_fp8_kernel
    return _k["expand"]


def fp4x2_to_fp8(q):
    """(M, H/2) packed E2M1 (uint8 / fp4x2, low nibble = even element) -> (M, H) fp8 e4m3fn bytes of the same values."""
    import torch
    import triton

    q = q.view(torch.uint8)
    m, hb = q.shape
    out = torch.empty((m, 2 * hb), dtype=torch.uint8, device=q.device)
    if m:
        block = 1024
        _expand_kernel()[(m, triton.cdiv(2 * hb, block))](q, out, 2 * hb, q.stride(0), out.stride(0), BLOCK=block,
                                                          num_warps=4)
    return out.view(torch.float8_e4m3fn)


def mxfp4_quant(a1, mode=None):
    """(n, H) bf16 -> (n, H/2) uint8 packed E2M1 (low nibble first), (n, H/32) uint8 E8M0; row-local."""
    import torch

    mode = mode or _QUANT
    n, h = a1.shape
    if n == 0:
        return (torch.empty((0, h // 2), dtype=torch.uint8, device=a1.device),
                torch.empty((0, h // _G), dtype=torch.uint8, device=a1.device))
    if mode == "hip":
        from aiter.ops.quant import per_1x32_mx_quant_hip

        q, s = per_1x32_mx_quant_hip(a1, quant_dtype=torch.float4_e2m1fn_x2, shuffle=False)
        q, s = q.view(torch.uint8), s.view(torch.uint8)
        if q.shape != (n, h // 2):
            q = q[:n, : h // 2]
        if s.shape != (n, h // _G):
            s = s[:n, : h // _G]
        return q.contiguous(), s.contiguous()
    from mxfp4_quant_rt import dynamic_mxfp4_quant

    q, s = dynamic_mxfp4_quant(a1)
    return q.view(torch.uint8), s.view(torch.uint8)


def dispatch_fp4_raw(pf, a1, topk_weights, topk_ids, num_experts, quant_config):
    """Test hook: the stock prepare with the MXFP4 quant -> gathered (M, H/2) uint8, (M, H/32) uint8, ids, weights."""
    import torch

    _tls.fp4 = True
    try:
        a1q, a1q_scale, _, ids, weights = _st["stock_prepare"](pf, a1, topk_weights, topk_ids, num_experts, None, False,
                                                               quant_config, True)
    finally:
        _tls.fp4 = False
    return a1q.view(torch.uint8), a1q_scale.view(torch.uint8), ids, weights


def _patch4(m, stock_prepare):
    import torch

    import d_fp8_dispatch as d8

    cls = m.MoEPrepareAndFinalizeNaiveDPEPModular
    d8_prepare = cls.prepare
    d8_quant = m._quantize_and_setup_dispatch
    if getattr(d8_prepare, "__module__", "") != "d_fp8_dispatch":
        _log(f"d_fp8_dispatch did not patch {_TARGET}; staying off")
        return
    e8m0 = torch.float8_e8m0fnu
    _st["stock_prepare"] = stock_prepare

    def _quantize_and_setup_dispatch(a1, quant_config, defer_input_quant=False):
        if not getattr(_tls, "fp4", False):
            return d8_quant(a1, quant_config, defer_input_quant)
        q, s = mxfp4_quant(a1)
        # bf16 views: same bytes, a dtype every all-gather backend (PyNccl, aiter custom AG, symm-mem) takes
        return q.view(torch.bfloat16), [s.view(torch.bfloat16)], None

    def _use(self, a1, num_experts, apply_router_weight_on_input, defer_input_quant):
        fe = getattr(d8._tls, "fe", None)  # set by d_fp8_dispatch's FusedMoEKernelModularImpl._prepare wrapper
        if (not _ENABLED or fe is None or not defer_input_quant or apply_router_weight_on_input
                or getattr(self, "_lora_context", None) is not None or a1.dim() != 2
                or a1.dtype != torch.bfloat16 or a1.shape[1] % (2 * _G) != 0
                or (_EXPERTS and num_experts not in _EXPERTS) or not d8._experts_ok(fe)):
            return None
        from vllm.distributed import get_ep_group
        from vllm.forward_context import get_forward_context

        try:
            mgr = get_ep_group().device_communicator.all2all_manager
            if type(mgr).__name__ != "AgRsAll2AllManager":
                return None
            group = mgr._get_comm_group(self.is_sequence_parallel)
            if group.world_size != 2:
                return None
            sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
        except Exception:  # noqa: BLE001
            return None
        if not sizes or len(sizes) != 2 or sizes[group.rank_in_group] != a1.shape[0]:
            return None
        bound = max(_MIN, d8._MIN, int(os.environ.get("AITER_BF16_FP8_MOE_BOUND", "256")))
        return list(sizes) if sum(sizes) >= bound else None

    def _count(key):
        _st[key] += 1
        n = _st["n_fp4"] + _st["n_d8"]
        if n in (1, 100, 10000, 1000000):
            _counters(f"{n} calls")

    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input, quant_config,
                defer_input_quant=False):
        sizes = _use(self, a1, num_experts, apply_router_weight_on_input, defer_input_quant)
        if sizes is None:
            _count("n_d8")
            return d8_prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input,
                              quant_config, defer_input_quant)
        _tls.fp4 = True
        try:
            a1q, a1q_scale, extra, ids, weights = stock_prepare(
                self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input,
                quant_config, defer_input_quant)
        finally:
            _tls.fp4 = False
        q = fp4x2_to_fp8(a1q.view(torch.uint8))
        s = a1q_scale.view(torch.uint8).view(e8m0)
        _count("n_fp4")
        if _st["logged"] < 3:
            _st["logged"] += 1
            _log(f"sizes {sizes}, E {num_experts}, a1 {tuple(a1.shape)} {a1.dtype} -> gathered fp4 "
                 f"{tuple(a1q.view(torch.uint8).shape)} -> a1q {tuple(q.shape)} {q.dtype}, scale {tuple(s.shape)} "
                 f"{s.dtype}, quant {_QUANT}, capturing {torch.cuda.is_current_stream_capturing()}")
        return q, s, extra, ids, weights

    m._quantize_and_setup_dispatch = _quantize_and_setup_dispatch
    cls.prepare = prepare
    _st["patched"] = True
    import atexit

    atexit.register(_counters, "exit")
    _log(f"patched {_TARGET} over d_fp8_dispatch (min tokens {_MIN}, quant {_QUANT}, experts "
         f"{sorted(_EXPERTS) if _EXPERTS else 'all'})")


if _ON and os.environ.get("VPD_D_FP8_DISPATCH") != "1":
    _log("needs VPD_D_FP8_DISPATCH=1 (d_fp8_dispatch is its fallback and hook); staying off")
    _ON = False
if _ON and _QUANT not in ("triton", "hip"):
    _log(f"VPD_D_FP4_DISPATCH_QUANT={_QUANT!r} unknown (triton|hip); staying off")
    _ON = False
if _ON and _QUANT == "triton":
    try:
        import mxfp4_quant_rt  # noqa: F401  (mounted with EXTRA_INSTR mxfp4_quant_rt)
    except Exception as e:  # noqa: BLE001
        _log(f"mxfp4_quant_rt not importable ({e!r}); using aiter's hip quant")
        _QUANT = "hip"

if _ON:
    try:
        import d_fp8_dispatch as _d8
    except Exception as e:  # noqa: BLE001
        _log(f"import d_fp8_dispatch failed ({e!r}); staying off")
        _d8 = None
    if _d8 is not None and not getattr(_d8, "_ON", False):
        _log("d_fp8_dispatch is off in this process; staying off")
    elif _d8 is not None:
        _orig_d8_patch = _d8._patch

        def _patch_both(m):
            stock_prepare = m.MoEPrepareAndFinalizeNaiveDPEPModular.prepare
            _orig_d8_patch(m)
            if _st["patched"]:
                return
            try:
                _patch4(m, stock_prepare)
            except Exception as e:  # noqa: BLE001
                _log(f"patch of {_TARGET} failed ({e!r}); d_fp8_dispatch only")

        # d_fp8_dispatch's import hook calls its module-global _patch(module) after executing naive_dp_ep
        _d8._patch = _patch_both
