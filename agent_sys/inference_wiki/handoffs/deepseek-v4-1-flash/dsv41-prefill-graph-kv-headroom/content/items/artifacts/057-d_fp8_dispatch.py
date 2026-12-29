"""Decode MoE dispatch as an MXFP8 all-gather that the a8w4 experts consume as is, also inside CUDA graphs (11-29, cluster B).

DSV4.1 decode runs MoE as DP2 AllGather + ReduceScatter (AgRsAll2AllManager, MoEPrepareAndFinalizeNaiveDPEPModular)
with AiterMxfp4Experts in a8w4 (quant_config.use_mxfp4_w4a16, VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 unset, gate_mode
INTERLEAVE; vLLM sets AITER_BF16_FP8_MOE_BOUND=0 at weight load so aiter picks fp8 activations at every M). The
all-gather moves bf16 hidden states (10,240 B/token, about half of decode's 27-29 ms of RCCL per ~106 ms step, a01).

How aiter quantizes them (aiter/fused_moe.py fused_moe_2stages, per_1x32 + fp8 + fp4x2 weights): MXFP8, i.e. FP8 e4m3fn
(gfx950's dtypes.fp8) with one E8M0 scale per 1x32 group, row-local. Above 8*256/topk = 341 tokens (all decode steps:
1,500-1,734 tokens per rank) that is per_1x32_mx_quant_hip(scale_type=e8m0, shuffle=False) followed by
mxfp4_moe_sort_hip on the scales (the profile's dynamic_per_group_scaled_quant_kernel<bf16, fp8, 32>, one per MoE call);
below it a fused quant+sort kernel. And when hidden_states is already fp8 with an a1_scale it takes the "MXFP8 dispatch
passthrough" branch: no quant, only mxfp4_moe_sort_fwd(a1_scale) = the same mxfp4_moe_sort_hip.

So here prepare() quantizes the LOCAL rows with that same per_1x32_mx_quant_hip (5,120 B fp8 + 160 B E8M0 per token,
1.94x less than bf16), all-gathers both (viewed as bf16 so every all-gather backend takes them), and hands the gathered
fp8 + per-token E8M0 scales to the experts as a1q / a1q_scale (rocm_aiter_fused_experts passes it on as a1_scale). No
dequant: the quant is row-local, so the experts see bit-identical FP8 values and scales to quantizing the gathered bf16
once, and their own quant of all 2x rows disappears (scripts/d_fp8_dispatch_test.py checks fused_moe outputs bit-exact,
eager and in graph replays).

Capture-safe: token split from dp_metadata as Python ints, no host syncs, scratch from the caching allocator / graph pool,
only shape-static Python branches. Combine is untouched (composes with fp8_combine_g); shared experts read the original
hidden states (aux stream unaffected). Fires only when ALL hold: 2-rank dispatch group, defer_input_quant, experts are
AiterMxfp4Experts with w4a16 config, SiLU, not use_mxfp4_w4a4_dsv4, no static a1 scale, no LoRA / router weight on
input, bf16 input, hidden % 64 == 0, aiter fp8 == float8_e4m3fn, VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 != 1 and
VPD_P_FP4_DISPATCH != 1 (so never in the prefill engine), and tokens over both ranks >= max(AITER_BF16_FP8_MOE_BOUND,
VPD_D_FP8_DISPATCH_MIN_TOKENS) (below aiter's bound the kernel runs bf16 activations). Otherwise the stock bf16 path.
Loaded through d_fp8_dispatch.pth; does nothing unless VPD_D_FP8_DISPATCH=1.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_D_FP8_DISPATCH") == "1"
_MIN = int(os.environ.get("VPD_D_FP8_DISPATCH_MIN_TOKENS", "0"))
_A4W4_DSV4 = os.environ.get("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4") == "1"
_P_FP4 = os.environ.get("VPD_P_FP4_DISPATCH") == "1"
_TARGET = "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep"
_G = 32
_tls = threading.local()
_logged = {"n": 0, "skip": 0}
_aiter = {}


def _aiter_fns():
    if not _aiter:
        import torch
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_mx_quant_hip

        _aiter.update(quant=per_1x32_mx_quant_hip, fp8=dtypes.fp8, e8m0=dtypes.fp8_e8m0,
                      fp8_ok=dtypes.fp8 == torch.float8_e4m3fn)
    return _aiter


def mxfp8_quant(a1):
    """(n, H) bf16 -> (n, H) fp8 e4m3fn, (n, H/32) e8m0: exactly aiter's a8w4 activation quant (split path)."""
    import torch

    f = _aiter_fns()
    n, h = a1.shape
    if n == 0:
        return (torch.empty((0, h), dtype=f["fp8"], device=a1.device),
                torch.empty((0, h // _G), dtype=torch.uint8, device=a1.device).view(f["e8m0"]))
    return f["quant"](a1, quant_dtype=f["fp8"], scale_type=f["e8m0"], shuffle=False)


def _experts_ok(fe):
    """Static per experts object: do these experts take aiter's a8w4 MXFP8 passthrough? Cached on the object."""
    ok = getattr(fe, "_vpd_d8d_ok", None)
    if ok is not None:
        return ok
    ok, why = False, ""
    try:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterMxfp4Experts

        qc, mc = fe.quant_config, fe.moe_config
        if not isinstance(fe, AiterMxfp4Experts):
            why = f"experts {type(fe).__name__}"
        elif not qc.use_mxfp4_w4a16 or qc.use_mxfp4_w4a4:
            why = "not w4a16"
        elif getattr(mc, "use_mxfp4_w4a4_dsv4", False) or _A4W4_DSV4 or _P_FP4:
            why = "a4w4 / prefill fp4 dispatch"
        elif mc.activation != MoEActivation.SILU:
            why = f"activation {mc.activation}"
        elif qc.a1_scale is not None:
            why = "static a1 scale"
        elif not _aiter_fns()["fp8_ok"]:
            why = f"aiter fp8 is {_aiter['fp8']}"
        else:
            ok = True
    except Exception as e:  # noqa: BLE001
        why = repr(e)
    try:
        fe._vpd_d8d_ok = ok
    except Exception:  # noqa: BLE001
        pass
    if not ok and _logged["skip"] < 3:
        _logged["skip"] += 1
        sys.stderr.write(f"[d_fp8_dispatch] pid {os.getpid()}: not used for these experts ({why})\n")
    return ok


def _patch(m):
    import torch

    mk = m.mk
    impl = mk.FusedMoEKernelModularImpl
    orig_mk_prepare = impl._prepare
    orig_quant = m._quantize_and_setup_dispatch
    cls = m.MoEPrepareAndFinalizeNaiveDPEPModular
    orig_prepare = cls.prepare

    def _prepare(self, *args, **kwargs):
        prev = getattr(_tls, "fe", None)
        _tls.fe = self.fused_experts
        try:
            return orig_mk_prepare(self, *args, **kwargs)
        finally:
            _tls.fe = prev

    def _quantize_and_setup_dispatch(a1, quant_config, defer_input_quant=False):
        if not getattr(_tls, "fp8", False):
            return orig_quant(a1, quant_config, defer_input_quant)
        q, s = mxfp8_quant(a1)
        # bf16 views: same bytes, a dtype every all-gather backend (PyNccl, aiter custom AG, symm-mem) takes
        return q.view(torch.bfloat16), [s.view(torch.uint8).view(torch.bfloat16)], None

    def _use(self, a1, apply_router_weight_on_input, defer_input_quant):
        fe = getattr(_tls, "fe", None)
        if (fe is None or not defer_input_quant or apply_router_weight_on_input
                or getattr(self, "_lora_context", None) is not None or a1.dim() != 2
                or a1.dtype != torch.bfloat16 or a1.shape[1] % (2 * _G) != 0 or not _experts_ok(fe)):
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
        if not sizes or sizes[group.rank_in_group] != a1.shape[0]:
            return None
        bound = max(_MIN, int(os.environ.get("AITER_BF16_FP8_MOE_BOUND", "256")))
        return list(sizes) if sum(sizes) >= bound else None

    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input, quant_config,
                defer_input_quant=False):
        sizes = _use(self, a1, apply_router_weight_on_input, defer_input_quant)
        if sizes is None:
            return orig_prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                                apply_router_weight_on_input, quant_config, defer_input_quant)
        _tls.fp8 = True
        try:
            a1q, a1q_scale, extra, ids, weights = orig_prepare(
                self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input,
                quant_config, defer_input_quant)
        finally:
            _tls.fp8 = False
        f = _aiter_fns()
        q = a1q.view(f["fp8"])
        s = a1q_scale.view(torch.uint8).view(f["e8m0"])
        if _logged["n"] < 3:
            _logged["n"] += 1
            sys.stderr.write(f"[d_fp8_dispatch] pid {os.getpid()}: sizes {sizes}, a1 {tuple(a1.shape)} {a1.dtype} -> "
                             f"a1q {tuple(q.shape)} {q.dtype}, scale {tuple(s.shape)} {s.dtype}, capturing "
                             f"{torch.cuda.is_current_stream_capturing()}\n")
        return q, s, extra, ids, weights

    impl._prepare = _prepare
    m._quantize_and_setup_dispatch = _quantize_and_setup_dispatch
    cls.prepare = prepare
    sys.stderr.write(f"[d_fp8_dispatch] patched {_TARGET} in pid {os.getpid()} (min tokens {_MIN}, a4w4_dsv4 "
                     f"{_A4W4_DSV4}, p_fp4_dispatch {_P_FP4})\n")


if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[d_fp8_dispatch] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
