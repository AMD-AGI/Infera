"""p_fp4_dispatch.py with a runtime-M quant kernel (instr/mxfp4_quant_rt.py): no Triton recompile per token count (11-29, AUS).

DSV4.1 prefill runs MoE as DP2 with AllGather+ReduceScatter (MoEPrepareAndFinalizeNaiveDPEPModular + AiterMxfp4Experts,
a4w4 = quant_config.use_mxfp4_w4a16 + VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4, the FlyDSL kernel quantizing to MXFP4 inline).
The all-gather of the bf16 hidden states (10,240 B/token) is about half of P's MoE communication. Here prepare()
quantizes them to MXFP4 first (2,560 B + 160 B of E8M0 scales per token), all-gathers that, and dequantizes back to bf16
(instr/mxfp4_dequant.py) before the experts, which then quantize inline exactly as before. Handing the FP4 tensors to
the kernel directly is not safe: its prequantized FlyDSL path expects expert-sorted, shuffled scales.

Numerics (scripts/fp4_doublequant_test.py, 11-27): MXFP4 values survive dequant -> requant unchanged with either aiter
quant routine, so the experts see the values of a single quantization with the pre-quant routine. aiter's Triton
dynamic_mxfp4_quant is used (relative error 0.159 vs 0.174 for the hip per_1x32 quant on activation-like data).

Loaded through p_fp4_dispatch.pth; does nothing unless VPD_P_FP4_DISPATCH=1. Token window: VPD_P_FP4_MIN_TOKENS
(default 129) to VPD_P_FP4_MAX_TOKENS (default unlimited), counted over all DP ranks.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_P_FP4_DISPATCH2") == "1"
_MIN = int(os.environ.get("VPD_P_FP4_MIN_TOKENS", "129"))
_MAX = int(os.environ.get("VPD_P_FP4_MAX_TOKENS", str(1 << 62)))
_A4W4_DSV4 = os.environ.get("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4") == "1"
_TARGET = "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep"
_tls = threading.local()
_logged = {"n": 0}


def _tokens_ok(n_local):
    from vllm.forward_context import get_forward_context

    try:
        sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
    except Exception:  # noqa: BLE001
        return False
    total = sum(sizes) if sizes else n_local
    return _MIN <= total <= _MAX


def _patch(m):
    from mxfp4_dequant import mxfp4_to_bf16

    orig_quant = m._quantize_and_setup_dispatch
    cls = m.MoEPrepareAndFinalizeNaiveDPEPModular
    orig_prepare = cls.prepare

    def _quantize_and_setup_dispatch(a1, quant_config, defer_input_quant=False):
        if not getattr(_tls, "fp4", False):
            return orig_quant(a1, quant_config, defer_input_quant)
        import torch
        from mxfp4_quant_rt import dynamic_mxfp4_quant

        n, k = a1.shape
        q, s = dynamic_mxfp4_quant(a1)
        q = q.view(torch.uint8)
        s = s[:n, : k // 32].contiguous().view(torch.uint8)
        _tls.bf16 = a1.dtype
        if _logged["n"] < 3:
            _logged["n"] += 1
            sys.stderr.write(f"[p_fp4_dispatch2] pid {os.getpid()}: a1 {tuple(a1.shape)} {a1.dtype} -> q {tuple(q.shape)}, "
                             f"scale {tuple(s.shape)}\n")
        return q.view(a1.dtype), [s.view(a1.dtype)], None

    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input, quant_config,
                defer_input_quant=False):
        use = (
            defer_input_quant
            and (quant_config.use_mxfp4_w4a4 or (quant_config.use_mxfp4_w4a16 and _A4W4_DSV4))
            and getattr(self, "_lora_context", None) is None
            and not apply_router_weight_on_input
            and a1.shape[-1] % 32 == 0
            and _tokens_ok(a1.shape[0])
        )
        if not use:
            return orig_prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                                apply_router_weight_on_input, quant_config, defer_input_quant)
        _tls.fp4 = True
        try:
            a1q, a1q_scale, extra, ids, weights = orig_prepare(
                self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input,
                quant_config, defer_input_quant)
        finally:
            _tls.fp4 = False
        import torch

        x = mxfp4_to_bf16(a1q.view(torch.uint8), a1q_scale.view(torch.uint8), low_first=True)
        return x.to(_tls.bf16), None, extra, ids, weights

    m._quantize_and_setup_dispatch = _quantize_and_setup_dispatch
    cls.prepare = prepare
    sys.stderr.write(f"[p_fp4_dispatch2] patched {_TARGET} in pid {os.getpid()} (tokens {_MIN}..{_MAX}, "
                     f"a4w4_dsv4 {_A4W4_DSV4})\n")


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
                    sys.stderr.write(f"[p_fp4_dispatch2] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
