"""Prefill MoE dispatch as an MXFP4 all-gather that the a4w4 experts consume as is: p_fp4_dispatch2 without the
dequant -> requant round trip (11-30, cluster B).

DSV4.1 prefill runs MoE as DP2 AllGather + ReduceScatter (MoEPrepareAndFinalizeNaiveDPEPModular + AiterMxfp4Experts,
a4w4 = quant_config.use_mxfp4_w4a16 + VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4, gate_mode SEPARATED, q_dtype_a fp4x2).
p_fp4_dispatch2 quantizes the local rows to MXFP4 (instr/mxfp4_quant_rt.py, aiter's Triton dynamic_mxfp4_quant),
all-gathers FP4 + E8M0, dequantizes back to bf16 (instr/mxfp4_dequant.py) and aiter quantizes that bf16 again. In
a07/b04's prefill profiles the round trip is _mxfp4_to_bf16_kernel ~2.5% + aiter's own quant (per_1x32_mx_quant_hip,
dynamic_per_group_scaled_quant_kernel<.., fp4>) ~0.8% of P GPU time, plus a gathered bf16 activation buffer.

What aiter does with it (aiter/fused_moe.py, 9c1d45c2): above 512 tokens the tuned dsv41 rows are non-inline-quant
GEMM1s (flydsl_mxmoe_g1_a4w4_{32,64,128}x..., the profile's gemm1_a4w4_port_fp4_..._cached_sep_...; only the BM16
"_f16in" rows for <= 512 tokens read bf16 directly). For those, fused_moe_2stages sets metadata.prequant (Opus aux
path, block_m != 16, a_dtype fp4) and quantizes with fused_dynamic_mxfp4_quant_moe_sort = per_1x32_mx_quant_hip
(per-token E8M0, unshuffled) + mxfp4_moe_sort_hip (expert-sorted, shuffled scale layout). When hidden_states is
already fp4x2 with an a1_scale it takes the "already quantized ... FP4 dispatch" branch instead: no quant, only
mxfp4_moe_sort_fwd(a1_scale) = the same mxfp4_moe_sort_hip, and _mxfp4_a4w4_stage1_fw hands A and the sorted scales to
GEMM1 as prequantized. So the experts want exactly what the all-gather carries: (M, H/2) fp4x2 + per-token (M, H/32)
E8M0, row-major; the sort/shuffle is aiter's. (p_fp4_dispatch2's note that this is unsafe predates checking this.)

Here prepare() quantizes and all-gathers as p_fp4_dispatch2 does and returns the gathered fp4x2 + e8m0 as a1q /
a1q_scale (rocm_aiter_fused_experts already doubles hidden_size for fp4x2 input and passes a1q_scale as a1_scale).
One vLLM fix-up: the modular kernel takes K from a1q.size(-1), which is H/2 for packed FP4, and sizes the experts'
output (and the combine buffer) from it; AiterMxfp4Experts.moe_problem_size is wrapped to report 2*K for fp4x2 input
(MoRI's own fp4 path, which doubles in workspace_shapes instead, is left alone).

Numerics (scripts/p_fp4_passthrough_test.py, 11-30). instr/mxfp4_dequant.py decodes E2M1 code 3 (1.5) as 2.0
(`mag - 1` for mag 2..3), so p_fp4_dispatch(2) has been feeding the experts every element in the 1.25-1.75 x scale
bin (12.6% of activation-like values) inflated by 1/3: activation rel. error 0.155 vs 0.147 for the same MXFP4 decoded
correctly, MoE output 0.145 rel. away from this path. The earlier "value-preserving, rel. error 0.159 vs 0.174" checks
used that same decoder as the reference. With a correct decode the round trip IS value- and code-preserving (aiter's
hip requant of the decoded Triton MXFP4 returns the same codes, and the same scales except all-zero blocks), so the
GEMM1 A bytes here are identical to "Triton quant -> AG -> correct dequant -> aiter quant" and the MoE output matches
it within the experts' own run-to-run noise (GEMM2 accumulates with atomics: two identical calls differ by rel.
~1e-3). So vs c14 this changes numerics: it removes the decode bug (the experts see the Triton quant's values, rel.
error 0.147; aiter's own hip quant of the raw bf16 would give 0.153).

Mode per MoE call, decided from dp_metadata's per-rank sizes (identical on both ranks, so the collectives always
match) and static config: the passthrough when the experts are AiterMxfp4Experts with use_mxfp4_w4a4_dsv4 (SiLU,
w4a16, not MoRI, no static a1 scale; found through FusedMoEKernelModularImpl.__init__, which tags the prepare/finalize
with its experts, so it also works when p_moe_chunk2 calls prepare per chunk without mk._prepare), the dispatch group
is AgRsAll2AllManager with 2 ranks, not capturing a graph (prefill runs eager), and tokens over both ranks (the
chunk's, under p_moe_chunk2) in max(513, VPD_P_FP4_PASS_MIN_TOKENS)..VPD_P_FP4_MAX_TOKENS; otherwise the stock bf16
path (<= 512 tokens the all-gather is a few MB). Composes with p_fp8_combine (combine untouched) and p_moe_chunk2.
Replaces p_fp4_dispatch / p_fp4_dispatch2 (stays off if either is enabled in the process). Loaded through
p_fp4_passthrough.pth; does nothing unless VPD_P_FP4_PASSTHROUGH=1. Needs mxfp4_quant_rt mounted.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_P_FP4_PASSTHROUGH") == "1"
_MAX = int(os.environ.get("VPD_P_FP4_MAX_TOKENS", str(1 << 62)))
# <= 512 tokens aiter's dsv41 rows are BM16 inline-quant GEMM1s that read bf16 (an fp4 input gets the row rejected).
_PASS_MIN = max(513, int(os.environ.get("VPD_P_FP4_PASS_MIN_TOKENS", "513")))
# Test hook only (scripts/p_fp4_passthrough_test.py): True = p_fp4_dispatch2's quant -> AG -> mxfp4_dequant instead.
_DEQ = False
_A4W4_DSV4 = os.environ.get("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4") == "1"
_TARGET = "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep"
_tls = threading.local()
_st = {"n_pass": 0, "n_deq": 0, "n_stock": 0, "logged": 0, "skip": 0, "fe_patched": False}
_find_guard = threading.local()


def _experts_ok(fe, quant_config):
    """Static per experts object: do these experts take aiter's prequantized fp4x2 input? Cached on the object."""
    if fe is None:
        return False
    ok = getattr(fe, "_vpd_pfp4p_ok", None)
    if ok is not None:
        return ok and fe.quant_config is quant_config
    ok, why = False, ""
    try:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterMxfp4Experts

        qc, mc = fe.quant_config, fe.moe_config
        if not isinstance(fe, AiterMxfp4Experts):
            why = f"experts {type(fe).__name__}"
        elif not qc.use_mxfp4_w4a16 or qc.use_mxfp4_w4a4:
            why = "not w4a16"
        elif not getattr(mc, "use_mxfp4_w4a4_dsv4", False):
            why = "not use_mxfp4_w4a4_dsv4 (a8w4)"
        elif getattr(mc, "use_mori_epv1_kernels", False):
            why = "MoRI"
        elif mc.activation != MoEActivation.SILU:
            why = f"activation {mc.activation}"
        elif qc.a1_scale is not None:
            why = "static a1 scale"
        else:
            ok = True
            _patch_experts(type(fe))
    except Exception as e:  # noqa: BLE001
        why = repr(e)
    try:
        fe._vpd_pfp4p_ok = ok
    except Exception:  # noqa: BLE001
        pass
    if not ok and _st["skip"] < 3:
        _st["skip"] += 1
        sys.stderr.write(f"[p_fp4_passthrough] pid {os.getpid()}: no passthrough for these experts ({why})\n")
    return ok and fe.quant_config is quant_config


def _patch_experts(cls):
    """moe_problem_size reports the logical hidden size (2 x packed bytes) for fp4x2 activations."""
    if _st["fe_patched"] or getattr(cls, "_vpd_pfp4p_patched", False):
        return
    import torch

    fp4 = torch.float4_e2m1fn_x2
    orig = cls.moe_problem_size

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        E, M, N, K, topk = orig(self, a1, w1, w2, topk_ids)
        if a1.dtype == fp4 and not getattr(self.moe_config, "use_mori_epv1_kernels", False):
            K *= 2
        return E, M, N, K, topk

    cls.moe_problem_size = moe_problem_size
    cls._vpd_pfp4p_patched = True
    _st["fe_patched"] = True
    sys.stderr.write(f"[p_fp4_passthrough] patched {cls.__module__}.{cls.__name__}.moe_problem_size (fp4x2 K x2) in pid "
                     f"{os.getpid()}\n")


def _mode(self, a1, apply_router_weight_on_input, quant_config, defer_input_quant):
    """('pass', sizes) or (None, reason); every input is identical on both ranks, so both take the same branch."""
    import torch

    if (not defer_input_quant or apply_router_weight_on_input or getattr(self, "_lora_context", None) is not None
            or a1.dim() != 2 or a1.dtype != torch.bfloat16 or a1.shape[-1] % 64 != 0):
        return None, "shape/flags"
    if not (quant_config.use_mxfp4_w4a4 or (quant_config.use_mxfp4_w4a16 and _A4W4_DSV4)):
        return None, "quant"
    from vllm.distributed import get_ep_group
    from vllm.forward_context import get_forward_context

    try:
        sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
    except Exception:  # noqa: BLE001
        return None, "dp_metadata"
    total = sum(sizes) if sizes else a1.shape[0]
    if not (_PASS_MIN <= total <= _MAX):
        return None, "tokens"
    if torch.cuda.is_current_stream_capturing() or not _experts_ok(getattr(self, "_vpd_fe", None), quant_config):
        return None, "experts/capture"
    try:
        mgr = get_ep_group().device_communicator.all2all_manager
        if type(mgr).__name__ != "AgRsAll2AllManager":
            return None, "all2all"
        group = mgr._get_comm_group(self.is_sequence_parallel)
        if group.world_size != 2 or not sizes or len(sizes) != 2 or sizes[group.rank_in_group] != a1.shape[0]:
            return None, "group/sizes"
    except Exception:  # noqa: BLE001
        return None, "group"
    return ("deq" if _DEQ else "pass"), list(sizes)


def _patch(m):
    import torch
    from mxfp4_quant_rt import dynamic_mxfp4_quant

    mk = m.mk
    impl = mk.FusedMoEKernelModularImpl
    orig_init = impl.__init__
    orig_quant = m._quantize_and_setup_dispatch
    cls = m.MoEPrepareAndFinalizeNaiveDPEPModular
    orig_prepare = cls.prepare
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        pf = getattr(self, "prepare_finalize", None)
        if isinstance(pf, cls):  # prepare() needs the experts; p_moe_chunk2 calls pf.prepare without mk._prepare
            pf._vpd_fe = getattr(self, "fused_experts", None)

    def _quantize_and_setup_dispatch(a1, quant_config, defer_input_quant=False):
        if not getattr(_tls, "fp4", False):
            return orig_quant(a1, quant_config, defer_input_quant)
        n, k = a1.shape
        if n == 0:
            q = torch.empty((0, k // 2), dtype=torch.uint8, device=a1.device)
            s = torch.empty((0, k // 32), dtype=torch.uint8, device=a1.device)
        else:
            q, s = dynamic_mxfp4_quant(a1)
            q, s = q.view(torch.uint8), s.view(torch.uint8)
        # bf16 views: same bytes, a dtype every all-gather backend takes
        return q.view(torch.bfloat16), [s.view(torch.bfloat16)], None

    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input, quant_config,
                defer_input_quant=False):
        mode, sizes = _mode(self, a1, apply_router_weight_on_input, quant_config, defer_input_quant)
        if mode is None:
            _st["n_stock"] += 1
            return orig_prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                                apply_router_weight_on_input, quant_config, defer_input_quant)
        _tls.fp4 = True
        try:
            a1q, a1q_scale, extra, ids, weights = orig_prepare(
                self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input,
                quant_config, defer_input_quant)
        finally:
            _tls.fp4 = False
        q = a1q.view(torch.uint8)
        s = a1q_scale.view(torch.uint8)
        if mode == "pass":
            _st["n_pass"] += 1
            q, s = q.view(fp4), s.view(e8m0)
        else:
            from mxfp4_dequant import mxfp4_to_bf16

            _st["n_deq"] += 1
            q, s = mxfp4_to_bf16(q, s, low_first=True).to(a1.dtype), None
        if _st["logged"] < 3:
            _st["logged"] += 1
            sys.stderr.write(f"[p_fp4_passthrough] pid {os.getpid()}: mode {mode} sizes {sizes}, a1 {tuple(a1.shape)} "
                             f"{a1.dtype} -> a1q {tuple(q.shape)} {q.dtype}, scale "
                             f"{None if s is None else (tuple(s.shape), s.dtype)}\n")
        return q, s, extra, ids, weights

    impl.__init__ = __init__
    m._quantize_and_setup_dispatch = _quantize_and_setup_dispatch
    cls.prepare = prepare
    sys.stderr.write(f"[p_fp4_passthrough] patched {_TARGET} (+ FusedMoEKernelModularImpl.__init__) in pid {os.getpid()} "
                     f"(tokens {_PASS_MIN}..{_MAX}, a4w4_dsv4 {_A4W4_DSV4})\n")


_d2 = sys.modules.get("p_fp4_dispatch2")
if _ON and (os.environ.get("VPD_P_FP4_DISPATCH2") == "1" or os.environ.get("VPD_P_FP4_DISPATCH") == "1"
            or (_d2 is not None and getattr(_d2, "_ON", False))):
    sys.stderr.write(f"[p_fp4_passthrough] pid {os.getpid()}: VPD_P_FP4_DISPATCH(2) is on in this process; "
                     f"p_fp4_passthrough stays off (it replaces them, enable only one)\n")
    _ON = False

if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET or getattr(_find_guard, "on", False):
                return None
            _find_guard.on = True  # other hooks on this module that ask every finder must not re-enter this one
            try:
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                else:
                    return None
            finally:
                _find_guard.on = False
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[p_fp4_passthrough] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
