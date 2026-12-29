"""Decode MoE on aiter's a4w4 experts with an MXFP4 all-gather handed to them as is, also inside CUDA graphs (12-04,
cluster A; d-step-breakdown #4 option B). p_fp4_passthrough (prefill) for the DECODE leg.

Why: scripts/d_fp4_dispatch_test.py (burst 383073, fp4d1) timed one decode MoE layer (quant + AG + experts, graph,
DP2) at gathered M 1024 / 2048 / 2560: a8w4 + MXFP8 dispatch (today) 658 / 885 / 869 us, a4w4 + MXFP4 dispatch
623 / 707 / 857 us (-36 / -178 / -11); MXFP4-dispatch + a8w4 (d_fp4_dispatch, option A) -15 / -36 / -55. Output rel
diff a4w4 vs option A 0.085 (both see the same MXFP4 activations; a4w4 also runs GEMM2 on MXFP4 intermediates, as P).

Engine side (the arm sets it on the decode leg only): VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 makes every aiter FusedMoE of
the deepseek_v41 model (the target MoE E384 top6 AND the DSpark draft MoE E128 top3) load its MXFP4 weights SEPARATED
and call aiter with q_dtype_a fp4x2 (rocm_aiter_moe.mxfp4_w4a16_extra_kwargs); aiter has tuned a4w4 rows for both
shapes. d_fp8_dispatch / d_fp4_dispatch switch themselves off for these experts (their experts check rejects a4w4).
DSV4.1's decode "mono_decode" kernels require a8w4 but are not used with DP > 1 anyway.

What this module adds: prepare() quantizes the LOCAL rows to MXFP4 (instr/mxfp4_quant_rt.py = aiter's Triton
dynamic_mxfp4_quant, row count as a runtime argument; VPD_D_A4W4_QUANT=hip -> aiter's per_1x32_mx_quant_hip),
all-gathers fp4x2 + E8M0 as bf16 views and returns them as a1q (M, H/2) float4_e2m1fn_x2 / a1q_scale (M, H/32)
float8_e8m0fnu; aiter takes its "already quantized ... FP4 dispatch" branch (scale sort only, no quant). The modular
kernel sizes K from a1q.size(-1) (= H/2 for packed fp4), so AiterMxfp4Experts.moe_problem_size reports 2*K for fp4x2
input (same patch and class flag as p_fp4_passthrough, never applied twice).

Small batches: aiter's a4w4 rows for <= 256 tokens (BM16 "_f16in" GEMM1s) read bf16 only, so calls with fewer than
VPD_D_A4W4_MIN_TOKENS (default 513, as p_fp4_passthrough) gathered tokens keep the stock bf16 all-gather and aiter
quantizes inline (stock vLLM a4w4 behaviour). The decision uses only dp_metadata's per-rank sizes (identical on both
ranks) and static config, so both ranks always take the same collective, eager or captured.

Capture-safe: Python-int sizes, no host syncs, scratch from the caching allocator / graph pool, Triton/HIP kernels,
shape-static branches only (unlike p_fp4_passthrough, no "not while capturing" guard: scripts/d_a4w4_dispatch_test.py
checks graph == eager). Experts are found through FusedMoEKernelModularImpl.__init__ (tags the prepare/finalize).
Loaded through d_a4w4_dispatch.pth; does nothing unless VPD_D_A4W4_DISPATCH=1 AND VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1
in the process; stays off if a prefill fp4 module (VPD_P_FP4_PASSTHROUGH / VPD_P_FP4_DISPATCH(2)) is on.
Optional VPD_D_A4W4_EXPERTS="384,..." restricts it to listed global expert counts (others: stock bf16 dispatch).
Log: one "[d_a4w4_dispatch] patched" line per process, the first calls, counters (fp4 / stock-small / stock-other)
at call counts 1, 100, 10^4, 10^6 and at exit.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_D_A4W4_DISPATCH") == "1"
_A4W4_DSV4 = os.environ.get("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4") == "1"
_MIN = int(os.environ.get("VPD_D_A4W4_MIN_TOKENS", "513"))
_QUANT = os.environ.get("VPD_D_A4W4_QUANT", "triton")
_EXPERTS = frozenset(int(e) for e in os.environ.get("VPD_D_A4W4_EXPERTS", "").replace(",", " ").split())
_ENABLED = True  # test hook
_TARGET = "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep"
_G = 32
_tls = threading.local()
_find_guard = threading.local()
_st = {"n_fp4": 0, "n_small": 0, "n_other": 0, "logged": 0, "skip": 0, "patched": False}


def _log(msg):
    sys.stderr.write(f"[d_a4w4_dispatch] pid {os.getpid()}: {msg}\n")


def _counters(where):
    _log(f"counters ({where}): fp4 passthrough {_st['n_fp4']}, stock bf16 below {_MIN} tokens {_st['n_small']}, "
         f"stock other {_st['n_other']}")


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


def _patch_experts(cls):
    """moe_problem_size reports the logical hidden size (2 x packed bytes) for fp4x2 activations (p_fp4_passthrough's)."""
    if getattr(cls, "_vpd_pfp4p_patched", False):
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
    _log(f"patched {cls.__module__}.{cls.__name__}.moe_problem_size (fp4x2 K x2)")


def experts_ok(fe, quant_config):
    """Static per experts object: aiter a4w4 (dsv4) experts that take prequantized fp4x2? Cached on the object."""
    if fe is None:
        return False
    ok = getattr(fe, "_vpd_da4_ok", None)
    if ok is None:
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
            fe._vpd_da4_ok = ok
        except Exception:  # noqa: BLE001
            pass
        if not ok and _st["skip"] < 3:
            _st["skip"] += 1
            _log(f"no fp4 passthrough for these experts ({why})")
    return ok and fe.quant_config is quant_config


def _mode(self, a1, num_experts, apply_router_weight_on_input, quant_config, defer_input_quant):
    """(mode, sizes): mode 'fp4', 'small' (stock, below the minimum) or None (stock); same on both ranks."""
    import torch

    if (not _ENABLED or not defer_input_quant or apply_router_weight_on_input
            or getattr(self, "_lora_context", None) is not None or a1.dim() != 2 or a1.dtype != torch.bfloat16
            or a1.shape[-1] % (2 * _G) != 0 or (_EXPERTS and num_experts not in _EXPERTS)
            or not experts_ok(getattr(self, "_vpd_da4_fe", None), quant_config)):
        return None, None
    from vllm.distributed import get_ep_group
    from vllm.forward_context import get_forward_context

    try:
        mgr = get_ep_group().device_communicator.all2all_manager
        if type(mgr).__name__ != "AgRsAll2AllManager":
            return None, None
        group = mgr._get_comm_group(self.is_sequence_parallel)
        if group.world_size != 2:
            return None, None
        sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
    except Exception:  # noqa: BLE001
        return None, None
    if not sizes or len(sizes) != 2 or sizes[group.rank_in_group] != a1.shape[0]:
        return None, None
    return ("fp4" if sum(sizes) >= _MIN else "small"), list(sizes)


def _patch(m):
    import torch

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
        if isinstance(pf, cls):
            pf._vpd_da4_fe = getattr(self, "fused_experts", None)

    def _quantize_and_setup_dispatch(a1, quant_config, defer_input_quant=False):
        if not getattr(_tls, "fp4", False):
            return orig_quant(a1, quant_config, defer_input_quant)
        q, s = mxfp4_quant(a1)
        # bf16 views: same bytes, a dtype every all-gather backend takes
        return q.view(torch.bfloat16), [s.view(torch.bfloat16)], None

    def _count(key):
        _st[key] += 1
        n = _st["n_fp4"] + _st["n_small"] + _st["n_other"]
        if n in (1, 100, 10000, 1000000):
            _counters(f"{n} calls")

    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input, quant_config,
                defer_input_quant=False):
        mode, sizes = _mode(self, a1, num_experts, apply_router_weight_on_input, quant_config, defer_input_quant)
        if mode != "fp4":
            _count("n_small" if mode == "small" else "n_other")
            return orig_prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                                apply_router_weight_on_input, quant_config, defer_input_quant)
        _tls.fp4 = True
        try:
            a1q, a1q_scale, extra, ids, weights = orig_prepare(
                self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input,
                quant_config, defer_input_quant)
        finally:
            _tls.fp4 = False
        q = a1q.view(torch.uint8).view(fp4)
        s = a1q_scale.view(torch.uint8).view(e8m0)
        _count("n_fp4")
        if _st["logged"] < 3:
            _st["logged"] += 1
            _log(f"sizes {sizes}, E {num_experts}, a1 {tuple(a1.shape)} {a1.dtype} -> a1q {tuple(q.shape)} {q.dtype}, "
                 f"scale {tuple(s.shape)} {s.dtype}, quant {_QUANT}, capturing "
                 f"{torch.cuda.is_current_stream_capturing()}")
        return q, s, extra, ids, weights

    impl.__init__ = __init__
    m._quantize_and_setup_dispatch = _quantize_and_setup_dispatch
    cls.prepare = prepare
    _st["patched"] = True
    import atexit

    atexit.register(_counters, "exit")
    _log(f"patched {_TARGET} (+ FusedMoEKernelModularImpl.__init__) (min tokens {_MIN}, quant {_QUANT}, experts "
         f"{sorted(_EXPERTS) if _EXPERTS else 'all'})")


if _ON and not _A4W4_DSV4:
    _log("needs VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 in this process (a4w4 experts); staying off")
    _ON = False
if _ON and any(os.environ.get(k) == "1" for k in ("VPD_P_FP4_PASSTHROUGH", "VPD_P_FP4_DISPATCH", "VPD_P_FP4_DISPATCH2")):
    _log("a prefill fp4 dispatch module is on in this process; staying off (decode only)")
    _ON = False
if _ON and _QUANT not in ("triton", "hip"):
    _log(f"VPD_D_A4W4_QUANT={_QUANT!r} unknown (triton|hip); staying off")
    _ON = False
if _ON and _QUANT == "triton":
    try:
        import mxfp4_quant_rt  # noqa: F401  (mounted with EXTRA_INSTR mxfp4_quant_rt)
    except Exception as e:  # noqa: BLE001
        _log(f"mxfp4_quant_rt not importable ({e!r}); using aiter's hip quant")
        _QUANT = "hip"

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
                if _st["patched"]:
                    return
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
