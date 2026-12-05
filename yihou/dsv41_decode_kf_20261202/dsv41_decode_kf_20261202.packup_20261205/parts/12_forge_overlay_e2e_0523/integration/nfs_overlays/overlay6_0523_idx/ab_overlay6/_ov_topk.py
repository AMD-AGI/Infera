"""KF overlay5 shim: MoE router top-k gating ONLY from upstream aiter main 826369e9a (kernel
aiter::topk_gating_kernel_opt_vwave<hip_bfloat16, hip_bfloat16, 384, 1, true, 0, false>), every other aiter op from the
image (aiter 581579ab). For the offline tool3 A/B (dsv41 decode, image v1.0.0-20261201, sglang 5d521f0d2a).

Same conventions as ab_overlay4/sitecustomize.py (KFOV_OPS op name "topk", hit(key) counters, the original outside the
covered calls, a broken overlay fails the run). The "entry" here is not a Forge module but main's JIT module
module_moe_topk built under the different name MD_NAME by build_topk_main.sh (see BUILD_NOTE_topk.md). Hook-up in a
sitecustomize:

    import _ov_topk
    ...  in _activate():  if "topk" in _OPS: _ENTRY["topk"] = _ov_topk.load_entry()      # path: $KFOV_TOPK_SO
    ...  _SITES[_ov_topk.MODULE] = ("topk", lambda m: _ov_topk.patch(m, _ENTRY["topk"], _hit))

Production call site (image sglang 5d521f0d2a, read in research/sgl5d5/python):
  DeepseekV2MoE.forward (models/deepseek_v2.py:1223) -> _hip_moe.forward_gate -> rocm_dsv3_router_split_k returns None
  for the DSv4.1 gate in the measured runs (the profile shows no split-K router launch per MoE layer, 40 aiter
  topk_gating calls/step instead) -> self.topk(...) -> select_experts -> biased_topk_jit_kernel_impl
  (layers/moe/topk.py:1634): _use_aiter and scoring_func == "sqrtsoftplus" and no fused shared experts and
  router_logits_partials is None -> `from aiter import topk_gating` AT EVERY CALL (topk.py:1670) and
  topk_gating(topk_weights fp32 [R,6], topk_ids int32 [R,6], gating_output, correction_bias, renormalize,
  routed_scaling_factor, score_func="sqrtsoftplus"). So the function the model calls is the attribute `topk_gating` of
  the `aiter` package at call time; patch() replaces only that attribute (aiter.ops.topk.topk_gating, topk_softplus and
  every aiter-internal caller keep the image function).
  Image kernel per the tool3 kernel tables (measure/results/t3/t3g_b*_l*/kernel_table.json, first-hand):
  topk_gating_kernel_opt<hip_bfloat16, hip_bfloat16, 384, true, 0>, 40 calls/step, 284..314 us/step at B8..B40;
  plus topk_gating_kernel_opt<..., 128, ...> 3 calls/step (~13 us, a 128-expert MoE: NOT covered here, original).

Covered (route "main", hit key "topk"): gating_output 2-D bf16 with 384 routed columns and unit column stride,
correction_bias a bf16 [384] tensor, topk <= 8, num_shared_experts 0, score_func "sqrtsoftplus", routed_scaling_factor
a number, need_renorm True, HERD routing off in the image (AITER_FLYDSL_USE_HERD unset), device arch gfx950, any row
count R >= 1. On exactly that contract main's C++ dispatcher (csrc/include/topk_gating_kernels.cuh, topk_gating_launch)
takes no earlier branch (opt_n is E=64/128 only, the wave32 branches need a 32-lane wave) and launches
topk_gating_kernel_opt_vwave<bf16, bf16, 384, WPT=1, need_renorm, SQRTSOFTPLUS, VEC=false> at every T: the kernel of the
317 -> 203 us/step arm-C measurement. Anything else -> the image's aiter.topk_gating (hit key topk_orig_<reason>).
KFOV_TOPK_CHECK=1 (debug, eager calls only, never during graph capture): also runs the original into fresh buffers and
records in INFO whether ids match exactly / as sets and the max |weight diff|; mismatches add hit topk_check_mismatch.
Counters run in Python, i.e. at eager warmup / graph capture, not per graph replay. Deletes nothing.
"""
import importlib.machinery
import importlib.util
import os
import sys

OP = "topk"
MODULE = "aiter"                    # patch target: the aiter package attribute `topk_gating`
MD_NAME = "module_moe_topk_kfmain"  # PyInit name of the renamed main module (AITER_EXTENSION_NAME at build time)
SO_DEFAULT = f"/cache/aiter_topk_main/jit/{MD_NAME}.so"
MAIN_SHA = "826369e9ab3fd2a52a88239122901512c6e6262d"
IMAGE_AITER_SHA = "581579ab51ca26ddd4a08a6aa6aa983a78aaf276"
NUM_EXPERTS = 384
MAX_TOPK = 8                        # main: vwave branch condition topk <= 8 (MAXK)
ARCH = "gfx950"
CHECK = os.environ.get("KFOV_TOPK_CHECK", "0") == "1"
INFO = {"so": None, "abi_key": None, "core_abi_key": None, "offload_archs": None,
        "check_n": 0, "check_ids_exact_fail": 0, "check_ids_set_fail": 0, "check_max_abs_w": 0.0}


def so_path():
    return os.environ.get("KFOV_TOPK_SO", SO_DEFAULT)


class _Main:
    """Lazy handle on main's renamed module: the .so is dlopen'ed at the first covered call (eager warmup precedes
    sglang's graph capture), so python subprocesses that never route a call never load it."""

    def __init__(self, path):
        self.path = path
        self._mod = None

    def module(self):
        if self._mod is None:
            self._mod = _load_so(self.path)
        return self._mod


def load_entry(path=None):
    """Validates the built module exists (fail loudly: a missing .so must not silently measure the A side)."""
    path = path or so_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(f"kfov topk: {path} missing; run build_topk_main.sh in the image first")
    INFO["so"] = path
    return _Main(path)


def _load_so(path):
    import aiter.jit.core as core   # the image's aiter (581579ab): its module_aiter_core owns aiter_tensor_t
    archs = core._so_offload_archs(path) if hasattr(core, "_so_offload_archs") else None
    INFO["offload_archs"] = sorted(archs) if archs else archs
    if archs is not None and archs and ARCH not in archs:
        raise RuntimeError(f"kfov topk: {path} has device code for {sorted(archs)}, not {ARCH}")
    core_mod = core.get_module("module_aiter_core")
    if hasattr(core, "_so_pybind11_abi_key"):
        mk = core._so_pybind11_abi_key(path)
        ck = core._so_pybind11_abi_key(getattr(core_mod, "__file__", "") or "")
        INFO["abi_key"], INFO["core_abi_key"] = mk, ck
        if not mk or not ck or mk != ck:   # every topk_gating argument is an aiter_tensor_t registered by the core
            raise RuntimeError(f"kfov topk: pybind11 ABI key of {path} ({mk}) != module_aiter_core's ({ck})")
    loader = importlib.machinery.ExtensionFileLoader(MD_NAME, path)
    spec = importlib.util.spec_from_file_location(MD_NAME, path, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    for name in ("topk_gating", "_set_current_hip_stream"):
        if not hasattr(mod, name):
            raise RuntimeError(f"kfov topk: {path} lacks {name}")
    sys.modules["_kfov_" + MD_NAME] = mod   # not under MD_NAME: aiter's get_module must never pick it up
    return mod


_ARCH_OK = {}


def _arch_ok(t):
    import torch
    dev = t.get_device()
    if dev not in _ARCH_OK:
        name = getattr(torch.cuda.get_device_properties(dev), "gcnArchName", "") or ""
        _ARCH_OK[dev] = name.split(":")[0] == ARCH
    return _ARCH_OK[dev]


def classify(gating_output, correction_bias, topk_ids, need_renorm, routed_scaling_factor, score_func,
             num_shared_experts, herd_on, arch_ok):
    """None when the call is covered (main's vwave kernel), else the fallback reason. Pure function of metadata."""
    import torch
    if score_func != "sqrtsoftplus":
        return "score"
    if num_shared_experts != 0:
        return "shared"
    if herd_on:
        return "herd"
    if not isinstance(routed_scaling_factor, (int, float)) or isinstance(routed_scaling_factor, bool):
        return "scale"
    if need_renorm is not True and need_renorm is not False:
        return "renorm_type"
    if not need_renorm:
        return "no_renorm"   # main would launch vwave<..., false, ...>: not the measured instantiation
    if gating_output.dim() != 2 or gating_output.dtype != torch.bfloat16:
        return "gating"
    if gating_output.shape[1] != NUM_EXPERTS:
        return f"e{gating_output.shape[1]}"
    if gating_output.stride(1) != 1 or gating_output.shape[0] < 1:
        return "gating_layout"
    if correction_bias is None or correction_bias.dtype != torch.bfloat16 or correction_bias.numel() != NUM_EXPERTS:
        return "bias"
    if topk_ids.dim() != 2 or not 1 <= topk_ids.shape[1] <= MAX_TOPK:
        return "topk"
    if not arch_ok:
        return "arch"
    return None


def _herd_on():
    t = sys.modules.get("aiter.ops.topk")
    return bool(getattr(t, "_FLYDSL_USE_HERD", False))


def call_main(E, topk_weights, topk_indices, gating_output, correction_bias, need_renorm, routed_scaling_factor,
              score_func, num_shared_experts, num_valid_rows):
    """Exactly what the image's compile_ops(develop=True) wrapper does for topk_gating_fwd, against main's module."""
    import torch
    from aiter.utility.dtypes import torch_to_aiter_pybind as conv
    mod = E.module()
    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    dev = torch.cuda.current_device()
    mod._set_current_hip_stream(raw(dev) if raw is not None else torch.cuda.current_stream(dev).cuda_stream)
    mod.topk_gating(conv(topk_weights), conv(topk_indices), conv(gating_output), conv(correction_bias),
                    bool(need_renorm), float(routed_scaling_factor), score_func, int(num_shared_experts),
                    conv(num_valid_rows) if num_valid_rows is not None else None)


def _check(orig, args, topk_weights, topk_indices, hit):
    import torch
    if torch.cuda.is_current_stream_capturing():
        return
    (g, b, renorm, rsf, sf, ns, nvr) = args
    w0 = torch.empty_like(topk_weights)
    i0 = torch.empty_like(topk_indices)
    orig(w0, i0, g, b, renorm, rsf, sf, ns, *((nvr,) if nvr is not None else ()))
    INFO["check_n"] += 1
    if not torch.equal(i0, topk_indices):
        INFO["check_ids_exact_fail"] += 1
        if not torch.equal(i0.sort(dim=1).values, topk_indices.sort(dim=1).values):
            INFO["check_ids_set_fail"] += 1
            hit("topk_check_mismatch")
    d = (w0.sort(dim=1).values - topk_weights.sort(dim=1).values).abs().max().item() if w0.numel() else 0.0
    INFO["check_max_abs_w"] = max(INFO["check_max_abs_w"], d)


def patch(m, E, hit):
    """m: the image's aiter package; E: load_entry(); hit(key): counter. Replaces m.topk_gating only."""
    orig = m.topk_gating

    def topk_gating(topk_weights, topk_indices, gating_output, correction_bias=None, need_renorm=True,
                    routed_scaling_factor=1.0, score_func="sqrtsoftplus", num_shared_experts=0, num_valid_rows=None):
        why = classify(gating_output, correction_bias, topk_indices, need_renorm, routed_scaling_factor, score_func,
                       num_shared_experts, _herd_on(), True)
        if why is None and not _arch_ok(gating_output):
            why = "arch"
        if why is not None:
            hit(f"topk_orig_{why}")
            # aiter 285579b6 (AKLR v0.5.23 image) has no num_valid_rows parameter (8 params): pass it only when set
            extra = (num_valid_rows,) if num_valid_rows is not None else ()
            return orig(topk_weights, topk_indices, gating_output, correction_bias, need_renorm,
                        routed_scaling_factor, score_func, num_shared_experts, *extra)
        hit("topk")
        call_main(E, topk_weights, topk_indices, gating_output, correction_bias, need_renorm, routed_scaling_factor,
                  score_func, num_shared_experts, num_valid_rows)
        if CHECK:
            _check(orig, (gating_output, correction_bias, need_renorm, routed_scaling_factor, score_func,
                          num_shared_experts, num_valid_rows), topk_weights, topk_indices, hit)

    topk_gating.__doc__ = orig.__doc__
    topk_gating._kfov_main = True
    m._kfov_orig_topk = orig
    m.topk_gating = topk_gating
