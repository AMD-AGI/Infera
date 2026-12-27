"""KF overlay5 shim: routed MoE experts (Forge dsv41_moe_experts_decode, HEAD 97b6aa9), for the offline tool3 A/B.

Same conventions as ab_overlay4/sitecustomize.py (KFOV_OPS op name "moe", entry from
$KFOV_ROOT/src/dsv41_moe_experts_decode/moe_decode.py, hit(key) counters, original outside the covered shapes), with ONE
difference the sitecustomize must honour: load the entry with this module's load_entry(path), not the generic
_load_entry, e.g.

    import _ov_moe
    ...  in _activate():  if "moe" in _OPS: _ENTRY["moe"] = _ov_moe.load_entry(os.path.join(_ROOT, "src", *_ov_moe.RUN))
    ...  _SITES[_ov_moe.MODULE] = ("moe", lambda m: _ov_moe.patch(m, _ENTRY["moe"], _hit))

Production call site (image sglang 5d521f0d2a, read in research/sgl5d5):
  DeepseekV2MoE experts -> Mxfp4MoEMethod._apply_aiter (layers/quantization/mxfp4.py:1732, expert_mask =
  dispatcher.expert_mask_gpu, gate_mode interleave) -> AiterRunnerCore.run (layers/moe/moe_runner/aiter.py:180), which
  does `from aiter.fused_moe import fused_moe` AT EVERY CALL (aiter.py:204) and calls it with keywords only
  (aiter.py:336; moe_sorting_dispatch_policy 2, swiglu_limit, quant_dtype_a fp8 for the V4.1 MXFP8 activations,
  output= when zero_copy_context publishes one). AiterRunnerCore.__init__ runs sglang's
  apply_aiter_small_moe_sort_patch (kernels/ops/moe/moe_sorting_small.py:799), which REPLACES aiter.fused_moe.fused_moe
  with a functools.wraps wrapper (the "functools-wrapped" fused_moe of the earlier capture) plus _moe_sorting_impl /
  fused_dynamic_mxfp8_quant_moe_sort wrappers. So the function the model calls is the attribute `fused_moe` of
  sys.modules["aiter.fused_moe"] at call time; patch() replaces that attribute (before or after sglang's wrapper,
  both orders work: sglang's wrapper only sets ContextVars around the call; its one-launch small sort requires
  expert_mask is None (moe_sorting_small.py:572), so under EP4 it passes through and the commit path loses nothing).

Why a custom loader: the commit edits four modules (aiter.fused_moe, aiter.ops.flydsl.kernels.{mixed_moe_gemm_2stage,
mixed_moe_gemm_2stage_common, mxfp4_gemm2}) and its entry resolves them from the checkout under the image's names. The
commit's mixed_moe_gemm_2stage.py changes EVERY FlyDSL stage-1 compile (pad_gx_xcd=True, pad_min_tokens,
clamp_gy_local=True, unguarded), and its fused_moe.py takes the DSv4.1 EP4 shape onto commit-only code at any row count
(_is_dsv41_ep_a8w4 has no row bound), so running the checkout for everything would not be the original outside the
measured rows. load_entry() therefore keeps BOTH copies in one process:
  1. import the image's four modules first (so torch.ops.aiter.fused_moe_ is registered with the image's body);
  2. hide them from sys.modules, exec the entry (its finder imports the checkout's four), keep those module objects;
  3. remove the entry's meta-path finder and put the image's four back into sys.modules and their parent packages;
  4. point the checkout module's global fused_moe_ at its raw Python body (aiter's torch_compile_guard returns, for a
     second module defining an already-registered op name, a wrapper that dispatches torch.ops.aiter.fused_moe_, i.e.
     the image's body: jit/utils/torch_guard.py:345). load_entry fails loudly if the body cannot be extracted.
A covered call runs the commit's fused_moe (the function the entry's entry() calls, with the production keywords
instead of the entry's fixed ones) with the checkout's four modules swapped into sys.modules and their parent packages
for the duration of the call: the commit and moe_kernels import the kernel modules lazily by name at call / compile
time (moe_kernels.py:811,899; mxfp4_gemm2_kernels.py:48), and the compile caches live in the kernel modules
(functools.cache per module object), so each side compiles and runs its own kernels. Everything else calls the
function that was there before (sglang's wrapper or the image's fused_moe).

Covered (route "commit", hit key moe_R<R>): every condition of classify(): DSv4.1 EP4 routed experts exactly as the
Forge workset (kit/build/ops/op_moe.py) and the production call: hidden bf16 [R, 5120] contiguous with
R = 24 * B, B in MEASURED_B (the D engine's graph buckets <= 40: 4 DP ranks x 6 verify rows x bucket), w1 fp4x2
[96, 4608, 2560] and w2 fp4x2 [96, 5120, 1152] marked is_shuffled, topk_ids int32 [R, 6], topk_weight fp32 [R, 6],
expert_mask [384], activation Silu, quant_type per_1x32, w1/w2 scales, policy 2, swiglu_limit 10, gate interleave,
quant_dtype_a fp8, no a1/a2 scale, bias, padding, num_local_tokens, scatter, shared expert or no_combine; output=None
or a tensor (output= was never exercised by the Forge workset: UNVERIFIED there). Anything else -> the original
(hit key moe_orig_<reason>): prefill / tool3 context build (R > 960), graph buckets > 40, eager rows that are not a
measured bucket, the DSpark draft MoE (32 local of 128 experts, top-3), unknown keywords.
KFOV_MOE_ROWS=<comma list> replaces the covered row set (default: the 21 measured rows).
KFOV_MOE_CHECK=1 (debug, eager calls only, never during graph capture): also runs the original on the same inputs and
records SNR(original, commit) in INFO; hit moe_check_lt<gate> when it is under SNR_GATE_DB (the Forge gate, 30 dB;
stage 2 is an atomic bf16 epilogue on both sides, so equality is not expected: incumbent eager-vs-eager 41-68 dB).
Counters run in Python, i.e. at eager warmup / graph capture, not per graph replay. Deletes nothing.
"""
import functools
import importlib
import importlib.util
import inspect
import os
import sys

RUN = ("dsv41_moe_experts_decode", "moe_decode.py")
MODULE = "aiter.fused_moe"
OP = "moe"
EDITABLE = (   # the entry's _install_checkout_modules order
    "aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common",
    "aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage",
    "aiter.ops.flydsl.kernels.mxfp4_gemm2",
    "aiter.fused_moe",
)
E_ALL, E_LOC, TOPK, H, I = 384, 96, 6, 5120, 2304
W1_SHAPE, W2_SHAPE = (E_LOC, 2 * I, H // 2), (E_LOC, H, I // 2)
ROWS_PER_BUCKET = 4 * 6   # DP ranks x verify rows per request (DP padding MAX_LEN: every rank pads to the bucket)
MEASURED_B = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 40)   # op_moe BUCKETS_S + _M
SNR_GATE_DB = 30.0   # op_moe GATE_DB (and the graph guard bar, GUARD_EQUALS_GATE)


def _rows_from_env():
    v = os.environ.get("KFOV_MOE_ROWS", "").replace(" ", "")
    if v:
        return frozenset(int(x) for x in v.split(",") if x)
    return frozenset(ROWS_PER_BUCKET * b for b in MEASURED_B)


COVERED_ROWS = _rows_from_env()
CHECK = os.environ.get("KFOV_MOE_CHECK", "0") == "1"

# keyword -> value the commit path requires ("present" values are checked in classify)
_DEFAULT_ONLY = {   # must be absent or equal to this (aiter fused_moe defaults / what production passes)
    "doweight_stage1": False, "a1_scale": None, "a2_scale": None, "block_size_M": None, "num_local_tokens": None,
    "dtype": None, "hidden_pad": 0, "intermediate_pad": 0, "bias1": None, "bias2": None, "splitk": 0, "beta": None,
    "linear_beta": None, "shared_w1": None, "shared_w2": None, "shared_w1_scale": None, "shared_w2_scale": None,
    "shared_expert_id": -1, "stage2_scatter": None, "quant_type_a": None, "quant_dtype_a2": None,
    "clamp_shared": True, "herd_topk": 0, "herd_routed_scaling_factor": 1.0, "no_combine": False,
}
_REQUIRED = ("expert_mask", "activation", "quant_type", "w1_scale", "w2_scale", "moe_sorting_dispatch_policy",
             "swiglu_limit", "gate_mode", "quant_dtype_a")
_PASS = ("output",)

INFO = {"mode": None, "new_shared_modules": [], "check_min_snr_db": None, "check_n": 0}
_STATE = {}


# ---------------------------------------------------------------- loading (both copies in one process)
def _parent(name):
    p, _, c = name.rpartition(".")
    return sys.modules[p], c


def _raw_body(f, ck_globals):
    """The Python body behind aiter's torch_compile_guard wrapper_custom (closure variable `func`)."""
    try:
        func = inspect.getclosurevars(f).nonlocals.get("func")
    except (TypeError, ValueError):
        return None
    if callable(func) and getattr(func, "__name__", "") == "fused_moe_" and func.__globals__ is ck_globals:
        return func
    return None


def load_entry(path, name="_kfov_moe"):
    """Exec the Forge entry at `path` with the image's four modules kept as the process default (see docstring)."""
    if "entry" in _STATE:
        return _STATE["entry"]
    root = os.path.dirname(os.path.abspath(path))
    import torch
    pre_registered = hasattr(torch.ops.aiter, "fused_moe_") if "aiter.fused_moe" not in sys.modules else None
    img = {n: importlib.import_module(n) for n in EDITABLE}   # image copies (no-op if already imported)
    for n, mod in img.items():
        if os.path.abspath(mod.__file__).startswith(root + os.sep):
            raise RuntimeError(f"kfov moe: {n} already resolves to the checkout ({mod.__file__}); load_entry must run "
                               "before anything else loads the moe entry")
    for n in EDITABLE:
        del sys.modules[n]   # hide (module objects are kept in `img`)
    before = set(sys.modules)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        ent = importlib.util.module_from_spec(spec)
        sys.modules[name] = ent
        spec.loader.exec_module(ent)
        ck = {n: sys.modules[n] for n in EDITABLE}
    finally:
        sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != name]   # the entry's checkout finder
        for n, mod in img.items():
            sys.modules[n] = mod
            p, c = _parent(n)
            setattr(p, c, mod)
    for n, mod in ck.items():
        if mod is img[n] or not os.path.abspath(mod.__file__).startswith(root + os.sep):
            raise RuntimeError(f"kfov moe: checkout {n} resolved to {mod.__file__}, not under {root}")
    ckfm = ck["aiter.fused_moe"]
    if ent.fused_moe is not ckfm.fused_moe:
        raise RuntimeError("kfov moe: entry.fused_moe is not the checkout's fused_moe")
    raw = _raw_body(ckfm.fused_moe_, ckfm.__dict__)
    if raw is None:
        raise RuntimeError("kfov moe: cannot extract the checkout's fused_moe_ body from aiter's torch_compile_guard "
                           "wrapper; the commit path would dispatch to the image's registered op")
    ckfm._kfov_guarded_fused_moe_ = ckfm.fused_moe_
    ckfm.fused_moe_ = raw
    INFO["new_shared_modules"] = sorted(set(sys.modules) - before - set(EDITABLE) - {name})
    INFO["op_registered_before_image"] = pre_registered
    INFO["mode"] = "dual"
    _STATE.update(entry=ent, img=img, ck=ck, root=root,
                  swap=[(n,) + _parent(n) + (ck[n], img[n]) for n in EDITABLE])
    return ent


class _Swap:
    """Checkout's four modules in sys.modules (and parent package attributes) for the duration of a call."""
    __slots__ = ("saved",)

    def __enter__(self):
        mods = sys.modules
        saved = []
        for n, p, c, ckm, _ in _STATE["swap"]:
            saved.append((n, p, c, mods.get(n), getattr(p, c, None)))
            mods[n] = ckm
            setattr(p, c, ckm)
        self.saved = saved
        return self

    def __exit__(self, *exc):
        mods = sys.modules
        for n, p, c, m, a in reversed(self.saved):
            mods[n] = m
            setattr(p, c, a)
        return False


# ---------------------------------------------------------------- routing
def constants():
    """The aiter enums / dtypes the production call passes (image objects; shared by both copies)."""
    if "const" not in _STATE:
        from aiter import ActivationType, QuantType, dtypes
        from aiter.ops.flydsl.moe_common import GateMode
        _STATE["const"] = dict(fp4x2=dtypes.fp4x2, fp8=dtypes.fp8, per_1x32=QuantType.per_1x32,
                               silu=ActivationType.Silu, interleave=GateMode.INTERLEAVE.value, GateMode=GateMode)
    return _STATE["const"]


def _gate_value(gm, GateMode):
    try:
        return GateMode(gm).value
    except (ValueError, TypeError):
        return None


def _is_default(v, d):
    if d is None or v is None:
        return v is d
    return not hasattr(v, "shape") and type(v) is type(d) and v == d


def classify(hidden_states, w1, w2, topk_weight, topk_ids, args, kwargs, k, rows=None):
    """None if the call is one the commit was measured on (route commit), else a short fallback reason."""
    import torch
    rows = COVERED_ROWS if rows is None else rows
    if args:
        return "posargs"
    for key in kwargs:
        if key not in _DEFAULT_ONLY and key not in _REQUIRED and key not in _PASS:
            return f"kw_{key}"
    for key, dflt in _DEFAULT_ONLY.items():
        if key in kwargs and not _is_default(kwargs[key], dflt):
            return f"kw_{key}"
    for key in _REQUIRED:
        if kwargs.get(key) is None:
            return f"no_{key}"
    hs = hidden_states
    if not isinstance(hs, torch.Tensor) or hs.dtype != torch.bfloat16 or hs.dim() != 2 or hs.shape[1] != H:
        return "hidden"
    if not hs.is_contiguous():
        return "hidden_layout"
    R = hs.shape[0]
    if R not in rows:
        return "rows"
    if w1.dtype != k["fp4x2"] or w2.dtype != k["fp4x2"]:
        return "w_dtype"
    if tuple(w1.shape) != W1_SHAPE or tuple(w2.shape) != W2_SHAPE:
        return "w_shape"   # incl. the DSpark draft MoE (32 local experts)
    if not (getattr(w1, "is_shuffled", False) and getattr(w2, "is_shuffled", False)):
        return "w_unshuffled"
    if (topk_ids.dtype != torch.int32 or tuple(topk_ids.shape) != (R, TOPK) or not topk_ids.is_contiguous()
            or topk_weight.dtype != torch.float32 or tuple(topk_weight.shape) != (R, TOPK)
            or not topk_weight.is_contiguous()):
        return "topk"
    em = kwargs["expert_mask"]
    if em.numel() != E_ALL or em.dtype != torch.int32:
        return "expert_mask"
    if kwargs["activation"] != k["silu"] or kwargs["quant_type"] != k["per_1x32"]:
        return "act_quant"
    if kwargs["quant_dtype_a"] != k["fp8"]:
        return "quant_dtype_a"
    if _gate_value(kwargs["gate_mode"], k["GateMode"]) != k["interleave"]:
        return "gate_mode"
    if kwargs["moe_sorting_dispatch_policy"] != 2:
        return "sort_policy"
    if float(kwargs["swiglu_limit"]) != 10.0:
        return "swiglu_limit"
    out = kwargs.get("output")
    if out is not None and (tuple(out.shape) != (R, H) or out.dtype != torch.bfloat16):
        return "output"
    return None


def _snr_db(ref, out):
    import torch
    ref, out = ref.float(), out.float()
    n = (ref - out).pow(2).sum().item()
    return 99.0 if n == 0 else 10.0 * torch.log10(ref.pow(2).sum() / n).item()


def patch(m, E, hit):
    """m: the image's aiter.fused_moe (sys.modules at the site hook); E: the entry from load_entry; hit(key): counter."""
    if _STATE.get("entry") is not E or m is not _STATE["img"]["aiter.fused_moe"]:
        raise RuntimeError("kfov moe: patch() needs the entry from _ov_moe.load_entry and the image's aiter.fused_moe "
                           "(the generic entry loader installs the checkout under the image name: no original left)")
    if getattr(m, "_kfov_moe_patched", False):
        return
    orig = m.fused_moe
    commit = E.fused_moe   # the commit's dispatch (what E.entry calls)
    k = constants()
    import torch

    @functools.wraps(orig)
    def fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, *args, **kwargs):
        why = classify(hidden_states, w1, w2, topk_weight, topk_ids, args, kwargs, k)
        if why is not None:
            hit(f"moe_orig_{why}")
            return orig(hidden_states, w1, w2, topk_weight, topk_ids, *args, **kwargs)
        hit(f"moe_R{hidden_states.shape[0]}")
        with _Swap():
            out = commit(hidden_states, w1, w2, topk_weight, topk_ids, **kwargs)
        if CHECK and not torch.cuda.is_current_stream_capturing():
            ref = orig(hidden_states, w1, w2, topk_weight, topk_ids,
                       **{kk: v for kk, v in kwargs.items() if kk != "output"})
            snr = _snr_db(ref, out)
            INFO["check_n"] += 1
            if INFO["check_min_snr_db"] is None or snr < INFO["check_min_snr_db"]:
                INFO["check_min_snr_db"] = snr
            if snr < SNR_GATE_DB:
                hit(f"moe_check_lt{int(SNR_GATE_DB)}")
        return out

    fused_moe._kfov_orig = orig
    m.fused_moe = fused_moe
    m._kfov_moe_patched = True
