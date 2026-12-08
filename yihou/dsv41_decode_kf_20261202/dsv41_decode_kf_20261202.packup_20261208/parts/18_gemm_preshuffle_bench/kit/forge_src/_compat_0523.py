"""ab_overlay6 compat layer for older images (forge2 12-05): the AKLR image lmsysorg/sglang:v0.5.23-rocm10-mi35x (sglang
297e54fd, aiter 285579b6) vs the image the round-3 checkouts were made on (sglang 5d521f0d2a, aiter 581579ab).

apply() runs in sitecustomize._activate BEFORE any Forge entry loads. It only ADDS names that are missing in the image
(nothing that exists is replaced), so on the 1.0 image it is a no-op. What it adds (static check, forge/port0523:
check_imports.py over the round-3 checkouts vs 297e54fd / 285579b6, 12-05):
  sglang.srt.utils.device            (missing in 297e54fd; the mHC checkout imports is_gfx95_supported, is_hip from it)
      -> an alias module of sglang.srt.utils.common (which defines both in 297e54fd)
  aiter.ops.triton.utils.gemm_config_utils.clamp_num_buffers   (GEMM checkout; a gfx1250 Gluon helper, copied from
      aiter 581579ab verbatim)
  aiter.utility.graph_alloc.capture_scoped_cache              (GEMM checkout; aiter 581579ab code, the HIP runtime
      loaded with ctypes because aiter.jit.utils.hip_runtime is missing in 285579b6)
  aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_decode_sparse._pa_decode_sparse_fp8   (smla checkout imports it
      at module level; gfx1250 only, never launched on gfx950) -> a placeholder that raises if launched
unportable() names the ops that cannot run on this image at all (they fail the run if requested):
  indexer  only WITHOUT the private 1.0 top-k stack in the overlay (_kfov_kf10.py, kf10_topk.py, kf10_vendor/; the
           0.5.23-ported checkout uses it): the image's topk_v2.cuh / topk_impl.cuh do not match the checkout's text
           patches (check_cuh_patches.py: 2 of 7 sites per table differ)
  moe      aiter.presorted_moe / aiter.ops.moe_mxfp4_aux names missing in 285579b6 (module-level imports of the
           checkout's aiter/fused_moe.py)
Deletes nothing."""
import importlib
import sys
import types


def _missing(mod, name):
    try:
        m = importlib.import_module(mod)
    except ImportError:
        return None, True
    return m, not hasattr(m, name)


def _has(mod):
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def unportable(ops):
    """{op: reason} for requested ops this image cannot serve (presence checks by find_spec only)."""
    out = {}
    if "indexer" in ops and not _has("sglang.kernels.arch"):
        import os
        vend = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kf10_vendor", "csrc", "deepseek_v4", "topk_v2.cuh")
        if not (_has("_kfov_kf10") and _has("kf10_topk") and os.path.isfile(vend)):
            out["indexer"] = ("sglang.kernels.arch missing and the private 1.0 top-k stack (_kfov_kf10, kf10_topk, "
                              "kf10_vendor) is not in the overlay; topk_v2/topk_impl text patches do not match this image")
    if "moe" in ops and not _has("aiter.presorted_moe"):
        out["moe"] = "aiter.presorted_moe missing (checkout aiter/fused_moe.py needs aiter >= 581579ab internals)"
    return out


def _clamp_num_buffers(num_buffers: int, k_tiles: int, prefetch_all: bool = False) -> int:
    """Clamp the NUM_BUFFERS of a gfx1250 Gluon GEMM to the K tiles of one split. (aiter 581579ab)"""
    return min(num_buffers, k_tiles if prefetch_all else k_tiles + 1)


def _make_capture_scoped_cache():
    import ctypes
    import functools

    import torch

    _rt = []

    def _hip():
        if not _rt:
            _rt.append(ctypes.CDLL("libamdhip64.so"))
        return _rt[0]

    def _target_stream(args):
        for arg in args:
            if isinstance(arg, torch.cuda.Stream):
                return arg.cuda_stream
        device = next((a for a in args if isinstance(a, torch.device)), None)
        if device is None and args and isinstance(args[0], int):
            device = args[0]
        return torch.cuda.current_stream(device).cuda_stream

    def _capture_id(stream):
        status, capture_id = ctypes.c_int(0), ctypes.c_ulonglong(0)
        err = _hip().hipStreamGetCaptureInfo(ctypes.c_void_p(stream), ctypes.byref(status), ctypes.byref(capture_id))
        if err != 0:
            raise RuntimeError(f"hipStreamGetCaptureInfo failed with error {err}")
        return capture_id.value if status.value != 0 else None

    def capture_scoped_cache(fn):
        """aiter 581579ab aiter/utility/graph_alloc.py capture_scoped_cache (functools.cache per graph capture)."""
        cache = {}

        @functools.wraps(fn)
        def wrapper(*args):
            eager = cache.get((None, *args))
            if eager is not None:
                return eager
            key = (_capture_id(_target_stream(args)), *args)
            buf = cache.get(key)
            if buf is None:
                buf = cache[key] = fn(*args)
            return buf

        wrapper.eager_cached = lambda *args: cache.get((None, *args))
        wrapper.cache_clear = cache.clear
        return wrapper

    return capture_scoped_cache


def _unavailable(name):
    def k(*a, **kw):
        raise RuntimeError(f"kfov compat: {name} is a placeholder on this image (gfx1250-only kernel)")
    return k


def flydsl_check():
    """KFOV_FLYDSL_EXPECT=<version>: the flydsl distribution first on sys.path must be that version (the 0.5.23 indexer
    A/B ships flydsl 0.4.2 in both arms via the overlay .pth); fail loudly otherwise. Returns (version, path)."""
    import os
    want = os.environ.get("KFOV_FLYDSL_EXPECT")
    if not want:
        return None
    import importlib.metadata
    import importlib.util
    have = importlib.metadata.version("flydsl")
    spec = importlib.util.find_spec("flydsl")
    where = spec.origin if spec is not None else None
    if have != want:
        raise RuntimeError(f"kfov compat: flydsl {have} at {where}, expected {want} (KFOV_FLYDSL_EXPECT)")
    return have, where


def apply(ops):
    """Add the missing names the requested ops need. Returns a list of what was added."""
    added = []
    fv = flydsl_check()
    if fv:
        added.append(f"flydsl {fv[0]} from {fv[1]}")
    if "mhc" in ops:
        try:
            importlib.import_module("sglang.srt.utils.device")
        except ImportError:
            common = importlib.import_module("sglang.srt.utils.common")
            m = types.ModuleType("sglang.srt.utils.device")
            m.__dict__.update({k: v for k, v in common.__dict__.items() if not k.startswith("__")})
            m.__kfov_compat__ = "alias of sglang.srt.utils.common"
            sys.modules["sglang.srt.utils.device"] = m
            setattr(importlib.import_module("sglang.srt.utils"), "device", m)
            added.append("sglang.srt.utils.device (alias of sglang.srt.utils.common)")
    if "gemm" in ops:
        m, miss = _missing("aiter.ops.triton.utils.gemm_config_utils", "clamp_num_buffers")
        if m is not None and miss:
            m.clamp_num_buffers = _clamp_num_buffers
            added.append("aiter.ops.triton.utils.gemm_config_utils.clamp_num_buffers")
        m, miss = _missing("aiter.utility.graph_alloc", "capture_scoped_cache")
        if m is not None and miss:
            m.capture_scoped_cache = _make_capture_scoped_cache()
            added.append("aiter.utility.graph_alloc.capture_scoped_cache")
    if "smla" in ops:
        mod = "aiter.ops.triton._gluon_kernels.gfx1250.attention.pa_decode_sparse"
        m, miss = _missing(mod, "_pa_decode_sparse_fp8")
        if m is not None and miss:
            m._pa_decode_sparse_fp8 = _unavailable(mod + "._pa_decode_sparse_fp8")
            added.append(mod + "._pa_decode_sparse_fp8 (placeholder)")
    return added
