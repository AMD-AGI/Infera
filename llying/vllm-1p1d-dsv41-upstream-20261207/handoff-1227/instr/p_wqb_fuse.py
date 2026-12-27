"""Prefill wq_b GEMM writes the attention's fp8 q directly (RoPE + q_scale + e4m3 in the GEMM epilogue) (12-05, crusoe;
analysis/p-wqb-fusion.zh-CN.md, follow-up of dense-gemm-tuning #5.1 / AUS p-wqb-qnorm-fusion option (b)).

What. P (TP1 / DP2, 64 heads x 512 per rank, plain fp8 KV + aiter sparse MLA, eager) per full layer today (k39 = k02 on):
  qr [M, 1280] bf16 -> mxfp8_e4m3_quantize -> wq_b FlyDSL mxpsh GEMM (flydsl_mxpsh_128x256x128_..._wb32x32, fp32 acc)
  -> q [M, 32768] bf16 (2 GiB at M = 32768, 1.38 ms/layer in the k95 trace) -> KV-only insert (k02) -> Gluon
  `_sparse_mla_fp8` Q_RAW variant (aiter#7997, k02): reads the 2 GiB bf16 q and does RoPE + * 1/q_scale + e4m3 itself
  (vllm#67800: +~0.25 ms/layer at 32K tokens vs the native fp8-q kernel).
Here the GEMM's epilogue (a vendored copy of aiter 0.1.29's mxscale_preshuffle.py with an added fp8 "q8rope" epilogue,
instr/vendor/flydsl-mxpsh-q8rope/, built by its mkvendor.py) does, per output, exactly the stock
GEMM(bf16 store) -> fusedDeepseekV4FullCacheKernel Q-store chain: fp32 acc -> bf16 (RNE) -> fp32 -> GPT-J RoPE on head
columns 448..511 (fma(x, cos, x_partner * +-sin), cos | sin of the row's position) -> * q_scale_inv -> +-448 -> e4m3,
and writes q as fp8 [M, 32768] (1 GiB). The KV half becomes the KV-only insert, and the attention runs the image's
native fp8-q `_sparse_mla_fp8` (p_smla_rope hands an fp8 q to the original function). Saves the 1 GiB of q stores, the
1 GiB of q reads and the Q_RAW in-kernel RoPE / cast.

Hooks (import hook on vllm.models.deepseek_v41.amd.rocm, like p_smla_rope; install order does not matter):
  - DeepseekV41ROCMAiterMLAAttention.forward: records (layer, positions) in a thread-local for the call.
  - DeepseekV41ROCMAiterMLAAttention._wq_b_proj (all three q paths: _forward_csa2_full / _forward_csa2_reindex /
    _prepare_and_attn): on a real step (metadata dict) of >= VPD_P_WQB_FUSE_MIN_TOKENS (2048) tokens of a plain-fp8,
    aiter-sparse-MLA, non-PCP layer on gfx950, not capturing, whose wq_b is the 32x32-block MXFP8 FlyDSL linear
    (weight_preshuffled set) and whose tuned aiter row for this M is a plain mxpsh kernel (split-K 1, no prefetch), with
    a bf16 2-D qr, fp32 [*, 64] cos_sin_cache and a 1-element fp32 q_scale_inv: mxfp8_e4m3_quantize(qr) (the stock op's
    quant) + the vendored GEMM with the same tile row -> fp8 [M, 32768]. Anything else: the original method (bf16 q).
  - DeepseekV41ROCMAiterMLAAttention._fused_qnorm_rope_kv_insert (wraps whatever is installed, e.g. p_smla_rope's): an fp8
    q (only our hook produces one before this call) -> fused_deepseek_v4_kv_rope_insert (the KV branch k02 already uses,
    bit-identical cache) and q returned as is. bf16 q: the wrapped method.
  The cos | sin rows of the step's positions ([M, 64] fp32, 8 MiB at 32k) are gathered once per forward context and
  cos_sin_cache. The profile run (metadata None) compiles the kernel once on 128 rows (VPD_P_WQB_FUSE_WARM=0: on the
  first real step instead). If the fused call raises, the stock bf16 q is computed, and the hook stays off for the rest
  of the process (no collectives in either path: a per-rank fallback cannot desynchronize DP).

Numerics: q codes equal the stock fp8 q for the 448 nope columns of every head (same bf16 rounding, multiply, saturating
RNE cast); RoPE columns use the stock op's fma order -- expected bit-equal, at worst rare 1-code (e4m3 step) differences
(the unit test measures it). vs k39 (k02 raw-q kernel) both are "~1e-8 of q codes one step away" class -> GATE=1.
Env: VPD_P_WQB_FUSE=1 (on; prefill only, set it in P_ENV_X), VPD_P_WQB_FUSE_MIN_TOKENS (2048), VPD_P_WQB_FUSE_PACK
(0 = byte stores, 1 = dword stores through a 4x4 lane transpose; default 0, the unit test picks), VPD_P_WQB_FUSE_WARM
(1), VPD_P_WQB_FUSE_VENDOR (vendor dir; else /opt/vpd/flydsl-mxpsh-q8rope, else the w/ path),
VPD_P_WQB_FUSE_ANY_BASE=1 (skip the installed-aiter blob check). Loaded through p_wqb_fuse.pth.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_P_WQB_FUSE") == "1"
_MIN = max(1, int(os.environ.get("VPD_P_WQB_FUSE_MIN_TOKENS", "2048")))
_PACK = int(os.environ.get("VPD_P_WQB_FUSE_PACK", "0"))
_WARM = os.environ.get("VPD_P_WQB_FUSE_WARM", "1") == "1"
_ANY_BASE = os.environ.get("VPD_P_WQB_FUSE_ANY_BASE") == "1"
_TARGET = "vllm.models.deepseek_v41.amd.rocm"
_W_VENDOR = "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr/vendor/flydsl-mxpsh-q8rope"
_VENDORS = [p for p in (os.environ.get("VPD_P_WQB_FUSE_VENDOR"), "/opt/vpd/flydsl-mxpsh-q8rope", _W_VENDOR) if p]
_KMOD = "aiter.ops.flydsl.kernels.gemm.mxscale_preshuffle"
_KFILE = "mxscale_preshuffle_q8rope.py"
_BASE_BLOB = "22993d47330f5066da430663f73f2a9b3320b454"  # aiter 0.1.29 kernels/gemm/mxscale_preshuffle.py (image)
_VEND_BLOB = "761c17fff549b63183918c81e503888f23d4dfd5"  # mkvendor.py output
_HEAD_DIM, _ROPE_START, _CS_W = 512, 448, 64
_lock = threading.Lock()
_find_guard = threading.local()
_tl = threading.local()
# k: None = not tried, False = unusable, else dict(exe, run, ptr, cfg, scales, parse)
_st = {"k": None, "src": "", "broken": False, "warmed": False, "n_fused": 0, "n_insert": 0, "n_small": 0,
       "n_other": 0, "why": set(), "logged": 0, "cs": (None, {}), "tiles": {}}


def _log(msg):
    sys.stderr.write(f"[p_wqb_fuse] {msg}\n")


def _blob(path):
    import hashlib

    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _load_kernel():
    import importlib
    import importlib.util

    inst = importlib.import_module(_KMOD)
    b = _blob(inst.__file__)
    if b != _BASE_BLOB:
        msg = f"installed {inst.__file__} is blob {b[:10]}, not the vendored copy's base {_BASE_BLOB[:10]}"
        if not _ANY_BASE:
            raise RuntimeError(msg + " (VPD_P_WQB_FUSE_ANY_BASE=1 to load anyway)")
        _log(f"pid {os.getpid()}: {msg}; loading anyway")
    vdir = next((d for d in _VENDORS if os.path.isfile(os.path.join(d, _KFILE))), None)
    if vdir is None:
        raise RuntimeError(f"no {_KFILE} in {_VENDORS}")
    path = os.path.join(vdir, _KFILE)
    b = _blob(path)
    if b != _VEND_BLOB:
        raise RuntimeError(f"{path} is blob {b[:10]}, not {_VEND_BLOB[:10]} (rebuild with mkvendor.py and update)")
    name = "_vpd_mxpsh_q8rope"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # The copy's imports are absolute; a package context also covers any relative import FlyDSL re-executes.
    mod.__package__ = "aiter.ops.flydsl.kernels.gemm"
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    import flydsl.compiler as flyc
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        MXFP8_ROW_SCALES_BY_W_SCALE_BLOCK,
        parse_kernel_name,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config

    # as aiter's _gemm_exe does for launch_gemm
    exe = flyc.jit(mod.launch_gemm_epi.func)
    return dict(exe=exe, run=_run_compiled, ptr=ptr_arg, cfg=get_mxscale_bpreshuffle_config,
                scales=dict(MXFP8_ROW_SCALES_BY_W_SCALE_BLOCK["32x32"]), parse=parse_kernel_name, mod=mod), vdir


def kernel():
    """The loaded vendored kernel bundle, or None (logged once)."""
    k = _st["k"]
    if k is None:
        with _lock:
            if _st["k"] is None:
                try:
                    _st["k"], _st["src"] = _load_kernel()
                    _log(f"pid {os.getpid()}: q8rope wq_b GEMM from {_st['src']} (pack {_PACK})")
                except Exception as e:  # noqa: BLE001
                    _st["k"] = False
                    _log(f"pid {os.getpid()}: vendored q8rope GEMM not usable ({e!r}); wq_b keeps the bf16 q")
            k = _st["k"]
    return k or None


def tile(M, N, K):
    """The stock op's tuned aiter row for (M, N, K, 32x32) as parse_kernel_name's dict if it is a plain mxpsh kernel
    the q8 epilogue supports, else None (cached)."""
    key = (M, N, K)
    t = _st["tiles"].get(key, 0)
    if t != 0:
        return t
    k = kernel()
    t = None
    if k is not None:
        row = k["cfg"](M, N, K, "32x32")
        if row is not None and str(row["libtype"]) == "flydsl" and str(row["kernelId"]) == "mxfp8":
            p = k["parse"](str(row["kernelName"]))
            if (p is not None and (p["a_dtype"], p["b_dtype"]) == ("fp8", "fp8") and p["split_k"] == 1
                    and not p["fused_split_k"] and not p["prefetch"] and not p["b_nt"] and p["tile_m"] != 16):
                waves = min(4, p["tile_n"] // 16)
                cw = p["tile_n"] // waves
                if _ROPE_START % cw == 0 and _HEAD_DIM % cw == 0 and N % p["tile_n"] == 0 and K % p["tile_k"] == 0:
                    t = p
    if len(_st["tiles"]) < 256:
        _st["tiles"][key] = t
    return t


def gemm_q8(x_q, x_scale, w_pre, w_scale, cs_rows, q_scale_inv, p, epi="q8rope", pack=None):
    """out[M, N] fp8 = q8 epilogue of x_q @ w_pre^T with the tuned tile p (rows chunked like _aiter_gemm)."""
    import torch

    k = kernel()
    if k is None or p is None:
        raise ValueError(f"q8 GEMM unavailable (kernel {k is not None}, tile {p})")
    pack = _PACK if pack is None else pack
    M, K = x_q.shape
    N = w_pre.shape[0]
    out = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x_q.device)
    st = torch.cuda.current_stream()
    sc = k["scales"]
    spec = (N, K, p["tile_m"], p["tile_n"], p["tile_k"], "fp8", "bf16", "fp8", 1, -1, -1, -1, -1, -1, -1,
            p["waves_per_eu"], p["xcd_swizzle"], 1, sc["a_scale_block"], sc["b_scale_block"], False,
            sc["a_scale_layout"], sc["b_scale_layout"], epi, int(pack))
    rows = (1 << 31) // max(K, N)
    wp, wsp, qp = k["ptr"](w_pre), k["ptr"](w_scale), k["ptr"](q_scale_inv)
    for m0 in range(0, M, rows):
        m1 = min(M, m0 + rows)
        k["run"](k["exe"], k["ptr"](out[m0:m1]), k["ptr"](x_q[m0:m1]), wp, k["ptr"](x_scale[m0:m1]), wsp,
                 k["ptr"](cs_rows[m0:m1]), qp, m1 - m0, N, st, *spec, specialization_key=spec)
    return out


def cs_rows_for(cos_sin_cache, positions):
    """[M, 64] fp32 cos | sin rows of `positions`, gathered once per forward context and cache."""
    ctx = None
    try:
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
    except Exception:  # noqa: BLE001
        pass
    key = (cos_sin_cache.data_ptr(), positions.data_ptr(), positions.shape[0])
    c_obj, d = _st["cs"]
    if ctx is None or c_obj is not ctx:
        d = {}
        _st["cs"] = (ctx, d)
    t = d.get(key) if ctx is not None else None
    if t is None:
        t = cos_sin_cache.index_select(0, positions).contiguous()
        if ctx is not None:
            d[key] = t
    return t


def _md():
    """This step's attention metadata (None outside a forward context); the unit test replaces it."""
    try:
        from vllm.forward_context import get_forward_context

        return get_forward_context().attn_metadata
    except Exception:  # noqa: BLE001
        return None


def _why_not(m, self, qr, qr_scale, positions, attn_metadata):
    """None if this call may run the fused GEMM, else the reason (cheap tests first)."""
    import torch

    if _st["broken"]:
        return "off after a failure"
    if qr_scale is not None or not isinstance(qr, torch.Tensor) or qr.dim() != 2:
        return "qr not a plain 2-D tensor"
    if qr.shape[0] < _MIN:
        return "small"
    if positions is None:
        return "no positions (not called from forward)"
    if not isinstance(attn_metadata, dict):
        return "no metadata (profile / dummy run)"
    if not (getattr(self, "_plain_fp8_kv", False) and getattr(self, "_use_aiter_sparse_mla", False)):
        return "not plain fp8 KV + aiter sparse MLA"
    if getattr(self, "use_pcp", False) or getattr(self, "accepts_unnormed_unroped_query", False):
        return "PCP / interleaved q"
    if not getattr(m, "_ON_GFX950", False):
        return "not gfx950"
    if torch.cuda.is_current_stream_capturing():
        return "capturing"
    M, K = qr.shape
    if qr.dtype != torch.bfloat16 or not qr.is_contiguous():
        return f"qr {tuple(qr.shape)} {qr.dtype}"
    if positions.dtype != torch.int64 or tuple(positions.shape) != (M,) or not positions.is_contiguous():
        return "positions"
    lin = getattr(self, "wq_b", None)
    w = getattr(lin, "weight", None)
    wpre = getattr(lin, "weight_preshuffled", None)
    ws = getattr(lin, "weight_scale", None)
    if w is None or wpre is None or ws is None or getattr(lin, "bias", None) is not None:
        return "wq_b is not the preshuffled MXFP8 FlyDSL linear"
    N = wpre.shape[0]
    if (wpre.dtype != torch.float8_e4m3fn or tuple(wpre.shape) != (N, K) or ws.element_size() != 1
            or tuple(ws.shape) != (N // 32, K // 32) or not ws.is_contiguous() or not wpre.is_contiguous()):
        return f"wq_b {tuple(wpre.shape)} {wpre.dtype} scale {tuple(ws.shape)}"
    if getattr(self, "head_dim", 0) != _HEAD_DIM or N != self.n_local_heads * _HEAD_DIM:
        return f"N {N} != heads x 512"
    cs = getattr(getattr(self, "rotary_emb", None), "cos_sin_cache", None)
    if cs is None or cs.dtype != torch.float32 or cs.dim() != 2 or cs.shape[1] != _CS_W or not cs.is_contiguous():
        return "cos_sin_cache"
    qsi = getattr(self, "_flashinfer_fp8_q_scale_inv", None)
    if qsi is None or qsi.numel() != 1 or qsi.dtype != torch.float32:
        return "q_scale_inv"
    md = attn_metadata.get(self.swa_cache_layer.prefix)
    cache = self.swa_cache_layer.kv_cache
    if md is None or cache is None or cache.dtype != torch.float8_e4m3fn or cache.dim() != 3:
        return "swa cache / metadata"
    if kernel() is None:
        return "no vendored kernel"
    if tile(M, N, K) is None:
        return f"tuned row for M {M} is not a plain mxpsh kernel"
    return None


def fused_q(self, qr, positions):
    """The fused wq_b of layer `self` on bf16 qr: fp8 [M, n_heads * 512]."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    lin = self.wq_b
    M, K = qr.shape
    N = lin.weight_preshuffled.shape[0]
    x_q, x_scale = mxfp8_e4m3_quantize(qr)
    cs = cs_rows_for(self.rotary_emb.cos_sin_cache, positions)
    return gemm_q8(x_q, x_scale, lin.weight_preshuffled, lin.weight_scale, cs, self._flashinfer_fp8_q_scale_inv,
                   tile(M, N, K))


def _warm(self, qr, positions):
    """Compile the kernel of this M's tile on 128 rows during the profile run (no result kept, ~no memory)."""
    import torch

    _st["warmed"] = True
    try:
        lin = getattr(self, "wq_b", None)
        wpre = getattr(lin, "weight_preshuffled", None)
        cs = getattr(getattr(self, "rotary_emb", None), "cos_sin_cache", None)
        qsi = getattr(self, "_flashinfer_fp8_q_scale_inv", None)
        if (wpre is None or cs is None or qsi is None or positions is None or qr.dtype != torch.bfloat16
                or kernel() is None):
            return
        M, K = qr.shape
        p = tile(M, wpre.shape[0], K)
        if p is None:
            return
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

        n = min(M, 128)
        x_q, x_scale = mxfp8_e4m3_quantize(qr[:n].contiguous())
        out = gemm_q8(x_q, x_scale, wpre, lin.weight_scale, cs.index_select(0, positions[:n].clamp(min=0)), qsi, p)
        del out
        _log(f"pid {os.getpid()}: compiled the q8rope wq_b GEMM ({p['tile_m']}x{p['tile_n']}x{p['tile_k']} "
             f"w{p['waves_per_eu']} x{p['xcd_swizzle']}, pack {_PACK}) in the profile run (M {M})")
    except Exception as e:  # noqa: BLE001
        _log(f"pid {os.getpid()}: warm-up failed ({e!r}); the first real step compiles (or falls back)")


def _patch(m):
    import functools

    import torch

    cls = m.DeepseekV41ROCMAiterMLAAttention
    orig_fwd = cls.forward
    orig_wqb = cls._wq_b_proj
    inner_insert = cls._fused_qnorm_rope_kv_insert  # p_smla_rope's wrapper if it patched first, else the stock method

    @functools.wraps(orig_fwd)
    def forward(self, positions, hidden_states, *args, **kwargs):
        if getattr(_tl, "layer", None) is self:  # super().forward re-entry
            return orig_fwd(self, positions, hidden_states, *args, **kwargs)
        prev = (getattr(_tl, "layer", None), getattr(_tl, "pos", None))
        _tl.layer, _tl.pos = self, positions
        try:
            return orig_fwd(self, positions, hidden_states, *args, **kwargs)
        finally:
            _tl.layer, _tl.pos = prev

    @functools.wraps(orig_wqb)
    def _wq_b_proj(self, qr, qr_scale=None):
        pos = _tl.pos if getattr(_tl, "layer", None) is self else None
        md = _md()
        why = _why_not(m, self, qr, qr_scale, pos, md)
        if why is not None:
            if why == "small":
                _st["n_small"] += 1
            else:
                _st["n_other"] += 1
                if why.startswith("no metadata") and _WARM and not _st["warmed"] and qr is not None \
                        and getattr(qr, "dim", lambda: 0)() == 2:
                    _warm(self, qr, pos)
                if why not in _st["why"] and len(_st["why"]) < 8:
                    _st["why"].add(why)
                    _log(f"pid {os.getpid()}: {qr.shape[0] if hasattr(qr, 'shape') else '?'}-token wq_b keeps the "
                         f"bf16 q ({why})")
            return orig_wqb(self, qr, qr_scale)
        try:
            q = fused_q(self, qr, pos)
        except Exception as e:  # noqa: BLE001
            _st["broken"] = True
            _log(f"pid {os.getpid()}: fused wq_b failed on qr {tuple(qr.shape)} ({e!r}); this call and the rest of "
                 f"the process use the stock bf16 q")
            return orig_wqb(self, qr, qr_scale)
        _st["n_fused"] += 1
        n = _st["n_fused"]
        if _st["logged"] < 2 or n in (1000, 100000):
            _st["logged"] += 1
            _log(f"pid {os.getpid()}: fused wq_b call {n}: qr {tuple(qr.shape)} -> fp8 q {tuple(q.shape)} "
                 f"(kv-only inserts {_st['n_insert']}, small {_st['n_small']}, other stock {_st['n_other']})")
        return q

    @functools.wraps(inner_insert)
    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        if q.dtype != torch.float8_e4m3fn or not isinstance(attn_metadata, dict):
            return inner_insert(self, q, kv, positions, attn_metadata)
        # q is our fused GEMM's (RoPE'd, scaled, e4m3): only the KV half remains (the branch p_smla_rope uses).
        md = attn_metadata[self.swa_cache_layer.prefix]
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv.contiguous(), self.swa_cache_layer.kv_cache, md.slot_mapping, positions, self.rotary_emb.cos_sin_cache,
            md.block_size, self._flashinfer_fp8_kv_scale, False)
        _st["n_insert"] += 1
        return q

    forward._vpd_orig = orig_fwd
    _wq_b_proj._vpd_orig = orig_wqb
    _fused_qnorm_rope_kv_insert._vpd_orig = inner_insert
    _fused_qnorm_rope_kv_insert._vpd_wqb = True
    cls.forward = forward
    cls._wq_b_proj = _wq_b_proj
    cls._fused_qnorm_rope_kv_insert = _fused_qnorm_rope_kv_insert
    _log(f"patched {_TARGET}.DeepseekV41ROCMAiterMLAAttention.forward + _wq_b_proj + _fused_qnorm_rope_kv_insert "
         f"(over {getattr(inner_insert, '__module__', '?')}) in pid {os.getpid()} (>= {_MIN} tokens, pack {_PACK}; "
         f"kernel loads on first use)")


def _late_patch():
    """The target was imported before this module (no import hook fired): patch it now."""
    mod = sys.modules.get(_TARGET)
    if mod is not None and not hasattr(mod.DeepseekV41ROCMAiterMLAAttention._wq_b_proj, "_vpd_orig"):
        _patch(mod)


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
                orig_exec_module(module)  # runs the other hooks' patches (e.g. p_smla_rope) first
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
    if _TARGET in sys.modules:
        _late_patch()
