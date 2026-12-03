"""Prefill sparse MLA takes the raw bf16 Q and applies its RoPE + fp8 cast itself: vllm#67800 (open) + ROCm/aiter#7997
(branch gluon-sparse-mla-fused-q-rope, b7c8a1cc) for our 9c1d45c2 snapshot / aiter 0.1.29 (12-02, AUS;
analysis/p-smla-rope.zh-CN.md, vllm-feature-survey #6).

What. P runs `--kv-cache-dtype fp8_e4m3` (plain per-tensor fp8 rows) with VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True,
TP1 / DP2, 64 heads x 512 per rank, eager. Every layer, every step:
  DeepseekV4Attention._fused_qnorm_rope_kv_insert (deepseek_v41/attention.py, per-tensor fp8 branch) ->
    fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert: reads bf16 q [N, 64, 512], GPT-J RoPE on columns
    448..511, * 1 / q_scale, writes an fp8 q [N, 64, 512] (and inserts the KV row) -- an HBM-bound pass over all of Q;
  forward_mqa -> _forward_prefill_aiter / _forward_decode -> _aiter_sparse_mla -> _plain_fp8_sparse_mla
    (deepseek_v4/amd/rocm.py) -> rocm_aiter_ops.triton_sparse_mla_fwd -> aiter sparse_mla_fwd (gfx950 Gluon
    `_sparse_mla_fp8`, fp8 dots, inverse-RoPE + MXFP8 store) reading that fp8 q.
aiter#7997 lets `_sparse_mla_fp8` take the raw bf16 q (q_rope_positions / q_rope_cos_sin_cache): it rotates and casts it
in registers on its Q load, so only a KV-only insert (fused_deepseek_v4_kv_rope_insert, the same KV branch of the same
kernel, already used by the PCP path) remains. PR (DEP8 MI355X, 32K tokens/rank): Q pass 748 -> 24 us, attention
+245 us, 355-422 us saved per layer (isolated kernels); not bit-exact (~1e-8 of q codes one e4m3 step away).

Here, as an import hook on vllm.models.deepseek_v41.amd.rocm (no image rebuild):
  - DeepseekV41ROCMAiterMLAAttention._fused_qnorm_rope_kv_insert: on a real step (metadata dict) of
    >= VPD_P_SMLA_ROPE_MIN_TOKENS (default 2048 = the PR's VLLM_ROCM_FUSE_Q_ROPE_MIN_TOKENS) tokens of a plain-fp8,
    aiter-sparse-MLA, non-PCP layer on gfx950, not capturing, with every shape / dtype the fused kernel requires, it
    runs the KV-only insert and returns q unchanged (bf16) -- vllm#67800's attention.py change. Anything else: the
    original method.
  - the module's `_plain_fp8_sparse_mla` (the name _aiter_sparse_mla calls): a bf16 q (only this hook produces one; the
    stock fp8 branch always returns fp8 q) goes to aiter#7997's sparse_mla_fwd with q_rope_positions = positions and
    q_rope_cos_sin_cache = layer.rotary_emb.cos_sin_cache (vllm#67800's deepseek_v4/amd/rocm.py change; the call is
    the one rocm_aiter_ops.triton_sparse_mla_fwd makes, minus FlyDSL, which the PR skips for these calls). Decode
    rows of a mixed step take the same branch (one dtype per step, as in the PR). fp8 q: the original function.
    If the fused call raises, q is made fp8 by the stock op in Q-only mode (empty slot_mapping, as the PCP branch
    does), the original function runs, and the hook stays off for the rest of the process.
  - aiter side: the image's aiter 0.1.29 has no q_rope_* (if the installed sparse_mla_fwd has them, it is used as is).
    instr/vendor/aiter7997-b7c8a1cc/ holds the PR's two files verbatim (SOURCE.txt). They are loaded under private
    module names (_vpd_aiter7997_*), NOT over the image's aiter: every other sparse MLA call (decode container, small
    prefill steps, DSpark) keeps the installed kernel. Loaded only if the installed two files are byte-identical to the
    PR's base (git blob ids below; VPD_P_SMLA_ROPE_ANY_BASE=1 skips that check) and the vendored files are the PR's.
    Vendor dir: VPD_P_SMLA_ROPE_VENDOR, else /opt/vpd/aiter7997-b7c8a1cc (arms/k02 mounts it), else the w/ path.

Not changed from the PR: threshold on the step's total token count (q.shape[0]); no new vLLM env vars (ours are VPD_*).
Gluon compiles the raw-q variants (SWA-only / two lists) on the first >= 2048-token step of each worker (no warm-up
here: the profile/dummy runs have no metadata). Attention has no collectives, so a per-rank fallback cannot
desynchronize DP. Loaded through p_smla_rope.pth; does nothing unless VPD_P_SMLA_ROPE=1. Prefill only: set it in
P_ENV_X, never on decode.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_P_SMLA_ROPE") == "1"
_MIN = max(1, int(os.environ.get("VPD_P_SMLA_ROPE_MIN_TOKENS", "2048")))
_ANY_BASE = os.environ.get("VPD_P_SMLA_ROPE_ANY_BASE") == "1"
_TARGET = "vllm.models.deepseek_v41.amd.rocm"
_W_VENDOR = "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr/vendor/aiter7997-b7c8a1cc"
_VENDORS = [p for p in (os.environ.get("VPD_P_SMLA_ROPE_VENDOR"), "/opt/vpd/aiter7997-b7c8a1cc", _W_VENDOR) if p]
_SMLA = "aiter.ops.triton.attention.sparse_mla"
_GLUON = "aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla_fp8"
# module -> (path in the vendor dir, git blob of the PR's base 95d21128 (= aiter 0.1.28.post1 .. 0.1.29), git blob at
# b7c8a1cc). Both files last changed on main in #7429 (11-05) before the PR.
_FILES = {
    _SMLA: ("aiter/ops/triton/attention/sparse_mla.py", "25452413c4fa26f211dc1981f6d1c12d156f0323",
            "19f381d29aac9e07b0e9a4d83ac62655393b7100"),
    _GLUON: ("aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py",
             "f40bee49473afe7d7aad420aa1c45268fb8338d4", "46dff4866dad8eb8d77c533b9ed6e4589a1fb6f9"),
}
_HEADS = (8, 16, 32, 64, 128)
_lock = threading.Lock()
_find_guard = threading.local()
# fwd: None = not tried, False = unusable, else aiter#7997's sparse_mla_fwd
_st = {"fwd": None, "src": "", "broken": False, "n_fused": 0, "n_attn": 0, "n_small": 0, "n_other": 0,
       "why": set(), "logged": 0}


def _log(msg):
    sys.stderr.write(f"[p_smla_rope] {msg}\n")


def _blob(path):
    """git blob id of a file (what `git hash-object` prints)."""
    import hashlib

    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _load_private(name, path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # Gluon's @aggregate dataclasses look their module up in sys.modules
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _load_kernel():
    import importlib
    import inspect

    inst = importlib.import_module(_SMLA)  # also imports the installed Gluon module and every other dependency
    if "q_rope_positions" in inspect.signature(inst.sparse_mla_fwd).parameters:
        return inst.sparse_mla_fwd, f"installed {inst.__file__} (already has q_rope_*)"
    ginst = importlib.import_module(_GLUON)
    for name, mod in ((_SMLA, inst), (_GLUON, ginst)):
        b = _blob(mod.__file__)
        if b != _FILES[name][1]:
            msg = f"installed {mod.__file__} is blob {b[:10]}, not aiter#7997's base {_FILES[name][1][:10]}"
            if not _ANY_BASE:
                raise RuntimeError(msg + " (VPD_P_SMLA_ROPE_ANY_BASE=1 to load anyway)")
            _log(f"pid {os.getpid()}: {msg}; loading anyway (VPD_P_SMLA_ROPE_ANY_BASE=1)")
    vdir = next((d for d in _VENDORS if os.path.isfile(os.path.join(d, _FILES[_SMLA][0]))), None)
    if vdir is None:
        raise RuntimeError(f"no vendored aiter#7997 files in {_VENDORS}")
    paths = {}
    for name, (rel, _base, want) in _FILES.items():
        paths[name] = os.path.join(vdir, rel)
        b = _blob(paths[name])
        if b != want:
            raise RuntimeError(f"{paths[name]} is blob {b[:10]}, not aiter#7997's {want[:10]}")
    gmod = _load_private("_vpd_aiter7997_sparse_mla_fp8", paths[_GLUON])
    # The vendored sparse_mla.py imports _sparse_mla_fp8 from the Gluon module by its aiter name: point that name at
    # the vendored module for the duration of its exec only (the installed one is already in sys.modules, so nothing
    # else imports it meanwhile), then put the installed one back.
    prev = sys.modules.get(_GLUON)
    sys.modules[_GLUON] = gmod
    try:
        smod = _load_private("_vpd_aiter7997_sparse_mla", paths[_SMLA])
    finally:
        if prev is not None:
            sys.modules[_GLUON] = prev
        else:
            sys.modules.pop(_GLUON, None)
    if smod._sparse_mla_fp8 is not gmod._sparse_mla_fp8:
        raise RuntimeError("vendored sparse_mla.py did not bind the vendored Gluon kernel")
    if "q_rope_positions" not in inspect.signature(smod.sparse_mla_fwd).parameters:
        raise RuntimeError("vendored sparse_mla_fwd has no q_rope_positions")
    return smod.sparse_mla_fwd, f"vendored {vdir}"


def kernel():
    """aiter#7997's sparse_mla_fwd, or None (logged once) if it cannot be had in this process."""
    fwd = _st["fwd"]
    if fwd is None:
        with _lock:
            if _st["fwd"] is None:
                try:
                    _st["fwd"], _st["src"] = _load_kernel()
                    _log(f"pid {os.getpid()}: fused Q RoPE sparse_mla_fwd from {_st['src']}")
                except Exception as e:  # noqa: BLE001
                    _st["fwd"] = False
                    _log(f"pid {os.getpid()}: aiter#7997 kernel not usable ({e!r}); prefill keeps the separate Q pass")
            fwd = _st["fwd"]
    return fwd or None


def _why_not(m, self, q, kv, positions, attn_metadata):
    """None if this step's Q may go to the attention kernel raw, else the reason (cheap tests first)."""
    import torch

    if _st["broken"]:
        return "off after a failure"
    if q.dim() != 3 or q.shape[0] < _MIN:
        return "small"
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
    n, h, d = q.shape
    if q.dtype != torch.bfloat16 or d != 512 or h not in _HEADS or not q.is_contiguous():
        return f"q {tuple(q.shape)} {q.dtype}"
    if kv.dtype != torch.bfloat16 or tuple(kv.shape) != (n, 512) or not kv.is_contiguous():
        return f"kv {tuple(kv.shape)} {kv.dtype}"
    if positions.dtype != torch.int64 or tuple(positions.shape) != (n,) or not positions.is_contiguous():
        return "positions"
    cs = getattr(getattr(self, "rotary_emb", None), "cos_sin_cache", None)
    if cs is None or cs.dtype != torch.float32 or cs.dim() != 2 or cs.shape[1] != 64:
        return "cos_sin_cache"
    md = attn_metadata.get(self.swa_cache_layer.prefix)
    cache = self.swa_cache_layer.kv_cache
    if md is None or cache is None or cache.dtype != torch.float8_e4m3fn or cache.dim() != 3:
        return "swa cache / metadata"
    if tuple(cache.shape[1:]) != (md.block_size, 512) or cache.stride(2) != 1:
        return f"swa cache {tuple(cache.shape)}"
    sm = md.slot_mapping
    if sm.dtype != torch.int64 or sm.dim() != 1 or not sm.is_contiguous() or sm.shape[0] > n:
        return "slot_mapping"
    if self._flashinfer_fp8_q_scale.numel() != 1 or self._flashinfer_fp8_kv_scale.numel() != 1:
        return "scales"
    if kernel() is None:
        return "no aiter#7997 kernel"
    return None


def _q_fp8(layer, q, positions, swa_k_cache):
    """The stock Q half on a raw q: the full-cache fp8 op with no rows to insert (as the PCP branch calls it)."""
    import torch

    q8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
        q.contiguous(), torch.zeros((q.shape[0], q.shape[2]), dtype=q.dtype, device=q.device), q8, swa_k_cache,
        positions.new_empty((0,)), positions.contiguous(), layer.rotary_emb.cos_sin_cache,
        layer._flashinfer_fp8_kv_scale, layer._flashinfer_fp8_q_scale_inv, layer.eps, swa_k_cache.shape[1], False)
    return q8


def _patch(m):
    import functools

    import torch

    cls = m.DeepseekV41ROCMAiterMLAAttention
    orig_insert = cls._fused_qnorm_rope_kv_insert  # DeepseekV4Attention's (deepseek_v41/attention.py)
    orig_plain = m._plain_fp8_sparse_mla  # imported from deepseek_v4/amd/rocm.py

    @functools.wraps(orig_insert)
    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        why = _why_not(m, self, q, kv, positions, attn_metadata)
        if why is not None:
            if why == "small":
                _st["n_small"] += 1
            else:
                _st["n_other"] += 1
                if why not in _st["why"] and len(_st["why"]) < 8:
                    _st["why"].add(why)
                    _log(f"pid {os.getpid()}: {q.shape[0]}-token step keeps the separate Q pass ({why})")
            return orig_insert(self, q, kv, positions, attn_metadata)
        md = attn_metadata[self.swa_cache_layer.prefix]
        # vllm#67800: the KV half alone (same kernel branch, same rounding); q stays raw for the attention kernel.
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv, self.swa_cache_layer.kv_cache, md.slot_mapping, positions, self.rotary_emb.cos_sin_cache,
            md.block_size, self._flashinfer_fp8_kv_scale, False)
        _st["n_fused"] += 1
        return q

    @functools.wraps(orig_plain)
    def _plain_fp8_sparse_mla(layer, q, output, swa_k_cache, swa_indices, swa_indptr, compressed_k_cache,
                              topk_indices, topk_indptr, positions=None, output_mxfp8=None):
        if q.dtype != torch.bfloat16:
            return orig_plain(layer, q, output, swa_k_cache, swa_indices, swa_indptr, compressed_k_cache,
                              topk_indices, topk_indptr, positions=positions, output_mxfp8=output_mxfp8)
        # A bf16 q here is raw: only the hook above hands one over.
        fwd = _st["fwd"]
        try:
            if not fwd or positions is None or _st["broken"]:
                raise RuntimeError(f"raw q without kernel / positions, or off (kernel {bool(fwd)}, "
                                   f"off {_st['broken']})")
            cs = layer.rotary_emb.cos_sin_cache
            fwd(q, swa_k_cache, swa_indptr, swa_indices, layer.scale, kv_scale=layer._flashinfer_fp8_kv_scale,
                kv_lora_rank=layer.head_dim, qk_rope_head_dim=0, has_invalid=False, dot_precision="fp8",
                q_scale=layer._flashinfer_fp8_q_scale, out=output, return_lse=False,
                attn_sink=layer.attn_sink[: q.shape[1]], extra_kv=compressed_k_cache, extra_indptr=topk_indptr,
                extra_indices=topk_indices, inv_rope_positions=positions, inv_rope_cos_sin_cache=cs,
                out_mxfp8=output_mxfp8, q_rope_positions=positions, q_rope_cos_sin_cache=cs)
        except Exception as e:  # noqa: BLE001
            _st["broken"] = True
            _log(f"pid {os.getpid()}: fused Q RoPE sparse MLA failed on q {tuple(q.shape)} ({e!r}); this call and the "
                 f"rest of the process use the separate Q pass")
            q8 = _q_fp8(layer, q, positions, swa_k_cache)
            return orig_plain(layer, q8, output, swa_k_cache, swa_indices, swa_indptr, compressed_k_cache,
                              topk_indices, topk_indptr, positions=positions, output_mxfp8=output_mxfp8)
        _st["n_attn"] += 1
        n = _st["n_attn"]
        if _st["logged"] < 2 or n in (1000, 100000):
            _st["logged"] += 1
            _log(f"pid {os.getpid()}: fused Q RoPE sparse MLA call {n}: q {tuple(q.shape)}, extra list "
                 f"{compressed_k_cache is not None}, MXFP8 out {output_mxfp8 is not None} (steps: fused inserts "
                 f"{_st['n_fused']}, small {_st['n_small']}, other stock {_st['n_other']})")
        return None

    _fused_qnorm_rope_kv_insert._vpd_orig = orig_insert
    _plain_fp8_sparse_mla._vpd_orig = orig_plain
    cls._fused_qnorm_rope_kv_insert = _fused_qnorm_rope_kv_insert
    m._plain_fp8_sparse_mla = _plain_fp8_sparse_mla
    _log(f"patched {_TARGET}.DeepseekV41ROCMAiterMLAAttention._fused_qnorm_rope_kv_insert + _plain_fp8_sparse_mla in "
         f"pid {os.getpid()} (steps >= {_MIN} tokens; kernel loads on first use)")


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
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
