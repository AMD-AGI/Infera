"""Decode sparse MLA (per-tensor fp8 KV) on aiter's FlyDSL kernel instead of the Triton sparse_mla_fwd: vllm#68996 (open
draft) + ROCm/aiter#8366 (closed unmerged 11-21) for our 9c1d45c2 snapshot (12-01, cluster B; analysis/decode-kernel-
backports.zh-CN.md #2).

What. Our decode runs `--kv-cache-dtype fp8_e4m3` with VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1: every layer's decode
attention is DeepseekV41ROCMAiterMLAAttention._forward_decode -> _aiter_sparse_mla -> _plain_fp8_sparse_mla ->
rocm_aiter_ops.triton_sparse_mla_fwd -> aiter Triton `_sparse_mla_fp8_..._LAZY_LOG2_8_...` (d04 decode profile: 94 us x
43 calls per step = 4.05 ms per step). aiter#8366 adds a FlyDSL gfx950 kernel for exactly this call (fp8 q [T, 64, 512],
e4m3 caches with one shared [1] fp32 scale, ragged int32 SWA list + top-k extra list without -1, [64] sink, inverse-RoPE
+ MXFP8 store); the PR table (MI355X, graph replay, cold MALL) gives 1.16-1.18x at 768-2048 rows (78.5 -> 67.2 us at 768,
104 -> 89.7 at 1024, 154 -> 133 at 1536), ties at 6 rows, loses at 1. vllm#68996 routes the call there when the caller
states a per-row key bound (the kernel stages a row's ids in LDS, at most 1024): decode passes
`decode_swa_width + topk_indices_buffer.shape[1]` (128 + 512 = 640 here).

Here, as an import hook on vllm.models.deepseek_v41.amd.rocm (no image rebuild):
  - DeepseekV41ROCMAiterMLAAttention._forward_decode is wrapped to put that bound in a thread-local for the duration of
    the call (the PR passes it down as an argument; prefill and every other caller see no bound and keep Triton).
  - rocm_aiter_ops.triton_sparse_mla_fwd is wrapped: with a bound, VPD_D_SMLA_FLYDSL_ROWS (default 6..2048, the PR's
    range) rows and aiter's `can_use_flydsl_sparse_mla_decode_fp8_h64(...)` accepting the call, it runs
    `flydsl_sparse_mla_decode_fp8_h64(..., p_terms=VPD_D_SMLA_FLYDSL_PTERMS (2))` and returns None (no LSE on this path);
    otherwise the original. Same dispatch as the PR's `_flydsl_sparse_mla_fp8_decode` (copied, including the warm-up
    bookkeeping).
  - The aiter side is not in the image's aiter 0.1.29: instr/vendor/aiter8366-468965bd/ holds the PR's two files,
    mounted into aiter/ops/flydsl/ by the arm (EXTRA_MOUNTS); imported as aiter.ops.flydsl.sparse_mla_decode_fp8_h64
    (no aiter __init__ change needed). If the import or the compile fails (aiter#8366's base wants FlyDSL >= 0.5.0, the
    image has 0.4.2), one warning and everything stays on Triton.

Graph capture: the choice reads host metadata only (shapes, dtypes, strides, pointers, the row count) -> identical on
every replay. The three head-group kernels of a configuration (extra list yes/no, MXFP8 out yes/no) compile in
`warmup_flydsl_sparse_mla_decode_fp8_h64` on the first EAGER call (vLLM runs one eager warm-up per capture size before
capturing, cudagraph_num_of_warmups = 1); a configuration not warmed by capture time records Triton in that graph
(warning), and a failed compile keeps Triton for good. No device reads, no sync; attention has no collectives, so a
per-rank choice cannot desynchronize DP. The kernel picks 16/32/64 heads per workgroup from the row count (host side).

Numerics: not bit-exact. The FlyDSL kernel carries P as p_terms=2 e4m3 terms (aiter: cosine > 0.99999 to fp64), Triton
as one e4m3 term (~0.9997); vs Triton the PR sees per-row cosine of the dequantized MXFP8 rows >= 0.999. Empty rows (graph
padding) are zeros from both. -> run with GATE=1; scripts/d_smla_flydsl_test.py checks our shapes first.

Loaded through d_smla_flydsl.pth; does nothing unless VPD_D_SMLA_FLYDSL=1.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_D_SMLA_FLYDSL") == "1"
_ROWS = tuple(int(s) for s in os.environ.get("VPD_D_SMLA_FLYDSL_ROWS", "6,2048").split(","))
_PTERMS = int(os.environ.get("VPD_D_SMLA_FLYDSL_PTERMS", "2"))
_TARGET = "vllm.models.deepseek_v41.amd.rocm"
_AITER_MOD = "aiter.ops.flydsl.sparse_mla_decode_fp8_h64"
_tls = threading.local()
_WARM = {}  # (device index, has extra list, MXFP8 output) -> compiled (True) / failed (False)
_st = {"fly": 0, "triton_bound": 0, "logged": 0, "ops": None}


def _log(msg):
    sys.stderr.write(f"[d_smla_flydsl] {msg}\n")


def _ops():
    """aiter#8366's (can_use, fwd, warmup), or False if the vendored module is missing / does not import."""
    if _st["ops"] is None:
        try:
            import importlib

            mod = importlib.import_module(_AITER_MOD)
            _st["ops"] = (
                mod.can_use_flydsl_sparse_mla_decode_fp8_h64,
                mod.flydsl_sparse_mla_decode_fp8_h64,
                mod.warmup_flydsl_sparse_mla_decode_fp8_h64,
            )
            _log(f"pid {os.getpid()}: imported {_AITER_MOD} ({mod.__file__})")
        except Exception as e:  # noqa: BLE001
            _st["ops"] = False
            _log(f"pid {os.getpid()}: {_AITER_MOD} not usable ({e!r}); decode sparse MLA stays on Triton")
    return _st["ops"]


def flydsl_decode(q, kv_buffer, sm_scale, kv_indptr, kv_indices, max_keys_per_row, **kwargs):
    """vllm#68996's rocm_aiter_ops._flydsl_sparse_mla_fp8_decode: True if the FlyDSL kernel ran the call.

    kwargs are sparse_mla_fwd's keyword names (kv_scale, kv_lora_rank, qk_rope_head_dim, has_invalid, dot_precision,
    q_scale, out, attn_sink, extra_kv, extra_indptr, extra_indices, inv_rope_positions, inv_rope_cos_sin_cache,
    out_mxfp8, return_lse)."""
    import torch

    lo, hi = _ROWS
    if not lo <= q.shape[0] <= hi:
        return False
    ops = _ops()
    if not ops:
        return False
    can_use, fwd, warmup = ops
    if not can_use(q, kv_buffer, kv_indptr, kv_indices, max_keys_per_row=max_keys_per_row, **kwargs):
        return False
    has_extra = kwargs.get("extra_kv") is not None
    mxfp8 = kwargs.get("out_mxfp8") is not None
    key = (q.device.index or 0, has_extra, mxfp8)
    warm = _WARM.get(key)
    if warm is None:
        if torch.cuda.is_current_stream_capturing():
            _log(f"pid {os.getpid()}: config extra={has_extra} mxfp8={mxfp8} not compiled before capture "
                 f"({q.shape[0]} rows); this graph keeps Triton")
            return False
        try:
            warmup(q.device, p_terms=_PTERMS, mxfp8=mxfp8, has_extra=has_extra)
            warm = True
        except Exception as e:  # noqa: BLE001
            _log(f"pid {os.getpid()}: FlyDSL compile failed for extra={has_extra} mxfp8={mxfp8} ({e!r}); Triton")
            warm = False
        _WARM[key] = warm
        if warm:
            _log(f"pid {os.getpid()}: FlyDSL fp8 sparse MLA decode: extra list={has_extra}, MXFP8 output={mxfp8} "
                 f"(first call: {q.shape[0]} rows, bound {max_keys_per_row}, p_terms {_PTERMS})")
    if not warm:
        return False
    fwd(q, kv_buffer, kv_indptr, kv_indices, sm_scale, max_keys_per_row=max_keys_per_row, p_terms=_PTERMS, **kwargs)
    return True


def _compiling():
    import torch

    return torch.compiler.is_compiling()


def _patch(m):
    import functools

    from vllm._aiter_ops import rocm_aiter_ops

    fp8 = None
    try:
        from vllm._aiter_ops import FP8_DTYPE as fp8
    except Exception:  # noqa: BLE001
        import torch

        fp8 = torch.float8_e4m3fn

    cls = m.DeepseekV41ROCMAiterMLAAttention
    orig_fd = cls._forward_decode

    @functools.wraps(orig_fd)
    def _forward_decode(self, q, positions, kv_cache, swa_metadata, attn_metadata, swa_only, output,
                        output_mxfp8=None):
        bound = None
        if getattr(self, "_use_aiter_sparse_mla", False) and getattr(self, "_plain_fp8_kv", False):
            bound = swa_metadata.decode_swa_width
            if not swa_only and self.topk_indices_buffer is not None:
                bound += self.topk_indices_buffer.shape[1]
        prev = getattr(_tls, "bound", None)
        _tls.bound = bound
        try:
            return orig_fd(self, q, positions, kv_cache, swa_metadata, attn_metadata, swa_only, output,
                           output_mxfp8=output_mxfp8)
        finally:
            _tls.bound = prev

    cls._forward_decode = _forward_decode

    orig_fwd = rocm_aiter_ops.triton_sparse_mla_fwd  # staticmethod -> plain function via the class

    @functools.wraps(orig_fwd)
    def triton_sparse_mla_fwd(q, kv_buffer, o, sm_scale, kv_indptr, kv_indices, kv_lora_rank=512,
                              qk_rope_head_dim=64, q_scale=None, kv_scale=None, attn_sink=None, extra_kv_buffer=None,
                              extra_kv_indptr=None, extra_kv_indices=None, has_invalid=True, inv_rope_positions=None,
                              inv_rope_cos_sin_cache=None, out_mxfp8=None, return_lse=False, dot_precision=None):
        bound = getattr(_tls, "bound", None)
        if bound is not None and rocm_aiter_ops._AITER_ENABLED and not _compiling():
            dp = dot_precision if dot_precision is not None else ("fp8" if q.dtype == fp8 else "bf16")
            if flydsl_decode(q, kv_buffer, sm_scale, kv_indptr, kv_indices, bound, kv_scale=kv_scale,
                             kv_lora_rank=kv_lora_rank, qk_rope_head_dim=qk_rope_head_dim, has_invalid=has_invalid,
                             dot_precision=dp, q_scale=q_scale, out=o, attn_sink=attn_sink,
                             extra_kv=extra_kv_buffer, extra_indptr=extra_kv_indptr, extra_indices=extra_kv_indices,
                             inv_rope_positions=inv_rope_positions, inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
                             out_mxfp8=out_mxfp8, return_lse=return_lse):
                _st["fly"] += 1
                return None
            _st["triton_bound"] += 1
            if _st["logged"] < 3 and _st["triton_bound"] in (1, 1000):
                _st["logged"] += 1
                _log(f"pid {os.getpid()}: decode call kept on Triton ({q.shape[0]} rows, q {q.dtype}, bound {bound}; "
                     f"counts fly {_st['fly']} triton {_st['triton_bound']})")
        return orig_fwd(q, kv_buffer, o, sm_scale, kv_indptr, kv_indices, kv_lora_rank=kv_lora_rank,
                        qk_rope_head_dim=qk_rope_head_dim, q_scale=q_scale, kv_scale=kv_scale, attn_sink=attn_sink,
                        extra_kv_buffer=extra_kv_buffer, extra_kv_indptr=extra_kv_indptr,
                        extra_kv_indices=extra_kv_indices, has_invalid=has_invalid,
                        inv_rope_positions=inv_rope_positions, inv_rope_cos_sin_cache=inv_rope_cos_sin_cache,
                        out_mxfp8=out_mxfp8, return_lse=return_lse, dot_precision=dot_precision)

    triton_sparse_mla_fwd._vpd_orig = orig_fwd
    rocm_aiter_ops.triton_sparse_mla_fwd = staticmethod(triton_sparse_mla_fwd)
    _log(f"patched {_TARGET}.DeepseekV41ROCMAiterMLAAttention._forward_decode + rocm_aiter_ops.triton_sparse_mla_fwd "
         f"(rows {_ROWS[0]}..{_ROWS[1]}, p_terms {_PTERMS}) in pid {os.getpid()}")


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
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
