"""overlay5 sparse-MLA shim for Forge commit 7c59eef (dsv41_sparse_mla_decode, round 2), for the offline tool3 A/B.

Call site: sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd (image sglang 5d521f0d2a). It is reached
from DeepseekV4HipRadixBackend.forward (deepseek_v4_backend_hip_radix.py:3479) for the DSV4AttnMetadata branch when
the swapab path declines (swapab needs 16 heads; DPA attention runs 64 heads per rank). q is [T, 1, 64, 512], so
n = b * s = T rows of the call.

Usage (from the overlay's sitecustomize, after the commit entry was loaded as E):
    import _ov_smla
    _ov_smla.install(hip_flash_mla_module, E, hit)     # hit(key) increments a counter

Routes (all need h == 64, the gfx950 "trailer" V4 cache (not V41 / V41_FP4 compact), no pinned split count
(hip_attn_kv_splits() == 0), an extra (compressed) cache, and n < _AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS):
  table    n in the commit's _SPLIT_PLAN / _ROW_CROSS / _UNIFORM_ROWS: the commit entry's per-row-count launch
           (splits, combine, BLOCK_M, long-last, fold, xcd remap, row-cross runs, uniform rows), byte-for-byte the
           kwargs entry() passes. Hit key smla_n<n>.
  generic  n in GENERIC_ROWS (measured by the commit's workset, not in any table: T180, T192, T240): the commit
           entry's call with no per-shape kwargs (aiter heuristic: 1 split, and the commit's new rule
           64 heads per program for num_sms/2 < n <= num_sms + XCD row sharing + prefetch at 64), skip_reduce=True,
           gfx950_uniform_rows=False. Hit key smla_gen_n<n>.
  orig     everything else: the image's function body. NOTE: the commit entry installs its checkout modules
           (pa_decode_sparse, the gluon sparse_mla kernel module, sparse_decode_reduce_hip) under the image's module
           names, so the original body ALSO runs the commit's kernel code (with aiter's default heuristic). This is
           not a fallback to the image's kernels. Counted as smla_orig_<reason>[_n<n>].
inv_rope (the model's inverse RoPE) is applied as the original does: fused into the sglang combine when the launch
returns split partials, else a separate _apply_inverse_rope launch (the workset measured inv_rope=None).
Counters run in Python, i.e. at eager warmup / graph capture, not per graph replay.
Env: KFOV_SMLA_STRICT_WIDTH=1 also requires the measured widths (128 SWA, 512 compressed indices per row) for the
table and generic routes (default 0: keyed on n only, as the commit's entry is); widths are counted either way.
Deletes nothing.
"""
import os

# Rows the commit's workset measured: T = 6 * B for B in BUCKETS_S + BUCKETS_M (kit/build/ops/op_smla.py).
MEASURED_ROWS = frozenset(6 * b for b in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20,
                                          22, 24, 26, 28, 30, 32, 40))
MEASURED_WIDTHS = (128, 512)   # SWA, compressed indices per row in the workset
STRICT_WIDTH = os.environ.get("KFOV_SMLA_STRICT_WIDTH", "0") == "1"


def tables(E):
    plan = dict(getattr(E, "_SPLIT_PLAN", {}))
    row_cross = dict(getattr(E, "_ROW_CROSS", {}))
    uniform = frozenset(getattr(E, "_UNIFORM_ROWS", ()))
    table_rows = frozenset(plan) | frozenset(row_cross) | uniform
    generic_rows = MEASURED_ROWS - table_rows
    return plan, row_cross, uniform, table_rows, generic_rows


def n_bucket(n):
    """Power-of-two ceiling of the row count (prefill-sized n would otherwise give one key per distinct length)."""
    return 1 << max(0, (int(n) - 1).bit_length())


def orig_hit_key(why, n):
    """Hit key of a call routed to the original function: decode-sized reasons carry the exact rows (_n<rows>),
    'big' (n >= the single-split minimum, prefill) a power-of-two bucket (_nb<2^k>, 12-05), the rest no shape."""
    if why in ("untuned", "width", "swa_only"):
        return f"smla_orig_{why}_n{n}"
    if why == "big":
        return f"smla_orig_big_nb{n_bucket(n)}"
    return f"smla_orig_{why}"


def classify(n, h, layout_compact, pinned_splits, has_extra, single_split_min, E, widths=None):
    """('table' | 'generic' | 'orig', reason). Pure; unit-testable on CPU."""
    _, _, _, table_rows, generic_rows = tables(E)
    if h != 64:
        return "orig", "h"
    if layout_compact:
        return "orig", "layout"
    if pinned_splits > 0:
        return "orig", "pinned"
    if not has_extra:
        return "orig", "swa_only"
    if n >= single_split_min:
        return "orig", "big"
    if STRICT_WIDTH and widths is not None and tuple(widths) != MEASURED_WIDTHS:
        return "orig", "width"
    if n in table_rows:
        return "table", ""
    if n in generic_rows:
        return "generic", ""
    return "orig", "untuned"


def commit_kwargs(n, h, E, idx_numel, swa_w, extra_numel, extra_w):
    """(skip_reduce, kwargs beyond the extra cache/indices/indptr) exactly as the commit's entry() builds them."""
    plan_of, row_cross, uniform, _, _ = tables(E)
    kw = {}
    plan = plan_of.get(n) if h == 64 else None
    skip_reduce = True
    if plan is not None:
        (kw["kv_splits"], combine, kw["gfx950_block_m"], kw["gfx950_split_long_last"], fold,
         kw["gfx950_xcd_remap"]) = plan
        skip_reduce = combine != "aiter"
        if fold:
            kw["gfx950_fold"] = "selfreset"
    if h == 64 and n in frozenset(getattr(E, "_MX_QK_ROWS", ())):   # round 3 (5385992): fp8 Q.K MFMAs at T180-T240
        kw["gfx950_mx_qk"] = True
    if h == 64 and n in row_cross:
        kw["gfx950_row_cross"] = row_cross[n]
        kw["gfx950_block_m"] = 64
        skip_reduce = False
    kw["gfx950_uniform_rows"] = n in uniform and idx_numel == n * swa_w and extra_numel == n * extra_w
    return skip_reduce, kw


def install(m, E, hit):
    """Replace m.aiter_sparse_decode_fwd (m = sglang.srt.layers.attention.hip_flash_mla)."""
    import sys

    import torch

    orig = m.aiter_sparse_decode_fwd
    pa_decode_sparse = E.pa_decode_sparse
    gfx_sparse_split_reduce = E.gfx_sparse_split_reduce
    compact = (m.KVLayout.V41.bytes_per_token, m.KVLayout.V41_FP4.bytes_per_token)
    single_min = m._AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS
    # Record whether the original body resolves the commit's modules (it imports pa_decode_sparse lazily).
    pds = sys.modules.get("aiter.ops.triton.attention.pa_decode_sparse")
    hit("smla_orig_is_commit" if pds is not None and getattr(pds, "pa_decode_sparse", None) is pa_decode_sparse
        else "smla_orig_is_image")

    def aiter_sparse_decode_fwd(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache=None,
                                extra_indices_in_kvcache=None, inv_rope=None, topk_length=None,
                                extra_topk_length=None, **kw):
        b, s, h, d = q.shape
        n = b * s
        has_extra = extra_k_cache is not None
        widths = (indices.shape[-1], extra_indices_in_kvcache.shape[-1]) if has_extra else None
        route, why = classify(n, h, k_cache.shape[-1] in compact, m.hip_attn_kv_splits(), has_extra, single_min, E,
                              widths)
        if route == "orig":
            hit(orig_hit_key(why, n))
            return orig(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices_in_kvcache, inv_rope=inv_rope,
                        topk_length=topk_length, extra_topk_length=extra_topk_length, **kw)
        hit(f"smla_n{n}" if route == "table" else f"smla_gen_n{n}")
        if widths != MEASURED_WIDTHS:
            hit(f"smla_w{widths[0]}x{widths[1]}_n{n}")
        q3 = q.reshape(n, h, d)
        cache = k_cache.view(torch.uint8).squeeze(2)
        idx = indices.reshape(-1)
        eidx = extra_indices_in_kvcache.reshape(-1)
        dev = str(q.device)
        extra = dict(extra_cache=extra_k_cache.view(torch.uint8).squeeze(2), extra_indices=eidx,
                     extra_indptr=m._uniform_indptr(n, widths[1], dev))
        skip_reduce, ckw = commit_kwargs(n, h, E, idx.numel(), widths[0], eidx.numel(), widths[1])
        extra.update(ckw)
        out = pa_decode_sparse(q3, cache, idx, m._uniform_indptr(n, widths[0], dev), attn_sink, softmax_scale,
                               skip_reduce=skip_reduce, **extra)
        if isinstance(out, tuple):
            part_acc, part_m, part_l = out
            out = gfx_sparse_split_reduce(part_acc, part_m, part_l, attn_sink, q.dtype, inv_rope=inv_rope)
        elif inv_rope is not None:
            m._apply_inverse_rope(out, inv_rope)
        return out.view(b, s, h, d), None

    m._kfov_smla_orig = orig
    m.aiter_sparse_decode_fwd = aiter_sparse_decode_fwd
    return aiter_sparse_decode_fwd
