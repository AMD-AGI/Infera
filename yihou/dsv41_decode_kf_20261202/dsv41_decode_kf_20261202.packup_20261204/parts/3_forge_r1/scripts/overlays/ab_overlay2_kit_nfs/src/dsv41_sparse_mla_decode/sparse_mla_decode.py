"""Sparse MLA decode attention (DSv4.1-Flash, gfx950): SWA window (128 keys) + 512 compressed top-k keys per query row,
64 heads x 512 (448 fp8 NoPE + 64 bf16 RoPE, ue8m0 per-64 scales, 584-B "trailer" records in 256-token blocks), bf16 q,
attention sink, bf16 out [T, 1, 64, 512].

entry(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache, extra_indices_in_kvcache, topk_length,
extra_topk_length) mirrors SGLang hip_flash_mla.aiter_sparse_decode_fwd (inv_rope None, non-deterministic mode):
aiter pa_decode_sparse: split-KV count, combine and heads per program chosen per row count from _SPLIT_PLAN
(aiter's own bf16-partial reduce where listed; else skip_reduce=True -> _gfx_sparse_decode_reduce_kernel).
Kernels in this checkout (editable): aiter/ops/triton/attention/pa_decode_sparse.py (host dispatch: splits, BLOCK_M),
aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py (gluon kernel + reduce),
sglang/kernels/ops/attention/sparse_decode_reduce_hip.py (split combine). T = 6..240 decode verify rows.
"""
import importlib
import importlib.abc
import importlib.util
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent


def _install_checkout_modules(names):
    """Resolve the editable kernel modules from this checkout (not the image's site-packages)."""
    hit = [m for m in names if m in sys.modules]
    if hit:
        raise RuntimeError(f"editable modules imported before the entry: {hit}")

    class _CheckoutModules(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name not in names:
                return None
            return importlib.util.spec_from_file_location(name, _ROOT.joinpath(*name.split(".")).with_suffix(".py"))

    sys.meta_path.insert(0, _CheckoutModules())
    for m in names:
        importlib.import_module(m)
        if not pathlib.Path(sys.modules[m].__file__).resolve().is_relative_to(_ROOT):
            raise RuntimeError(f"{m} resolved to {sys.modules[m].__file__}, not the checkout {_ROOT}")


_install_checkout_modules((
    "aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla",
    "aiter.ops.triton.attention.pa_decode_sparse",
    "sglang.kernels.ops.attention.sparse_decode_reduce_hip",
))

import torch  # noqa: E402
from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse  # noqa: E402
from sglang.kernels.ops.attention.sparse_decode_reduce_hip import gfx_sparse_split_reduce  # noqa: E402

_INDPTR = {}

# Query rows -> (KV splits, combine, heads per program, long-last, fold): "aiter" merges bf16 partials in aiter's own
# reduce launch, "sglang" hands fp32 partials to gfx_sparse_split_reduce; heads per program None keeps
# aiter's heuristic; long-last puts a row's ceil-sized tile runs on its highest split ids (the split holding
# the SWA tiles gets the short run) instead of its lowest. Raced per row count on the driver (not a formula: the grid's last-round fill and
# the tiles per split are discontinuous in T); rows not listed keep aiter's heuristic + sglang combine.
# fold: the aiter combine runs inside the attention launch (the last split program of a row and head block to
# arrive merges, in split order) instead of a second launch; grids resident all at once (LDS and wave slots,
# pa_decode_sparse._fold_dist_fits) merge distributed (every split merges its own share after a bounded wait).
_SPLIT_PLAN = {
    6: (10, "aiter", None, False, True),
    12: (5, "aiter", None, False, True),
    18: (6, "aiter", 16, False, True),
    24: (5, "aiter", 16, True, True),
    30: (4, "aiter", 16, False, True),
    36: (3, "aiter", None, True, True),
    42: (3, "aiter", None, True, True),
    48: (5, "aiter", 64, False, True),
    60: (2, "aiter", None, False, True),
    72: (3, "aiter", 64, True, True),
    84: (3, "aiter", 64, True, True),
    96: (2, "aiter", 64, False, True),
    108: (2, "aiter", 64, False, True),
    120: (2, "aiter", 64, False, True),
}


def _uniform_indptr(n, width, device):
    key = (n, width, device)
    t = _INDPTR.get(key)
    if t is None:
        t = torch.arange(0, (n + 1) * width, width, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _INDPTR[key] = t
    return t


def entry(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache, extra_indices_in_kvcache,
          topk_length=None, extra_topk_length=None):
    b, s, h, d = q.shape
    n = b * s
    q3 = q.reshape(n, h, d)
    cache = k_cache.view(torch.uint8).squeeze(2)
    idx = indices.reshape(-1)
    indptr = _uniform_indptr(n, indices.shape[-1], str(q.device))
    extra = dict(
        extra_cache=extra_k_cache.view(torch.uint8).squeeze(2),
        extra_indices=extra_indices_in_kvcache.reshape(-1),
        extra_indptr=_uniform_indptr(n, extra_indices_in_kvcache.shape[-1], str(q.device)),
    )
    if n >= 1024:
        extra["kv_splits"] = 1
    plan = _SPLIT_PLAN.get(n) if h == 64 else None
    skip_reduce = True
    if plan is not None:
        extra["kv_splits"], combine, extra["gfx950_block_m"], extra["gfx950_split_long_last"], fold = plan
        skip_reduce = combine != "aiter"
        if fold:
            extra["gfx950_fold"] = "selfreset"
    out = pa_decode_sparse(q3, cache, idx, indptr, attn_sink, softmax_scale, skip_reduce=skip_reduce, **extra)
    if isinstance(out, tuple):
        part_acc, part_m, part_l = out
        out = gfx_sparse_split_reduce(part_acc, part_m, part_l, attn_sink, q.dtype, inv_rope=None)
    return out.view(b, s, h, d)
