"""DSA indexer decode chain (DSv4.1-Flash, gfx950): FP4 paged MQA logits (32 heads x 128, fp4 q + index-K pool with
ue8m0 scales, per-head weights) over the compressed context, then top-512 selection written as paged page/raw indices;
on the candidate-source layer also the candidate-block selection, on reindex layers the top-k within published
candidate blocks (page8 pools: one fused call). Context length L enters through the compressed lengths (the only
L-dependent op of the decode step).

entry(chain) -> list of output tensors: chain = {"logits": {"fn", "args", "kwargs"} | None, "consumers": [{"fn",
"args", "kwargs", "mutated"}]}; a consumer argument equal to "__LOGITS__" takes the logits step's result, so logits
and top-k may be fused (logits never need to be materialized). Outputs, in order: each consumer's mutated buffers
(page_indices / raw_indices) then the tensors it returns (CandidateBlocks fields). Today: FlyDSL
pa_mqa_logits_fp4(_rowgroup) (aiter/ops/flydsl/kernels/mqa_logits/) via sglang fp4_indexer_hip.py, Triton block
scores + JIT HIP top-k v2 via sglang candidate_blocks_hip.py. Editable: this file and those files in this checkout
(the JIT HIP top-k .cuh sources are not in this checkout). On the candidate-source layer with rows wider than the
candidate cap (2048 blocks of 8), the full top-512 runs on the gathered compact candidate row (the same set: every
top-512 position lies in a kept block) instead of the whole context. When the chain's candidate selection takes
8-position blocks, the row-group logits kernel also writes the block maxima, so the selection does not re-read the
logits plane; that launch also writes the selection's lengths and each row's newest-block +inf (above the
candidate cap) or the identity candidate blocks (at or below it), so the selection launches no fixup kernel.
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
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4",
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup",
    "sglang.kernels.ops.attention.dsv4.fp4_indexer_hip",
    "sglang.kernels.ops.attention.dsv4.candidate_blocks_hip",
))

import torch  # noqa: E402
from sglang.kernels.ops.attention.dsv4 import candidate_blocks_hip as _cb  # noqa: E402
from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip as _fp4  # noqa: E402

_FN = {"aiter_fp4_paged_mqa_logits": _fp4.aiter_fp4_paged_mqa_logits}
for _n in ("topk_transform_paged_hip", "select_candidate_blocks_hip", "topk_within_candidate_blocks_hip",
           "topk_within_candidate_blocks_page8"):
    _FN[_n] = getattr(_cb, _n)


def _flat(v, acc):
    if isinstance(v, torch.Tensor):
        acc.append(v)
    elif isinstance(v, (list, tuple)):
        for x in v:
            _flat(x, acc)
    return acc


def _sub(v, logits):
    return logits if isinstance(v, str) and v == "__LOGITS__" else v


def _is_logits(v):
    return isinstance(v, str) and v == "__LOGITS__"


def _within_candidates(con, args, logits, cand):
    """Source layer above the candidate cap: the full top-512 of a row lies inside its published
    candidate blocks (each top element's block max is >= the 512th value, so at most 512 blocks plus
    the forced newest one rank above it, well within the 2048 kept), so the top-k runs on the compact
    candidate row instead of the whole context. None when the call is not that shape."""
    if (cand is None or con["fn"] != "topk_transform_paged_hip" or con["kwargs"] or len(args) != 6
            or not _is_logits(con["args"][0])):
        return None
    scores, seq_lens, page_table, page_indices, page_size, raw_indices = args
    if (page_table is None or page_indices.shape[1] != 512 or seq_lens.shape != (scores.shape[0],)
            or cand.ids.shape[0] != scores.shape[0] or scores.shape[1] <= cand.ids.shape[1] * cand.block_size):
        return None
    _cb.topk_within_candidate_blocks_hip(scores, seq_lens, cand, page_table=page_table, page_size=page_size,
                                         page_indices=page_indices, raw_indices=raw_indices)
    return True


def _block_select(con):
    """The candidate selection over the logits in 8-position blocks at the block top-k's k."""
    kw = con["kwargs"]
    return (con["fn"] == "select_candidate_blocks_hip" and len(con["args"]) == 2 and _is_logits(con["args"][0])
            and set(kw) == {"topk_blocks", "block_size"} and kw["topk_blocks"] == 2048 and kw["block_size"] == 8)


def entry(chain):
    logits = None
    block_scores = None
    want_bm = False
    ident = sel = bm_lens = None
    if chain["logits"] is not None:
        lg = chain["logits"]
        want_bm = (lg["fn"] == "aiter_fp4_paged_mqa_logits" and not lg["args"]
                   and "block_max" not in lg["kwargs"] and any(_block_select(c) for c in chain["consumers"]))
        if want_bm:
            # the selection's lengths: at or below the candidate cap the launch writes
            # the identity candidates for them instead of block maxima
            sel = next(c for c in chain["consumers"] if _block_select(c))["args"][1]
            logits, block_scores = _FN[lg["fn"]](*lg["args"], **lg["kwargs"], block_max=True,
                                                 candidate_lens=sel if isinstance(sel, torch.Tensor) else None)
            if isinstance(block_scores, tuple) and len(block_scores) == 3:
                ident, block_scores = block_scores, None
            elif isinstance(block_scores, tuple):
                block_scores, bm_lens = block_scores
        else:
            logits = _FN[lg["fn"]](*lg["args"], **lg["kwargs"])
    outs = []
    cand = None
    for con in chain["consumers"]:
        args = [_sub(a, logits) for a in con["args"]]
        kwargs = {k: _sub(v, logits) for k, v in con["kwargs"].items()}
        if want_bm and block_scores is not None and _block_select(con):
            nb = -(-logits.shape[1] // 8)
            if block_scores.shape == (logits.shape[0], nb) and nb > 2048:
                kwargs["block_scores"] = block_scores
                if bm_lens is not None and con["args"][1] is sel:
                    kwargs["block_lens"] = bm_lens
        if want_bm and ident is not None and _block_select(con) and con["args"][1] is sel:
            kwargs["identity"] = ident
        ret = None
        if _within_candidates(con, args, logits, cand) is None:
            ret = _FN[con["fn"]](*args, **kwargs)
        if (con["fn"] == "select_candidate_blocks_hip" and con["args"] and _is_logits(con["args"][0])
                and isinstance(ret, _cb.CandidateBlocks) and ret.block_size == 8):
            cand = ret
        for where, key in con["mutated"]:
            outs.append(args[key] if where == "args" else kwargs[key])
        _flat(ret, outs)
    return outs
