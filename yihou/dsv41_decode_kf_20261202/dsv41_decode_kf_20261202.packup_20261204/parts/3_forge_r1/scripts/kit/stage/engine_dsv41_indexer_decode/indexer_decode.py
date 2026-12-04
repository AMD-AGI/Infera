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
(the JIT HIP top-k .cuh sources are not in this checkout).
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


def entry(chain):
    logits = None
    if chain["logits"] is not None:
        lg = chain["logits"]
        logits = _FN[lg["fn"]](*lg["args"], **lg["kwargs"])
    outs = []
    for con in chain["consumers"]:
        args = [_sub(a, logits) for a in con["args"]]
        kwargs = {k: _sub(v, logits) for k, v in con["kwargs"].items()}
        ret = _FN[con["fn"]](*args, **kwargs)
        for where, key in con["mutated"]:
            outs.append(args[key] if where == "args" else kwargs[key])
        _flat(ret, outs)
    return outs
