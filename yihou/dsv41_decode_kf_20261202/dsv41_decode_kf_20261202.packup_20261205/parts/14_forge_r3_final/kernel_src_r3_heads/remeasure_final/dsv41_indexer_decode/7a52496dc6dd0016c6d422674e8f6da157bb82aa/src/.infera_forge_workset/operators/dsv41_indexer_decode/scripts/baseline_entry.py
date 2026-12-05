"""PROTECTED baseline: the DSA indexer decode chain as SGLang 5d521f0d2a low_ratio_backend_hip runs it (installed
image packages): aiter_fp4_paged_mqa_logits then the recorded consumers (topk_transform_paged_hip,
select_candidate_blocks_hip, topk_within_candidate_blocks_hip) or the fused topk_within_candidate_blocks_page8."""
import torch
from sglang.kernels.ops.attention.dsv4 import candidate_blocks_hip as _cb
from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip as _fp4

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
