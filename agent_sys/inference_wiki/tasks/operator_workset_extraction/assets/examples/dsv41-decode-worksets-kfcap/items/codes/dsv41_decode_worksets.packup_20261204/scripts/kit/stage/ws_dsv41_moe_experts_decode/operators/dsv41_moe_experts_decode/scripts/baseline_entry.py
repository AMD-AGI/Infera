"""PROTECTED baseline: SGLang 5d521f0d2a moe_runner/aiter.py -> aiter.fused_moe.fused_moe (installed image packages),
with the arguments the D engine passes on gfx950 (tool2 export of aiter::fused_moe_)."""
import aiter
from aiter import dtypes
from aiter.fused_moe import fused_moe


def entry(hidden, w1, w2, topk_weight, topk_ids, expert_mask, w1_scale, w2_scale):
    return fused_moe(hidden, w1, w2, topk_weight, topk_ids, expert_mask=expert_mask,
                     activation=aiter.ActivationType.Silu, quant_type=aiter.QuantType.per_1x32,
                     doweight_stage1=False, w1_scale=w1_scale, w2_scale=w2_scale, moe_sorting_dispatch_policy=2,
                     swiglu_limit=10.0, gate_mode="interleave", quant_dtype_a=dtypes.fp8)
