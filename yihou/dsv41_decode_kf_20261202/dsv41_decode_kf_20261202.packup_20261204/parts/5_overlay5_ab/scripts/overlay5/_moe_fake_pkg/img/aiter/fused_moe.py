
import functools
from aiter.jit.utils.torch_guard import torch_compile_guard
TAG = "img"

def _deco(f):
    @functools.wraps(f)
    def w(*a, **k):
        return f(*a, **k)
    return w

@_deco
def fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, expert_mask=None, activation=None, quant_type=None,
              doweight_stage1=False, w1_scale=None, w2_scale=None, a1_scale=None, a2_scale=None, block_size_M=None,
              num_local_tokens=None, moe_sorting_dispatch_policy=0, dtype=None, hidden_pad=0, intermediate_pad=0,
              bias1=None, bias2=None, swiglu_limit=None, gate_mode="separated", output=None, quant_dtype_a=None):
    if output is not None and output == "raise":
        raise ValueError("boom")
    return fused_moe_(hidden_states)

@torch_compile_guard()
def fused_moe_(hidden_states):
    import aiter.ops.flydsl.moe_kernels as mk
    return (TAG, mk.stage1_tag(), mk.gemm2_tag())
