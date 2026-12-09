# Diagnose: AITER MXFP4 W4A4 fused MoE, BF16 input vs pre-quantized FP4 input.
import sys
from types import SimpleNamespace
import torch
from aiter.ops.triton.quant import dynamic_mxfp4_quant
import vllm.distributed.parallel_state as ps
from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe
from vllm.model_executor.layers.fused_moe import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig, RoutingMethodType
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend, convert_gpt_oss_weight_to_mxfp4_moe_kernel_format, make_mxfp4_moe_quant_config)

ps._TP = SimpleNamespace(world_size=1)
rocm_aiter_moe.rocm_aiter_ops._AITER_ENABLED = True
backend = Mxfp4MoeBackend.AITER_MXFP4_MXFP4
E_, topk, hidden, inter = 257, 9, 6144, int(sys.argv[1]) if len(sys.argv) > 1 else 512
dtype, device = torch.bfloat16, "cuda"
torch.manual_seed(0)
w13_q, w13_s = dynamic_mxfp4_quant(torch.randn(E_ * 2 * inter, hidden, dtype=dtype, device=device) / 8)
w2_q, w2_s = dynamic_mxfp4_quant(torch.randn(E_ * hidden, inter, dtype=dtype, device=device) / 8)
w13_q, w2_q, w13_s, w2_s, _, _ = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
    mxfp4_backend=backend, layer=SimpleNamespace(w13_input_scale=None, w2_input_scale=None),
    w13_weight=w13_q.view(E_, 2 * inter, -1), w2_weight=w2_q.view(E_, hidden, -1),
    w13_weight_scale=w13_s.view(E_, 2 * inter, -1), w2_weight_scale=w2_s.view(E_, hidden, -1),
    w13_bias=None, w2_bias=None)
qc = make_mxfp4_moe_quant_config(mxfp4_backend=backend, w1_scale=w13_s, w2_scale=w2_s)
mc = FusedMoEConfig(num_experts=E_, experts_per_token=topk, hidden_dim=hidden, intermediate_size=inter,
    num_local_experts=E_, num_logical_experts=E_, moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
    activation=MoEActivation.SILU, in_dtype=dtype, device=device, routing_method=RoutingMethodType.Renormalize)

def stats(name, a, b):
    d = (a.float() - b.float()).abs()
    rel = d.norm() / b.float().norm()
    print(f"{name}: max_abs={d.max().item():.4g} rel_l2={rel.item():.3e} mism={(a != b).float().mean().item():.4f} "
          f"ref_absmax={b.float().abs().max().item():.4g}", flush=True)

for M in [160, 256, 512]:
    x = torch.randn(M, hidden, dtype=dtype, device=device) * 3
    scores = torch.randn(M, E_ - 1, device=device)
    tw, ti = torch.topk(scores.softmax(-1), topk - 1, dim=-1)
    ti = torch.cat([ti, torch.full((M, 1), E_ - 1, device=device)], 1).to(torch.int32)
    tw = torch.cat([tw, torch.ones(M, 1, device=device)], 1)
    def run(h, s):
        return rocm_aiter_moe.rocm_aiter_fused_experts(hidden_states=h, w1=w13_q, w2=w2_q, topk_weights=tw,
            topk_ids=ti, moe_config=mc, quant_type=rocm_aiter_moe.AiterMxfp4Experts._AITER_QUANT_TYPE,
            quant_config=qc, a1q_scale=s, output_dtype=dtype)
    b1, b2 = run(x, None), run(x, None)
    q, s = rocm_aiter_moe.quantize_mxfp4_for_dispatch(x)
    f1, f2 = run(q, s), run(q, s)
    print(f"--- M={M} q={tuple(q.shape)} {q.dtype} s={tuple(s.shape)} {s.dtype}")
    stats("bf16 vs bf16", b2, b1); stats("fp4 vs fp4", f2, f1); stats("fp4 vs bf16", f1, b1)
    # per-row: which rows differ
    rowbad = (f1 != b1).any(1)
    print(f"rows differing: {rowbad.sum().item()}/{M}; first: {rowbad.nonzero().flatten()[:10].tolist()}")
    # single-expert test: route every token only to expert 0 with weight 1 (topk=1 path not allowed) -> skip
