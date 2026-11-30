#!/usr/bin/env python3
"""Single-GPU check of the GEMM2 output-column split (aiter _stage2_override) used by d_moe_overlap_bench.py.

Runs the DSV4.1 decode a8w4 experts (random weights) at M tokens once normally and once with stage 2 run per
column part (w2 / w2-scale column slices of the shuffled tensors), each part into its own [M, H/K] buffer, and
compares the reassembled output with the normal output (stage 2 accumulates top-k with atomics, so the reference
is the normal path's own run-to-run difference). Env: M=3000, COLS=2,4, MODE=view|copy (part output buffers:
views of aiter's zeroed moe_out, or separate zeroed tensors).
"""
import os
import sys
import types

H, E, TOPK, INTER = 5120, 384, 6, 1152
M = int(os.environ.get("M", "3000"))
COLS = [int(s) for s in os.environ.get("COLS", "2,4").split(",")]
MODE = os.environ.get("MODE", "view")
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import d_fp8_dispatch  # noqa: E402  (env off: mxfp8_quant only)

import torch  # noqa: E402


def main():
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    from vllm.config import VllmConfig, set_current_vllm_config

    set_current_vllm_config(VllmConfig()).__enter__()
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram

    rocm_aiter_ops.register_ops_once()
    import aiter.fused_moe as afm
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    gen = torch.Generator(device=dev).manual_seed(1234)
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
    s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
    s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)
    w13s = shuffle_weight(w13.view(fp4), is_guinterleave=True, gate_up=True).view(fp4)
    w2s = shuffle_weight(w2.view(fp4), is_guinterleave=True, gate_up=False).view(fp4)
    w13s.is_shuffled = True
    w2s.is_shuffled = True
    s13s = shuffle_scale(s13.view(e8m0).reshape(-1, H // 32), E, True, True)
    s2s = shuffle_scale(s2.view(e8m0).reshape(-1, INTER // 32), E, True, False)
    print(f"w2s {tuple(w2s.shape)} {w2s.dtype}, s2s {tuple(s2s.shape)} {s2s.dtype}", flush=True)
    mc = types.SimpleNamespace(
        hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
        intermediate_pad=None, tp_size=1, swiglu_limit=10.0, activation_situ_beta=None,
        activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=False, activation=MoEActivation.SILU,
        use_mori_epv1_kernels=False)
    qc = types.SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True, w1_scale=s13s, w2_scale=s2s, a1_scale=None,
                               a2_scale=None, w1_bias=None, w2_bias=None, quant_dtype=None, is_scale_swizzled=False,
                               a1_gscale=None, use_nvfp4_w4a4=False)
    extra = ram.mxfp4_w4a16_extra_kwargs(qc, mc)
    pol = rocm_aiter_ops.get_moe_dispatch_policy()

    def moe(x, scale, tw, tid):
        return ram.rocm_aiter_fused_experts(
            hidden_states=x, w1=w13s, w2=w2s, topk_weights=tw, topk_ids=tid, moe_config=mc,
            quant_type=ram.AiterQuantType.BLOCK_1X32, activation=MoEActivation.SILU, quant_config=qc, a1q_scale=scale,
            output_dtype=torch.bfloat16, moe_sorting_dispatch_policy=pol, **extra)

    st = {"K": None}
    orig = afm.fused_moe_2stages

    def override(ordinary_stage2, stage2_args, stage2_kwargs):
        a2, w1, w2_, sid, seid, nv, moe_out, topk = stage2_args
        K = st["K"]
        hk = H // K
        print(f"  override: a2 {tuple(a2.shape)} {a2.dtype}, moe_out {tuple(moe_out.shape)} contiguous "
              f"{moe_out.is_contiguous()}, kwargs {sorted(stage2_kwargs)}, stage2 {ordinary_stage2}", flush=True)
        outs = []
        for k in range(K):
            wp = w2s.view(torch.uint8).view(E, H, -1)[:, k * hk:(k + 1) * hk].contiguous().view(fp4)
            wp.is_shuffled = True
            sp = s2s.view(torch.uint8).view(E, H, -1)[:, k * hk:(k + 1) * hk].contiguous()
            sp = sp.view(-1, sp.shape[-1]).view(e8m0)
            o = moe_out.view(K, -1, hk)[k] if MODE == "view" else torch.zeros(moe_out.shape[0], hk,
                                                                              dtype=moe_out.dtype, device=dev)
            kw = dict(stage2_kwargs)
            kw["w2_scale"] = sp
            kw["model_dim"] = hk  # the partial pins model_dim=H
            ordinary_stage2(a2, w1, wp, sid, seid, nv, o, topk, **kw)
            torch.cuda.synchronize()
            print(f"  part {k}: ok", flush=True)
            outs.append(o)
        st["outs"] = outs
        return moe_out

    def f2(*a, **k):
        if st["K"]:
            k["_stage2_override"] = override
        return orig(*a, **k)

    afm.fused_moe_2stages = f2
    g = torch.Generator(device=dev).manual_seed(5)
    x = torch.randn(M, H, generator=g, device=dev).to(torch.bfloat16)
    q, s = d_fp8_dispatch.mxfp8_quant(x)
    tw = torch.softmax(torch.randn(M, TOPK, generator=g, device=dev), -1)
    tid = torch.randint(0, E, (M, TOPK), generator=g, device=dev, dtype=torch.int32)
    ref = moe(q, s, tw, tid).clone()
    ref2 = moe(q, s, tw, tid).clone()
    torch.cuda.synchronize()
    nz = ((ref2.float() - ref.float()).norm() / ref.float().norm()).item()
    print(f"M {M}: normal run-to-run rel diff {nz:.2e}", flush=True)
    for K in COLS:
        st["K"] = K
        moe(q, s, tw, tid)
        st["K"] = None
        torch.cuda.synchronize()
        o = torch.cat(st["outs"], dim=1)
        d = ((o.float() - ref.float()).norm() / ref.float().norm()).item()
        print(f"RESULT M {M} K {K} mode {MODE}: column-split rel diff vs normal {d:.2e} (normal run-to-run {nz:.2e}),"
              f" max abs {(o.float() - ref.float()).abs().max().item():.3g}", flush=True)


if __name__ == "__main__":
    main()
