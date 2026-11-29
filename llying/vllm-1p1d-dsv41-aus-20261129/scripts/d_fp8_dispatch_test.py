#!/usr/bin/env python3
"""Eager + CUDA/HIP-graph test of instr/d_fp8_dispatch.py (MXFP8 dispatch for the DECODE leg), 2 ranks (torchrun).

Setup as fp8_combine_g_test.py: real vLLM DP2 state (external_launcher, allgather_reducescatter -> AgRsAll2AllManager,
DP-group PyNccl), a DPMetadata forward context. VPD_D_FP8_DISPATCH=1 patches naive_dp_ep (prepare) and the modular
kernel's _prepare; VPD_FP8_COMBINE_G=1 patches the combine. The real MoEPrepareAndFinalizeNaiveDPEPModular runs through
FusedMoEKernelModularImpl._prepare with an AiterMxfp4Experts instance (DSV4.1 decode config: SiLU, w4a16, interleave).
Experts: DSV4.1 shape (384 experts, hidden 5120, aiter inter_dim 1152 as in the a01 profile's gemm2 imax1152, topk 6,
swiglu_limit 10) with random MXFP4 weights shuffled
as vLLM's oracle does, called through vLLM's rocm_aiter_fused_experts (-> torch.ops.vllm.rocm_aiter_fused_moe -> aiter).
  0. experts: fused_moe(bf16 x) == fused_moe(mxfp8_quant(x) passed as fp8 + a1_scale) at many M (both aiter quant paths:
     fused quant+sort for M <= 341, per_1x32 + sort above), and aiter's quant/sort calls (passthrough really taken).
  1. eager dispatch: patched prepare output (fp8, e8m0) == mxfp8_quant(stock bf16 gathered) bytewise, and fused_moe on
     it == fused_moe on the stock dispatch; equal / unequal / zero-token splits; bound fallback (stock path exactly).
  2. graph: vLLM graph_capture() + torch.cuda.CUDAGraph of a 43-layer step (dispatch + dummy GEMM + combine) and with
     MOE=1 a 43-layer step with the real experts; REPLAYS replays with fresh input, each torch.equal vs eager.
  3. timing in graphs: 43 x bf16 AG vs 43 x fp8 dispatch (quant + AG), dummy step and real-MoE step bf16 vs fp8+fp8c.
Env: SIZES="1500,1734", REPLAYS=1000, MOE_REPLAYS=250, LAYERS=43, TIME_REPLAYS=100, MOE=1.
"""
import os
import sys
import time
import types

H, E, TOPK = 5120, 384, 6
INTER = int(os.environ.get("INTER", "1152"))  # aiter inter_dim (w13 rows / 2) of the DSV4.1 decode experts
SIZES = [int(s) for s in os.environ.get("SIZES", "1500,1734").split(",")]
REPLAYS = int(os.environ.get("REPLAYS", "1000"))
MOE_REPLAYS = int(os.environ.get("MOE_REPLAYS", "250"))
LAYERS = int(os.environ.get("LAYERS", "43"))
TIME_REPLAYS = int(os.environ.get("TIME_REPLAYS", "100"))
MOE = os.environ.get("MOE", "1") == "1"

os.environ["VPD_D_FP8_DISPATCH"] = "1"
os.environ["VPD_FP8_COMBINE_G"] = "1"
os.environ.pop("VPD_P_FP4_DISPATCH", None)
os.environ.pop("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", None)
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"  # what vLLM's mxfp4 oracle sets at weight load (interleaved a8w4)
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import d_fp8_dispatch  # noqa: E402
import fp8_combine_g  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

CNT = {"q8": 0, "sort": 0}


def init_vllm(rank, local):
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    pc = ParallelConfig(data_parallel_size=2, distributed_executor_backend="external_launcher",
                        all2all_backend="allgather_reducescatter")
    cm = set_current_vllm_config(VllmConfig(parallel_config=pc))
    cm.__enter__()
    init_distributed_environment(world_size=2, rank=rank, distributed_init_method="env://", local_rank=local,
                                 backend="nccl")
    initialize_model_parallel(1, 1)
    return cm


def ctx_for(sizes):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import DPMetadata

    md = DPMetadata(torch.tensor(sizes, dtype=torch.int32))
    md.local_sizes = list(sizes)
    return types.SimpleNamespace(dp_metadata=md, cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor=None)


def all_ok(flag):
    t = torch.tensor([1 if flag else 0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def rel_err(a, ref):
    return ((a.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()


def u8(t):
    return t.contiguous().view(torch.uint8)


def acts(n, gen, dev):
    """Activation-like bf16: per-token log-normal scale, a few hot channels, some exact zeros."""
    x = torch.randn(n, H, generator=gen, device=dev) * torch.exp(torch.randn(n, 1, generator=gen, device=dev))
    hot = torch.randint(0, H, (16,), generator=gen, device=dev)
    x[:, hot] *= 30.0
    x[:, :64] = 0.0
    return x.to(torch.bfloat16)


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = init_vllm(rank, local)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import get_dp_group, get_ep_group
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as nde

    assert nde.MoEPrepareAndFinalizeNaiveDPEPModular.prepare.__module__ == "d_fp8_dispatch", "prepare not patched"
    assert mk.FusedMoEKernelModularImpl._prepare.__module__ == "d_fp8_dispatch", "mk._prepare not patched"
    rocm_aiter_ops.register_ops_once()
    import aiter.fused_moe as afm
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    # count aiter's own activation quant (fused or split) vs scale-only sort (passthrough)
    o_q8, o_sort = afm.fused_dynamic_mxfp8_quant_moe_sort, afm.mxfp4_moe_sort_fwd

    def q8(*a, **k):
        CNT["q8"] += 1
        return o_q8(*a, **k)

    def srt(*a, **k):
        CNT["sort"] += 1
        return o_sort(*a, **k)

    afm.fused_dynamic_mxfp8_quant_moe_sort, afm.mxfp4_moe_sort_fwd = q8, srt
    o_cfg = afm.get_2stage_cfgs
    KN = {}

    def cfg_rec(*a, **k):
        md = o_cfg(*a, **k)
        names = []
        for st in (md.stage1, md.stage2):
            kw = getattr(st, "keywords", None) or {}
            fn = getattr(st, "func", st)
            names.append(str(kw.get("kernelName", kw.get("kernelName1", kw.get("kernelName2", getattr(fn, "__name__", fn))))))
        KN["last"] = f"{names[0]} + {names[1]}"
        return md

    afm.get_2stage_cfgs = cfg_rec

    mgr = get_ep_group().device_communicator.all2all_manager
    dpg = get_dp_group()
    print(f"rank {rank}: all2all {type(mgr).__name__}, dp ws {dpg.world_size}, aiter_ag_rs="
          f"{getattr(dpg.device_communicator, 'use_aiter_ag_rs', None)}, DEBUG_HIP_GRAPH_CLASSIC_PATH="
          f"{os.environ.get('DEBUG_HIP_GRAPH_CLASSIC_PATH')}, MOE={MOE}", flush=True)

    # ---------------- experts (DSV4.1 decode shape, random MXFP4 weights, vLLM oracle shuffle) ----------------
    gen = torch.Generator(device=dev).manual_seed(1234)  # same weights on both ranks
    w13s = w2s = s13s = s2s = None
    if MOE:
        fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
        w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
        s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
        w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
        s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)
        w13s = shuffle_weight(w13.view(fp4), is_guinterleave=True, gate_up=True).view(fp4)  # new object: no attrs,
        w2s = shuffle_weight(w2.view(fp4), is_guinterleave=True, gate_up=False).view(fp4)   # like nn.Parameter
        w13s.is_shuffled = True
        w2s.is_shuffled = True
        s13s = shuffle_scale(s13.view(e8m0).reshape(-1, H // 32), E, True, True)
        s2s = shuffle_scale(s2.view(e8m0).reshape(-1, INTER // 32), E, True, False)
        del w13, w2, s13, s2
        torch.cuda.empty_cache()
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

    fe = object.__new__(ram.AiterMxfp4Experts)
    fe.__dict__.update(quant_config=qc, moe_config=mc)
    pf = nde.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2)
    fake_mk = types.SimpleNamespace(prepare_finalize=pf, fused_experts=fe)

    def disp_fp8(x, tw, tid):  # through the modular kernel's _prepare (sets the experts context) -> patched prepare
        a1q, a1s, _, ids, wts = mk.FusedMoEKernelModularImpl._prepare(fake_mk, x, tw, tid, E, None, False)
        return a1q, a1s, ids, wts

    def disp_bf16(x, tw, tid):  # no experts context -> stock prepare
        a1q, a1s, _, ids, wts = pf.prepare(x, tw, tid, E, None, False, qc, True)
        assert a1s is None
        return a1q, ids, wts

    def deq(q, s):
        m = q.shape[0]
        sc = torch.exp2(s.view(torch.uint8).float() - 127.0)
        return (q.float().view(m, H // 32, 32) * sc[:, :, None]).view(m, H).to(torch.bfloat16)

    def routing(n, g):
        tw = torch.softmax(torch.randn(n, TOPK, generator=g, device=dev), -1)
        tid = torch.stack([torch.randperm(E, generator=g, device=dev)[:TOPK] for _ in range(n)]).to(torch.int32) \
            if 0 < n <= 64 else torch.randint(0, E, (n, TOPK), generator=g, device=dev, dtype=torch.int32)
        return tw, tid

    # ---------------- 0. experts: bf16 input vs pre-quantized MXFP8 input ----------------
    # Stage-1 GEMM inputs (a1, sorted E8M0 scales) are compared bytewise. aiter allocates them with torch.empty and
    # leaves sort padding unwritten, so torch.empty is zero-filling inside aiter.ops.quant while comparing. The final
    # outputs cannot be compared bitwise: stage 2 accumulates with atomics (bf16 path differs run to run), so their
    # difference is reported next to that run-to-run noise.
    import aiter.ops.quant as aq

    class _ZeroTorch:
        empty = staticmethod(torch.zeros)

        def __getattr__(self, k):
            return getattr(torch, k)

    def stage1_inputs(x, scale, tw, tid):
        cap = {}

        # stage 1 only (model_dim columns); stage 2 quantizes the intermediate (inter_dim columns) with the same call
        def q8c(*a, **k):
            r = q8(*a, **k)
            inp = k.get("input", a[0] if a else None)
            if inp is not None and inp.shape[-1] == H:
                cap["a1"], cap["s"] = r
                cap["n_q1"] = cap.get("n_q1", 0) + 1
            return r

        def srtc(*a, **k):
            r = srt(*a, **k)
            if k.get("cols", a[4] if len(a) > 4 else None) == H:
                cap["s"] = r
                cap["n_s1"] = cap.get("n_s1", 0) + 1
            return r

        afm.fused_dynamic_mxfp8_quant_moe_sort, afm.mxfp4_moe_sort_fwd = q8c, srtc
        aq.torch = _ZeroTorch()
        try:
            out = moe(x, scale, tw, tid)
        finally:
            aq.torch = torch
            afm.fused_dynamic_mxfp8_quant_moe_sort, afm.mxfp4_moe_sort_fwd = q8, srt
        if "a1" not in cap:
            cap["a1"] = x
        return out, cap

    t0 = time.time()
    if MOE:
        ok_all = True
        for M in [1, 2, 12, 64, 200, 341, 342, 1000, 3000, 3468]:
            g = torch.Generator(device=dev).manual_seed(77 + M)
            x = acts(M, g, dev)
            tw, tid = routing(M, g)
            c0 = dict(CNT)
            ref, cr = stage1_inputs(x, None, tw, tid)
            kn_b = KN.get("last")
            c1 = dict(CNT)
            ref2 = moe(x, None, tw, tid)
            q, s = d_fp8_dispatch.mxfp8_quant(x)
            c2 = dict(CNT)
            out, cf = stage1_inputs(q, s, tw, tid)
            kn_f = KN.get("last")
            c3 = dict(CNT)
            torch.cuda.synchronize()
            eq_a = cr["a1"].dtype == cf["a1"].dtype and torch.equal(u8(cr["a1"]), u8(cf["a1"]))
            eq_s = cr["s"].shape == cf["s"].shape and torch.equal(u8(cr["s"]), u8(cf["s"]))
            ref_q = cr.get("n_q1", 0)
            pt_q, pt_s = cf.get("n_q1", 0), cf.get("n_s1", 0)
            noise, diff = rel_err(ref2, ref), rel_err(out, ref)
            ok = eq_a and eq_s and pt_q == 0 and pt_s == 1 and ref_q == 1 and kn_b == kn_f  # outputs: informational
            ok_all &= ok
            print(f"RESULT experts rank {rank} M {M}: stage-1 inputs fp8 a1 equal {eq_a}, sorted e8m0 scales equal "
                  f"{eq_s} ({tuple(cf['s'].shape)}); aiter act quant calls bf16 {ref_q} / fp8 {pt_q}, scale sorts fp8 "
                  f"{pt_s}; output rel diff {diff:.2e} vs bf16 run-to-run {noise:.2e}; kernels same {kn_b == kn_f}: {kn_f} -> "
                  f"{'PASS' if ok else 'FAIL'}",
                  flush=True)
        ok_all = all_ok(ok_all)
        if rank == 0:
            print(f"RESULT experts overall {'PASS' if ok_all else 'FAIL'} ({time.time() - t0:.0f} s)", flush=True)

    # ---------------- 1. eager dispatch exactness ----------------
    t0 = time.time()
    cases = [(s, s) for s in SIZES] + [(1734, 1200), (1500, 900), (2000, 0), (0, 2000), (1, 1733), (300, 300), (6, 6)]
    all_pass = True
    for ci, sizes in enumerate(cases):
        with override_forward_context(ctx_for(sizes)):
            n = sizes[rank]
            g = torch.Generator(device=dev).manual_seed(1000 * ci + rank)
            x = acts(n, g, dev)
            tw, tid = routing(n, g)
            gb, ids_b, wts_b = disp_bf16(x, tw, tid)
            q, s, ids, wts = disp_fp8(x, tw, tid)
            q2, s2, _, _ = disp_fp8(x, tw, tid)
            rq, rs = d_fp8_dispatch.mxfp8_quant(gb)
            torch.cuda.synchronize()
            fp8 = q.dtype == torch.float8_e4m3fn
            eq_q = fp8 and torch.equal(u8(q), u8(rq)) and torch.equal(u8(s), u8(rs))
            det = torch.equal(u8(q), u8(q2)) and torch.equal(u8(s), u8(s2))
            eq_r = torch.equal(ids, ids_b) and torch.equal(wts, wts_b)
            dq_err = rel_err(deq(q, s), gb) if sum(sizes) else 0.0
            eq_m = True
            if MOE and sum(sizes):
                _, cf = stage1_inputs(q, s, wts, ids)
                _, cr = stage1_inputs(gb, None, wts_b, ids_b)
                eq_m = torch.equal(u8(cf["a1"]), u8(cr["a1"])) and torch.equal(u8(cf["s"]), u8(cr["s"]))
            ok = all_ok(eq_q and det and eq_r and eq_m)
            all_pass &= ok
        print(f"RESULT eager rank {rank} sizes {sizes}: fp8 {fp8}, (q,scale) == mxfp8_quant(stock bf16 gather) {eq_q}, "
              f"deterministic {det}, topk == {eq_r}, stage-1 inputs == stock {eq_m if MOE else 'n/a'}, dequant rel err "
              f"{dq_err:.4f} -> {'PASS' if ok else 'FAIL'}", flush=True)
    # bound fallback: above aiter's bf16/fp8 bound the kernel would run bf16 activations -> must stay stock bf16
    os.environ["AITER_BF16_FP8_MOE_BOUND"] = "100000"
    with override_forward_context(ctx_for((300, 300))):
        g = torch.Generator(device=dev).manual_seed(5 + rank)
        x = acts(300, g, dev)
        tw, tid = routing(300, g)
        a, _, _, _ = disp_fp8(x, tw, tid)
        b, _, _ = disp_bf16(x, tw, tid)
        ok = all_ok(a.dtype == torch.bfloat16 and torch.equal(a, b))
    os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
    all_pass &= ok
    print(f"RESULT eager rank {rank} bound fallback (AITER_BF16_FP8_MOE_BOUND > tokens): stock bf16 {ok} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    if rank == 0:
        print(f"RESULT eager overall {'PASS' if all_pass else 'FAIL'} ({time.time() - t0:.0f} s)", flush=True)
    dist.barrier()

    # ---------------- 2./3. graphs ----------------
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for n in SIZES:
        sizes = (n, n)
        ctx = ctx_for(sizes)
        pool = torch.cuda.graph_pool_handle()
        gen = torch.Generator(device=dev).manual_seed(4242 + rank)
        w = [(torch.randn(H, H, generator=gen, device=dev) / H ** 0.5).to(torch.bfloat16) for _ in range(LAYERS)]
        x_in = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        tw_in = torch.empty(n, TOPK, dtype=torch.float32, device=dev)
        tid_in = torch.empty(n, TOPK, dtype=torch.int32, device=dev)

        def comb_fp8(y):
            return mgr.combine_into_output(y, torch.empty(n, H, dtype=torch.bfloat16, device=dev))

        def comb_bf16(y):
            out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
            return dpg.reduce_scatterv_into_output(y, out, dim=0, sizes=mgr._get_sizes(n, dpg))

        def step(fp8, comb):  # dispatch + dummy GEMM + combine
            x = x_in
            for li in range(LAYERS):
                if fp8:
                    q, s, _, _ = disp_fp8(x, tw_in, tid_in)
                    gx = deq(q, s)
                else:
                    gx, _, _ = disp_bf16(x, tw_in, tid_in)
                    if fp8 is None:  # the experts' own MXFP8 quant on the gathered bf16
                        gx = deq(*d_fp8_dispatch.mxfp8_quant(gx))
                x = comb(gx @ w[li]) * 0.7
            return x

        def step_moe(fp8, comb):  # dispatch + real experts + combine
            x = x_in
            for _ in range(LAYERS):
                if fp8:
                    q, s, ids, wts = disp_fp8(x, tw_in, tid_in)
                    y = moe(q, s, wts, ids)
                else:
                    gx, ids, wts = disp_bf16(x, tw_in, tid_in)
                    y = moe(gx, None, wts, ids)
                yc = comb(y).float()
                x = (x_in.float() + 0.1 * yc * torch.rsqrt(yc.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            return x

        def ag_layers(fp8):
            outs = []
            for _ in range(LAYERS):
                outs.append(disp_fp8(x_in, tw_in, tid_in)[0] if fp8 else disp_bf16(x_in, tw_in, tid_in)[0])
            return outs[-1]

        def new_data(i):
            g = torch.Generator(device=dev).manual_seed(100000 * n + 2 * i + rank)
            x_in.copy_(acts(n, g, dev))
            tw, tid = routing(n, g)
            tw_in.copy_(tw)
            tid_in.copy_(tid)

        fns = [("step_fp8", lambda: step(True, comb_fp8)), ("step_bf16", lambda: step(False, comb_bf16)),
               ("ag_fp8", lambda: ag_layers(True)), ("ag_bf16", lambda: ag_layers(False)),
               ("step_fp8d_bf16c", lambda: step(True, comb_bf16)), ("step_bf16q_bf16c", lambda: step(None, comb_bf16))]
        if MOE:
            fns += [("moe_fp8", lambda: step_moe(True, comb_fp8)), ("moe_bf16", lambda: step_moe(False, comb_bf16)),
                    ("moe_fp8d_bf16c", lambda: step_moe(True, comb_bf16))]
        fdict = dict(fns)
        with override_forward_context(ctx):
            new_data(0)
            graphs = {}
            with graph_capture(device=dev) as gc:
                for _ in range(2):
                    for _, fn in fns:
                        fn()
                torch.cuda.synchronize()
                d_fp8_dispatch._logged["n"] = 0
                fp8_combine_g._logged["n"] = 0
                sys.stderr.write(f"[test] rank {rank} n {n}: capturing (patched-module log lines below are capture-time)\n")
                for name, fn in fns:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, pool=pool, stream=gc.stream):
                        o = fn()
                    graphs[name] = (gr, o)
                    torch.cuda.synchronize()
                print(f"RESULT capture rank {rank} n {n}: captured {[k for k, _ in fns]}", flush=True)
                dist.barrier()

                checks = [("step_fp8", REPLAYS)] + ([("moe_fp8", MOE_REPLAYS)] if MOE else [])
                for name, reps in checks:
                    # dummy step: torch.equal graph vs eager. Real-MoE step: aiter's stage 2 accumulates with atomics
                    # (not bitwise reproducible even eagerly), so graph-vs-eager rel diff is held against the
                    # eager-vs-eager rel diff of the same input.
                    exact = not name.startswith("moe")
                    gr, o = graphs[name]
                    bad, first_bad, maxd, t1, worst, nz_max = 0, None, 0.0, time.time(), 0.0, 0.0
                    for i in range(reps):
                        new_data(i + 1)
                        gr.replay()
                        ref = fdict[name]()
                        if exact:
                            if not torch.equal(o, ref):
                                bad += 1
                                first_bad = first_bad if first_bad is not None else i
                                maxd = max(maxd, (o.float() - ref.float()).abs().max().item())
                        else:
                            ref2 = fdict[name]()
                            d, nz = rel_err(o, ref), rel_err(ref2, ref)
                            nz_max = max(nz_max, nz)
                            worst = max(worst, d / max(nz, 1e-7))
                            maxd = max(maxd, d)
                            if not (d <= 3 * nz_max + 1e-5) or not torch.isfinite(o).all():
                                bad += 1
                                first_bad = first_bad if first_bad is not None else i
                    torch.cuda.synchronize()
                    ok = all_ok(bad == 0)
                    detail = (f"mismatches vs eager {bad}{f' (first at {first_bad}, max diff {maxd:.3g})' if bad else ''}"
                              if exact else f"rel diff vs eager max {maxd:.2e}, worst ratio to eager run-to-run "
                              f"{worst:.2f}, eager run-to-run max {nz_max:.2e}, outside 3x noise {bad}")
                    print(f"RESULT replay rank {rank} n {n} {name}: {reps} replays, {detail}, {time.time() - t1:.0f} s "
                          f"-> {'PASS' if ok else 'FAIL'}", flush=True)
                # dispatch exactness inside graphs: fp8 dispatch == bf16 dispatch + the experts' own quant
                eq_all = True
                for i in range(20):
                    new_data(10000 + i)
                    graphs["step_fp8d_bf16c"][0].replay()
                    graphs["step_bf16q_bf16c"][0].replay()
                    eq_all &= torch.equal(graphs["step_fp8d_bf16c"][1], graphs["step_bf16q_bf16c"][1])
                ok = all_ok(eq_all)
                print(f"RESULT rank {rank} n {n} graph step fp8-dispatch == graph step bf16-dispatch + MXFP8 quant (both "
                      f"bf16 combine, {LAYERS} chained layers) over 20 inputs: {eq_all} -> {'PASS' if ok else 'FAIL'}",
                      flush=True)
                if MOE:
                    ga, gb_ = graphs["moe_fp8d_bf16c"], graphs["moe_bf16"]
                    ga[0].replay()
                    gb_[0].replay()
                    ra = ga[1].clone()
                    rb = gb_[1].clone()
                    gb_[0].replay()
                    print(f"RESULT rank {rank} n {n} graph MoE step fp8-dispatch vs bf16-dispatch (bf16 combine): rel "
                          f"diff {rel_err(ra, rb):.2e} vs bf16 graph run-to-run {rel_err(gb_[1], rb):.2e}", flush=True)
                if MOE:
                    gr, o = graphs["moe_fp8"]
                    gr.replay()
                    graphs["moe_bf16"][0].replay()
                    print(f"RESULT rank {rank} n {n} moe_fp8 (fp8 dispatch + fp8 combine) vs moe_bf16: rel err "
                          f"{rel_err(o, graphs['moe_bf16'][1]):.4f}", flush=True)

                tres = {}
                for name, _ in fns:
                    gr, _ = graphs[name]
                    for _ in range(5):
                        gr.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    ev_s.record()
                    for _ in range(TIME_REPLAYS):
                        gr.replay()
                    ev_e.record()
                    torch.cuda.synchronize()
                    tres[name] = ev_s.elapsed_time(ev_e) / TIME_REPLAYS
                if rank == 0:
                    msg = (f"RESULT timing n {n}/rank (graph, {TIME_REPLAYS} replays): dispatch per layer bf16 AG "
                           f"{1e3 * tres['ag_bf16'] / LAYERS:.1f} us vs fp8 quant+AG {1e3 * tres['ag_fp8'] / LAYERS:.1f} "
                           f"us; dummy step bf16 {tres['step_bf16']:.3f} ms, fp8d+bf16c {tres['step_fp8d_bf16c']:.3f}, "
                           f"fp8d+fp8c {tres['step_fp8']:.3f} ms")
                    if MOE:
                        msg += (f"; MoE step bf16 {tres['moe_bf16']:.3f} ms, fp8d+bf16c {tres['moe_fp8d_bf16c']:.3f} "
                                f"ms, fp8d+fp8c {tres['moe_fp8']:.3f} ms ({tres['moe_bf16'] - tres['moe_fp8']:+.3f} "
                                f"ms, fp8d alone {tres['moe_bf16'] - tres['moe_fp8d_bf16c']:+.3f} ms)")
                    print(msg, flush=True)
            del graphs
            torch.cuda.synchronize()
            dist.barrier()
    print(f"rank {rank}: done", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
