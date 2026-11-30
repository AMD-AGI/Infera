#!/usr/bin/env python3
"""Test of instr/p_fp4_passthrough.py (prefill MXFP4 dispatch handed to the a4w4 experts without dequant -> requant).

Experts: DSV4.1-Flash prefill shape (384 experts, hidden 5120, aiter inter_dim 1152, topk 6, swiglu_limit 10), random
MXFP4 weights shuffled like vLLM's use_separated_a4w4 path, called through vLLM's rocm_aiter_fused_experts with the
a4w4 kwargs (gate SEPARATED, q_dtype_a fp4x2) -> aiter fused_moe (tuned dsv41 rows).

WORLD_SIZE 1 (python): aiter level.
  A. quant: mxfp4_quant_rt (Triton, what the dispatch uses) vs per_1x32_mx_quant_hip (aiter's own quant of bf16):
     byte agreement of codes and scales, relative error of each vs the bf16 input; hip requant of the Triton dequant
     == Triton bytes (the round trip is value-preserving).
  B. experts: current path moe(dequant(q, s)) vs passthrough moe(q fp4x2, s e8m0) at many M: stage-1 inputs (per-token
     scales into mxfp4_moe_sort_hip, A into gemm1), stage-1 output rows, final output (torch.equal); which aiter branch
     ran (quant+sort vs sort only), kernel names; plus moe(bf16 x) (aiter quantizes the raw input) for the numeric
     difference Triton vs hip quant.
  C. timing at M = TIME_M (default 32768 = 16k tokens/rank x 2): quant + dequant + experts vs quant + experts, CUDA
     events + per-kernel profile.
WORLD_SIZE 2 (torchrun): real vLLM DP2 (AgRsAll2AllManager), real MoEPrepareAndFinalizeNaiveDPEPModular +
  FusedMoEKernelModularImpl + AiterMxfp4Experts, p_fp8_combine and p_moe_chunk2 loaded. "deq" mode (= p_fp4_dispatch2:
  quant -> AG -> dequant) vs "pass" on equal / unequal / zero splits, K=1 and K=3 (torch.equal), stock bf16 path as a
  numeric reference; whole MoE layer timing at 16384 tokens/rank (LAYERS calls) and peak memory.
Env: MS (B's M list), TIME_M, REPS, LAYERS.
"""
import os
import statistics
import sys
import time
import types

H, E, TOPK, INTER = 5120, 384, 6, 1152
WS = int(os.environ.get("WORLD_SIZE", "1"))
REPS = int(os.environ.get("REPS", "20"))
LAYERS = int(os.environ.get("LAYERS", "10"))
TIME_M = int(os.environ.get("TIME_M", "32768"))
MS = [int(s) for s in os.environ.get("MS", "513,777,1024,2051,4096,6000,8192,10923,12000,16384,21846,32768").split(",")]

os.environ.update(VLLM_ROCM_USE_AITER="1", VLLM_ROCM_USE_AITER_MOE="1", VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4="1")
os.environ.pop("VPD_P_FP4_DISPATCH2", None)
os.environ.pop("VPD_P_FP4_DISPATCH", None)
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
if WS == 2:
    os.environ.update(VPD_P_FP4_PASSTHROUGH="1", VPD_P_FP8_COMBINE="1", VPD_P_MOE_CHUNKS="3")
    import p_fp4_passthrough as P  # noqa: E402
    import p_fp8_combine  # noqa: F401,E402
    import p_moe_chunk2 as C  # noqa: E402

import torch  # noqa: E402

from mxfp4_dequant import mxfp4_to_bf16  # noqa: E402
from mxfp4_quant_rt import dynamic_mxfp4_quant  # noqa: E402

FP4, E8M0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu


def acts(n, gen, dev):
    """Activation-like bf16: per-token log-normal scale, a few hot channels, some exact zeros."""
    x = torch.randn(n, H, generator=gen, device=dev) * torch.exp(torch.randn(n, 1, generator=gen, device=dev))
    hot = torch.randint(0, H, (16,), generator=gen, device=dev)
    x[:, hot] *= 30.0
    x[:, :64] = 0.0
    return x.to(torch.bfloat16)


def routing(n, gen, dev, skew=0.6):
    pop = torch.exp(skew * torch.randn(E, generator=gen, device=dev))
    ids = torch.multinomial(pop.expand(n, E), TOPK, replacement=False, generator=gen).to(torch.int32) if n else \
        torch.empty((0, TOPK), dtype=torch.int32, device=dev)
    w = torch.softmax(torch.randn(n, TOPK, generator=gen, device=dev), dim=-1).float()
    return ids, w


_LUT = {}


def deq_ok(q, s):
    """Reference MXFP4 -> bf16 (E2M1 LUT 0, .5, 1, 1.5, 2, 3, 4, 6; low nibble = even element; E8M0 2^(e-127))."""
    q8, s8 = u8(q), u8(s)
    lut = _LUT.get(q8.device)
    if lut is None:
        v = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=q8.device)
        lut = _LUT[q8.device] = torch.cat([v, -v])
    m, kb = q8.shape
    codes = torch.stack([q8 & 0xF, q8 >> 4], dim=-1).reshape(m, 2 * kb).long()
    sc = torch.exp2(s8[:m, : 2 * kb // 32].float() - 127.0).repeat_interleave(32, dim=1)
    return (lut[codes] * sc).to(torch.bfloat16)


def rel(a, ref):
    return ((a.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()


def u8(t):
    return t.contiguous().view(torch.uint8)


def build_experts(dev):
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram

    rocm_aiter_ops.register_ops_once()
    g = torch.Generator(device=dev).manual_seed(1234)
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=g, device=dev, dtype=torch.uint8)
    s13 = torch.randint(119, 122, (E, 2 * INTER, H // 32), generator=g, device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=g, device=dev, dtype=torch.uint8)
    s2 = torch.randint(119, 122, (E, H, INTER // 32), generator=g, device=dev, dtype=torch.uint8)
    w13s = shuffle_weight(w13.view(FP4), is_guinterleave=False, gate_up=True).view(FP4)
    w2s = shuffle_weight(w2.view(FP4), is_guinterleave=False, gate_up=False).view(FP4)
    w13s.is_shuffled = True
    w2s.is_shuffled = True
    s13s = shuffle_scale(s13.view(E8M0).reshape(-1, H // 32), E, False, True)
    s2s = shuffle_scale(s2.view(E8M0).reshape(-1, INTER // 32), E, False, False)
    del w13, w2, s13, s2
    torch.cuda.empty_cache()
    mc = types.SimpleNamespace(
        hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
        intermediate_pad=None, tp_size=1, swiglu_limit=10.0, activation_situ_beta=None,
        activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=True, activation=MoEActivation.SILU,
        use_mori_epv1_kernels=False,
        moe_parallel_config=types.SimpleNamespace(dp_size=2, use_ep=False, use_passthrough_all2all=False))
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
    return moe, fe, w13s, w2s, extra


# ------------------------------------------------------------------------------------------------ single GPU
def single():
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    free = torch.cuda.mem_get_info()[0] / 2**30
    print(f"device {torch.cuda.get_device_name(0)} pci {torch.cuda.get_device_properties(0).pci_bus_id if hasattr(torch.cuda.get_device_properties(0), 'pci_bus_id') else '?'} free {free:.0f} GiB", flush=True)
    assert free > 200, "GPU not free"
    import aiter.fused_moe as afm
    import aiter.ops.flydsl.mxfp4_gemm1_kernels as g1m
    import aiter.ops.quant as aq
    from aiter.ops.quant import per_1x32_mx_quant_hip

    gen = torch.Generator(device=dev).manual_seed(7)
    # ---------------- A. quant ----------------
    x = acts(32768, gen, dev)
    qt, st = dynamic_mxfp4_quant(x)
    qh, sh = per_1x32_mx_quant_hip(x, quant_dtype=FP4, shuffle=False)
    qh, sh = u8(qh)[:, : H // 2], u8(sh)[: x.shape[0], : H // 32]
    qt, st = u8(qt), u8(st)
    xt = deq_ok(qt, st)
    xh = deq_ok(qh, sh)
    xb = mxfp4_to_bf16(qt, st, low_first=True)  # instr/mxfp4_dequant.py, what p_fp4_dispatch(2) feeds the experts
    print(f"RESULT mxfp4_dequant.py vs reference decode: values equal {(xb == xt).float().mean().item():.6f}, rel err "
          f"vs bf16 input {rel(xb, x):.4f} (reference decode {rel(xt, x):.4f}); per code: " + ", ".join(
              f"{c}->{mxfp4_to_bf16(torch.full((1, 16), c * 17, dtype=torch.uint8, device=dev), torch.full((1, 1), 127, dtype=torch.uint8, device=dev))[0, 0].item():g}"
              for c in range(8)), flush=True)
    qr, sr = per_1x32_mx_quant_hip(xt, quant_dtype=FP4, shuffle=False)
    qr, sr = u8(qr)[:, : H // 2], u8(sr)[: x.shape[0], : H // 32]
    nz = x.view(-1, 32).abs().amax(1) > 0
    print(f"RESULT quant M=32768: scale bytes equal {(st == sh).float().mean().item():.6f}, code bytes equal "
          f"{(qt == qh).float().mean().item():.6f}, dequant values equal {(xt == xh).float().mean().item():.6f}; "
          f"rel err vs bf16: triton {rel(xt, x):.4f} hip {rel(xh, x):.4f}; rel diff triton-vs-hip dequant "
          f"{rel(xt, xh):.4f}", flush=True)
    d = (st.view(-1).int() - sh.view(-1).int())[nz]
    print(f"RESULT quant scale diff (triton - hip) over nonzero blocks: " +
          ", ".join(f"{v}: {(d == v).sum().item()}" for v in torch.unique(d).tolist()), flush=True)
    print(f"RESULT roundtrip hip_quant(dequant(triton)): codes equal {torch.equal(qr, qt)}, scales equal "
          f"{torch.equal(sr, st)} (nonzero blocks {torch.equal(sr.view(-1)[nz], st.view(-1)[nz])}), values equal "
          f"{torch.equal(deq_ok(qr, sr), xt)}", flush=True)
    del x, qt, st, qh, sh, xt, xh, qr, sr, xb
    torch.cuda.empty_cache()

    # ---------------- B. experts ----------------
    moe, _, _, _, _ = build_experts(dev)
    CNT = {"qsort": 0, "sort": 0}
    CAP = {}
    o_qs, o_sort, o_hip_sort, o_g1 = (afm.fused_dynamic_mxfp4_quant_moe_sort, afm.mxfp4_moe_sort_fwd,
                                      aq.mxfp4_moe_sort_hip, g1m.flydsl_mxfp4_gemm1)

    def qs(*a, **k):
        CNT["qsort"] += 1
        return o_qs(*a, **k)

    def srt(*a, **k):
        CNT["sort"] += 1
        return o_sort(*a, **k)

    def hip_sort(out_scale, scale, *a, **k):
        CAP["tok_scale"] = u8(scale).clone()
        return o_hip_sort(out_scale, scale, *a, **k)

    def g1(**kw):
        r = o_g1(**kw)
        CAP["a_quant"] = u8(kw["a_quant"]).clone()
        CAP["m_ind"] = kw["m_indices"].clone()
        CAP["eids"] = kw["sorted_expert_ids"].clone()
        CAP["BM"] = kw["BM"]
        CAP["a_scale"] = u8(kw["a_scale_sorted_shuffled"]).clone()
        CAP["inter"] = u8(kw["inter_sorted_quant"]).clone()
        CAP["ntok"] = kw["n_tokens"]
        CAP["inline"] = kw["inline_quant"]
        return r

    afm.fused_dynamic_mxfp4_quant_moe_sort, afm.mxfp4_moe_sort_fwd = qs, srt
    aq.mxfp4_moe_sort_hip, g1m.flydsl_mxfp4_gemm1 = hip_sort, g1
    o_make = afm._make_mxfp4_metadata
    KN = {}

    def make(kn1, kn2, *a, **k):
        KN["k"] = (kn1, kn2)
        return o_make(kn1, kn2, *a, **k)

    afm._make_mxfp4_metadata = make
    allok = True
    for M in MS:
        x = acts(M, gen, dev)
        ids, w = routing(M, gen, dev)
        q, s = dynamic_mxfp4_quant(x)
        res = {}
        for name in ("old", "fixed", "pass", "stock", "stock2", "fixed2"):
            CAP.clear()
            CNT.update(qsort=0, sort=0)
            KN.clear()
            if name == "old":  # p_fp4_dispatch2: mxfp4_dequant.py, aiter requantizes
                out = moe(mxfp4_to_bf16(q, s, low_first=True), None, w, ids)
            elif name in ("fixed", "fixed2"):  # same with a correct decode
                out = moe(deq_ok(q, s), None, w, ids)
            elif name == "pass":
                out = moe(q.view(FP4), s.view(E8M0), w, ids)
            else:  # bf16 dispatch: aiter quantizes the raw activations (hip per_1x32)
                out = moe(x, None, w, ids)
            torch.cuda.synchronize()
            res[name] = (out.clone(), dict(CAP), dict(CNT))
        of, cf, nf = res["fixed"]
        op, cp, np_ = res["pass"]
        oo, os_, os2 = res["old"][0], res["stock"][0], res["stock2"][0]
        def rows(c):  # stage-1 output rows keyed by (expert, token): moe_sorting's order within an expert can vary
            mi = c["m_ind"].long()
            ex = c["eids"].long().repeat_interleave(c["BM"])[: mi.numel()]
            v = mi < M
            key = ex[v] * (M + 1) + mi[v]
            return c["inter"][: mi.numel()][v][torch.argsort(key)]

        cf2 = res["fixed2"][1]
        if torch.equal(cf["m_ind"], cf2["m_ind"]):
            v2 = cf["m_ind"] < M
            det = f"fixed rerun (same order): rows equal {torch.equal(cf['inter'][: v2.numel()][v2], cf2['inter'][: v2.numel()][v2])}, out equal {torch.equal(of, res['fixed2'][0])}"
        else:
            det = f"fixed rerun: sort order differs, out equal {torch.equal(of, res['fixed2'][0])}"
        same_order = torch.equal(cf["m_ind"], cp["m_ind"])
        if same_order:  # positional: valid rows of the stage-1 output, and the sorted+shuffled A scales (32-row chunks)
            v = cf["m_ind"] < M
            nchunk = (v.nonzero().max().item() // 32 + 1) if v.any() else 0
            sc_eq = torch.equal(cf["a_scale"].view(-1)[: nchunk * 32 * (H // 32)], cp["a_scale"].view(-1)[: nchunk * 32 * (H // 32)])
            same_inter = f"same sort order, rows equal {torch.equal(cf['inter'][: v.numel()][v], cp['inter'][: v.numel()][v])}, sorted A scales equal {sc_eq}"
        else:
            same_inter = f"sort order differs (moe_sorting), keyed rows equal {torch.equal(rows(cf), rows(cp))}"
        nzc = (cf["a_quant"] != cp["a_quant"])
        neg0 = ((cf["a_quant"] ^ cp["a_quant"]) & ~((cf["a_quant"] ^ cp["a_quant"]) & 0x77)).bool()  # only sign bits differ
        eq = torch.equal(of, op)
        allok &= (rel(op, of) <= max(3 * rel(os2, os_), 2e-3)) and np_["qsort"] == 0 and np_["sort"] == 1
        print(f"RESULT experts M={M}: pass==fixed {eq} (rel {rel(op, of):.1e}); gemm1 A bytes differing {nzc.sum().item()} "
              f"(of which sign-of-zero only {(nzc & neg0).sum().item()}), gemm1 out rows equal {same_inter}; aiter calls "
              f"fixed quant+sort {nf['qsort']} sort {nf['sort']} / pass quant+sort {np_['qsort']} sort {np_['sort']}; "
              f"inline {cp.get('inline')}; kernels {KN.get('k', 'cached')} | rel vs stock: pass {rel(op, os_):.4f} old "
              f"{rel(oo, os_):.4f}; {det}; stock rerun equal {torch.equal(os_, os2)} (rel {rel(os2, os_):.1e}); old vs pass {rel(oo, op):.4f}", flush=True)
        del x, ids, w, q, s, res, of, op, oo, os_, os2, cf, cp
        torch.cuda.empty_cache()
    print(f"RESULT experts pass vs fixed within the kernels' run-to-run noise at every M and sort-only branch taken: {allok}", flush=True)
    afm.fused_dynamic_mxfp4_quant_moe_sort, afm.mxfp4_moe_sort_fwd = o_qs, o_sort
    aq.mxfp4_moe_sort_hip, g1m.flydsl_mxfp4_gemm1 = o_hip_sort, o_g1
    afm._make_mxfp4_metadata = o_make

    # ---------------- C. timing ----------------
    M = TIME_M
    xs = [acts(M, gen, dev) for _ in range(2)]
    ids, w = routing(M, gen, dev)

    def cur(i):
        q, s = dynamic_mxfp4_quant(xs[i % 2])
        return moe(mxfp4_to_bf16(q, s, low_first=True), None, w, ids)

    def pas(i):
        q, s = dynamic_mxfp4_quant(xs[i % 2])
        return moe(q.view(FP4), s.view(E8M0), w, ids)

    for f in (cur, pas):
        for i in range(3):
            f(i)
    torch.cuda.synchronize()
    tm = {"cur": [], "pass": []}
    for r in range(REPS):
        for name, f in (("cur", cur), ("pass", pas)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for i in range(5):
                f(i)
            b.record()
            torch.cuda.synchronize()
            tm[name].append(a.elapsed_time(b) / 5)
    mc_, mp = statistics.median(tm["cur"]), statistics.median(tm["pass"])
    print(f"RESULT timing M={M} (quant + [dequant] + experts, median of {REPS}x5): cur {mc_:.3f} ms, pass {mp:.3f} ms, "
          f"saving {mc_ - mp:.3f} ms ({(mc_ - mp) / mc_ * 100:.1f}%)", flush=True)
    from torch.profiler import ProfilerActivity, profile

    for name, f in (("cur", cur), ("pass", pas)):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for i in range(5):
                f(i)
            torch.cuda.synchronize()
        agg = {}
        for e in prof.events():
            if e.device_type is not None and str(e.device_type).endswith("CUDA") and e.device_time_total > 0:
                agg[e.name] = agg.get(e.name, 0.0) + e.device_time_total / 5
        tot = sum(agg.values())
        top = sorted(agg.items(), key=lambda kv: -kv[1])[:10]
        print(f"RESULT profile {name} M={M}: total {tot:.0f} us; " + "; ".join(f"{k[:70]} {v:.0f}" for k, v in top),
              flush=True)
    # memory: peak of one call each
    for name, f in (("cur", cur), ("pass", pas)):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        f(0)
        torch.cuda.synchronize()
        print(f"RESULT peak extra memory {name} M={M}: {(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB",
              flush=True)


# ------------------------------------------------------------------------------------------------ 2 ranks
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
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda", local))
    return cm


def dual():
    import torch.distributed as dist

    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    free = torch.cuda.mem_get_info()[0] / 2**30
    assert free > 200, f"GPU {local} not free ({free:.0f} GiB)"
    cm = init_vllm(rank, local)  # noqa: F841
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import DPMetadata, override_forward_context
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernelModularImpl
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as nde

    assert nde.MoEPrepareAndFinalizeNaiveDPEPModular.prepare.__module__ == "p_fp4_passthrough", "prepare not patched"
    moe, fe, w13s, w2s, _ = build_experts(dev)
    kern = FusedMoEKernelModularImpl(nde.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2), fe)
    assert kern.prepare_finalize._vpd_fe is fe

    def all_ok(flag):
        t = torch.tensor([1 if flag else 0], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return bool(t.item())

    def run(x, ids, w, sizes):
        md = DPMetadata(torch.tensor(sizes, dtype=torch.int32))
        md.local_sizes = list(sizes)
        ctx = types.SimpleNamespace(dp_metadata=md, cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor=None)
        with override_forward_context(ctx):
            return kern.apply(x, w13s, w2s, ids, w)

    import mxfp4_dequant as MD

    PASS_MIN, buggy = P._PASS_MIN, MD.mxfp4_to_bf16

    def set_mode(m):
        """stock: bf16 AG, aiter quantizes; old: p_fp4_dispatch2 (mxfp4_dequant.py); fixed: same with a correct
        decode; pass: p_fp4_passthrough."""
        P._PASS_MIN = (1 << 62) if m == "stock" else PASS_MIN
        P._DEQ = m in ("old", "fixed")
        MD.mxfp4_to_bf16 = (lambda q, s, low_first=True: deq_ok(q, s)) if m == "fixed" else buggy

    cases = [(16384, 16384), (6000, 5000), (4100, 1), (2, 4200), (4500, 0), (0, 4500), (300, 200), (700, 0),
             (5003, 4097), (257, 256)]
    allok = True
    for ci, sizes in enumerate(cases):
        g = torch.Generator(device=dev).manual_seed(100 * ci + rank)
        n = sizes[rank]
        x = acts(n, g, dev)
        ids, w = routing(n, g, dev)
        line = []
        for K in (1, 3):
            C._K = K
            outs = {}
            for m in ("stock", "old", "fixed", "pass", "fixed2"):
                set_mode(m[:5] if m == "fixed2" else m)
                c0, n0 = C._st["chunked"], dict(P._st)
                outs[m] = run(x, ids, w, sizes).clone()
                torch.cuda.synchronize()
                outs[m + "_info"] = (C._st["chunked"] > c0, P._st["n_pass"] - n0["n_pass"], P._st["n_deq"] - n0["n_deq"])
            eq = torch.equal(outs["fixed"], outs["pass"])
            r_pf, noise = rel(outs["pass"], outs["fixed"]), rel(outs["fixed2"], outs["fixed"])
            ok = all_ok(eq or r_pf <= max(3 * noise, 2e-3))
            allok &= ok
            ch, npas, _ = outs["pass_info"]
            line.append(f"K{K}: {'chunked' if ch else 'plain'} pass-calls {npas} pass==fixed {eq} rel {r_pf:.1e} (fixed rerun rel {noise:.1e}; both ranks within noise {ok}); "
                        f"rel vs stock: pass {rel(outs['pass'], outs['stock']):.4f} old {rel(outs['old'], outs['stock']):.4f}")
        print(f"RESULT dp2 rank {rank} sizes {sizes}: " + " | ".join(line), flush=True)
        dist.barrier()
    set_mode("pass")
    if rank == 0:
        print(f"RESULT dp2 all pass vs fixed within run-to-run noise: {allok}", flush=True)

    # timing: whole MoE layer (prepare: quant+AG[+dequant]; experts; finalize: fp8 combine), 16384 tokens/rank
    n = 16384
    sizes = (n, n)
    g = torch.Generator(device=dev).manual_seed(999 + rank)
    xs = [acts(n, g, dev) for _ in range(2)]
    ids, w = routing(n, g, dev)
    for K in (1, 3):
        C._K = K
        tm = {"old": [], "pass": []}
        for m in ("old", "pass"):
            set_mode(m)
            for i in range(3):
                run(xs[i % 2], ids, w, sizes)
        torch.cuda.synchronize()
        for r in range(REPS):
            for m in ("old", "pass"):
                set_mode(m)
                dist.barrier()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for i in range(LAYERS):
                    run(xs[i % 2], ids, w, sizes)
                b.record()
                torch.cuda.synchronize()
                tm[m].append(a.elapsed_time(b) / LAYERS)
        md_, mp = statistics.median(tm["old"]), statistics.median(tm["pass"])
        mem = {}
        for m in ("old", "pass"):
            set_mode(m)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            run(xs[0], ids, w, sizes)
            torch.cuda.synchronize()
            mem[m] = (torch.cuda.max_memory_allocated() - base) / 2**20
        print(f"RESULT dp2 timing rank {rank} K={K} 16384 tok/rank, MoE layer (median of {REPS}x{LAYERS}): old "
              f"{md_:.3f} ms, pass {mp:.3f} ms, saving {md_ - mp:.3f} ms ({(md_ - mp) / md_ * 100:.1f}%); peak extra "
              f"memory old {mem['old']:.0f} MiB pass {mem['pass']:.0f} MiB", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    t0 = time.time()
    single() if WS == 1 else dual()
    print(f"done in {time.time() - t0:.0f} s", flush=True)
