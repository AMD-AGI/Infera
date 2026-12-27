#!/usr/bin/env python3
"""Eager + CUDA/HIP-graph test and timing of instr/d_moe_overlap.py (decode MoE: FP8 combine overlapped with GEMM2 split
by output columns, k39-step-breakdown #1), 2 ranks (torchrun), real vLLM DP2 state as d_a4w4_dispatch_test.py, on top
of k39's decode MoE path: d_a4w4_dispatch (MXFP4 all-gather passthrough) + aiter a4w4 experts + fp8_combine_g.
Random MXFP4 weights of the DSV4.1 decode shape (384 experts, top-6, hidden 5120, inter 1152 per rank, swiglu_limit
10), shuffled SEPARATED (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 layout), held twice: one copy for the stock layer (module
disabled, never rearranged), one for the overlap layer (rearranged in place by the module on its first call). Both go
through vLLM's real FusedMoEKernelModularImpl.apply (prepare = quant + AG, experts, finalize = combine).
  1. layout: after the first overlap call, every column part of the rearranged w2 / scale == aiter's shuffle of the raw
     column slice (bytewise); the stock copy untouched.
  2. numerics (eager) for several splits (equal / unequal / zero rows / forced one-exchange split path / below fp8_combine_g min -> copy-back / tiny M -> bf16
     dispatch + copy-back): overlap layer vs stock layer rel diff within 3x the larger run-to-run noise + TOL, finite,
     and the expected path taken (overlap / one-exchange / copy-back counters).
  3. graphs per gathered M in MS: one overlap layer captured, REPLAYS replays with new data vs eager (within 3x eager
     noise + TOL).
  4. timing per M (graph, LAYERS chained layers per replay, a residual/norm stand-in between layers, shared-expert
     stand-in on a high-priority aux stream if SHEXP=1): whole MoE layer (dispatch + experts + combine) stock vs overlap
     vs split-only (rearranged, no overlap, one exchange: the cost of the split itself); min over ROUNDS alternating rounds, max over
     ranks; prints us/layer saved and whether TARGET_US (40) is met.
Prints "RESULT PASS" / "RESULT FAIL" last (rank 0; correctness only, timing is reported separately).
Env: MS (1024,1536,2048,2560), LAYERS (12), TIME_REPLAYS (30), ROUNDS (3), REPLAYS (10), SHEXP (1), SHEXP_INTER (1152),
TOL (2e-3), TARGET_US (40), QUANT (triton), VPD_D_MOE_OVERLAP_K (2), VPD_D_MOE_OVERLAP_MIN_TOKENS (1024),
VPD_D_MOE_OVERLAP_KICK (1), VPD_D_MOE_OVERLAP_PRIO (hi), AITER_CONFIG_FMOE (default: k39's a4map4096to2048s table).
"""
import os
import sys
import time
import types

H, E, TOPK = 5120, 384, 6
INTER = int(os.environ.get("INTER", "1152"))
LIMIT = 10.0
MS = [int(s) for s in os.environ.get("MS", "1024,1536,2048,2560").split(",")]
LAYERS = int(os.environ.get("LAYERS", "12"))
TIME_REPLAYS = int(os.environ.get("TIME_REPLAYS", "30"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
REPLAYS = int(os.environ.get("REPLAYS", "10"))
SHEXP = os.environ.get("SHEXP", "1") == "1"
SHI = int(os.environ.get("SHEXP_INTER", "1152"))
TOL = float(os.environ.get("TOL", "2e-3"))
TARGET_US = float(os.environ.get("TARGET_US", "40"))
W = "/shared_nfs/liyingli/vllm-pd-dpsk/w-up"

os.environ.setdefault("AITER_CONFIG_FMOE", f"{W}/tune/dmoe/a4map4096to2048s/tuned_fmoe.csv")
for k in ("VPD_D_FP8_DISPATCH", "VPD_D_FP4_DISPATCH", "VPD_P_FP4_DISPATCH", "VPD_P_FP4_DISPATCH2",
          "VPD_P_FP4_PASSTHROUGH", "VPD_P_MOE_CHUNKS"):
    os.environ.pop(k, None)
os.environ["VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4"] = "1"
os.environ["VPD_D_A4W4_DISPATCH"] = "1"
os.environ["VPD_D_A4W4_QUANT"] = os.environ.get("QUANT", "triton")
os.environ["VPD_FP8_COMBINE_G"] = "1"
os.environ["VPD_D_MOE_OVERLAP"] = "1"
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
sys.path.insert(0, f"{W}/instr")
import d_a4w4_dispatch as DA  # noqa: E402
import d_moe_overlap as DMO  # noqa: E402
import fp8_combine_g as FC  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

FP4, E8M0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
FAILS = []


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


def check(name, ok):
    if not ok:
        FAILS.append(name)
    return "PASS" if ok else "FAIL"


def rel(a, ref):
    a, ref = a.double(), ref.double()
    return ((a - ref).norm() / ref.norm().clamp_min(1e-300)).item()


def finite(t):
    return bool(torch.isfinite(t.float()).all())


def acts(n, gen, dev):
    x = torch.randn(n, H, generator=gen, device=dev) * torch.exp(torch.randn(n, 1, generator=gen, device=dev))
    hot = torch.randint(0, H, (16,), generator=gen, device=dev)
    x[:, hot] *= 30.0
    x[:, :64] = 0.0
    return x.to(torch.bfloat16)


def routing(n, g, dev):
    tw = torch.softmax(torch.randn(n, TOPK, generator=g, device=dev), -1)
    tid = torch.randint(0, E, (n, TOPK), generator=g, device=dev, dtype=torch.int32)
    return tw, tid


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    free0 = torch.cuda.mem_get_info()[0] / 2**30
    assert free0 > 100, f"GPU {local} looks busy ({free0:.0f} GiB free)"
    cm = init_vllm(rank, local)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as nde
    from vllm.distributed import get_ep_group

    assert DMO._ON and DMO._st["patched"], "d_moe_overlap did not patch modular_kernel"
    assert mk.FusedMoEKernelModularImpl._fused_experts.__module__ == "d_moe_overlap"
    assert DA._st["patched"], "d_a4w4_dispatch did not patch naive_dp_ep"
    mgr = get_ep_group().device_communicator.all2all_manager
    assert type(mgr).combine_into_output.__module__ == "fp8_combine_g", "fp8_combine_g not patched"
    rocm_aiter_ops.register_ops_once()
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    K = DMO._K
    hk = H // K
    print(f"rank {rank}: all2all {type(mgr).__name__}, K {K}, overlap min {DMO._MIN} (fp8_combine_g min {FC._MIN}), "
          f"kick {int(DMO._KICK)}, prio {DMO._PRIO}, a4w4 dispatch min {DA._MIN}, MS {MS}, LAYERS {LAYERS}, SHEXP "
          f"{int(SHEXP)}, AITER_CONFIG_FMOE {os.environ.get('AITER_CONFIG_FMOE')}", flush=True)

    # ---------------- weights ----------------
    gen = torch.Generator(device=dev).manual_seed(1234)
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
    s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
    s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)
    w13s = shuffle_weight(w13.view(FP4), is_guinterleave=False, gate_up=True).view(FP4)
    w13s.is_shuffled = True
    s13s = shuffle_scale(s13.view(E8M0).reshape(-1, H // 32), E, False, True)
    del w13, s13
    w2st = shuffle_weight(w2.clone().view(FP4), is_guinterleave=False, gate_up=False).view(FP4)
    w2st.is_shuffled = True
    s2st = shuffle_scale(s2.clone().view(E8M0).reshape(-1, INTER // 32), E, False, False)
    w2ov = w2st.view(torch.uint8).clone().view(FP4)
    w2ov.is_shuffled = True
    s2ov = s2st.view(torch.uint8).clone().view(s2st.dtype)
    w2st_sum = w2st.view(torch.uint8).sum(dtype=torch.int64).item()
    torch.cuda.empty_cache()

    def make(w2s, s2s):
        mc = types.SimpleNamespace(
            hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
            intermediate_pad=None, tp_size=1, swiglu_limit=LIMIT, activation_situ_beta=None,
            activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=True, activation=MoEActivation.SILU,
            use_mori_epv1_kernels=False,
            moe_parallel_config=types.SimpleNamespace(dp_size=2, use_ep=False, use_passthrough_all2all=False))
        qc = types.SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True, w1_scale=s13s, w2_scale=s2s,
                                   a1_scale=None, a2_scale=None, w1_bias=None, w2_bias=None, quant_dtype=None,
                                   is_scale_swizzled=False, a1_gscale=None, use_nvfp4_w4a4=False)
        fe = object.__new__(ram.AiterMxfp4Experts)
        fe.__dict__.update(quant_config=qc, moe_config=mc)
        return mk.FusedMoEKernelModularImpl(nde.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2), fe)

    kern_st, kern_ov = make(w2st, s2st), make(w2ov, s2ov)

    # shared-expert stand-in on a high-priority aux stream (timing only)
    _, hi_p = torch.cuda.Stream.priority_range()
    aux = torch.cuda.Stream(device=dev, priority=hi_p)
    gsh = torch.Generator(device=dev).manual_seed(99)
    sw1 = (torch.randn(H, 2 * SHI, generator=gsh, device=dev) / H ** 0.5).to(torch.bfloat16)
    sw2 = (torch.randn(SHI, H, generator=gsh, device=dev) / SHI ** 0.5).to(torch.bfloat16)

    def run(variant, x, tw, tid, shexp=False):
        """One MoE layer. variant: stock (module disabled, stock weights) | overlap | split (rearranged, no overlap)."""
        DMO._ENABLED = variant == "overlap"
        f = None
        if shexp:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            aux.wait_event(ev)
            with torch.cuda.stream(aux):
                gu = x @ sw1
                se = (torch.nn.functional.silu(gu[:, :SHI]) * gu[:, SHI:]) @ sw2
                ev2 = torch.cuda.Event()
                ev2.record(aux)
            f = (se, ev2)
        try:
            if variant == "stock":
                o = kern_st.apply(x, w13s, w2st, tid, tw, global_num_experts=E)
            else:
                o = kern_ov.apply(x, w13s, w2ov, tid, tw, global_num_experts=E)
        finally:
            DMO._ENABLED = True
        if f is not None:
            torch.cuda.current_stream().wait_event(f[1])
            o = o + f[0]
        return o

    def mix(x_in, out):
        yc = out.float()
        return (x_in.float() + 0.1 * yc * torch.rsqrt(yc.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)

    def counts():
        return DMO._st["n_overlap"], DMO._st["n_fused"], DMO._st["n_split"]

    # ---------------- 1. layout ----------------
    with override_forward_context(ctx_for((1024, 1024))):
        g = torch.Generator(device=dev).manual_seed(7 + rank)
        x = acts(1024, g, dev)
        tw, tid = routing(1024, g, dev)
        run("overlap", x, tw, tid)
        torch.cuda.synchronize()
    lay = DMO._REG.get(w2ov.data_ptr())
    ok_w = ok_s = lay is not None
    if lay is not None:
        for k in range(K):
            cols = slice(k * hk, (k + 1) * hk)
            rw = shuffle_weight(w2[:, cols].contiguous().view(FP4), is_guinterleave=False, gate_up=False)
            rs = shuffle_scale(s2[:, cols].contiguous().view(E8M0).reshape(-1, INTER // 32), E, False, False)
            ok_w &= torch.equal(lay.w_parts[k].view(torch.uint8), rw.view(torch.uint8))
            ok_s &= lay.s_parts[k].numel() == rs.numel() and torch.equal(lay.s_parts[k].reshape(-1),
                                                                          rs.view(torch.uint8).reshape(-1))
            del rw, rs
    untouched = w2st.view(torch.uint8).sum(dtype=torch.int64).item() == w2st_sum and w2st.data_ptr() not in DMO._REG
    del w2, s2
    torch.cuda.empty_cache()
    md = {getattr(f, "__qualname__", str(f)): v for f, v in DMO._MD.items()}
    ok = all_ok(ok_w and ok_s and untouched and DMO._st["layers"] == 1)
    print(f"RESULT layout rank {rank}: layer rearranged {lay is not None} (layers {DMO._st['layers']}), {K} column parts of "
          f"w2 == shuffle(raw column slice) {ok_w}, scale parts {ok_s}, stock copy untouched {untouched}; stage2 "
          f"callables (passes model_dim) {md} -> {check('layout', ok)}", flush=True)
    dist.barrier()

    # ---------------- 2. numerics (eager) ----------------
    # (sizes, overlap minimum for this case: None = module default, BIG = force the one-exchange split path)
    BIG = 1 << 40
    cases = [((512, 512), None), ((1024, 1024), None), ((1280, 1280), None), ((1100, 948), None), ((1536, 0), None),
             ((0, 1536), None), ((1024, 1024), BIG), ((1100, 948), BIG), ((1536, 0), BIG), ((0, 1536), BIG),
             ((384, 384), None), ((32, 32), None)]
    min0 = DMO._MIN
    for ci, (sizes, mn) in enumerate(cases):
        M = sum(sizes)
        DMO._MIN = min0 if mn is None else mn
        want = "overlap" if M >= max(DMO._MIN, FC._MIN) else ("one-exchange" if M >= FC._MIN else "copy-back")
        with override_forward_context(ctx_for(sizes)):
            g = torch.Generator(device=dev).manual_seed(300 + ci * 10 + rank)
            n = sizes[rank]
            x = acts(n, g, dev)
            tw, tid = routing(n, g, dev)
            st1 = run("stock", x, tw, tid).clone()
            st2 = run("stock", x, tw, tid).clone()
            c0 = counts()
            ov1 = run("overlap", x, tw, tid).clone()
            c1 = counts()
            ov2 = run("overlap", x, tw, tid).clone()
            torch.cuda.synchronize()
        DMO._MIN = min0
        took = ("overlap" if c1[0] == c0[0] + 1 else "one-exchange" if c1[1] == c0[1] + 1
                else "copy-back" if c1[2] == c0[2] + 1 else "?")
        noise = max(rel(st2, st1), rel(ov2, ov1))
        d = rel(ov1, st1)
        good = finite(ov1) and d <= 3 * noise + TOL and took == want
        ok = all_ok(good)
        print(f"RESULT numerics rank {rank} sizes {sizes} (M {M}): path {took} (want {want}), overlap vs stock rel "
              f"{d:.2e}, run-to-run stock {rel(st2, st1):.2e} overlap {rel(ov2, ov1):.2e}, finite {finite(ov1)} -> "
              f"{check(f'numerics {sizes} min {DMO._MIN if mn is None else mn}', ok)}", flush=True)
        dist.barrier()

    # ---------------- 3./4. graphs + timing ----------------
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    saved = {}
    for M in MS:
        n = M // 2
        sizes = (n, M - n)
        pool = torch.cuda.graph_pool_handle()
        x_in = torch.empty(sizes[rank], H, dtype=torch.bfloat16, device=dev)
        tw_in = torch.empty(sizes[rank], TOPK, dtype=torch.float32, device=dev)
        tid_in = torch.empty(sizes[rank], TOPK, dtype=torch.int32, device=dev)

        def new_data(i):
            g = torch.Generator(device=dev).manual_seed(100000 * M + 2 * i + rank)
            x_in.copy_(acts(sizes[rank], g, dev))
            tw, tid = routing(sizes[rank], g, dev)
            tw_in.copy_(tw)
            tid_in.copy_(tid)

        def chain(variant):
            def f():
                saved_min = DMO._MIN
                if variant == "split":
                    DMO._MIN = 1 << 40
                try:
                    x = x_in
                    for _ in range(LAYERS):
                        x = mix(x_in, run("stock" if variant == "stock" else "overlap", x, tw_in, tid_in, SHEXP))
                    return x
                finally:
                    DMO._MIN = saved_min
            return f

        def one_ov():
            return run("overlap", x_in, tw_in, tid_in)

        fns = [("one_ov", one_ov), ("stock", chain("stock")), ("overlap", chain("overlap")), ("split", chain("split"))]
        with override_forward_context(ctx_for(sizes)):
            new_data(0)
            graphs = {}
            with graph_capture(device=dev) as gc:
                for _ in range(2):
                    for _, fn in fns:
                        fn()
                torch.cuda.synchronize()
                c0 = counts()
                for name, fn in fns:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, pool=pool, stream=gc.stream):
                        o = fn()
                    graphs[name] = (gr, o)
                    torch.cuda.synchronize()
                c1 = counts()
                dist.barrier()
                # captured: one_ov 1 + overlap chain LAYERS overlap calls; split chain LAYERS one-exchange calls
                # (copy-back instead when M is below fp8_combine_g's minimum)
                si = 1 if M >= FC._MIN else 2
                cap_ok = c1[0] - c0[0] == (1 + LAYERS if M >= max(min0, FC._MIN) else 0) and c1[si] - c0[si] == LAYERS
                gr, o = graphs["one_ov"]
                bad, worst, nzm = 0, 0.0, 0.0
                for i in range(REPLAYS):
                    new_data(i + 1)
                    gr.replay()
                    e1, e2 = one_ov(), one_ov()
                    d, nz = rel(o, e1), rel(e2, e1)
                    nzm, worst = max(nzm, nz), max(worst, d)
                    bad += not (d <= 3 * nzm + TOL and finite(o))
                ok = all_ok(bad == 0 and cap_ok)
                print(f"RESULT replay rank {rank} M {M}: overlap layer graph vs eager over {REPLAYS} replays: rel max "
                      f"{worst:.2e}, eager run-to-run max {nzm:.2e}, outside 3x noise (+{TOL:g}) {bad}; captured calls "
                      f"overlap / one-exchange / copy-back {[c1[i] - c0[i] for i in range(3)]} (ok {cap_ok}) -> "
                      f"{check(f'replay M {M}', ok)}", flush=True)
                new_data(0)
                tres = {}
                for _ in range(ROUNDS):
                    for name in ("stock", "overlap", "split"):
                        gr = graphs[name][0]
                        for _ in range(3):
                            gr.replay()
                        torch.cuda.synchronize()
                        dist.barrier()
                        ev_s.record()
                        for _ in range(TIME_REPLAYS):
                            gr.replay()
                        ev_e.record()
                        torch.cuda.synchronize()
                        t = torch.tensor([1e3 * ev_s.elapsed_time(ev_e) / TIME_REPLAYS / LAYERS], device=dev)
                        dist.all_reduce(t, op=dist.ReduceOp.MAX)
                        tres[name] = min(tres.get(name, 1e18), t.item())
                # the chained steps: stock vs overlap outputs after LAYERS layers (sanity, loose)
                d_chain = rel(graphs["overlap"][1], graphs["stock"][1])
            sv = tres["stock"] - tres["overlap"]
            saved[M] = sv
            if rank == 0:
                print(f"RESULT timing M {M} ({sizes[0]}+{sizes[1]} tokens, {LAYERS} layers, graph, us/layer incl. "
                      f"residual stand-in{' + shexp stand-in' if SHEXP else ''}, min of {ROUNDS} rounds, max over ranks): "
                      f"stock {tres['stock']:.1f}, overlap {tres['overlap']:.1f} (saved {sv:+.1f}), split-only "
                      f"{tres['split']:.1f} ({'one exchange' if M >= FC._MIN else 'copy-back'}, cost "
                      f"{tres['split'] - tres['stock']:+.1f}; overlap vs split-only {tres['split'] - tres['overlap']:+.1f}); "
                      f"chained output rel "
                      f"overlap vs stock {d_chain:.2e}; target {TARGET_US:g} us/layer "
                      f"{'MET' if sv >= TARGET_US else 'NOT MET'}", flush=True)
            del graphs
            torch.cuda.synchronize()
            dist.barrier()
    DMO._counters("test end")
    DA._counters("test end")
    ok = all_ok(not FAILS)
    if rank == 0:
        print("RESULT saved us/layer (stock - overlap, graph): " + ", ".join(f"M {m} {v:+.1f}" for m, v in saved.items())
              + f"; x 43 layers = " + ", ".join(f"{43 * v / 1e3:+.2f} ms" for v in saved.values()) + " per decode step",
              flush=True)
        print(f"RESULT {'PASS' if ok else 'FAIL'}{'' if ok else ' (rank 0 fails: ' + ', '.join(FAILS) + ')'}", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.0f} s", flush=True)
