#!/usr/bin/env python3
"""Test + timing of instr/d_mori_fp4.py (decode EP2 + MoRI EPv1 on aiter a4w4 experts: MXFP4 dispatch, zero-copy P2P
combine). 2 ranks (torchrun, NPROC=2), real vLLM state: DP2 + --enable-expert-parallel + all2all "mori" (EPv1 manager,
mori shmem), the real all2all_utils.maybe_make_prepare_finalize (patched by the module), MoriPrepareAndFinalize,
AiterMxfp4Experts and FusedMoEKernel. DSV4.1 decode MoE shape: hidden 5120, 384 experts (192 per rank, linear
placement, expert_mask as FusedMoE builds it for aiter), top-6, intermediate 2304 per expert (EP keeps experts full width;
1152 was the TP2 shard), swiglu_limit 10, random MXFP4 weights shuffled SEPARATED (the A4W4_DSV4 layout).
max_num_tokens = MAXTOK (4096 = k61's max-num-batched-tokens) so MoRI's receive capacity, and with it aiter's M bucket and
kernel choice, are the engine's.

Four kernels built side by side (module switches flipped between builds; the module's own env vars are set here):
  stock    bf16 dispatch, PUSH combine (_nop2p)            = k61 today
  fp4      MXFP4 dispatch, PUSH combine                     (VPD_D_MORI_FP4_DISPATCH=1)
  p2p      bf16 dispatch, zero-copy PULL combine (_p2p)     (VPD_D_MORI_P2P=1)
  fp4+p2p  both
Checks (eager):
  0. build: each kernel got the prepare/finalize it should (use_fp4_dispatch / _vpd_p2p), experts output width hidden.
  1. dispatch bytes: the fp4 rows+scales MoRI delivers == aiter per_1x32_mx_quant_hip of the rows the stock (bf16)
     handle delivers, compared as multisets (MoRI's receive order is atomics-dependent), per case.
  2. layer output vs stock: expected BITWISE (same quantizer on the same bf16 rows, same aiter kernels, combine sums
     the top-k in the same order). stock is first run twice: if stock itself is not bitwise reproducible (atomic GEMM2
     accumulation) the bar becomes rel <= max(TOL, 3 x stock noise). Also a dense single-GPU aiter run with all 384
     experts as a sanity reference (info, FAIL only above SANE).
Timing (per tokens-per-rank in NS, both ranks the same n, graphs unless GRAPH=0, INNER calls per graph, mean of both
ranks): comm = prepare + finalize only (dispatch [+ quant] + combine, experts skipped) and layer = full kernel.apply.
Prints "RESULT ..." lines, "RESULT PASS"/"RESULT FAIL" last (rank 0).
Env: NS (256,512,1024), MAXTOK (4096), INTER (2304), ITERS (20), INNER (10), GRAPH (1), TOL (1e-3), SANE (0.05),
REF (1), UNEVEN (1: also run (n, n/2) and (1, 7) token splits in the checks).
"""
import os
import sys
import time

H, E, TOPK = 5120, 384, 6
INTER = int(os.environ.get("INTER", "2304"))
MAXTOK = int(os.environ.get("MAXTOK", "4096"))
NS = [int(s) for s in os.environ.get("NS", "256,512,1024").split(",")]
ITERS = int(os.environ.get("ITERS", "20"))
INNER = int(os.environ.get("INNER", "10"))
GRAPH = os.environ.get("GRAPH", "1") == "1"
TOL = float(os.environ.get("TOL", "1e-3"))
SANE = float(os.environ.get("SANE", "0.05"))
REF = os.environ.get("REF", "1") == "1"
UNEVEN = os.environ.get("UNEVEN", "1") == "1"
LIMIT = 10.0
MODES = ("stock", "fp4", "p2p", "fp4+p2p")

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS"] = "0"
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "8G")
# FusedMoEConfig.__post_init__ rejects this env without a deepseek_v41 model config; the test sets the resulting
# config flag (use_mxfp4_w4a4_dsv4=True) directly instead.
os.environ.pop("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", None)
os.environ["VPD_D_MORI_FP4_DISPATCH"] = "1"
os.environ["VPD_D_MORI_P2P"] = "1"
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w/instr")
import d_mori_fp4 as DM  # noqa: E402  (before any vllm import: installs the all2all_utils hook)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

FP4, E8M0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
FAILS = []


def check(name, ok):
    if not ok:
        FAILS.append(name)
    return "PASS" if ok else "FAIL"


def all_ok(flag):
    t = torch.tensor([1 if flag else 0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def rank_mean(v):
    t = torch.tensor([float(v)], device="cuda", dtype=torch.float64)
    dist.all_reduce(t)
    return t.item() / dist.get_world_size()


def rel64(a, ref):
    a, ref = a.double(), ref.double()
    return ((a - ref).norm() / ref.norm().clamp_min(1e-300)).item()


def init_vllm(rank, local):
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    pc = ParallelConfig(data_parallel_size=2, enable_expert_parallel=True, all2all_backend="mori",
                        distributed_executor_backend="external_launcher")
    cm = set_current_vllm_config(VllmConfig(parallel_config=pc))
    cm.__enter__()
    init_distributed_environment(world_size=2, rank=rank, distributed_init_method="env://", local_rank=local,
                                 backend="nccl")
    initialize_model_parallel(1, 1)
    return cm


def acts(n, g, dev):
    x = torch.randn(n, H, generator=g, device=dev) * torch.exp(torch.randn(n, 1, generator=g, device=dev))
    hot = torch.randint(0, H, (16,), generator=g, device=dev)
    x[:, hot] *= 30.0
    x[:, :64] = 0.0
    return x.to(torch.bfloat16)


def routing(n, g, dev):
    tid = torch.rand(n, E, generator=g, device=dev).topk(TOPK, dim=-1).indices.to(torch.int32)
    tw = torch.softmax(torch.randn(n, TOPK, generator=g, device=dev), -1).float()
    return tw, tid


def multiset_equal(a, b):
    """Rows of two uint8 matrices equal as multisets (sorted by a float64 row hash, then compared in full)."""
    if a.shape != b.shape:
        return False
    if a.shape[0] == 0:
        return True
    w = torch.rand(a.shape[1], dtype=torch.float64, device=a.device, generator=torch.Generator(device=a.device)
                   .manual_seed(7)) + 0.5
    ia = torch.argsort(a.double() @ w)
    ib = torch.argsort(b.double() @ w)
    return torch.equal(a[ia], b[ib])


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    init_vllm(rank, local)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe import all2all_utils as A2A
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
        mxfp4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    assert getattr(A2A.maybe_make_prepare_finalize, "__wrapped__", None) is not None, \
        "d_mori_fp4 did not patch all2all_utils.maybe_make_prepare_finalize"
    rocm_aiter_ops.register_ops_once()
    if not is_workspace_manager_initialized():
        init_workspace_manager(dev)
    import aiter.fused_moe as afm
    from aiter import QuantType, get_hip_quant
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    quant = get_hip_quant(QuantType.per_1x32)
    o_cfg = afm.get_2stage_cfgs
    KN = {}

    def cfg(*a, **k):  # record aiter's kernel choice (same lookup, unchanged)
        md = o_cfg(*a, **k)
        names = []
        for st in (md.stage1, md.stage2):
            kw = getattr(st, "keywords", None) or {}
            fn = getattr(st, "func", st)
            names.append(str(kw.get("kernelName", kw.get("kernelName1", kw.get("kernelName2",
                                                                                getattr(fn, "__name__", fn))))))
        KN["last"] = f"bm {getattr(md, 'block_m', '?')} {names[0]} + {names[1]}"
        return md

    afm.get_2stage_cfgs = cfg

    mgr = get_ep_group().device_communicator.all2all_manager
    world = mgr.world_size
    assert type(mgr).__name__ == "MoriAll2AllManager" and world == 2, f"EP all2all manager {type(mgr).__name__} {world}"
    EL = E // world
    lo = rank * EL
    print(f"rank {rank}: all2all {type(mgr).__name__} internode {getattr(mgr, 'internode', '?')}, local experts "
          f"[{lo}, {lo + EL}), H {H} INTER {INTER} MAXTOK {MAXTOK}, NS {NS}, graph {GRAPH}", flush=True)

    # ---------------- weights (global, same on both ranks; each rank keeps its slice) ----------------
    t0 = time.time()
    gen = torch.Generator(device=dev).manual_seed(1234)
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
    s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
    s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)

    def shuf(a, b, c, d, ne):  # vllm oracle/mxfp4.py:1861-1903 with use_separated_a4w4=True
        w13s = shuffle_weight(a.contiguous().view(FP4), is_guinterleave=False, gate_up=True).view(FP4)
        w2s = shuffle_weight(c.contiguous().view(FP4), is_guinterleave=False, gate_up=False).view(FP4)
        w13s.is_shuffled = True
        w2s.is_shuffled = True
        s13s = shuffle_scale(b.contiguous().view(E8M0).reshape(-1, H // 32), ne, False, True)
        s2s = shuffle_scale(d.contiguous().view(E8M0).reshape(-1, INTER // 32), ne, False, False)
        return w13s, w2s, s13s, s2s

    w13l, w2l, s13l, s2l = shuf(w13[lo:lo + EL], s13[lo:lo + EL], w2[lo:lo + EL], s2[lo:lo + EL], EL)
    full = shuf(w13, s13, w2, s2, E) if REF else None
    del w13, s13, w2, s2
    torch.cuda.empty_cache()
    qc = mxfp4_w4a16_moe_quant_config(w1_scale=s13l, w2_scale=s2l)
    assert qc.use_mxfp4_w4a16 and not qc.use_mxfp4_w4a4
    mask = torch.zeros(E + 1, dtype=torch.int32, device=dev)  # expert_map_manager.py:96-101 (aiter expert_mask)
    mask[lo:lo + EL] = 1
    print(f"rank {rank}: weights {time.time() - t0:.0f} s", flush=True)

    def make_moe():
        pc = FusedMoEParallelConfig(tp_size=1, pcp_size=1, dp_size=world, ep_size=world, tp_rank=0, pcp_rank=0,
                                    dp_rank=rank, ep_rank=rank, sp_size=1, use_ep=True, all2all_backend="mori",
                                    enable_eplb=False)
        return FusedMoEConfig(num_experts=E, experts_per_token=TOPK, hidden_dim=H, intermediate_size=INTER,
                              num_local_experts=EL, num_logical_experts=E, activation=MoEActivation.SILU,
                              device=dev, routing_method=RoutingMethodType.Renormalize, moe_parallel_config=pc,
                              in_dtype=torch.bfloat16, max_num_tokens=MAXTOK, swiglu_limit=LIMIT,
                              use_mxfp4_w4a4_dsv4=True)

    # ---------------- 0. build ----------------
    K, PF = {}, {}
    for mode in MODES:
        DM.STATE["fp4"] = "fp4" in mode
        DM.STATE["p2p"] = "p2p" in mode
        moe = make_moe()
        assert moe.use_mori_epv1_kernels, "FusedMoEConfig does not select MoRI EPv1"
        pf = A2A.maybe_make_prepare_finalize(moe=moe, quant_config=qc, routing_tables=None, allow_new_interface=True,
                                             use_monolithic=False, all2all_manager=mgr)
        fe = ram.AiterMxfp4Experts(moe_config=moe, quant_config=qc)
        K[mode], PF[mode] = mk.FusedMoEKernel(pf, fe), pf
        got_fp4, got_p2p = bool(pf.use_fp4_dispatch), bool(getattr(pf, "_vpd_p2p", False))
        _, _, wo = fe.workspace_shapes(8, 2 * INTER, H // 2 if got_fp4 else H, TOPK, E, EL, None, MoEActivation.SILU)
        ok = all_ok(got_fp4 == ("fp4" in mode) and got_p2p == ("p2p" in mode) and wo == (8, H))
        print(f"RESULT build rank {rank} {mode}: {type(pf).__name__} fp4 dispatch {got_fp4} p2p {got_p2p}, experts "
              f"output {wo}, handle {id(pf.mori_op):x} -> {check(f'build {mode}', ok)}", flush=True)
    DM.STATE["fp4"] = DM.STATE["p2p"] = True
    cap = PF["stock"].mori_op.max_num_tokens_to_recv()
    noop = TopKWeightAndReduceNoOP()

    def layer(mode, x, tw, tid):
        return K[mode].apply(hidden_states=x, w1=w13l, w2=w2l, topk_weights=tw, topk_ids=tid,
                             activation=MoEActivation.SILU, global_num_experts=E, expert_map=mask,
                             apply_router_weight_on_input=False)

    fused_bufs = {}

    def fused_for(mode):  # what the modular kernel hands finalize(): registered buffer (p2p) or a workspace tensor
        if mode not in fused_bufs:
            b = PF[mode].allocate_fused_expert_output((cap, H), torch.bfloat16, dev, noop)
            fused_bufs[mode] = b if b is not None else torch.zeros(cap, H, dtype=torch.bfloat16, device=dev)
        return fused_bufs[mode]

    def comm(mode, x, tw, tid, out):
        pf = PF[mode]
        a1q, a1s, meta, ids, wts = pf.prepare(x, tw, tid, E, mask, False, qc, defer_input_quant=False)
        pf.finalize(out, fused_for(mode), tw, tid, False, noop)
        return a1q, a1s, meta

    def dense_ref(x, tw, tid):
        w13f, w2f, s13f, s2f = full
        qf = mxfp4_w4a16_moe_quant_config(w1_scale=s13f, w2_scale=s2f)
        moe = K["stock"].fused_experts.moe_config
        return ram.rocm_aiter_fused_experts(
            hidden_states=x, w1=w13f, w2=w2f, topk_weights=tw, topk_ids=tid, moe_config=moe,
            quant_type=ram.AiterQuantType.BLOCK_1X32, activation=MoEActivation.SILU, quant_config=qf,
            output_dtype=torch.bfloat16, moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
            **ram.mxfp4_w4a16_extra_kwargs(qf, moe))

    cases = [(n, n) for n in NS] + ([(NS[-1], NS[-1] // 2), (1, 7)] if UNEVEN else [])

    # ---------------- 1. dispatch bytes ----------------
    for ci, sizes in enumerate(cases):
        n = sizes[rank]
        g = torch.Generator(device=dev).manual_seed(100 + 10 * ci + rank)
        x = acts(n, g, dev)
        tw, tid = routing(n, g, dev)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)

        def disp(mode):  # prepare, read the receive count and rows BEFORE combine (combine zeroes the count)
            pf = PF[mode]
            a1q, a1s, meta, _, _ = pf.prepare(x, tw, tid, E, mask, False, qc, defer_input_quant=False)
            r = int(meta.expert_num_tokens.item())
            rows = a1q[:r].clone()
            sc = None if a1s is None else a1s[:r].clone()
            pf.finalize(out, fused_for(mode), tw, tid, False, noop)
            return a1q, a1s, r, rows, sc

        q4, s4, r4, rows4, sc4 = disp("fp4")
        qb, sb, rb, rowsb, _ = disp("stock")
        assert sb is None and qb.dtype == torch.bfloat16
        got = torch.cat([rows4.view(torch.uint8), sc4.view(torch.uint8)], 1) if sc4 is not None else rows4
        rq, rs = quant(rowsb.contiguous(), shuffle=False)
        want = torch.cat([rq.view(torch.uint8), rs.view(torch.uint8)[:, : H // 32]], 1)
        dtype_ok = q4.dtype == FP4 and s4 is not None and s4.dtype == E8M0 and q4.shape[1] == H // 2
        eq = dtype_ok and r4 == rb and multiset_equal(got, want)
        ok = all_ok(eq)
        print(f"RESULT dispatch rank {rank} sizes {sizes}: received fp4 {r4} rows {tuple(q4.shape)} {q4.dtype} scale "
              f"{None if s4 is None else (tuple(s4.shape), s4.dtype)}, bf16 {rb} rows; fp4 bytes == aiter quant of the "
              f"bf16-dispatched rows {eq} -> {check(f'dispatch {sizes}', ok)}", flush=True)
    dist.barrier()

    # ---------------- 2. layer output vs stock ----------------
    for ci, sizes in enumerate(cases):
        n = sizes[rank]
        g = torch.Generator(device=dev).manual_seed(500 + 10 * ci + rank)
        x = acts(n, g, dev)
        tw, tid = routing(n, g, dev)
        o = {}
        kn = {}
        took = {}
        for mode in MODES:
            c0 = dict(DM.C)
            o[mode] = [layer(mode, x, tw, tid).clone() for _ in range(2)]
            kn[mode] = KN.get("last")
            d = {k: DM.C[k] - c0.get(k, 0) for k in ("fp4_prepare", "p2p", "p2p_fallback", "bcopy")}
            want_b = 2 if ("p2p" in mode and DM._COPY == "bounded") else 0
            took[mode] = (d["fp4_prepare"] == (2 if "fp4" in mode else 0) and d["p2p"] == (2 if "p2p" in mode else 0)
                          and d["p2p_fallback"] == 0 and d["bcopy"] == want_b, d)
        torch.cuda.synchronize()
        bit0 = torch.equal(o["stock"][0], o["stock"][1])
        noise = rel64(o["stock"][1], o["stock"][0])
        stock_det = all_ok(bit0)
        fin = bool(torch.isfinite(o["stock"][0].float()).all())
        ref_s = ""
        sane = True
        if REF:
            r = dense_ref(x, tw, tid)
            e = rel64(o["stock"][0], r)
            sane = fin and e <= SANE
            ref_s = f", stock vs dense 384-expert aiter {e:.2e}"
        ok0 = all_ok(sane and fin)
        print(f"RESULT layer rank {rank} sizes {sizes} stock: deterministic {bit0} (rel {noise:.1e}), finite {fin}{ref_s}"
              f"; aiter {kn['stock']} -> {check(f'stock {sizes}', ok0)}", flush=True)
        bar = max(TOL, 3 * rank_mean(noise))
        for mode in MODES[1:]:
            bits = torch.equal(o[mode][0], o["stock"][0])
            rel = rel64(o[mode][0], o["stock"][0])
            mx = (o[mode][0].float() - o["stock"][0].float()).abs().max().item() if n else 0.0
            det = torch.equal(o[mode][0], o[mode][1])
            if all_ok(bits):
                verdict, ok = "bitwise", True
            else:
                ok = all_ok(rel <= bar and bool(torch.isfinite(o[mode][0].float()).all()))
                verdict = f"NOT bitwise, rel {rel:.2e} max abs {mx:.3g} (bar {bar:.1e}{', stock itself nondeterministic' if not stock_det else ''})"
            same_k = kn[mode] == kn["stock"]
            ok = ok and all_ok(took[mode][0])
            verdict += f"; path counters {took[mode][1]}"
            print(f"RESULT layer rank {rank} sizes {sizes} {mode} vs stock: {verdict}; deterministic {det}; aiter "
                  f"{'same kernels' if same_k else kn[mode]} -> {check(f'{mode} {sizes}', ok)}", flush=True)
            if not bits and stock_det and ok:
                print(f"WARN rank {rank} {mode} {sizes}: within tolerance but not bitwise although stock is "
                      f"deterministic -- quantizer or kernel choice differs from stock", flush=True)
        del o
    dist.barrier()
    print(f"rank {rank}: checks done, fails so far {FAILS}", flush=True)

    # ---------------- 3. timing ----------------
    def bench(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        how = "eager"
        g = None
        if GRAPH:
            try:
                g = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    with torch.cuda.graph(g, stream=s):
                        for _ in range(INNER):
                            fn()
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                how = "graph"
            except Exception as e:  # noqa: BLE001
                print(f"rank {rank}: graph capture failed ({e!r}); eager timing", flush=True)
                g = None
        ok = all_ok(g is not None) if GRAPH else False
        if not ok:
            g, how = None, "eager"
        step = g.replay if g is not None else (lambda: [fn() for _ in range(INNER)])
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(ITERS):
            step()
        b.record()
        b.synchronize()
        us = a.elapsed_time(b) * 1000.0 / (ITERS * INNER)
        del g
        dist.barrier()
        return rank_mean(us), how

    rows = []
    for n in NS:
        g = torch.Generator(device=dev).manual_seed(900 + n + rank)
        x = acts(n, g, dev)
        tw, tid = routing(n, g, dev)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        for mode in MODES:
            tc, how_c = bench(lambda: comm(mode, x, tw, tid, out))
            tl, how_l = bench(lambda: layer(mode, x, tw, tid))
            rows.append((n, mode, tc, tl, how_c, how_l))
            if rank == 0:
                print(f"TIME n/rank {n} {mode:8s}: dispatch+combine {tc:8.1f} us ({how_c}), layer {tl:8.1f} us "
                      f"({how_l})", flush=True)
    if rank == 0:
        print("TIME table (us per MoE layer call, mean of both ranks; delta vs stock)", flush=True)
        print(f"{'n/rank':>7} {'mode':8} {'comm':>9} {'d comm':>8} {'layer':>9} {'d layer':>8}", flush=True)
        base = {(r[0]): r for r in rows if r[1] == "stock"}
        for n, mode, tc, tl, _, _ in rows:
            b = base[n]
            print(f"{n:7d} {mode:8} {tc:9.1f} {tc - b[2]:+8.1f} {tl:9.1f} {tl - b[3]:+8.1f}", flush=True)
    dist.barrier()
    DM._counters("test end")
    if rank == 0:
        print(f"RESULT {'PASS' if not FAILS else 'FAIL'}" + (f" ({FAILS})" if FAILS else ""), flush=True)


if __name__ == "__main__":
    main()
