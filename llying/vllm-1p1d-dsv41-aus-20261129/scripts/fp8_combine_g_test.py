#!/usr/bin/env python3
"""Eager + CUDA/HIP-graph test of instr/fp8_combine_g.py (FP8 combine for the DECODE leg), 2 ranks (torchrun).

Same setup as moe_chunk_test.py: real vLLM DP2 distributed state (external_launcher, allgather_reducescatter ->
AgRsAll2AllManager, DP group PyNccl), a DPMetadata forward context; VPD_FP8_COMBINE_G=1 patches combine_into_output.
  1. eager: fp8_combine_g == p_fp8_combine (the original module's combine, applied to a subclass) bit-exactly, and its
     relative error vs the bf16 reduce-scatter (reduce_scatterv_into_output, = the unpatched method); equal decode
     sizes, unequal sizes, zero-token ranks and a below-threshold case (must fall back to bf16 exactly).
  2. graph: vLLM graph_capture() context + torch.cuda.CUDAGraph of (a) one combine and (b) a 43-layer step
     (dispatch all_gatherv + dummy GEMM + combine per layer); REPLAYS replays with fresh input each time, every replay
     compared torch.equal against the same function run eagerly.
  3. timing inside graphs: 43 x bf16 RS vs 43 x fp8 combine (and the whole step both ways), per layer.
Env: SIZES="1500,1734" (equal per-rank decode sizes), REPLAYS=2000, LAYERS=43, TIME_REPLAYS=200.
"""
import os
import sys
import time
import types

H, E, TOPK = 5120, 384, 6
SIZES = [int(s) for s in os.environ.get("SIZES", "1500,1734").split(",")]
REPLAYS = int(os.environ.get("REPLAYS", "2000"))
LAYERS = int(os.environ.get("LAYERS", "43"))
TIME_REPLAYS = int(os.environ.get("TIME_REPLAYS", "200"))

os.environ["VPD_FP8_COMBINE_G"] = "1"
os.environ.pop("VPD_P_FP8_COMBINE", None)
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import fp8_combine_g  # noqa: E402
import p_fp8_combine  # noqa: E402  (env off: only provides _patch)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

# Count calls of the patched combine and whether each one was during capture.
CNT = {"fp8": 0, "fp8_capturing": 0}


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


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = init_vllm(rank, local)
    from vllm.distributed import get_dp_group, get_ep_group
    from vllm.distributed.device_communicators import all2all as a2a
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import override_forward_context

    mgr = get_ep_group().device_communicator.all2all_manager
    cls = type(mgr)
    assert cls is a2a.AgRsAll2AllManager, cls
    patched = cls.combine_into_output
    assert patched.__module__ == "fp8_combine_g", f"not patched: {patched.__module__}"

    def counting(self, h, out, is_sequence_parallel=False):
        CNT["fp8"] += 1
        CNT["fp8_capturing"] += int(torch.cuda.is_current_stream_capturing())
        return patched(self, h, out, is_sequence_parallel)

    cls.combine_into_output = counting

    class PRef(a2a.AgRsAll2AllManager):
        pass

    p_fp8_combine._patch(types.SimpleNamespace(AgRsAll2AllManager=PRef))
    dpg = get_dp_group()
    pyn = dpg.device_communicator.pynccl_comm
    print(f"rank {rank}: dp group ws {dpg.world_size}, pynccl disabled={pyn.disabled}, aiter_ag_rs="
          f"{getattr(dpg.device_communicator, 'use_aiter_ag_rs', None)}, DEBUG_HIP_GRAPH_CLASSIC_PATH="
          f"{os.environ.get('DEBUG_HIP_GRAPH_CLASSIC_PATH')}", flush=True)

    def comb_fp8(h, out):
        return mgr.combine_into_output(h, out)

    def comb_bf16(h, out):
        sizes = mgr._get_sizes(h.shape[0] // 2, dpg)
        return dpg.reduce_scatterv_into_output(h, out, dim=0, sizes=sizes)

    def comb_pref(h, out):
        return PRef.combine_into_output(mgr, h, out)

    def partials(sizes, seed):
        g = torch.Generator(device=dev).manual_seed(seed * 7 + rank)
        n = sum(sizes)
        rs = torch.exp(torch.randn(n, 1, generator=g, device=dev))
        return (torch.randn(n, H, generator=g, device=dev) * rs).to(torch.bfloat16)

    # ---------------- 1. eager exactness ----------------
    t0 = time.time()
    cases = [(s, s) for s in SIZES] + [(1734, 1200), (1500, 900), (2000, 0), (0, 2000), (1, 1733), (300, 300)]
    all_pass = True
    for ci, sizes in enumerate(cases):
        with override_forward_context(ctx_for(sizes)):
            h = partials(sizes, ci)
            n_me = sizes[rank]
            c0 = CNT["fp8"]
            o_g = comb_fp8(h, torch.empty(n_me, H, dtype=torch.bfloat16, device=dev))
            o_p = comb_pref(h, torch.empty(n_me, H, dtype=torch.bfloat16, device=dev))
            o_b = comb_bf16(h, torch.empty(n_me, H, dtype=torch.bfloat16, device=dev))
            o_g2 = comb_fp8(h, torch.empty(n_me, H, dtype=torch.bfloat16, device=dev))
            torch.cuda.synchronize()
        below = sum(sizes) < fp8_combine_g._MIN
        eq_p, det = torch.equal(o_g, o_p), torch.equal(o_g, o_g2)
        eq_b = torch.equal(o_g, o_b)
        re = rel_err(o_g, o_b) if n_me else 0.0
        ok = eq_p and det and (eq_b if below else (re < 0.03 and (not eq_b or n_me == 0)))
        ok = all_ok(ok)
        all_pass &= ok
        print(f"RESULT eager rank {rank} sizes {sizes}{' (below min -> bf16 fallback)' if below else ''}: "
              f"==p_fp8_combine {eq_p}, deterministic {det}, ==bf16 {eq_b}, rel err vs bf16 RS {re:.4f} -> "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    if rank == 0:
        print(f"RESULT eager overall {'PASS' if all_pass else 'FAIL'} ({time.time() - t0:.0f} s)", flush=True)
    dist.barrier()

    # ---------------- 2./3. graphs ----------------
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for n in SIZES:
        sizes = (n, n)
        ctx = ctx_for(sizes)
        pool = torch.cuda.graph_pool_handle()  # fresh pool per size (the old one dies with its graphs)
        gen = torch.Generator(device=dev).manual_seed(4242 + rank)
        w = [(torch.randn(H, H, generator=gen, device=dev) / H ** 0.5).to(torch.bfloat16) for _ in range(LAYERS)]
        tw = torch.rand(n, TOPK, generator=gen, device=dev)
        tid = torch.randint(0, E, (n, TOPK), generator=gen, device=dev, dtype=torch.int32)
        # static buffers
        x_in = torch.empty(n, H, dtype=torch.bfloat16, device=dev)          # step input
        h_in = torch.empty(2 * n, H, dtype=torch.bfloat16, device=dev)      # combine-only input (partials)
        h_lay = [torch.empty(2 * n, H, dtype=torch.bfloat16, device=dev) for _ in range(LAYERS)]

        def step(comb):
            x = x_in
            for l in range(LAYERS):
                g, _, _ = mgr.dispatch(x, tw, tid)
                y = g @ w[l]
                out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
                out = comb(y, out)
                x = out * 0.7
            return x

        def comb_only(comb):
            out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
            return comb(h_in, out)

        def comb_layers(comb):
            outs = []
            for l in range(LAYERS):
                out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
                outs.append(comb(h_lay[l], out))
            return outs[-1]

        def new_data(i):
            g = torch.Generator(device=dev).manual_seed(100000 * n + 2 * i + rank)
            x_in.copy_(torch.randn(n, H, generator=g, device=dev).to(torch.bfloat16))
            h_in.copy_((torch.randn(2 * n, H, generator=g, device=dev) *
                        torch.exp(torch.randn(2 * n, 1, generator=g, device=dev))).to(torch.bfloat16))

        with override_forward_context(ctx):
            new_data(0)
            for l in range(LAYERS):
                h_lay[l].copy_(h_in)
            # warm-up (Triton JIT, hipBLASLt) on the capture stream as vLLM does
            graphs = {}
            fp8_combine_g._logged["n"] = 0
            with graph_capture(device=dev) as gc:
                for _ in range(2):
                    step(comb_fp8), step(comb_bf16), comb_only(comb_fp8), comb_layers(comb_fp8), comb_layers(comb_bf16)
                torch.cuda.synchronize()
                fp8_combine_g._logged["n"] = 0
                sys.stderr.write(f"[test] rank {rank} n {n}: capturing (patched-module log lines below are capture-time)\n")
                for name, fn in [("comb_fp8", lambda: comb_only(comb_fp8)), ("step_fp8", lambda: step(comb_fp8)),
                                 ("step_bf16", lambda: step(comb_bf16)), ("layers_fp8", lambda: comb_layers(comb_fp8)),
                                 ("layers_bf16", lambda: comb_layers(comb_bf16))]:
                    c0, cc0 = CNT["fp8"], CNT["fp8_capturing"]
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, pool=pool, stream=gc.stream):
                        o = fn()
                    graphs[name] = (gr, o)
                    torch.cuda.synchronize()
                    print(f"RESULT capture rank {rank} n {n} {name}: patched combine calls during capture "
                          f"{CNT['fp8_capturing'] - cc0} (of {CNT['fp8'] - c0})", flush=True)
                dist.barrier()

                # replay stability: fresh data each replay, graph output == eager each time
                for name, fn in [("comb_fp8", lambda: comb_only(comb_fp8)), ("step_fp8", lambda: step(comb_fp8))]:
                    gr, o = graphs[name]
                    bad, first_bad, t1 = 0, None, time.time()
                    reps = REPLAYS if name == "comb_fp8" else max(REPLAYS // 4, 1)
                    maxd = 0.0
                    for i in range(reps):
                        new_data(i + 1)
                        gr.replay()
                        ref = fn()
                        if not torch.equal(o, ref):
                            bad += 1
                            first_bad = first_bad if first_bad is not None else i
                            maxd = max(maxd, (o.float() - ref.float()).abs().max().item())
                        if i == 0 and name == "step_fp8":
                            # graph step vs bf16-combine step: shows the fp8 path ran in the graph
                            refb = step(comb_bf16)
                            print(f"RESULT rank {rank} n {n} step_fp8 graph vs eager bf16-combine step: equal "
                                  f"{torch.equal(o, refb)}, rel err {rel_err(o, refb):.4f} (43 chained layers)",
                                  flush=True)
                    torch.cuda.synchronize()
                    ok = all_ok(bad == 0)
                    print(f"RESULT replay rank {rank} n {n} {name}: {reps} replays, mismatches vs eager {bad}"
                          f"{f' (first at {first_bad}, max diff {maxd:.3g})' if bad else ''}, "
                          f"{time.time() - t1:.0f} s -> {'PASS' if ok else 'FAIL'}", flush=True)
                # also: comb graph output vs bf16 eager on last data (fp8 numerics inside graph)
                gr, o = graphs["comb_fp8"]
                gr.replay()
                rb = comb_only(comb_bf16)
                print(f"RESULT rank {rank} n {n} comb_fp8 graph vs bf16 RS: rel err {rel_err(o, rb):.4f}, "
                      f"equal {torch.equal(o, rb)}", flush=True)

                # timing (graph replays back to back)
                tres = {}
                for name in ("layers_bf16", "layers_fp8", "step_bf16", "step_fp8"):
                    gr, _ = graphs[name]
                    for _ in range(10):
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
                    print(f"RESULT timing n {n}/rank (graph, {TIME_REPLAYS} replays): combine per layer bf16 RS "
                          f"{1e3 * tres['layers_bf16'] / LAYERS:.1f} us vs fp8 exchange "
                          f"{1e3 * tres['layers_fp8'] / LAYERS:.1f} us; {LAYERS}-layer step (AG+GEMM+combine) bf16 "
                          f"{tres['step_bf16']:.3f} ms vs fp8 {tres['step_fp8']:.3f} ms "
                          f"({tres['step_bf16'] - tres['step_fp8']:+.3f} ms)", flush=True)
            del graphs
            torch.cuda.synchronize()
            dist.barrier()
    print(f"rank {rank}: done, patched combine calls {CNT['fp8']} (during capture {CNT['fp8_capturing']})", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
