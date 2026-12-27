#!/usr/bin/env python3
"""GPU test of instr/d_aiter_ag.py (decode dp-group all_gatherv -> aiter custom IPC all-gather inside CUDA graphs).
2 ranks (torchrun), no model weights. Run with scripts/d_aiter_ag_test.sh.

Setup as d_fp8_dispatch_test.py: real vLLM DP2 state (external_launcher, init_distributed_environment +
initialize_model_parallel -> 'dp:0' GroupCoordinator with CudaCommunicator: PyNccl + AiterCustomAllreduce).
The gathered tensors are the decode MoE dispatch of DSV4.1 with d_fp8_dispatch: [(n,2560) bf16 (= MXFP8 hidden 5120
viewed as bf16), (n,6) f32 topk weights, (n,6) i32 topk ids, (n,80) bf16 (= e8m0 scales 160 viewed as bf16)], filled with
random BITS (any bit pattern incl. NaN/Inf encodings; all comparisons are on the integer views).

  0. eager (outside capture): the patched all_gatherv is the stock PyNccl path, result == expected.
  1. capture, like the engine: ONE vllm graph_capture() context (dp aiter capture() entered), sizes largest first; per
     size an eager warm-up then torch.cuda.graph(...) with the shared pool, for variant aiter (patch on) and pynccl
     (patch switched off via d_aiter_ag.STATE): a "check" graph of LAYERS layers, each layer x_i = src_i ^ layer
     (computed in the graph, so inputs live in the graph pool as in the model), all_gatherv of the 4 tensors, outputs
     copied to static result buffers right away (the model consumes them before the next layer); and a "time" graph of
     LAYERS bare all_gatherv calls on static inputs. Registration happens when the context exits (not before replays).
     Checks d_aiter_ag counters: every aiter-variant call took aiter, every pynccl-variant call took PyNccl.
  2. REPLAYS rounds: fresh random src on both ranks, all check graphs replayed in a seeded random order (same on both
     ranks); every layer's gathered tensors == cat(src_rank0 ^ l, src_rank1 ^ l) bitwise, and aiter == pynccl bitwise.
  3. timing in graphs: us per all_gatherv call (4 tensors) aiter vs PyNccl, per size.
Prints "RESULT PASS" / "RESULT FAIL" last (rank 0).
Env: SIZES="48,512,1024,1536", LAYERS=43, REPLAYS=20, TIME_REPLAYS=200, VPD_D_AITER_AG_CONSENSUS (1).
"""
import os
import random
import sys
import time

SIZES = [int(s) for s in os.environ.get("SIZES", "48,512,1024,1536").split(",")]
LAYERS = int(os.environ.get("LAYERS", "43"))
REPLAYS = int(os.environ.get("REPLAYS", "20"))
TIME_REPLAYS = int(os.environ.get("TIME_REPLAYS", "200"))

os.environ["VPD_D_AITER_AG"] = "1"
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_CUSTOM_AR", "1")
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr")
import d_aiter_ag  # noqa: E402  (installs the import hook before vllm is imported)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

# (cols, gathered dtype, integer carrier dtype of the same width)
SPECS = [(2560, torch.bfloat16, torch.int16), (6, torch.float32, torch.int32), (6, torch.int32, torch.int32),
         (80, torch.bfloat16, torch.int16)]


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


def all_ok(flag):
    t = torch.tensor([1 if flag else 0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def rand_src(n, seed, dev):
    """The 4 source tensors (integer carriers) of one rank for one round; same on every rank for a given seed."""
    g = torch.Generator(device=dev).manual_seed(seed)
    out = []
    for cols, _, it in SPECS:
        info = torch.iinfo(it)
        out.append(torch.randint(info.min, info.max, (n, cols), generator=g, device=dev, dtype=it))
    return out


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = init_vllm(rank, local)
    from vllm.distributed import get_dp_group
    from vllm.distributed.device_communicators import cuda_communicator as ccm
    from vllm.distributed.parallel_state import graph_capture

    C = d_aiter_ag.C
    dpg = get_dp_group()
    comm = dpg.device_communicator
    assert getattr(ccm.CudaCommunicator.all_gatherv, "_vpd_d_aiter_ag", False), "all_gatherv not patched"
    ac = getattr(comm, "aiter_ar_comm", None)
    impl = getattr(ac, "aiter_ca", None)
    names = sorted(a for a in dir(type(impl)) if any(k in a.lower() for k in ("gather", "regist", "pool", "captur")))
    print(f"rank {rank}: dp group {dpg.unique_name} ws {dpg.world_size}, use_aiter_ag_rs "
          f"{getattr(comm, 'use_aiter_ag_rs', None)}, aiter_ar_comm {'set' if ac is not None else None}, disabled "
          f"{getattr(ac, 'disabled', None)}, registers_graph_buffers {getattr(ac, 'registers_graph_buffers', None)}, "
          f"impl {type(impl).__module__}.{type(impl).__name__}, defers_capture_registration "
          f"{getattr(type(impl), 'defers_capture_registration', None)}, _IS_CAPTURING "
          f"{getattr(impl, '_IS_CAPTURING', 'n/a')}, attrs {names}", flush=True)
    if not (comm.use_aiter_ag_rs and ac is not None and not ac.disabled):
        print("RESULT FAIL: aiter custom AG not available on the dp group", flush=True)
        sys.exit(1)
    ok_all = True

    # ---------------- 0. eager: stock path ----------------
    for n in SIZES:
        srcs = [rand_src(n, 7000 + 10 * n + r, dev) for r in range(2)]
        xs = [s.view(dt) for s, (_, dt, _) in zip(srcs[rank], SPECS)]
        e0 = C["eager_stock"]
        outs = dpg.all_gatherv(xs, dim=0, sizes=[n, n])
        ok = C["eager_stock"] == e0 + 1 and all(
            torch.equal(o.view(it), torch.cat([srcs[0][i], srcs[1][i]]))
            for i, (o, (_, _, it)) in enumerate(zip(outs, SPECS)))
        ok_all &= ok
        print(f"RESULT eager rank {rank} n {n}: stock path {C['eager_stock'] - e0 == 1}, == expected {ok}", flush=True)
    torch.cuda.synchronize()
    dist.barrier()

    # ---------------- 1. capture (one graph_capture context, like the engine) ----------------
    bufs = {}
    for n in SIZES:
        src = [torch.zeros(n, cols, dtype=it, device=dev) for cols, _, it in SPECS]
        res = {v: [torch.zeros(LAYERS, 2 * n, cols, dtype=it, device=dev) for cols, _, it in SPECS]
               for v in ("aiter", "pynccl")}
        tin = [torch.zeros(n, cols, dtype=it, device=dev).view(dt) for cols, dt, it in SPECS]
        bufs[n] = (src, res, tin)

    def body_check(n, variant):
        src, res, _ = bufs[n]
        for li in range(LAYERS):
            xs = [torch.bitwise_xor(s, li).view(dt) for s, (_, dt, _) in zip(src, SPECS)]
            outs = dpg.all_gatherv(xs, dim=0, sizes=[n, n])
            for i, (o, (_, _, it)) in enumerate(zip(outs, SPECS)):
                res[variant][i][li].copy_(o.view(it))

    def body_time(n, variant):
        tin = bufs[n][2]
        for _ in range(LAYERS):
            dpg.all_gatherv(tin, dim=0, sizes=[n, n])

    pool = torch.cuda.graph_pool_handle()
    graphs = {}
    t0 = time.time()
    c0 = dict(C)
    with graph_capture(device=dev) as gc:
        for n in sorted(SIZES, reverse=True):
            for variant in ("aiter", "pynccl"):
                d_aiter_ag.STATE["enabled"] = variant == "aiter"
                for kind, body in (("check", body_check), ("time", body_time)):
                    body(n, variant)  # eager warm-up inside the capture context (stock path)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=gc.stream):
                        body(n, variant)
                    torch.cuda.synchronize()
                    graphs[(n, variant, kind)] = g
        d_aiter_ag.STATE["enabled"] = True
        cap_aiter, cap_pyn = C["cap_aiter"] - c0.get("cap_aiter", 0), C["cap_pynccl"] - c0.get("cap_pynccl", 0)
    reg_s = time.time() - t0
    want = 2 * LAYERS * len(SIZES)
    ok = cap_aiter == want and cap_pyn == want and C["cap_disagree"] == 0 and C["cap_aiter_none_fallback"] == 0
    ok_all &= ok
    print(f"RESULT capture rank {rank}: {len(graphs)} graphs in {reg_s:.1f} s (incl. registration at ctx exit); "
          f"captured aiter AG calls {cap_aiter} (want {want}), pynccl {cap_pyn} (want {want}), counters {dict(C)} -> "
          f"{'ok' if ok else 'MISMATCH'}", flush=True)
    torch.cuda.synchronize()
    dist.barrier()

    # ---------------- 2. replays: bit-exact vs expected and vs PyNccl ----------------
    t1 = time.time()
    order_rng = random.Random(1234)  # same order on both ranks
    keys = [(n, v) for n in SIZES for v in ("aiter", "pynccl")]
    bad = []
    for rep in range(REPLAYS):
        exp = {}
        for n in SIZES:
            srcs = [rand_src(n, 1_000_003 * rep + 10 * n + r, dev) for r in range(2)]
            for s, x in zip(bufs[n][0], srcs[rank]):
                s.copy_(x)
            exp[n] = srcs
            for v in ("aiter", "pynccl"):
                for t in bufs[n][1][v]:
                    t.fill_(0)
        order_rng.shuffle(keys)
        for n, v in keys:
            graphs[(n, v, "check")].replay()
        torch.cuda.synchronize()
        for n in SIZES:
            src0, src1 = exp[n]
            res = bufs[n][1]
            for i in range(len(SPECS)):
                lidx = torch.arange(LAYERS, device=dev, dtype=src0[i].dtype).view(LAYERS, 1, 1)
                want_t = torch.bitwise_xor(torch.cat([src0[i], src1[i]]).unsqueeze(0), lidx)
                a_ok = torch.equal(res["aiter"][i], want_t)
                p_ok = torch.equal(res["pynccl"][i], want_t)
                ap_ok = torch.equal(res["aiter"][i], res["pynccl"][i])
                if not (a_ok and p_ok and ap_ok):
                    nbad = (res["aiter"][i] != want_t).flatten(1).any(1).nonzero().flatten().tolist()
                    bad.append(f"rep {rep} n {n} tensor {i}: aiter==exp {a_ok}, pynccl==exp {p_ok}, aiter==pynccl "
                               f"{ap_ok}, aiter-bad layers {nbad[:8]}")
    ok = not bad
    ok_all &= ok
    print(f"RESULT replay rank {rank}: {REPLAYS} rounds x {len(keys)} graphs x {LAYERS} layers, bit-exact "
          f"{'all ok' if ok else 'FAIL: ' + '; '.join(bad[:6])} ({time.time() - t1:.0f} s)", flush=True)
    dist.barrier()

    # ---------------- 3. timing ----------------
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    tres = {}
    for n in SIZES:
        for v in ("aiter", "pynccl"):
            g = graphs[(n, v, "time")]
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            dist.barrier()
            ev_s.record()
            for _ in range(TIME_REPLAYS):
                g.replay()
            ev_e.record()
            torch.cuda.synchronize()
            tres[(n, v)] = 1e3 * ev_s.elapsed_time(ev_e) / TIME_REPLAYS / LAYERS
    if rank == 0:
        for n in SIZES:
            mb = n * sum(cols * torch.empty(0, dtype=dt).element_size() for cols, dt, _ in SPECS) / 1e6
            a, p = tres[(n, "aiter")], tres[(n, "pynccl")]
            print(f"RESULT timing n {n}/rank ({mb:.2f} MB/rank/call, graph of {LAYERS} calls, {TIME_REPLAYS} replays): "
                  f"aiter {a:.1f} us/call vs pynccl {p:.1f} us/call ({p - a:+.1f} us, x{p / a:.2f}); per step of 43 "
                  f"layers {43 * (p - a) / 1e3:+.3f} ms", flush=True)

    del graphs
    torch.cuda.synchronize()
    final = all_ok(ok_all)
    if rank == 0:
        print(f"RESULT {'PASS' if final else 'FAIL'}", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)
    sys.exit(0 if final else 1)


if __name__ == "__main__":
    main()
