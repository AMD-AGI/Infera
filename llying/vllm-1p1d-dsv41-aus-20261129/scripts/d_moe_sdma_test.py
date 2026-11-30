#!/usr/bin/env python3
"""Does a peer copy over xGMI overlap with the decode a8w4 experts? (2 ranks, torchrun, one GPU each, graphs)

Feasibility check for a copy-engine transport of the decode MoE combine (instead of RCCL send/recv kernels, which
need CUs and lose the race against the expert GEMMs, see d_moe_overlap_bench.py). Each GPU d runs, inside one
captured graph, LAYERS x the DSV4.1 experts (2n gathered tokens, random a8w4 weights) and/or LAYERS x a copy of an
[n, H] FP8 block (+ fp32 scales, = the combine payload of one layer) into a buffer on the other GPU (CUDA IPC
handle of the peer's buffer, hipMemcpyAsync D2D on our own stream, so it is a memcpy node in the graph). Variants:
moe only, copy only, both on one stream (serial), both on two streams (fork/join, copies on a high-priority side
stream). Both GPUs replay at the same time (the copy direction is d -> 1-d on both, like the exchange).
With HSA_ENABLE_SDMA=0 the HIP runtime uses blit kernels instead of the copy engines (compare two runs).
Env: N=1500, LAYERS=43, REPS=20, PARTS=1 (copy split in PARTS pieces per layer).
"""
import os
import sys
import types

H, E, TOPK, INTER = 5120, 384, 6, 1152
N = int(os.environ.get("N", "1500"))
LAYERS = int(os.environ.get("LAYERS", "43"))
REPS = int(os.environ.get("REPS", "20"))
PARTS = int(os.environ.get("PARTS", "1"))
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import d_fp8_dispatch  # noqa: E402

import ctypes  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", local)
    torch.cuda.set_device(dev)
    dist.init_process_group("gloo")
    from vllm.config import VllmConfig, set_current_vllm_config

    set_current_vllm_config(VllmConfig()).__enter__()
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram

    rocm_aiter_ops.register_ops_once()
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight
    from torch.multiprocessing.reductions import reduce_tensor

    hip = ctypes.CDLL("libamdhip64.so")
    hip.hipMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    gen = torch.Generator(device=dev).manual_seed(1234)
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
    del w13, w2, s13, s2
    mc = types.SimpleNamespace(
        hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
        intermediate_pad=None, tp_size=1, swiglu_limit=10.0, activation_situ_beta=None,
        activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=False, activation=MoEActivation.SILU,
        use_mori_epv1_kernels=False)
    qc = types.SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True, w1_scale=s13s, w2_scale=s2s,
                               a1_scale=None, a2_scale=None, w1_bias=None, w2_bias=None, quant_dtype=None,
                               is_scale_swizzled=False, a1_gscale=None, use_nvfp4_w4a4=False)
    extra = ram.mxfp4_w4a16_extra_kwargs(qc, mc)
    pol = rocm_aiter_ops.get_moe_dispatch_policy()
    g = torch.Generator(device=dev).manual_seed(5)
    q, s = d_fp8_dispatch.mxfp8_quant(torch.randn(2 * N, H, generator=g, device=dev).to(torch.bfloat16))
    tw = torch.softmax(torch.randn(2 * N, TOPK, generator=g, device=dev), -1)
    tid = torch.randint(0, E, (2 * N, TOPK), generator=g, device=dev, dtype=torch.int32)
    payload = torch.randint(0, 255, (N, H + 4 * H // 128), generator=g, device=dev, dtype=torch.uint8)
    recv = torch.zeros_like(payload)
    torch.cuda.synchronize()
    handles = [None, None]
    dist.all_gather_object(handles, reduce_tensor(recv))
    fn, args = handles[1 - rank]
    peer_recv = fn(*args)  # the peer's receive buffer, mapped into this process
    print(f"rank {rank}: peer buffer on {peer_recv.device}, {peer_recv.numel() / 1e6:.2f} MB, HSA_ENABLE_SDMA="
          f"{os.environ.get('HSA_ENABLE_SDMA')}", flush=True)
    lo, hi = torch.cuda.Stream.priority_range()
    side = torch.cuda.Stream(device=dev, priority=hi)

    def moe():
        return ram.rocm_aiter_fused_experts(
            hidden_states=q, w1=w13s, w2=w2s, topk_weights=tw, topk_ids=tid, moe_config=mc,
            quant_type=ram.AiterQuantType.BLOCK_1X32, activation=MoEActivation.SILU, quant_config=qc, a1q_scale=s,
            output_dtype=torch.bfloat16, moe_sorting_dispatch_policy=pol, **extra)

    rowb = payload.shape[1]

    def copies():
        rows = [N * k // PARTS for k in range(PARTS + 1)]
        strm = torch.cuda.current_stream().cuda_stream
        for k in range(PARTS):
            off = rows[k] * rowb
            err = hip.hipMemcpyAsync(ctypes.c_void_p(peer_recv.data_ptr() + off), ctypes.c_void_p(payload.data_ptr() + off),
                                     (rows[k + 1] - rows[k]) * rowb, 3, ctypes.c_void_p(strm))
            assert err == 0, err

    def make(kind):
        def f():
            for _ in range(LAYERS):
                if kind == "copy":
                    copies()
                    continue
                if kind == "overlap":
                    ev = torch.cuda.Event()
                    ev.record()
                    side.wait_event(ev)
                    with torch.cuda.stream(side):
                        copies()
                        ev2 = torch.cuda.Event()
                        ev2.record()
                moe()
                if kind == "serial":
                    copies()
                if kind == "overlap":
                    torch.cuda.current_stream().wait_event(ev2)
        return f

    kinds = ["moe", "copy", "serial", "overlap"]
    graphs = {}
    cs = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(cs):
        for k in kinds:
            make(k)()
    torch.cuda.synchronize()
    for k in kinds:
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=cs):
            make(k)()
        graphs[k] = gr
    torch.cuda.synchronize()
    # data check: one copy graph replay delivers the peer's payload
    recv.zero_()
    torch.cuda.synchronize()
    dist.barrier()
    graphs["copy"].replay()
    torch.cuda.synchronize()
    dist.barrier()
    exp = [None, None]
    dist.all_gather_object(exp, int(payload.long().sum().item()))
    ok = int(recv.long().sum().item()) == exp[1 - rank]
    print(f"rank {rank}: captured {kinds}; copy delivered the peer payload: {ok}", flush=True)

    def timeit(k, active=True):
        for _ in range(2):
            if active:
                graphs[k].replay()
        torch.cuda.synchronize()
        dist.barrier()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        if active:
            for _ in range(REPS):
                graphs[k].replay()
        e1.record()
        torch.cuda.synchronize()
        t = [None, None]
        dist.all_gather_object(t, e0.elapsed_time(e1) / REPS)
        dist.barrier()
        return max(t)

    res = {k: min(timeit(k), timeit(k)) for k in kinds}
    alone = min(timeit("copy", rank == 0), timeit("copy", rank == 0))
    mb = payload.numel() / 1e6
    hid = res["moe"] + res["copy"] - res["overlap"]
    if rank == 0:
        print(f"RESULT N {N} LAYERS {LAYERS} PARTS {PARTS} SDMA={os.environ.get('HSA_ENABLE_SDMA', 'default')}: "
              f"moe {res['moe']:.2f} ms, copy {res['copy']:.2f} ms ({mb:.2f} MB/layer each way, "
              f"{LAYERS * mb / res['copy']:.1f} GB/s per direction; one direction only {LAYERS * mb / alone:.1f} GB/s),"
              f" serial {res['serial']:.2f}, overlap {res['overlap']:.2f} ms -> hidden {hid:.2f} of "
              f"{res['copy']:.2f} ms copy ({100 * hid / res['copy']:.0f}%), vs moe alone "
              f"{res['overlap'] - res['moe']:+.2f} ms", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
