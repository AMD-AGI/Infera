#!/usr/bin/env python3
"""Memory + race test for instr/p_moe_chunk2.py vs p_moe_chunk.py under CPU run-ahead, 2 ranks (torchrun).

Real vLLM AgRs path + p_fp4_dispatch/p_fp8_combine, stand-in experts (moe_chunk_test.py's "row"/"rowslow").
A long torch.cuda._sleep on the compute stream first lets the CPU enqueue LAYERS MoE layers ahead of the GPU, as in a
long-context prefill where attention dominates. Reports max reserved / max allocated growth over the unchunked run and
checks the chunked results bit-exact vs K=1 (rowslow: catches a buffer reused while still read).
MOD=p_moe_chunk|p_moe_chunk2, LAYERS (43), N tokens/rank (16384), SLEEP_MS (2000).
"""
import os
import sys
import time

MOD = os.environ.get("MOD", "p_moe_chunk2")
LAYERS = int(os.environ.get("LAYERS", "43"))
N = int(os.environ.get("N", "16384"))
SLEEP_MS = int(os.environ.get("SLEEP_MS", "2000"))
os.environ.setdefault("VPD_P_MOE_CHUNKS", "3")
os.environ.update(VPD_P_FP4_DISPATCH="1", VPD_P_FP8_COMBINE="1", VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4="1")
W = "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w"
sys.path.insert(0, W + "/instr")
sys.path.insert(0, W + "/scripts")
import importlib  # noqa: E402

import p_fp4_dispatch  # noqa: F401,E402
import p_fp8_combine  # noqa: F401,E402

pm = importlib.import_module(MOD)
sys.modules["p_moe_chunk"] = pm  # moe_chunk_test's helpers refer to p_moe_chunk
import moe_chunk_test as T  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

G = 2 ** 30


def run(kern, xs, ids, wts, sizes, K, sleep_ms):
    pm._K = K
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_r, base_a = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    if sleep_ms:
        torch.cuda._sleep(int(sleep_ms * 2.1e6))  # ~2.1 GHz shader clock -> cycles
    t0 = time.time()
    x = xs
    for _ in range(LAYERS):
        y = T.run_moe(kern, x, ids, wts, sizes)
        x = (y * 0.5 + xs * 0.5).to(torch.bfloat16) if y.numel() else y
    t_cpu = time.time() - t0
    torch.cuda.synchronize()
    return x, (torch.cuda.max_memory_reserved() - base_r) / G, (torch.cuda.max_memory_allocated() - base_a) / G, t_cpu


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = T.init_vllm(rank, local)
    sizes = (N, N)
    ok_all = True
    for kind in ("row", "rowslow"):
        kern = T.make_kernel(kind, dev)
        x, ids, wts = T.inputs(N, rank, 5, dev)
        x = x.clamp(-4, 4)
        run(kern, x, ids, wts, sizes, 3, 0)  # warm (JIT, comm stream, NCCL)
        ref, r1, a1, _ = run(kern, x, ids, wts, sizes, 1, SLEEP_MS)
        out, r3, a3, tc = run(kern, x, ids, wts, sizes, 3, SLEEP_MS)
        eq = torch.equal(ref, out)
        ok_all &= T.all_ok(eq)
        print(f"RESULT mem MOD={MOD} kind={kind} rank {rank} layers {LAYERS} N {N}/rank sleep {SLEEP_MS} ms (cpu enqueue "
              f"{tc * 1e3:.0f} ms): K=1 max reserved +{r1:.2f} GiB allocated +{a1:.2f}; K=3 max reserved +{r3:.2f} "
              f"GiB allocated +{a3:.2f}; K=3 bit-exact vs K=1: {eq}", flush=True)
    if rank == 0:
        print(f"RESULT overall MOD={MOD} exact {'PASS' if ok_all else 'FAIL'}", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
