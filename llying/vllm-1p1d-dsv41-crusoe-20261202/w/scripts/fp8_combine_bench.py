"""Prefill MoE combine: bf16 reduce-scatter vs FP8 exchange of the peer's partial sums (candidate H, HANDOFF 13).

usage: python3 fp8_combine_bench.py [TOKENS=16384] [HIDDEN=5120] [GROUP=128]
DP2 naive DP-EP: after the experts each rank holds partial outputs for all 2n tokens; the reduce-scatter sends the
peer's n rows (bf16) and adds. Candidate: quantize the peer's rows to FP8 e4m3 with one fp32 scale per row and GROUP
columns, exchange them with all_to_all_single (uint8 views), dequantize and add to the own rows. Prints on rank 0:
ms per call for the reduce-scatter, the FP8 exchange alone, and quant + exchange + dequant/add (unfused torch ops, an
upper bound), plus the relative error of the FP8 path against the exact sum (expert-output-like heavy-tailed data).
"""
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def quant(x, g):
    n, h = x.shape
    xg = x.float().view(n, h // g, g)
    s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
    q = (xg / s).to(torch.float8_e4m3fn).view(n, h)
    return q, s.view(n, h // g)


def dequant(q, s, g):
    n, h = q.shape
    return (q.float().view(n, h // g, g) * s.view(n, h // g, 1)).view(n, h)


def timeit(fn, it=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


def run(rank, ws, port, n, h, g):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=ws, device_id=torch.device("cuda", rank))
    torch.manual_seed(1234 + rank)
    # Heavy-tailed partial sums: per-token magnitude spread x Student-t-like values.
    part = (torch.randn(2 * n, h, device="cuda") * torch.rand(2 * n, 1, device="cuda").pow(3) * 4
            * (1 + torch.randn(2 * n, h, device="cuda").pow(2))).to(torch.bfloat16)
    rs_out = torch.empty(n, h, dtype=torch.bfloat16, device="cuda")
    own = slice(rank * n, (rank + 1) * n)
    peer = slice((1 - rank) * n, (2 - rank) * n)

    def rs():
        dist.reduce_scatter_tensor(rs_out, part)

    q0, s0 = quant(part[peer], g)
    send_q = torch.empty(2 * n, h, dtype=torch.uint8, device="cuda")
    send_s = torch.empty(2 * n, h // g, dtype=torch.float32, device="cuda")
    recv_q = torch.empty_like(send_q)
    recv_s = torch.empty_like(send_s)
    # all_to_all_single over 2 ranks: chunk r goes to rank r; this rank's own chunk is a no-op copy.
    send_q[peer] = q0.view(torch.uint8)
    send_s[peer] = s0

    def xchg():
        dist.all_to_all_single(recv_q, send_q)
        dist.all_to_all_single(recv_s, send_s)

    def full():
        q, s = quant(part[peer], g)
        send_q[peer] = q.view(torch.uint8)
        send_s[peer] = s
        xchg()
        return part[own].float() + dequant(recv_q[peer].view(torch.float8_e4m3fn), recv_s[peer], g)

    t_rs = timeit(rs)
    t_x = timeit(xchg)
    t_full = timeit(full)
    rs()
    approx = full()
    torch.cuda.synchronize()
    exact = rs_out.float()
    err = ((approx - exact).norm() / exact.norm()).item()
    bf16_err = ((approx.to(torch.bfloat16).float() - exact).norm() / exact.norm()).item()
    if rank == 0:
        mb = n * h * 2 / 1e6
        print(f"n={n} h={h} group={g}: reduce-scatter bf16 {t_rs:.3f} ms ({mb / t_rs:.1f} GB/s); "
              f"fp8 exchange only {t_x:.3f} ms; quant+exchange+dequant/add (unfused) {t_full:.3f} ms; "
              f"rel. error vs exact {err:.4f} (after bf16 cast {bf16_err:.4f})", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
    h = int(sys.argv[2]) if len(sys.argv) > 2 else 5120
    g = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    mp.spawn(run, args=(2, 29556, n, h, g), nprocs=2, join=True)
