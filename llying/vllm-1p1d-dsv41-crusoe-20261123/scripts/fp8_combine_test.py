"""Two-GPU check of instr/p_fp8_combine.py's Triton kernels (candidate H): FP8 quant of the peer's rows, exchange,
dequant + add, against the exact bf16 reduce-scatter. Exchange via torch.distributed send/recv (the engine uses PyNccl).

usage: python3 fp8_combine_test.py [TOKENS=16384] [HIDDEN=5120]   (instr/ must be on PYTHONPATH)
Prints on rank 0: reduce-scatter ms, fused FP8 path ms (quant + exchange + dequant/add), quant and dequant kernel ms,
relative error vs exact, and the max difference against the torch reference quantizer.
"""
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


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


def run(rank, ws, port, n, h):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=ws, device_id=torch.device("cuda", rank))
    import triton
    from p_fp8_combine import _G, _kernels

    quant_kernel, dequant_add_kernel = _kernels()
    gpb = 8
    grid_g = triton.cdiv(h // _G, gpb)
    torch.manual_seed(1234 + rank)
    part = (torch.randn(2 * n, h, device="cuda") * torch.rand(2 * n, 1, device="cuda").pow(3) * 4
            * (1 + torch.randn(2 * n, h, device="cuda").pow(2))).to(torch.bfloat16)
    own = part[rank * n:(rank + 1) * n]
    peer = part[(1 - rank) * n:(2 - rank) * n]
    p = 1 - rank
    rs_out = torch.empty(n, h, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(n, h, dtype=torch.bfloat16, device="cuda")
    sq = torch.empty(n, h, dtype=torch.float8_e4m3fn, device="cuda")
    ss = torch.empty(n, h // _G, dtype=torch.float32, device="cuda")
    rq = torch.empty_like(sq)
    rsc = torch.empty_like(ss)

    def q():
        quant_kernel[(n, grid_g)](peer, sq, ss, peer.stride(0), sq.stride(0), ss.stride(0), h, G=_G, GPB=gpb)

    def x():
        ops = [dist.P2POp(dist.isend, sq.view(torch.uint8), p), dist.P2POp(dist.isend, ss, p),
               dist.P2POp(dist.irecv, rq.view(torch.uint8), p), dist.P2POp(dist.irecv, rsc, p)]
        for w in dist.batch_isend_irecv(ops):
            w.wait()

    def d():
        dequant_add_kernel[(n, grid_g)](own, rq, rsc, out, own.stride(0), rq.stride(0), rsc.stride(0), out.stride(0), h,
                                        G=_G, GPB=gpb)

    def full():
        q(); x(); d()

    t_rs = timeit(lambda: dist.reduce_scatter_tensor(rs_out, part))
    t_q = timeit(q)
    t_d = timeit(d)
    t_full = timeit(full)
    dist.reduce_scatter_tensor(rs_out, part)
    full()
    torch.cuda.synchronize()
    exact = rs_out.float()
    err = ((out.float() - exact).norm() / exact.norm()).item()
    # Torch reference of the quantizer on the peer rows.
    xg = peer.float().view(n, h // _G, _G)
    s_ref = xg.abs().amax(-1).clamp_min(1e-12) / 448.0
    q_ref = (xg / s_ref[..., None]).to(torch.float8_e4m3fn).float()
    q_tri = sq.float().view(n, h // _G, _G)
    code_diff = (q_ref != q_tri).float().mean().item()
    scale_diff = ((ss - s_ref).abs() / s_ref).max().item()
    if rank == 0:
        print(f"n={n} h={h}: reduce-scatter {t_rs:.3f} ms; fused fp8 path {t_full:.3f} ms (quant {t_q:.3f}, dequant+add "
              f"{t_d:.3f}); rel. error vs exact {err:.4f}; vs torch quantizer: code mismatch {code_diff:.2e}, "
              f"max scale rel diff {scale_diff:.1e}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
    h = int(sys.argv[2]) if len(sys.argv) > 2 else 5120
    mp.spawn(run, args=(2, 29557, n, h), nprocs=2, join=True)
