#!/usr/bin/env python3
"""DSv4.1-Flash P comm microbench at the 16k shape (NOT RUN YET; draft for the op-level tests in kernels/comm.md).
Launch inside the SGLang image on one node, e.g.:
  HIP_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node 4 comm_microbench.py      # TP4 group (current SGLang P)
  HIP_VISIBLE_DEVICES=0,1     torchrun --nproc-per-node 2 comm_microbench.py      # TP2 group (vLLM-like)
Cases (rows R=16384 per rank, hidden H=5120):
  ag_bf16      : all_gather_into_tensor, R x H bf16                 (= SGLang C5 / vLLM AG payload minus topk)
  ag_mxfp8     : all_gather_into_tensor, R x (H + H/32 + 6*4 + 6*4) uint8  (#51269-style packed row, 5.3 KB)
  rs_bf16      : reduce_scatter_tensor (ncclReduceScatter), world*R x H bf16   (vLLM uniform path, option P2)
  rs_grouped   : world x dist.reduce to each root inside one coalescing group  (SGLang reduce_scatterv today)
  ag+shexp     : ag_bf16 on the default stream while a shared-expert-like GEMM pair (R x H @ H x 4608, R x 2304 @ 2304 x H)
                 runs on a side stream; priority -1 (high) and 0 are both timed (llying R19 analogue, option P4)
Env knobs to record with the result: NCCL_DEBUG=INFO (RCCL version / algo), GPU_MAX_HW_QUEUES (SGLang P uses 5)."""
import os, torch, torch.distributed as dist
R, H, ITERS = int(os.getenv("ROWS", 16384)), 5120, int(os.getenv("ITERS", 20))
dist.init_process_group("nccl"); rk, ws = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.getenv("LOCAL_RANK", 0))); dev = torch.cuda.current_device()
def timeit(fn):
    for _ in range(3): fn()
    torch.cuda.synchronize(); dist.barrier()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(ITERS): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / ITERS
x = torch.randn(R, H, dtype=torch.bfloat16, device=dev); g = torch.empty(ws * R, H, dtype=torch.bfloat16, device=dev)
row8 = H + H // 32 + 48; x8 = torch.randint(0, 255, (R, row8), dtype=torch.uint8, device=dev)
g8 = torch.empty(ws * R, row8, dtype=torch.uint8, device=dev)
big = torch.randn(ws * R, H, dtype=torch.bfloat16, device=dev); out = torch.empty(R, H, dtype=torch.bfloat16, device=dev)
def rs_grouped():
    with dist._coalescing_manager(async_ops=True) as cm:
        for root in range(ws):
            dist.reduce(big[root * R:(root + 1) * R] if root != rk else out.copy_(big[rk * R:(rk + 1) * R]), dst=root, async_op=True)
    cm.wait()
w1 = torch.randn(H, 4608, dtype=torch.bfloat16, device=dev); w2 = torch.randn(2304, H, dtype=torch.bfloat16, device=dev)
def shexp(): return (x @ w1)[:, :2304] @ w2
res = {"ag_bf16": timeit(lambda: dist.all_gather_into_tensor(g, x)),
       "ag_mxfp8": timeit(lambda: dist.all_gather_into_tensor(g8, x8)),
       "rs_bf16": timeit(lambda: dist.reduce_scatter_tensor(out, big)),
       "rs_grouped": timeit(rs_grouped),
       "shexp_alone": timeit(shexp)}
for prio in (0, -1):
    side = torch.cuda.Stream(priority=prio)
    def overlap():
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side): shexp()
        dist.all_gather_into_tensor(g, x); torch.cuda.current_stream().wait_stream(side)
    res[f"ag+shexp_prio{prio}"] = timeit(overlap)
if rk == 0:
    for k, v in res.items(): print(f"ws={ws} rows={R} {k:18s} {v:7.3f} ms")
dist.destroy_process_group()
