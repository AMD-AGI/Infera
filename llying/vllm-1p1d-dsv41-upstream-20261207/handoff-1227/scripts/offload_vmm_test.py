"""Unit check of instr/offload_vmm2.py on one GPU: a VMM host tensor from the proxy's zeros(), vLLM's swap_blocks_batch
GPU -> host and host -> GPU with pointers translated as compute_sub_block_ptrs does, bytes compared through the CPU
view, and copy bandwidth versus a torch pinned tensor.
"""
import time

import numpy as np
import torch

import offload_vmm2 as ov
from vllm import _custom_ops as ops

torch.accelerator.set_device_index(0)
rows, row_bytes = 4096, 1 << 20  # 4 GiB host tensor, 1 MiB blocks
proxy = ov._TorchProxy(torch)
host = proxy.zeros((rows, row_bytes), dtype=torch.int8, device="cpu", pin_memory=True)
print("host tensor", tuple(host.shape), "regions", [(hex(b), s, hex(d)) for b, s, d in ov._regions])
gpu = torch.randint(-128, 127, (512, row_bytes), dtype=torch.int8, device="cuda")
n = 512
dst_rows = np.random.default_rng(0).choice(rows, n, replace=False)


def ptrs(t, idx):
    out = np.empty(len(idx), dtype=np.int64)
    out[:] = t.data_ptr() + idx.astype(np.int64) * t.stride(0)
    d = ov._delta_for(t.data_ptr())
    if d:
        out.view(np.uint64)[:] += np.uint64(d)
    return torch.from_numpy(out)


src = ptrs(gpu, np.arange(n))
dst = ptrs(host, dst_rows)
sizes = torch.full((n,), row_bytes, dtype=torch.int64)
torch.cuda.synchronize()
t = time.perf_counter()
ops.swap_blocks_batch(src, dst, sizes)
torch.cuda.synchronize()
dt = time.perf_counter() - t
ok = torch.equal(host[torch.from_numpy(dst_rows)], gpu.cpu())
print(f"GPU -> VMM host: {n} MiB in {dt * 1e3:.1f} ms ({n / 1024 / dt:.1f} GiB/s), bytes equal: {ok}")
back = torch.empty_like(gpu)
t = time.perf_counter()
ops.swap_blocks_batch(ptrs(host, dst_rows), ptrs(back, np.arange(n)), sizes)
torch.cuda.synchronize()
dt = time.perf_counter() - t
print(f"VMM host -> GPU: {n / 1024 / dt:.1f} GiB/s, bytes equal: {torch.equal(back, gpu)}")
pinned = torch.zeros((n, row_bytes), dtype=torch.int8, pin_memory=True)
t = time.perf_counter()
ops.swap_blocks_batch(src, ptrs(pinned, np.arange(n)), sizes)
torch.cuda.synchronize()
dt = time.perf_counter() - t
print(f"GPU -> torch pinned: {n / 1024 / dt:.1f} GiB/s, bytes equal: {torch.equal(pinned, gpu.cpu())}")
