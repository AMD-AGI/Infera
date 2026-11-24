#!/usr/bin/env python3
"""gpuburn: keep one AMD GPU ~100% busy with near-zero host CPU / RAM / PCIe.

Five load types; each start picks one at random (BURN_LOAD=<name> forces one):
  gemm_bf16       bf16 GEMM 20480^3 (matrix cores, near-TDP power)
  gemm_fp64       fp64 GEMM 8192^3 (FP64 pipeline)
  hbm_stream      per-row sums over a 1 GiB complex128 array read 31x per kernel (HBM read bandwidth)
  attention       scaled_dot_product_attention bf16, B16 H32 S8192 D128 (fused attention kernels)
  gather_scatter  random gather + atomic scatter-add, 2^29 int32 indices (memory latency, atomics)
All tensors are created on the GPU (no host<->device copies after init). Ops are kept >= several ms,
two bursts stay queued so the GPU never drains, and the host waits by polling an event with sleep.
Every kernel must stay long (>= ~5 ms): the ROCr runtime wakes (KFD ioctl) once per kernel completion,
so host CPU scales with kernels/s (3 ms kernels: 7-21% of a core; 13 ms: ~2%; results/loads_mi300x.txt).
Do NOT switch to HIP graphs or blocking syncs: both spin a host core on ROCm 7.x, graphs even with
ROCPROFILER_REGISTER_ENABLED=0 (~110% for all 5 loads; results/cpu_matrix.txt, loads_mi300x.txt).
Select the GPU with HIP_VISIBLE_DEVICES; stop with SIGTERM/SIGINT (docker stop).
"""
import os, random, signal, time
os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")  # else a ROCr thread spins ~100% CPU (ROCm 7.14, 7.2.3)
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")   # rocBLAS: ~345 MB less host RSS than hipBLASLt
import torch
import torch.nn.functional as F

dev = "cuda"


def gemm_bf16():
    n = int(os.environ.get("BURN_N", "20480"))      # ~12 ms/kernel on MI355X, ~26 ms on MI300X
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16); b = torch.randn_like(a); c = torch.empty_like(a)
    return lambda: torch.mm(a, b, out=c)


def gemm_fp64():
    n = 8192
    a = torch.randn(n, n, device=dev, dtype=torch.float64); b = torch.randn_like(a); c = torch.empty_like(a)
    return lambda: torch.mm(a, b, out=c)


def hbm_stream():
    # 1 GiB complex128 (> 256 MiB last-level cache) read 31x through a stride-0 view, summed per row: ONE kernel,
    # no 2-pass global reduction, ~4 TB/s MI300X / ~6.3 TB/s MI355X (below HBM peak, so not cache-served).
    # Measured dead ends (results/loads_mi3*.txt): numel > 2^31 (fp32 x32, c128 x127) -> more CPU, probably split
    # into 32-bit-indexable kernels; global .sum() -> +1 kernel/op (9.9% vs 6.3% CPU on MI355X);
    # sum(dim=0) over the stride-0 dim and stride-0 bmm -> cache hits (6.2 / 13 TB/s "bandwidth"), not HBM.
    z = torch.randn(1 << 26, device=dev, dtype=torch.complex128).view(8192, 8192)
    out = torch.empty(31, 8192, device=dev, dtype=torch.complex128)
    return lambda: torch.sum(z.expand(31, -1, -1), dim=-1, out=out)


def attention():
    q = torch.randn(16, 32, 8192, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q); v = torch.randn_like(q)
    return lambda: F.scaled_dot_product_attention(q, k, v)


def gather_scatter():
    src = torch.rand(1 << 28, device=dev)            # 1 GiB table
    n = 1 << 29
    idx = torch.randint(0, src.numel(), (n,), device=dev, dtype=torch.int32)
    dst_idx = torch.randint(0, 1 << 20, (n,), device=dev, dtype=torch.int32)  # 1M bins -> atomic contention
    g = torch.empty(n, device=dev); acc = torch.zeros(1 << 20, device=dev)

    def op():
        torch.index_select(src, 0, idx, out=g)
        acc.index_add_(0, dst_idx, g)
    return op


LOADS = {f.__name__: f for f in (gemm_bf16, gemm_fp64, hbm_stream, attention, gather_scatter)}
load = os.environ.get("BURN_LOAD") or random.SystemRandom().choice(sorted(LOADS))
if load not in LOADS:
    raise SystemExit(f"gpuburn: unknown BURN_LOAD={load}, choose from {sorted(LOADS)}")
BURST_MS = float(os.environ.get("BURN_BURST_MS", "200"))     # GPU time per enqueued burst
POLL_S = float(os.environ.get("BURN_POLL_S", "0.05"))        # host sleep between event polls

stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
signal.signal(signal.SIGINT, lambda *_: stop.append(1))

op = LOADS[load]()
op(); op(); torch.cuda.synchronize()
t0 = time.time()
for _ in range(3):
    op()
torch.cuda.synchronize()
op_ms = (time.time() - t0) / 3 * 1000
k = max(1, round(BURST_MS / op_ms))                           # ops per burst


def burst():
    for _ in range(k):
        op()


print(f"gpuburn: {torch.cuda.get_device_name()} load={load} op_ms={op_ms:.2f} ops/burst={k}", flush=True)
ev = [torch.cuda.Event(), torch.cuda.Event()]
burst(); ev[0].record()
i = 0
while not stop:
    burst(); ev[(i + 1) % 2].record()                         # next burst queued behind the current one
    while not ev[i % 2].query():
        time.sleep(POLL_S)
    i += 1
torch.cuda.synchronize()
print(f"gpuburn: stopped after {i} bursts", flush=True)
