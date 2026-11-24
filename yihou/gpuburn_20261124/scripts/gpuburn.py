#!/usr/bin/env python3
"""gpuburn: keep one AMD GPU ~100% busy with near-zero host CPU / RAM / PCIe.

Large bf16 matmuls on device-resident tensors (no host<->device copies after init). Each matmul
runs ~10+ ms, so the host launches only tens of kernels per second; two bursts are kept queued so
the GPU never drains, and the host waits by polling an event with sleep (no spin).
Do NOT switch to HIP graphs: on ROCm 7.2 graph replay makes a ROCr thread spin at ~100% CPU
(measured on MI300X, results/cpu_matrix.txt). Select the GPU with HIP_VISIBLE_DEVICES;
stop with SIGTERM/SIGINT (docker stop).
"""
import os, signal, time
os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")  # else a ROCr thread spins ~100% CPU (ROCm 7.14, 7.2.3)
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")  # rocBLAS: ~345 MB less host RSS than hipBLASLt
import torch

N = int(os.environ.get("BURN_N", "16384"))                   # square matrix size (3*N*N*2 B VRAM)
BURST_MS = float(os.environ.get("BURN_BURST_MS", "200"))     # GPU time per enqueued burst
POLL_S = float(os.environ.get("BURN_POLL_S", "0.05"))        # host sleep between event polls

stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
signal.signal(signal.SIGINT, lambda *_: stop.append(1))

a = torch.randn(N, N, device="cuda", dtype=torch.bfloat16)
b = torch.randn_like(a)
c = torch.empty_like(a)
torch.mm(a, b, out=c); torch.cuda.synchronize()
t0 = time.time()
for _ in range(5):
    torch.mm(a, b, out=c)
torch.cuda.synchronize()
k = max(1, round(BURST_MS / 1000 / ((time.time() - t0) / 5)))  # matmuls per burst

def burst():
    for _ in range(k):
        torch.mm(a, b, out=c)

print(f"gpuburn: {torch.cuda.get_device_name()} N={N} mm/burst={k}", flush=True)
ev = [torch.cuda.Event(), torch.cuda.Event()]
burst(); ev[0].record()
i = 0
while not stop:
    burst(); ev[(i + 1) % 2].record()                        # next burst queued behind the current one
    while not ev[i % 2].query():
        time.sleep(POLL_S)
    i += 1
torch.cuda.synchronize()
print(f"gpuburn: stopped after {i} bursts", flush=True)
