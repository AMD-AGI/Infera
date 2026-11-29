"""Per-GPU dense GEMM throughput (bf16 and fp8 e4m3, 8192^3) to compare GPUs / nodes. usage: python3 gemm_bench.py"""
import time
import torch

def bench(fn, it=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it

for d in range(torch.cuda.device_count()):
    torch.cuda.set_device(d)
    n = 8192
    a = torch.randn(n, n, dtype=torch.bfloat16, device="cuda"); b = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    t = bench(lambda: a @ b)
    a8 = a.to(torch.float8_e4m3fn); b8 = b.to(torch.float8_e4m3fn).t()
    one = torch.ones((), device="cuda")
    t8 = bench(lambda: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
    print(f"gpu {d}: bf16 {2 * n**3 / t / 1e12:.0f} TFLOP/s, fp8 {2 * n**3 / t8 / 1e12:.0f} TFLOP/s", flush=True)
