import os, time
os.environ["ROCPROFILER_REGISTER_ENABLED"] = "0"; os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "0"
import torch
d = "cuda"
def t(name, f, nbytes, n=5):
    f(); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); ms = (time.time() - t0) / n * 1000
    print(f"{name:46s} {ms:8.2f} ms  {nbytes/ms/1e9:6.2f} TB/s-equiv  vram={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
M, K = 16384, 32768                                # A = 1 GiB bf16
A = torch.randn(M, K, device=d, dtype=torch.bfloat16)
for N in (8, 32):
    for R in (16, 64):
        B = torch.randn(K, N, device=d, dtype=torch.bfloat16)
        Ae, Be = A.expand(R, M, K), B.expand(R, K, N)
        out = torch.empty(R, M, N, device=d, dtype=torch.bfloat16)
        print("strides", Ae.stride(), flush=True) if N == 8 and R == 16 else None
        t(f"bmm stride0 A 1GiB N={N} R={R}", lambda: torch.bmm(Ae, Be, out=out), R * A.numel() * 2)
z = torch.randn(1 << 26, device=d, dtype=torch.complex128).view(8192, 8192)
o = torch.empty(31, 8192, device=d, dtype=torch.complex128)
t("rows-sum c128 x31 (current)", lambda: torch.sum(z.expand(31, -1, -1), dim=-1, out=o), 31 * 2**30)
