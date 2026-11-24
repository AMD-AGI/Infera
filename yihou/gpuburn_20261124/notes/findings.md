# gpuburn findings (first-hand unless marked)

## MI300X a16-19 (2026-11-24, results/cpu_matrix.txt)
| variant | image | GPU busy | host CPU | host RSS |
|---|---|---|---|---|
| HIP graph replay, N=8192 | vllm 0.29 (ROCm 7.2.3) | 100% | 108% | 1.6 GB |
| HIP graph replay, any N | atom (ROCm 7.2.4) | 100% | 108% | 1.4-1.7 GB |
| eager, N=8192 | atom | 100% | 19% | 1.2 GB |
| eager, N=16384 | atom | 100% | 2% | 1.5 GB |
| eager N=16384 + rocBLAS (TORCH_BLAS_PREFER_HIPBLASLT=0) | atom | 100% | 1% | 1.17 GB |
| idle torch process (zeros(1) + sleep) | vllm 0.29 / slim rocm7.14 | 0% | 100% | 1.1-1.3 GB |
| idle, ROCPROFILER_REGISTER_ENABLED=0 | vllm 0.29 / slim rocm7.14 | 0% | 0% | 1.1 GB |
| final gpuburn.py (eager N=16384, rocBLAS, ROCPROFILER_REGISTER_ENABLED=0) | slim rocm7.14 | 100% | 1% | 1.19 GB |
| final gpuburn.py | vllm 0.29 | 100% | 1% | 1.22 GB |
Power 750-751 W per burning GPU (MI300X TDP); VRAM 2.6 GB per GPU; amd-smi PCIe BANDWIDTH 18 Mb/s while burning.
Idle spin cause (survey.md sec 3a, upstream code read): rocprofiler-register tool loaded by libtorch -> ROCr async
events loop polls without sleep. Graph-mode spin under ROCPROFILER_REGISTER_ENABLED=0 not re-measured.

## Slim image
python:3.12-slim + torch 2.14.1+rocm7.14 (--no-deps) + rocm[libraries,device-gfx942,device-gfx950]==7.14.1 +
libatomic1 libnuma1 libelf1 libdrm2 -> docker Size 4.34 GB (site-packages ~7.7 GB on disk by du). Build 5 min.

## MI355X crusoe v3-159 (2026-11-24 11:44-11:53Z, job 309042, results/mi355x_crusoe.txt)
Auto-picked image rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261123; all 8 GPUs: busy 100 in 12/12 samples, 1399-1401 W,
container CPU 0.2-0.5% (docker stats; spur exec cannot see container PIDs), mem 1.23-1.31 GiB, net 0 B, VRAM 2.5 GB,
amd-smi PCIe BANDWIDTH 65-76 Mb/s, node load avg 0.48-1.24 / 160 cores. Slim image built on node (3 min), GPU0 on it:
busy 100, 1400 W, CPU 0.2%, 1.23 GiB. Node cleaned (containers stopped, image rmi'd, /tmp file removed), released.

## Phase 2: 5 loads, MI300X a16-19 (results/loads_mi300x.txt, probe_ops_mi300x.txt)
- Host CPU scales with kernel completions/s: strace of hbm_stream (3 ms kernels): ~520 KFD ioctls/s for ~310 ops/s;
  ~0.33 ms host CPU per kernel completion on a16-19 (gemm 75/s -> 2.5%, triad 330/s -> 7-21%).
- HIP graphs still spin ~110% with ROCPROFILER_REGISTER_ENABLED=0, for all 5 loads -> dropped.
- Final sizes (slim + sglang images): all 5 loads busy 100% 12/12 samples, 680-752 W; CPU gemm_bf16 2.4-2.5,
  gemm_fp64 2.1-2.7, hbm_stream 6.1-8.4, attention 0.2-0.9, gather_scatter 1.5-2.0 %; RSS 1.1-1.5 GB.
- Unexplained, not reproduced: one sample in the first sglang run with all 5 GPUs dipping at once (19-89%).
- Random pick: 10 draws over 2 starts -> 4 of 5 loads, independent per GPU.

## Phase 2 final (2026-11-24 12:29-12:54Z)
MI355X crusoe v3-182 (job 309095, results/loads_mi355x.txt): final code, g0-4 public rocm/sgl-dev rocm7.2.4 forced loads,
g5-7 slim random: 8 GPUs 100% 12/12; 60 s cgroup CPU gemm_bf16 2.2-2.8, fp64 1.8, hbm 5.1, attention 0.8, gather 1.2-2.2 %.
Changes found on MI355X: gemm_bf16 N=16384 was 6 ms/kernel -> 5% CPU -> N=20480 (12 ms, 2.4%); hbm global sum 9.9% ->
per-row sum 6.3% (5.1% final run); c128 x127 13.9%; stride-0 bmm 13 TB/s = cache, rejected.
Phase-1 MI355X "0.2-0.5% CPU" was from instantaneous docker stats samples: unreliable (60 s average for same kernels: 5%).
MI300X final (slim + sglang): 23/24 samples all 100%, one 94-99%; CPU gemm_bf16 1.1-1.5, fp64 2.1-2.7, hbm 3.3-3.5,
attention 0.2-1.0, gather 1.6-2.0 %. Node cleaned (image rmi, /tmp files), released ~12:51Z.
- Researcher survey §5 (source read): plain launches get no interrupt signal; per-kernel wake source unidentified.
  Tested hypothesis (b) HSA_SCRATCH_SINGLE_LIMIT=4294967296 on MI300X (bash, one variable, 60 s): hbm_stream 4.06 -> 3.63%,
  gemm_bf16 1.03 -> 1.03% -> no material effect; not adopted. Wake source left open (next step if needed:
  AMD_LOG_LEVEL=4 AMD_LOG_MASK=0x22 "Set Handler" count per kernel, or gdb hit counts on the two handlers).
- Watchdog2 items: GPU5 772 W = gather_scatter (expected ~760 W on MI355X); pool gpu_use=0% was the grant-time sample.
