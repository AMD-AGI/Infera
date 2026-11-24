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
