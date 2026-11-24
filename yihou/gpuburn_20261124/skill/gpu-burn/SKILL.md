---
name: gpu-burn
description: Use when an AMD Instinct GPU (MI300X, MI325X, MI355X) must be driven to ~100% busy / full power on a given machine and GPU index, or such a load stopped — GPU stress or burn-in, thermal or power soak, keeping clocks hot before a benchmark, testing a utilisation monitor — while the host CPU, RAM and PCIe stay nearly untouched. Covers the local host, ssh hosts and held crusoe (spur) jobs. 中文触发词：打满GPU、占满GPU利用率、GPU 压力测试、烤机、停止占满。
---

# gpu-burn — fill chosen AMD GPUs, nearly free for the host

One docker container per GPU (`yihou-gpuburn-g<idx>`) runs ~100 lines of torch: long kernels on
device-resident tensors, two bursts queued, host waits by `event.query()` + sleep. Each start picks
one of five loads at random, independently per GPU (`BURN_LOAD=<name>` forces one):

| load | what it stresses | kernel ms MI300X / MI355X | host CPU (60 s avg) MI300X / MI355X | VRAM | power MI300X / MI355X |
|---|---|---|---|---|---|
| `gemm_bf16` | bf16 GEMM 20480³, matrix cores | 27 / 12 | 1.1-1.5% / 2.2-2.8% | 3.5 GB | 750 / 1370-1395 W |
| `gemm_fp64` | fp64 GEMM 8192³, FP64 pipeline | 15.6 / 15.5 | 2.1-2.7% / 1.8% | 2.6 GB | 750 / 1300 W |
| `hbm_stream` | per-row sums over a 1 GiB complex128 array read 31x (~4 / ~6.3 TB/s HBM read) | 8.3 / 5.2 | 3.3-3.5% / 5.1% | 1.9 GB | 750 / 1200 W |
| `attention` | `scaled_dot_product_attention` bf16 B16 H32 S8192 D128 | 35-55 / 14-25 | 0.2-1.0% / 0.8% | 5.1 GB | 750 / 1290 W |
| `gather_scatter` | random gather + atomic scatter-add, 2^29 int32 indices | 37 / 36 | 1.6-2.0% / 1.2-2.2% | 8.4 GB | 690 / 760 W |

Final code, 2026-11-24: MI300X a16-19 (slim + lmsysorg/sglang-rocm mi30x): 23/24 samples all 5 GPUs 100%, one
sample 94-99%. MI355X crusoe v3-182 (rocm/sgl-dev rocm7.2.4 mi35x + slim): 8 GPUs 100% in 12/12 samples.
Host RSS 1.1-1.5 GB per GPU. CPU % is of one core (hosts have 160-256 cores).

Phase-1 numbers below are for `gemm_bf16`. Measured 2026-11-24 (MI300X a16-19): busy 100% in every sample, 750 W (TDP), host CPU ~1% per GPU,
host RSS ~1.2 GB per GPU (container capped `--cpus 1 --memory 4g`), VRAM 2.6 GB per GPU
(1.6 GB matrices + ~1 GB runtime/BLAS workspace), no host<->device copies after start.
MI355X (crusoe v3-159, 8 GPUs, phase 1, N=16384): busy 100% in 12/12 samples, 1399-1401 W (TDP), container
mem 1.23-1.31 GiB, net 0 B. (Its "0.2-0.5% CPU" came from instantaneous `docker stats` samples and is NOT
reliable: a 60 s cgroup average for the same N=16384 kernels was 5%, hence N=20480 now.)

## Commands

The scripts are self-contained and run from any path (installed copy: `~/.claude/skills/gpu-burn/scripts`).

```bash
G=~/.claude/skills/gpu-burn/scripts
bash $G/gpuburn.sh <target> start  <gpus|all> [image]   # gpus = rocm-smi indices, e.g. 0,3,7
bash $G/gpuburn.sh <target> stop   <gpus|all>
bash $G/gpuburn.sh <target> status                      # containers + per-GPU busy% and power
bash $G/gpuburn.sh <target> build                       # slim image yihou-gpuburn:rocm7.14 on the target
```

| target | meaning |
|---|---|
| `local` | this host |
| `ssh:<host>` | any host with ssh + docker (BatchMode, no password prompts) |
| `crusoe:<jobid>` | a crusoe job you hold (from the machine-pool skill); runs via `spur exec` on a login node |

- `start` with no image auto-picks the newest local image whose `python3` imports torch
  (`yihou-gpuburn:*`, `rocm/atom*`, `lmsysorg/sglang*`, `rocm/vllm*`, `vllm/vllm-openai-rocm*`,
  `rocm/pytorch*`, `rocm/primus*`), so nothing is downloaded. It waits for each container's
  `gpuburn: <GPU name> load=<name> op_ms=... ops/burst=...` line and prints it — no line means it did not start.
- GPU indices are **rocm-smi indices**. Each container gets `/dev/kfd` + all of `/dev/dri` and is
  pinned only by `HIP_VISIBLE_DEVICES=<idx>` inside a fresh container env (host-side `*_VISIBLE_DEVICES`
  do not apply). Mapping checked on a16-19: burning idx 4,5,6,7 lit exactly rocm-smi GPU 4,5,6,7.
- Re-`start` of a burning GPU is a no-op. `stop 2` stops only `yihou-gpuburn-g2`; `stop all` stops
  every container labelled `yihou-gpuburn=1` on that host. `docker stop` sends SIGTERM, the loop exits
  in < 1 s, `--rm` removes the container a moment later.
- Tuning env goes in front of the command and is forwarded to every target type:
  `BURN_LOAD=hbm_stream bash $G/gpuburn.sh crusoe:309040 start all`. `BURN_N` matrix size (default 20480,
  matrices 6·N² bytes, `gemm_bf16` only), `BURN_LOAD` (one of the five names), `BURN_BURST_MS` (GPU time per queued burst, default 200; `ops/burst` in the start
  line = ops per burst, calibrated from the measured `op_ms`), `BURN_POLL_S` (default 0.05), `GPUBURN_IMAGE`.

Sample output (MI300X):
```
$ bash $G/gpuburn.sh local start 2,3
host=smc300x-ccs-aus-a16-19 image=yihou-gpuburn:rocm7.14
g2: started
g3: started
g2: gpuburn: AMD Instinct MI300X load=gather_scatter op_ms=36.76 ops/burst=5
g3: gpuburn: AMD Instinct MI300X load=gemm_bf16 op_ms=13.02 ops/burst=15
$ bash $G/gpuburn.sh local status          # burn containers only, then one line per GPU, then KFD PIDs
yihou-gpuburn-g3  Up 30 seconds  yihou-gpuburn:rocm7.14
yihou-gpuburn-g3 cpu=0.28% mem=787.3MiB / 4GiB
GPU[3] busy=100% power=751.0W vram=1%
$ bash $G/gpuburn.sh local stop all
yihou-gpuburn-g3: stopped
```

**Verify "burning"** = `busy=100%` AND power near TDP (MI300X 750 W). Busy % is a CP duty cycle
(any kernel shows 100%), so power is the check that the load is real.
**Before starting on a shared host**, run `status`: a GPU with `vram` > ~1% or a foreign PID in the
KFD table belongs to someone, even at `busy=0%`.

## Lightest image

`build` makes `yihou-gpuburn:rocm7.14`: `python:3.12-slim` + `torch==2.14.1+rocm7.14 --no-deps` +
`rocm[libraries,device-gfx942,device-gfx950]==7.14.*` + libatomic1/libnuma1/libelf1/libdrm2.
Size: site-packages ~7.7 GB on disk; `docker image inspect` Size 4.3 GB on a16-19 (same metric: vllm
11.5, rocm/atom 14.6, sglang 23.9 GB), `docker images` shows 12.8 GB on crusoe (containerd store).
Needs internet on the target; build 5 min on a16-19, 3 min on crusoe. Verified on gfx942 and gfx950.
Usually unnecessary: `start` without an image reuses a torch image already on the node (0 bytes pulled).
The monolithic `torch+rocm7.2` wheel alone is 6.2 GB compressed — not lighter. The burner itself is
shipped inline (base64 env), so any torch image works and no bind mount is needed.

## Must-keep details (each one measured; do not "simplify" them away)

| detail in `scripts/gpuburn.py` | without it |
|---|---|
| `ROCPROFILER_REGISTER_ENABLED=0` before `import torch` | a ROCr thread spins ~100% CPU even in an idle torch process (ROCm 7.2.3, 7.14; upstream fix only in ROCm 10.1+) |
| eager matmuls, **no HIP graph** | graph replay: ~108% CPU at any N (ROCm 7.2.4) |
| N=16384 (~14 ms per matmul) | N=8192 eager: 19% CPU (kernel launch/completion rate) |
| `event.query()` + `sleep` | `Event(blocking=True).synchronize()` / `synchronize()` spin a core |
| `TORCH_BLAS_PREFER_HIPBLASLT=0` (rocBLAS) | +345 MB host RSS |
| every kernel long (>= ~5-12 ms; measure CPU as a 60 s average, never one `docker stats` sample) | host CPU ∝ kernels/s: the ROCr thread does a KFD ioctl per kernel completion (~0.33 ms CPU each on a16-19); 3 ms kernels cost 7-21% |
| `hbm_stream` reduction numel < 2^31 | fp32 read 32x (2^35 elements): 64% CPU; c128 x127: 13.9% vs 6.3% |
| `hbm_stream` per-row sum (`dim=-1`) | global `.sum()` adds a kernel per op (9.9% vs 6.3% CPU, MI355X) |
| `hbm_stream` not via `sum(dim=0)` or stride-0 `bmm` | those re-read cached data (6.2 / 13 TB/s "bandwidth" > HBM peak): not an HBM load |
| do not trust a load as HBM-bound unless bytes/time < HBM peak (MI300X 5.3, MI355X 8 TB/s) | |

## Common mistakes

- Bind-mounting the script from `/home/yihou` (autofs NFS): dockerd (root) cannot read it — the
  inline base64 path avoids this; keep it.
- Treating `docker stop` + `--rm` as synchronous: the name stays taken for a moment; wait for
  `docker inspect` to fail before reusing the name.
- crusoe: start only after the machine-pool `granted` message; `spur exec` is non-root, so check
  `docker ps` works on that node (`burn_host.sh` exits with "docker not usable" otherwise).
- Assigning loads per GPU in a loop: zsh arrays are 1-indexed, so `L=(a b c); ${L[$i]}` with i=0 is
  empty and that GPU silently gets a random load. Run such loops under `bash -c '...'`.
- Shared hosts: burn only GPUs you hold (check `status` first, see above).

## Files

`scripts/gpuburn.sh` (dispatcher), `scripts/burn_host.sh` (runs on the target), `scripts/gpuburn.py`
(the burner), `scripts/Dockerfile` (same as `build`). Evidence: infera.dsv41
`yihou/gpuburn_20261124/` (results/, notes/findings.md, research/survey.md).
