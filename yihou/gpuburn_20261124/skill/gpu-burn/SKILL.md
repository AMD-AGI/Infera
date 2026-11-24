---
name: gpu-burn
description: Use when an AMD Instinct GPU (MI300X, MI325X, MI355X) must be driven to ~100% busy / full power on a given machine and GPU index, or such a load stopped — GPU stress or burn-in, thermal or power soak, keeping clocks hot before a benchmark, testing a utilisation monitor — while the host CPU, RAM and PCIe stay nearly untouched. Covers the local host, ssh hosts and held crusoe (spur) jobs. 中文触发词：打满GPU、占满GPU利用率、GPU 压力测试、烤机、停止占满。
---

# gpu-burn — fill chosen AMD GPUs, nearly free for the host

One docker container per GPU (`yihou-gpuburn-g<idx>`) runs ~40 lines of torch: large bf16
matmuls on device-resident tensors, two bursts queued, host waits by `event.query()` + sleep.

Measured 2026-11-24 (MI300X a16-19): busy 100% in every sample, 750 W (TDP), host CPU ~1% per GPU,
host RSS ~1.2 GB per GPU (container capped `--cpus 1 --memory 4g`), VRAM 2.6 GB per GPU
(1.6 GB matrices + ~1 GB runtime/BLAS workspace), no host<->device copies after start.
MI355X (crusoe v3-159, all 8 GPUs, 2026-11-24): busy 100% in 12/12 samples on every GPU, 1399-1401 W
(TDP), container CPU 0.2-0.5%, container mem 1.23-1.31 GiB, net 0 B, VRAM 2.5 GB/GPU, node load avg
0.5-1.2 on 160 cores; start of 8 GPUs took ~10 s; `mm/burst` ~32 (MI300X 15).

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
  `gpuburn: <GPU name> N=... mm/burst=...` line and prints it — no line means it did not start.
- GPU indices are **rocm-smi indices**. Each container gets `/dev/kfd` + all of `/dev/dri` and is
  pinned only by `HIP_VISIBLE_DEVICES=<idx>` inside a fresh container env (host-side `*_VISIBLE_DEVICES`
  do not apply). Mapping checked on a16-19: burning idx 4,5,6,7 lit exactly rocm-smi GPU 4,5,6,7.
- Re-`start` of a burning GPU is a no-op. `stop 2` stops only `yihou-gpuburn-g2`; `stop all` stops
  every container labelled `yihou-gpuburn=1` on that host. `docker stop` sends SIGTERM, the loop exits
  in < 1 s, `--rm` removes the container a moment later.
- Tuning env goes in front of the command and is forwarded to every target type:
  `BURN_N=8192 bash $G/gpuburn.sh crusoe:309040 start all`. `BURN_N` matrix size (default 16384,
  matrices 6·N² bytes), `BURN_BURST_MS` (GPU time per queued burst, default 200; `mm/burst` in the start
  line = matmuls per burst, calibrated from it), `BURN_POLL_S` (default 0.05), `GPUBURN_IMAGE`.

Sample output (MI300X):
```
$ bash $G/gpuburn.sh local start 2,3
host=smc300x-ccs-aus-a16-19 image=yihou-gpuburn:rocm7.14
g2: started
g3: started
g2: gpuburn: AMD Instinct MI300X N=16384 mm/burst=15
g3: gpuburn: AMD Instinct MI300X N=16384 mm/burst=15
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

## Common mistakes

- Bind-mounting the script from `/home/yihou` (autofs NFS): dockerd (root) cannot read it — the
  inline base64 path avoids this; keep it.
- Treating `docker stop` + `--rm` as synchronous: the name stays taken for a moment; wait for
  `docker inspect` to fail before reusing the name.
- crusoe: start only after the machine-pool `granted` message; `spur exec` is non-root, so check
  `docker ps` works on that node (`burn_host.sh` exits with "docker not usable" otherwise).
- Shared hosts: burn only GPUs you hold (check `status` first, see above).

## Files

`scripts/gpuburn.sh` (dispatcher), `scripts/burn_host.sh` (runs on the target), `scripts/gpuburn.py`
(the burner), `scripts/Dockerfile` (same as `build`). Evidence: infera.dsv41
`yihou/gpuburn_20261124/` (results/, notes/findings.md, research/survey.md).
