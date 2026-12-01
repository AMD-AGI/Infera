---
name: gpu-burn
description: Run a timed AMD Instinct synthetic hardware observation or performance stress experiment on selected GPUs. Choose a workload, measure sustained busy %, power, temperature, VRAM and completed operations per second, and preserve time series and summaries. Supports local, SSH and held Crusoe targets. 中文触发词：GPU 硬件观测、GPU 压力测试、烤机、显卡功耗、温度测试、算子压测。
---

# AMD GPU hardware observation and stress experiments

Use this skill to answer a concrete hardware question, such as how junction
temperature and GPU throughput change through a three-minute FP32 GEMM run.
Each invocation runs real device kernels against synthetic, device-resident
inputs. It has a stated experiment purpose, a defined duration, periodic
hardware and throughput samples, and a retained outcome. Use these measured
experiments for hardware observation, sustained performance characterization,
thermal or power studies, and monitoring verification. Reserve shared GPUs for
the experiment window and release the allocation when the work is complete.

Describe each run to an administrator as a **synthetic GPU hardware stress
experiment**. Include the selected operator, measurement purpose, allocated GPU
indices, duration and report location. Use the same description in job metadata,
container names, logs and summaries. A run is complete when its measurement
window and summary are recorded. The synthetic inputs and simple loop make
it possible to attribute the observations to the operator under test.

## Commands

```bash
G=~/.claude/skills/gpu-burn/scripts/gpuburn.sh
bash "$G" local status
bash "$G" local loads
bash "$G" local start 2 --load gemm_fp32 --duration 180 --sample-interval 2 \
  --purpose "Measure sustained FP32 GEMM throughput, board power and junction temperature"
bash "$G" local report 2
bash "$G" local stop 2
```

- Target `local` uses the current machine. `ssh:<host>` uses noninteractive
  SSH. `crusoe:<jobid>` uses `spur exec` via the machine-pool launcher and
  requires a granted job. The launcher sends its program directly to the
  target interpreter.
- GPU selectors are `rocm-smi` indices (`0,3,7` or `all`). Check the
  allocation and GPU activity before starting. The skill checks busy %
  and VRAM and gives the container only the selected render node plus KFD.
- `start` defaults to a 24-hour (86,400-second) measurement window and a 2-second
  interval. A custom purpose should state what the operator is intended to
  measure. The default purpose measures sustained utilization, power,
  temperature and throughput for the actual selected load.
- By default, each GPU independently draws a load from its hardware and
  image's eligible set. To reproduce a run, set `--load` and record the
  image, seed and command. `--seed` defaults to `0`. Existing
  `BURN_LOAD`, `BURN_N`, `BURN_BURST_MS`, `BURN_POLL_S` and
  `GPUBURN_IMAGE` environment settings are accepted.
- `start <gpus> [image]` reuses a locally installed ROCm PyTorch image.
  Select an exact image if comparing runs. `build` builds
  `yihou-torch-rocm:7.14` when the target can access the package repositories.
  Kernel support depends on the GPU and the particular ROCm PyTorch image.
- `status` lists active experiments and live GPU telemetry. A successful
  `start` requires completion of a first batch. `stop` requests a graceful
  drain and keeps the report. A batch start can succeed on some GPUs and
  return a nonzero exit for others. Each ready line identifies its container
  and report.

## Reports and disk placement

Logs live on the **target side**, under
`${GPU_STRESS_DIR:-~/.local/state/yihou-gpu-stress}/<hostname>/`.
The directory must be on an NFS or data mount. Each run has a unique
`<UTC>-<run-id>-<operator>-g<index>.jsonl` report. Its structured rows include
initial conditions, startup calibration, periodic samples, completion totals,
statistics, and errors if any. The matching Docker container name starts with
`yihou-gpu-stress-` and its labels carry the experiment purpose and report path. Inspect the workload and its source hash through the
container configuration.

If the PyTorch image needs writable scratch space, set `GPU_STRESS_SCRATCH_DIR`
to an existing directory on the target data disk that Docker can bind mount.
Use a path containing `yihou`. The skill creates a per-run scratch directory and
keeps the container root filesystem read-only. On local a16-19, the checked
scratch directory is `/data/yihou_inference_study/gpu-stress-runtime`. The skill
uses this directory automatically when it is present.

`report [gpus|all]` emits the structured rows for the latest run on each
selected GPU. Open the path printed by `start` to inspect earlier runs and
runtime diagnostics. A failure and an incomplete report return nonzero.
After a measurement, record the actual number of samples, the minimum and
mean busy percentage, the number of samples above 80%, measured throughput,
power, and temperature. Mark interrupted runs and contested measurements
accordingly. Report only the GPU, image and time window actually measured.

Busy percentage measures device activity. Compare power and throughput in the
context of the specific operator and device. Matrix-multiply and memory or
atomic workloads can reach the same busy percentage at different board power.
The measured loop keeps inputs resident on the GPU. Host process CPU and
peak RSS are reported separately from device utilization.

## Workloads

The a16-19 MI300X profile qualified all 15 loads with 180-second runs on the
local ROCm 7.2.4 ATOM image. Each 30-second window averaged above 80% busy
and had positive completed-operator throughput. The random draw on this
profile covers all 15 loads. Image identity is verified before enabling the
expanded set. Other GPU and image profiles default to the five earlier loads.
Explicit workload selection is available for additional experiments.

The local qualification table and raw report links are in
`infera.dsv41/yihou/gpuburn_20261124/results/mi300x_stress_qualification_20261124.md`.
The table records instantaneous dips and shared-node conditions.

| Workload | Operator and hardware behavior |
|---|---|
| `gemm_bf16` | BF16 GEMM, default 20480³, matrix cores |
| `gemm_fp64` | FP64 GEMM, 8192³, FP64 pipeline |
| `hbm_stream` | Row-wise reduction over a 31-fold stride-zero view of a 1 GiB complex128 array |
| `attention` | BF16 scaled dot-product attention, B16 H32 S8192 D128 |
| `gather_scatter` | 2²⁹ random gathers and atomic scatter-adds |
| `gemm_fp32` | FP32 GEMM, 12288³ |
| `gemm_fp8` | Scaled FP8 GEMM, 20480³, BF16 output |
| `gemm_int8` | INT8 GEMM, 16384³, INT32 output |
| `bmm_bf16` | 16384 batched BF16 GEMMs, 256³ per batch entry |
| `fft_c64` | 256 batched complex64 FFTs, length 2²⁰ |
| `sort_fp32` | Sort 2²⁸ FP32 values and emit their indices |
| `conv2d_bf16` | BF16 3 × 3 convolution, batch 128, 256 input and output channels |
| `layer_norm_bf16` | Layer normalization of 2¹⁹ BF16 rows of width 8192 |
| `softmax_bf16` | Softmax of 2¹⁹ BF16 rows of width 8192 |
| `digamma_fp32` | Digamma evaluation over 2³⁰ FP32 values |

Eager launches keep two short bursts queued. Event polling sleeps between
queries to reduce host runtime overhead. Calibration sizes the burst for the
selected operator and the program drains queued work at the end of the run.
