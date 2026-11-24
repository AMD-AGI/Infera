# GPU burn on MI300X / MI355X with minimal host CPU/RAM/PCIe — research survey (2026-11-24)

Evidence tags: **[1st]** = read in source code / official index / measured via HTTP metadata;
**[2nd]** = web page, README claim, or search-summary not re-verified. Nothing was run on GPUs.
Source snapshots used for the HIP/ROCr reads are in `research/src_dl/` (fetched via `gh api`).

## 0. Bottom line

0. Idle ~100% ROCr thread (sec. 3a): matches ROCr `AsyncEventsLoop` spin bugs present in rocm-7.2.3 (our vllm image).
   Try `ROCPROFILER_REGISTER_ENABLED=0` first; version fix = ROCr therock-10.1/10.2 (torch-2.15.0+rocm10.2.0, AMD whl-next),
   full fix only on develop >= 2026-11-12. No HSA_* env var fixes it in released ROCr.

1. Do not wait with `torch.cuda.Event(blocking=True).synchronize()` and expect a sleeping thread. On
   ROCm >= 7.1 runtimes it is still an active (spinning) wait, for two independent reasons (sec. 3).
   `event.query()` + `sleep` (the leader's design) is exactly what upstream gpu-burn does
   (`cuEventQuery`/`hipEventQuery` + `usleep(1000)`), and is the robust choice. **[1st]**
2. Keep >= 2 graph replays queued ahead of the poll so the command processor never drains while the
   host sleeps; "GPU use %" is a CP-busy duty cycle, so any idle gap shows up directly (sec. 4).
3. Smallest torch install: TheRock-based wheel `torch==2.14.1+rocm7.14` (1.39 GB) with `--no-deps`, plus
   `rocm[libraries,device-gfx942,device-gfx950]==7.14.1` (core 0.42 + libs 0.14 + gfx942 1.60 + gfx950
   0.68 GB) ~= 4.2 GB download, vs 6.22 GB for the monolithic `+rocm7.2` wheel. Skip triton (0.36 GB). (sec. 2)
4. No existing tool is clearly "near-zero CPU": hip-fryer (Rust, hipBLASLt) syncs with
   `hipStreamSynchronize` under default (spin) scheduling; RVS/AGFHC are heavyweight validation suites.

## 1. Existing burn / stress tools on ROCm

| Tool | Lang / backend | ROCm? | Size / install | CPU behaviour | Maintained |
|---|---|---|---|---|---|
| wilicc/gpu-burn | CUDA C++ | No (CUDA only) | small build | `cuEventQuery` + `usleep(1000)` poll, `gpu_burn-drv.cpp:366-367` **[1st]** | yes, 2.4k stars, pushed 2026-11 **[1st]** |
| KerwinTsaiii/amd-gpu-burn (kerwtsai-amd) | HIP port of gpu-burn, hipBLAS | yes | Dockerfile in repo | same `hipEventQuery` + `usleep(1000)` poll, events created with flags 0 (`gpu_burn-drv.cpp:354-366`) **[1st]** | last push 2024-09-07 **[1st]** |
| AUR `gpu-burn-rocm` | HIP port, needs hipblas + rocm-hip-sdk | yes | Arch only | n/a | **[2nd]** https://aur.archlinux.org/packages/gpu-burn-rocm |
| wiggels/hip-fryer (port of huggingface/gpu-fryer) | Rust + hipBLASLt, fp32/bf16/fp8, MI300X/325X/355X | yes, ROCm 7 | `ghcr.io/wiggels/hip-fryer:latest` amd64 = **3.21 GB compressed** (base `rocm/dev-ubuntu-24.04:7.0.2`, 1.22 GB compressed, + rocblas-dev, clang) **[1st]** | one OS thread per GPU, `PIPELINE_DEPTH` streams, `hipStreamSynchronize` on oldest in-flight GEMM (`src/main.rs` ~L878-890, L1909) -> spins under default scheduling (sec. 3) **[1st code, inference on spin]** | last push 2026-05-27, 4 stars **[1st]** https://github.com/wiggels/hip-fryer |
| ROCm Validation Suite (RVS): `gst` (GEMM stress, BF16/FP8 via rocBLAS/hipBLASLt), `iet` (power/TGP via GEMM), `pebb`/`pbqt` (PCIe bandwidth via TransferBench), new `pulse` | C++ | yes, per-GPU configs incl. MI300X, MI350X, MI355X | part of ROCm install (`rocm-validation-suite` pkg) | not checked | yes, v1.7.0 docs 2026-09 **[2nd]** https://github.com/ROCm/ROCmValidationSuite , https://rocm.docs.amd.com/projects/ROCmValidationSuite/en/latest/conceptual/rvs-modules.html , https://instinct.docs.amd.com/projects/system-acceptance/en/latest/common/system-validation.html |
| AMD AGFHC (GPU Field Health Check) | closed tarball (`agfhc-mi300x_1.22.0_ub2204.tar.bz2`), recipes `gfx_lvl4` (~1 h GFX: dgemm/sgemm/fp8/bf16, gfx_maxpower, rocHPL), `all_lvl1`, `xgmi_lvl1` | yes (MI300X) | installs to /opt/amd/agfhc; log dir must be non-NFS | not checked | yes **[2nd]** https://instinct.docs.amd.com/projects/gpu-operator/en/latest/test/agfhc.html , https://rocm.docs.amd.com/projects/cvs/en/latest/reference/configuration-files/health.html |
| TransferBench | C++ | yes | in ROCm / RVS | copy benchmark - stresses PCIe/XGMI, the opposite of what we want | **[2nd]** (RVS docs above) |
| hipBLASLt-bench loops | C++ | yes | needs full ROCm userspace | not checked (timed loops likely sync per iteration) | — |
| PyPI `gpu-stress` 1.0.0 | PyTorch CLI | requires torch>=2.7.1 (backend not checked) | tiny + torch | not checked | **[1st]** https://pypi.org/project/gpu-stress/ |
| PyPI `gpu-burn` 2.2.1 | PaddlePaddle-GPU | CUDA (paddlepaddle-gpu) | — | — | **[1st]** https://pypi.org/project/gpu-burn/ |
| UQ-RCC/rocm-stress-test, namanadep/mi300x-rocm-validation | small personal repos | yes | — | not checked | **[2nd]** |

## 2. Lightest ROCm torch in docker

Index: https://download.pytorch.org/whl/torch/ (Content-Length via HEAD, cp312 manylinux_2_28 x86_64) **[1st]**

| wheel | size | ROCm runtime |
|---|---|---|
| torch-2.12.1+rocm7.1 | 5.81 GB | bundled in wheel |
| torch-2.13.0+rocm7.2 / 2.14.1+rocm7.2 | 6.23 / 6.22 GB | bundled in wheel |
| torch-2.14.1+rocm7.14 | 1.39 GB | **not bundled**: `Requires-Dist: rocm[device-all,libraries]==7.14.*`, `triton-rocm~=3.8.0` (from `.whl.metadata`) |
| torch-2.15.0+rocm10.0 | 1.74 GB | same split, `rocm[device-all,libraries]==10.0.*` |

- Monolithic rocm7.x wheels bundle the ROCm shared libraries via `repair_wheel.py` **[2nd]**
  https://github.com/pytorch/pytorch/issues/189756 . So `python:3.12-slim` (43 MB compressed **[1st]**)
  + wheel + `--device /dev/kfd --device /dev/dri` should need no host ROCm userspace, only the host
  amdgpu/KFD kernel driver **[2nd, not tested]**.
- Split packages at https://download.pytorch.org/whl/rocm7.14/ **[1st]**: `rocm-sdk-core` 0.415 GB,
  `rocm-sdk-libraries` 0.143 GB, `rocm-sdk-device-gfx942` 1.602 GB, `rocm-sdk-device-gfx950` 0.681 GB,
  `triton-rocm` 3.8.0 cp312 0.362 GB. The `rocm` meta sdist (`rocm-7.14.1/src/rocm.egg-info/requires.txt`)
  defines extras `device-gfx942`, `device-gfx950`, `device-all` (= ~25 targets), `libraries`, `devel` **[1st]**.
  Minimal recipe (not tested):
  ```
  pip install --no-deps --index-url https://download.pytorch.org/whl/rocm7.14 torch==2.14.1+rocm7.14
  pip install --index-url https://download.pytorch.org/whl/rocm7.14 "rocm[libraries,device-gfx942,device-gfx950]==7.14.1"
  pip install filelock typing-extensions sympy networkx jinja2 fsspec   # torch's plain deps
  ```
  ~4.2 GB for both archs, ~2.6 GB for gfx950 only. Whether torch imports/works without triton-rocm
  is untested. AMD's own index uses the same pattern: `torch[device-gfx942,device-gfx950]` from
  `https://nightly.repo.amd.com/rocm/whl-next/`, and vLLM docs pin `torch[device-${GPU_ARCH}]==2.12.0+rocm10.0.0`
  from `stable.repo.amd.com/rocm/whl-next/` **[2nd]** https://docs.vllm.ai/en/stable/getting_started/installation/gpu/ ,
  https://github.com/ROCm/TheRock/tree/main/external-builds/pytorch
- gfx950 kernels in torch itself: `PYTORCH_ROCM_ARCH` in `.ci/docker/manywheel/build.sh` lacks gfx950 at
  v2.9.0, includes gfx942+gfx950 from v2.10.0 onward (also v2.12.0, v2.14.1) **[1st]**. => use torch >= 2.10
  on ROCm >= 7.0 wheels for MI355X. gfx950 needs ROCm 7.0 **[2nd]** https://github.com/pytorch/FBGEMM/pull/6674 .
  hipBLASLt/rocBLAS gfx950 coverage inside the bundled libs was not inspected.

## 3a. PRIORITY: idle ROCr thread at ~100% CPU (leader observation on a16-19, 2026-11-24)

Observation (leader, first-hand): MI300X, host amdgpu dkms 6.14.14, container `vllm/vllm-openai-rocm:v0.29.0`;
`torch.zeros(1,device='cuda'); time.sleep()` -> one pthread in `libhsa-runtime64.so.1` at ~100%.
`HSA_ENABLE_INTERRUPT=1` no change; `AMD_DIRECT_DISPATCH=0` -> ~324%; `Event(blocking=True).synchronize()` adds a 2nd ~100% thread.

Image facts (read with `docker run --entrypoint bash`, no GPU) **[1st]**: ROCm 7.2.3 (`/opt/rocm/.info/version`),
`hsa-rocr 1.18.0.70203`, torch `2.12.0+git6bbd260` / HIP 7.2.53211, `rocprofiler-sdk 1.1.0`, `rocprofiler-register 0.6.0`;
`libtorch_cpu.so` exports `rocprofiler_configure` (so rocprofiler-register loads a tool into every torch process);
image env sets `HIP_FORCE_DEV_KERNARG=1 HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_IPC_MODE_LEGACY=1`.

Known upstream causes of exactly this symptom — ROCr `Runtime::AsyncEventsLoop` spinning at idle:

| # | Cause | How to tell | Fixed in | Source |
|---|---|---|---|---|
| A | **Polling fallback with no sleep.** If any signal registered via `hsa_amd_signal_async_handler` has no KFD event (`EopEvent()==nullptr`), the whole wait batch switches to `polling=true` and re-scans in userspace with no sleep. In rocm-7.2.3 `runtime.cpp:1779-1896` this branch has no nap **[1st]**. | hot thread makes ~no syscalls (`strace -f -c -p <tid>` empty) | nap 20us->200us added by #7898 (2026-08-18), removed again for interrupt-capable Linux by #13149 (10-15), replaced by a `PollSentinel` helper by #15086 (2026-11-12; idle torch thread 100% -> 3.2-3.7%) | https://github.com/ROCm/rocm-systems/pull/7898 , /pull/13149 , /pull/15086 |
| A1 | Why a signal lacks a KFD event in every torch process: rocprofiler-sdk (loaded because libtorch exports `rocprofiler_configure`) allocates a 4096-signal pool = `KFD_SIGNAL_EVENT_LIMIT`; later interrupt signals (its queue `ready_signal`, which carries a persistent async handler) get no event silently. Measured 996/1000 ticks idle -> 0 with pool 1024. | gdb: `ready_signal` `event_id=0`; `/proc/<pid>/maps` contains `librocprofiler-sdk.so` | open PR #13179 (pool 4096 -> 1024). Pool file `hsa/signal_pool.cpp` exists in therock-7.14.1 and develop but **not** at tag rocm-7.2.3 **[1st]**, so A1 as written may not be the trigger in our 7.2.3 image; 7.2.3 rocprofiler-sdk still registers an async handler on `ready_signal` (`profile_serializer.cpp:66-75`) **[1st]** | https://github.com/ROCm/rocm-systems/issues/13177 , https://github.com/ROCm/rocm-systems/pull/13179 |
| B | **Event-age re-prime.** `PrepareInterrupt` re-primes a slot's KFD `event_age` to 1 whenever the slot occupant changes; any event already signalled then reports satisfied immediately -> `hsaKmtWaitOnMultipleEvents` returns at once -> spin. The rocm-7.2.3 code has the buggy guard `if (init_age \|\| hsa_events[unique_evts] != hsa_event) event_age=1` (`runtime.cpp:1790-1792`) **[1st]**. | hot thread issues millions of `AMDKFD_IOC_WAIT_EVENTS` ioctls (trace in the commit: ~3.1M) | c06ea68a59 (2026-06-18) | https://github.com/ROCm/rocm-systems/commit/c06ea68a59 , umbrella issue https://github.com/ROCm/rocm-systems/issues/12674 |

`HSA_ENABLE_INTERRUPT` cannot help: per #12674 the signals loop is created with `AsyncEventsInfo(false)` so the flag does
not reach it **[2nd]**; and `=0` would force *every* signal into the no-sleep poll on 7.2.3 (sec. A). No `HSA_*` env var
removes A or B in released ROCr; `HSA_WAIT_ANY_DEBUG=1` switches the loop to the `WaitMultiple` path (`flag.h:263`) —
effect on CPU unknown, untested.

Fix presence by release (grep of `runtime.cpp` per tag + GitHub compare) **[1st]**:

| ROCr tag | B fix (`age_by_event_`) | A nap (`uSleep(poll_nap_us)`, applies to mixed batches) | A PollSentinel (#15086) |
|---|---|---|---|
| rocm-7.2.3 / 7.2.4 (our image), therock-7.14.1 | no | no | no |
| therock-10.0 (torch 2.15.0+rocm10.0 on download.pytorch.org) | yes | no | no |
| therock-10.1, **therock-10.2** | yes | yes (20->200 us, `g_use_interrupt_wait ? Mixed(200us) : 2ms`) | no |
| develop (>= 2026-11-12) | yes | yes | yes |

Wheels with 10.1/10.2: `torch-2.15.0+rocm10.2.0` and `rocm-sdk-core 10.2.0` on `https://stable.repo.amd.com/rocm/whl-next/`
(also 10.3.0a nightlies on `nightly.repo.amd.com/rocm/whl-next/`) **[1st index listing]**. Compatibility of 10.2 userspace
with host KFD 6.14.14 is untested.

Suggested measurements (ordered, each one variable; not run):
1. `strace -f -c -p <hot tid>` for 5 s -> ioctl storm = cause B; silence = cause A.
2. `grep rocprofiler /proc/<pid>/maps`; then rerun with `ROCPROFILER_REGISTER_ENABLED=0` (honoured at the top of
   `rocprofiler_register_library_api_table` in rocm-7.2.3, `rocprofiler_register.cpp:725` **[1st]**). If CPU drops, the
   trigger is the profiler's event-less async signal (A/A1) — cheapest fix, no version change.
3. Same 3-line repro on `torch==2.15.0+rocm10.2.0` (+ `rocm[libraries,device-gfx942]==10.2.*`) from stable.repo.amd.com
   in `python:3.12-slim`: expect B gone and A throttled to the 20-200 us nap (PR #13177 estimates ~1% CPU, not measured).
4. The extra thread from `Event(blocking=True).synchronize()` is the separate kernel-completion wait path (sec. 3:
   GPU_ONLY `BusyWaitSignal` spin), independent of AsyncEventsLoop; `event.query()`+sleep avoids it.

## 3. Low-CPU waiting in HIP / torch (source reads, rocm-systems develop + release tags)

- torch: `torch.cuda.Event(blocking=True)` creates flags
  `cudaEventBlockingSync | (enable_timing ? 0 : cudaEventDisableTiming)` (`torch/csrc/cuda/Event.cpp:44-47`),
  hipified to `hipEventBlockingSync` (`torch/utils/hipify/cuda_to_hip_mappings.py`). Default
  `enable_timing=False` => flags = 0x1|0x2 = 0x3. **[1st]**
- HIP >= rocm-7.1.0 (checked rocm-7.1.0, 7.2.0, 7.2.4, therock-7.12/7.14.1/10.0/10.2, develop):
  `hip_event.cpp` uses `policy = (flags_ == hipEventBlockingSync) ? Blocking : Auto` — **exact equality**,
  so torch's 0x3 gets `Auto` = active wait. In rocm-6.4.0 / 7.0.0 it was a bitmask
  (`!(hip_event_flags & kHipEventBlockingSync) && ActiveWait()`), so 0x3 still blocked there. **[1st]**
  Workaround for the flag: `torch.cuda.Event(blocking=True, enable_timing=True)` -> flags exactly 0x1.
- But even then: HIP sets `SetActiveWait(true)` on every device at init (`hip_context.cpp:52`). With active
  wait on, command signals are created as `HSA_AMD_SIGNAL_AMD_GPU_ONLY` (no interrupt)
  (`rocvirtual.cpp:825-831`, `SignalAttributes`: "Use interrupts when active wait is disabled"). A wait on such
  a signal goes to ROCr `BusyWaitSignal::WaitRelaxed`, which spins with mwaitx (`WaitForValueChange`)
  regardless of the BLOCKED hint unless `HSA_ENABLE_YIELDING_POLL=1` (`default_signal.cpp:95-138`) — and that
  env var exists only on develop, not in any release tag up to therock-10.2 / rocm-7.2.4. **[1st]**
  Interrupt signals (`InterruptSignal::WaitRelaxed`) spin 200 us then sleep in `hsaKmtWaitOnEvent`
  (`interrupt_signal.cpp:153-210`) **[1st]**.
- Real fix at the HIP level: `hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` (0x4) ->
  `SetActiveWait(false)` (`hip_device_runtime.cpp:873-891`) -> new signals get interrupts; HIP waits do
  100 us active then blocked (`rocvirtual.hpp:56-100`). Must be set **before streams/signals exist**, else
  mixed signal pools (ROCm/rocm-systems#15387, closed) **[1st]**
  https://github.com/ROCm/rocm-systems/issues/15387 . From torch this needs ctypes on torch's bundled
  `libamdhip64.so`, per device, before first CUDA use — untested. No env var selects the schedule mode
  (grep of `rocclr/utils/flags.hpp`; only `ROC_ACTIVE_WAIT_TIMEOUT`, default 0) **[1st]**.
  Official docs say BlockingSync is "a synonym for Yield" on ROCm, which contradicts the current code
  **[2nd]** https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/device_management.html
- `hipStreamSynchronize` / `hipDeviceSynchronize` (hip-fryer, RVS-style loops) use `gpu_.ActiveWait()` =>
  spin by default. `hipEventQuery` = one relaxed signal load, no wait (`IsHwEventReady(wait=false)`) **[1st]**.
- Caveat: `kTimeout4Secs` is actually ~4 ms (ROCm/rocm-systems#13513, cited in `poll_backoff.h`) — relevant
  only to re-arm cadence, not to whether it spins **[1st comment]**.

## 4. What "GPU use %" means

- rocm-smi `--showuse` reads sysfs `gpu_busy_percent`: "the SMU samples every ms or so to see if any GPU
  block (RLC, MEC, PFP, CP) is busy ... 5 high and 5 low samples = 50%". It is a busy duty cycle, not CU
  occupancy **[1st doc]** https://github.com/ROCm/rocm-systems/blob/develop/projects/rocm-smi-lib/python_smi_tools/README.md (L424-430).
- amd-smi `GFX_ACTIVITY`/`gfx_activity` = `average_gfx_activity` from the SMU gpu_metrics table; also an
  accumulated counter **[2nd]** https://rocm.docs.amd.com/projects/amdsmi/en/latest/reference/amdsmi-py-api.html ,
  https://rocm.blogs.amd.com/software-tools-optimization/amd-smi-overview/README.html . Whether it equals
  `gpu_busy_percent` on MI300/MI355 was not established.
- Consequence (derived from the definition, not measured): one stream of back-to-back GEMMs with no host gaps
  should read ~100%; even a tiny kernel keeps it at 100%, so "100% use" does not imply max power/TFLOPS.
  If the goal is power/thermal load too, check `amd-smi metric` power vs TBP, not just use %.

## 5. Per-kernel wakeups of the ROCr async thread (leader observation 2026-11-24; source reading only)

Observation (leader, first-hand): back-to-back kernels on one stream, main thread polls one event with
`query()`+`sleep(50 ms)`, `ROCPROFILER_REGISTER_ENABLED=0`; CPU ~0.3 ms per kernel on MI300X (7.14 slim, 7.2.x sglang)
and MI355X (7.2.4); strace at ~310 kernels/s: ~520 AMDKFD ioctls/s (~1.7 per kernel), all from the
`Runtime::AsyncEventsLoop` thread.

### 5.1 What CLR does per kernel dispatch (tags rocm-7.2.4 and therock-7.14.1) [1st]

- Direct dispatch is on by default on Linux: 7.2.4 `hipamd/src/hip_context.cpp:46-54` (`kDirectDispatch=true` on Linux,
  `AMD_DIRECT_DISPATCH` flag default false in `rocclr/utils/flags.hpp:182` is overridden); 7.14.1 `flags.hpp:172`
  `AMD_DIRECT_DISPATCH` default `IS_LINUX`.
- A kernel's AQL packet gets a completion signal only if the command has a timestamp (profiling) or the caller asks:
  `rocvirtual.cpp:1126-1128` (7.2.4) `attachSignal = timestamp_ != nullptr || attach_signal; packet->completion_signal =
  Barriers().ActiveSignal(...)`. Otherwise `ActiveSignal(..., attach_signal=false)` returns handle 0 (`rocvirtual.cpp:484-495`).
- Per-dispatch signals come from a recycled ring (`ROC_SIGNAL_POOL_SIZE`, default 64, `flags.hpp:224` 7.2.4 / `:214`
  7.14.1). With active wait on (HIP default, `hip_context.cpp` `SetActiveWait(true)`), they are created
  `HSA_AMD_SIGNAL_AMD_GPU_ONLY`, i.e. **no KFD event, no interrupt**: 7.2.4 `rocvirtual.cpp:437-454`
  (`interrupt |= !AMD_DIRECT_DISPATCH || !ActiveWait()`), 7.14.1 `rocvirtual.cpp:540`.
- An interrupt signal **plus** `hsa_amd_signal_async_handler` is attached only when
  `enqueHandler = (Callback() != nullptr || GetBatchHead() != nullptr) && !CpuWaitRequested()`:
  7.2.4 `rocvirtual.cpp:543-571, 597-621`; 7.14.1 `rocvirtual.cpp:641-712`. `GetBatchHead()` is set only for
  markers / `CL_COMMAND_TASK` / internal type-0 commands with `batch_flush_` (`rocclr/platform/command.cpp:392-405`, 7.2.4),
  plus one forced marker every `DEBUG_CLR_MAX_BATCH_SIZE` (default 1000) commands (`commandqueue.cpp:144-152`).
  Markers come from hipEventRecord, hipStreamWaitEvent, stream/device sync (`HostQueue::finish`, `commandqueue.cpp:172-210`),
  hipLaunchHostFunc (callback), etc.
- => By source, a plain `hipLaunchKernel` / `hipModuleLaunchKernel` on a default stream does **not** get an interrupt
  signal or an async handler in 7.2.4 / 7.14.1. One wakeup per kernel therefore implies either (a) a marker/callback per
  kernel issued by something above HIP (torch op internals, hipBLASLt, a library calling hipEventRecord/hipStreamWaitEvent per
  call), or (b) a ROCr-internal handler, or (c) spurious wakes (sec. 3a cause B). Which one it is was not established.

### 5.2 ROCr-internal per-dispatch handler candidate: scratch "use once" [1st code, applicability unknown]

- Every AQL queue registers `DynamicQueueEventsHandler` on `amd_queue_.queue_inactive_signal` (an InterruptSignal) and
  `ExceptionHandler` on `exception_signal_`: therock-7.14.1 `core/runtime/amd_aql_queue.cpp:315-330`.
- CP raises that signal when a dispatch needs more scratch than the queue has (`error_code & 0x401`, `HandleInsufficientScratch`)
  and, for "use once" large scratch, again after the dispatch to reclaim it (`error_code == 512`, "Large scratch reclaim")
  (`amd_aql_queue.cpp:1255-1290`). A kernel whose scratch need exceeds the single limit therefore costs **two** async-thread
  wakeups per dispatch (allocate + reclaim) — consistent in count with ~1.7 ioctls/kernel, but only if the kernels use
  large scratch, which is unverified.
- Env vars (ROCr `core/util/flag.h`, 7.2.4 / therock-7.14.1):
  `HSA_SCRATCH_SINGLE_LIMIT` (default 140 MiB, `flag.h:69,130` / `:72,151`), `HSA_SCRATCH_SINGLE_LIMIT_ASYNC`
  (default 0 -> agent threshold; 3 GB/XCC constant), `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM` (default on; `=0` off),
  `HSA_NO_SCRATCH_RECLAIM` (default off; vllm/sglang images set `=1`), `HSA_SCRATCH_MEM`, `HSA_ENABLE_SCRATCH_ALT`.
  Raising `HSA_SCRATCH_SINGLE_LIMIT` above the kernels' scratch need keeps scratch resident -> one interrupt only at first use.

### 5.3 Env vars / APIs relevant to per-kernel completion interrupts [1st, flags.hpp of each tag]

| knob | default | effect (per source) |
|---|---|---|
| `AMD_DIRECT_DISPATCH` | on (Linux) | `=0`: MT path, `CreateSignal` forces `interrupt=true` for every signal (`rocvirtual.cpp:442`, 7.2.4) — more interrupts, matches leader's 324% |
| `hipSetDeviceFlags(hipDeviceScheduleBlockingSync)` | off | `ActiveWait=false` -> every per-dispatch signal created with an interrupt (`rocvirtual.cpp:442` / 7.14.1 `:540`) — more interrupts, avoid |
| `ROC_SIGNAL_POOL_SIZE` | 64 | ring size only |
| `DEBUG_CLR_MAX_BATCH_SIZE` | 1000 | forced marker (+async handler) every N commands |
| `DEBUG_CLR_BATCH_CPU_SYNC_SIZE` | 16 | finish() marker CPU-wait threshold |
| `DEBUG_HIP_BLOCK_SYNC` | 50 | forces CPU wait in finish() when >N async handlers queued |
| `GPU_FORCE_QUEUE_PROFILING` | false | `=1` gives every command a timestamp -> signal on every dispatch (`commandqueue.cpp:46`) — avoid |
| `HSA_ENABLE_INTERRUPT` | 1 | `=0` removes KFD events entirely; async thread then polls (no sleep on 7.2.x/7.14.1, sec. 3a) — avoid |
| `hipStreamCreateWithFlags`, `hipExtLaunchKernel` flags | — | no code path found that changes the completion-signal choice |

No knob was found that suppresses a handler that CLR/ROCr *does* register (marker/callback/scratch); the lever is to
not create the trigger.

### 5.4 Measurements that would identify the trigger (not run)

1. `AMD_LOG_LEVEL=4 AMD_LOG_MASK=0x22` (LOG_CMD|LOG_SIG, `rocclr/utils/debug.hpp:50,54`): count `Set Handler: handle(...)`
   lines (logged at every CLR async-handler registration, `rocvirtual.cpp:619-623` 7.2.4) and marker commands per kernel.
   ~1 per kernel => (a) CLR markers; ~0 => ROCr-internal or spurious.
2. gdb on the ROCr thread, breakpoints with counts: `rocr::AMD::AqlQueue::DynamicQueueEventsHandler<false>` (scratch, 5.2),
   `rocr::AMD::AqlQueue::ExceptionHandler`, `roc::VirtualGPU::HsaAmdSignalHandler` (CLR marker/callback). None hit while ioctls
   continue => spurious wake / event-age re-prime (3a cause B; fixed by c06ea68a59, in therock-10.0+).
3. If (5.2) hits: rerun with `HSA_SCRATCH_SINGLE_LIMIT` raised (e.g. 4 GiB) — one variable.
4. If (a): `ltrace -e hipEventRecord+hipStreamWaitEvent+hipLaunchHostFunc` or `AMD_LOG_MASK=0x1` (API) on the main thread to
   find the per-kernel API call.
