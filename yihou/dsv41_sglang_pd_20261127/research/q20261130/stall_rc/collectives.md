# Collectives code read + external search (stall RC, 2026-11-30)

Scope: why each RCCL kernel on P0/DP1 starts ~1.0 s after the previous stream-6 kernel (GPU idle), while DP0's same
kernels run ~1.05 s (waiting for the peer). Read-only. Tags: [FH] first-hand, [2H] second-hand, [inference].

## 1. Code path (sglang 6be0d75ae)

Gather: dp_attention.py:_dp_gather (~990) -> is_dp_gatherv_active (893) -> sizes = get_dp_global_num_tokens() (CPU list,
1021) -> _dp_gather_via_all_gatherv (928) -> tp_group.all_gatherv(local_real, sizes, output=global_tokens) (979)
-> parallel_state.py:all_gatherv (1465): require_pynccl_comm (623, attribute check only), change_state (pynccl.py:417,
flag flip only), output given so no allocation (1497-1501), group_start / pynccl.all_gather / group_end (1520-1523)
-> pynccl.py:all_gather (199): ncclGroupStart + one ncclBroadcast per root on stream = get_current_device_stream_fast()
(146-148) + ncclGroupEnd. [FH]
- Only possible extra GPU op before the RCCL launch: local_real = new_zeros + copy_ when local rows < sizes[rank]
  (dp_attention.py:947-949), a same-stream caching-allocator allocation. [FH]

Combine: dp_attention.py:dp_reduce_scatter_tensor (1116) -> tp_group.reduce_scatterv(input, output=output, sizes)
(1133) -> parallel_state.py:reduce_scatterv (1281): output passed, no allocation -> pynccl.py:reduce_scatter (243):
ncclGroupStart + one ncclReduce per root on the current stream + ncclGroupEnd. [FH]
(dp_reduce_scatterv_async, 1240, uses a separate comm stream + wait_stream; the trace shows every RCCL kernel on stream
6, so that TBO path is not the one in the trace [FH trace].)

Result of the read: no host sync, no size exchange (sizes are CPU ints), no event wait, no stream switch and no
allocation on another stream in either collective. Nothing in SGLang's code is rank-asymmetric here. [FH]

## 2. Trace check of the launch neighbourhood (DP1 file, first-hand)

- 164 ncclDevKernel_Generic_1 kernels, all on stream 6; each launched by hipModuleLaunchKernel on the main thread (tid
  426) preceded by hipGetFuncBySymbol and two hipStreamGetCaptureInfo_v2. No hipStreamWaitEvent, hipLaunchHostFunc,
  hipEventSynchronize or hipMalloc next to any RCCL launch. Whole 2-step trace: 8 hipStreamWaitEvent, 7
  hipEventSynchronize, 1 hipMalloc (2 MiB, 33.8 ms), none adjacent to RCCL launches. [FH]
- GPU idle gaps > 50 ms on DP1: 168, of which 164 are immediately before an ncclDevKernel (others: 2 elementwise on
  stream 5, 1 DtoD on stream 5, 1 HtoD = the step-boundary H2D). Start-to-start of consecutive RCCL kernels ~1.023 s.
  RCCL kernel durations on DP1: min 0.022 ms, median 0.13 ms, max 3.1 ms. DP0: no gaps > 50 ms except the step-boundary
  ones; RCCL durations 0.99 / 1.05 / 1.08 s (min/median/max). [FH]
- So the delay is GPU-side, at dispatch of the RCCL kernel only (compute kernels on the same stream/queue are not
  delayed), on DP1 only. The host has already enqueued the kernel ~1 s earlier. [FH trace; "GPU-side at dispatch" is a
  reading of the timestamps]

## 3. External matches

- vllm-project/vllm#64791 (open, MI355X, RCCL 2.30.4): "per-dispatch scratch allocation costs ~130 us before large RCCL
  all-reduces" - GPU idle in front of RCCL kernels whose scratch need exceeds HSA_SCRATCH_SINGLE_LIMIT; ROCr allocates
  scratch per dispatch and releases it after; HSA_SCRATCH_SINGLE_LIMIT=2-4 GiB removes the gap (+4-5% e2e).
  https://github.com/vllm-project/vllm/issues/64791 [FH official issue; magnitude there is 130 us, not 1 s]
- ROCm/rccl#1216: RCCL kernel launch latency depends on stack (scratch) size, 10 us -> 244 us (pre-MI300).
  https://github.com/ROCm/rccl/issues/1216 [FH]
- ROCm/rocm-systems#8452: RCCL fp8/LL128 reduce kernels on gfx942/gfx950 use excessive scratch.
  https://github.com/ROCm/rocm-systems/issues/8452 [FH]
- ROCm/rocm-systems#1391 (merged docs): HSA_SCRATCH_SINGLE_LIMIT. https://github.com/ROCm/rocm-systems/pull/1391 [FH]
- ROCr source (rocm-systems main, copies in ./src/*.txt; NOT verified to equal the image's ROCm): a dispatch needing
  more scratch than bound traps to the runtime (AqlQueue::HandleInsufficientScratch, amd_aql_queue.cpp.txt:1036-1300);
  GpuAgent::AcquireQueueMainScratch (amd_gpu_agent.cpp.txt:3108+): "large" (single-use) allocations "have significant
  latency"; path = cache -> scratch_pool alloc + KFD MakeMemoryResident, trim cache x2, reserved, then if other large
  scratch is in use: AddScratchNotifier + retry (queue stays stopped until a notifier fires), else reduce occupancy. [FH
  code, newer than image]
- Nothing found for: sglang all_gatherv/HiCache prefill stall, Mooncake ROCm GPU stall, hipHostRegister slows GPU,
  1-second HSA busy-wait. [FH: empty search results]

## 4. Our config facts relevant to the scratch path

- s3_pd_lib*.sh:97-103 set HSA_NO_SCRATCH_RECLAIM=0 and no HSA_SCRATCH_SINGLE_LIMIT. [FH]
- In-process bench preset also HSA_NO_SCRATCH_RECLAIM=0 (inproc_bench_20261125/sglang_inproc/presets/dsv41.env:10)
  and does not stall -> that env alone does not produce the stall. [FH config; stall-free result from task context]
- hip_gem_alloc.c (dsv41_kf_20261120/pd/gem/hip_gem_alloc.c:1-20, 263-283): KV pools are amdgpu GEM BOs created via
  DRM_IOCTL_AMDGPU_GEM_CREATE, i.e. outside KFD's accounting. [FH]

## 5. Hypothesis (NOT established)

[inference] The DP1 RCCL kernel needs scratch that the queue does not hold, so every dispatch traps to ROCr's scratch
handler; under PD serving (GEM BOs outside KFD accounting, HiCache, higher VRAM use) the allocation/residency step or the
retry-until-notifier step takes ~1 s instead of ~130 us, and only DP1's GPU hits it. Nothing here shows the scratch
handler fires, nor why only DP1, nor why ~1 s.

Experiments that would decide it:
1. Env A/B on the stalling config: HSA_SCRATCH_SINGLE_LIMIT=2147483648 (+/- HSA_NO_SCRATCH_RECLAIM=1). Gap gone =>
   scratch path confirmed as the gate.
2. rocprofv3 --scratch-memory-trace (or HSA tools scratch events) on P0 during the stall: alloc start/end events on
   DP1's queue timed against the 1 s gaps.
3. llvm-readelf --notes on the image's librccl.so: .private_segment_fixed_size of ncclDevKernel_Generic_1 (is scratch
   non-zero?).
4. amd-smi VRAM used per GPU (GPU of DP0 vs DP1) during the stall + dmesg for amdgpu/KFD eviction messages.
