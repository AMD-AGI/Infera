# SYNTHESIS: the ~1 s per-collective gate on P DP1 (2026-11-30)

Inputs: hicache_streams.md, collectives.md, trace.md, kb.md, kfd_queues_leader.md, and the ROCr sources in src/.
Tags: [FH] = code read, trace, or official source. [2H] = someone else's record. [inference] = my reasoning, not measured.

## 0. What is established (the four reports agree, no conflicts)
- [FH trace] The profiled engine is P1 (GPU ids 2 and 3). DP1 = GPU 3, TP rank 1.
- [FH trace] Every one of the 164 RCCL collectives per 2 steps is preceded on DP1 stream 6 by a 997-1082 ms GPU-idle gap. That is
  all 82 per step: the AG and RS of every layer plus the two odd gathers. No compute kernel is ever gated this way.
  DP0's RCCL kernel starts on time and spins about 1 s. Both ranks end the collective together, so DP1's late dispatch is the gate.
  The gap length does not depend on payload: a grid-1 gather still waits 1064 ms.
- [FH trace] Each RCCL kernel is enqueued 1-86 s before it starts. Nothing sits between the previous launch and the RCCL launch:
  no hipStreamWaitEvent, no hipEventRecord, no wait-value. 162 of 164 gaps contain no runtime call on any thread and no GPU event
  on any stream. During gaps #0 and #82, stream 5 still dispatched kernels on GPU 3. About 1.7k launches were also enqueued behind
  the held RCCL packet on stream 6, and none of them dispatched.
  So GPU 3 is able to dispatch, the stream-6 hardware queue is stopped, and only RCCL packets stop it.
- [FH trace] py-spy's `_build_late_layer_tail_metadata` (:2296) is a 4-byte synchronous H2D. It drains stream 6, so it is a victim
  of the delay, not its cause. The same is true of earlier BusyWaitSignal stacks in our records (kb.md).
- [FH code] Ruled out:
  - The SGLang collective host path: pynccl group Broadcast/Reduce on the current stream, with CPU-side sizes and no sync
    (collectives.md).
  - HiCache and radix stream dependencies: only 8 waits per 2 steps, all at step boundaries, and streams 5 and 7 overlap the
    171 s of gaps by 0.57 ms. The layer-wise LayerDoneCounter path needs a load-back, and there is none at #cached-token 0
    (hicache_streams.md).
  - The DSv4 alt-stream paths: these need capture mode or decode.
- [FH, leader census 13:53Z] The KFD queue census during a live stall shows one process with queues per GPU, and at most 7 of
  the 24 CP queues per GPU in use. So there is neither HW-queue oversubscription nor a second process on the stalled GPU.

## 1. Ranked hypotheses

### H1 (rank 1, inference with FH support): RCCL dispatches on DP1 trap into ROCr's dynamic-scratch handler every time
Mechanism: ncclDevKernel_Generic_1 needs more private-segment (scratch) memory than DP1's queue has bound. The CP stops the queue
and raises queue_inactive_signal. The ROCr async thread then runs HandleInsufficientScratch -> AcquireQueueMainScratch.
- [FH src/amd_aql_queue.cpp.txt:311,315-327,1035-1060] This handler takes the queue's retry path.
- [FH src/amd_gpu_agent.cpp.txt:3153-3166] With reclaim enabled (HSA_NO_SCRATCH_RECLAIM=0, our setting), a request is marked
  "large" in either of two cases:
  - it exceeds use_once_limit. The default is 128 MB when async reclaim is unsupported (amd_aql_queue.cpp.txt:1049-1052).
  - pool use + request > pool/8.
- A "large" allocation is not retained: it is freed after the dispatch. So every RCCL dispatch would re-trap. That matches
  "every collective, never compute".
- [FH :3189-3290] When MakeMemoryResident fails (VRAM pressure), the handler goes through three steps in order:
  - it trims the cache and retries;
  - it waits on a scratch notifier if other large scratch is outstanding;
  - it reduces occupancy step by step, making one KFD residency attempt per step.
  Under our P memory state, any of these can be slow [inference]: --mem-fraction-static 0.92 (go_np1d8.sh:32), and GEM BOs
  allocated through LD_PRELOAD outside KFD accounting (s3_pd_lib4.sh:125).
- The stopped-queue behaviour fits gaps #0 and #82, where doorbells were rung behind the held packet and nothing dispatched
  [inference].

Support:
- [FH trace] the pattern above.
- [FH config] HSA_NO_SCRATCH_RECLAIM=0 (s3_pd_lib4.sh:103).
- [FH] vllm-project/vllm#64791 (MI355X): GPU idle before RCCL kernels from per-dispatch scratch, fixed by HSA_SCRATCH_SINGLE_LIMIT.
- [FH] ROCm/rccl#1216 and rocm-systems#8452: RCCL kernel scratch use on gfx950.
- [FH trace] DP1 alone shows a 33.8 ms hipMalloc and a 140.9 ms hipMemcpyAsync. This hints at memory pressure on GPU 3.

Against / gaps:
- Elsewhere the effect is 130-244 us, not 1 s.
- The scratch size of the RCCL kernel in this image has not been measured.
- The ROCr source read is newer than the image's ROCr.
- Why DP0 is exempt is unknown. One untested idea: DP0's heavier indexer/topk work (36 vs 6 pa_mqa_logits) leaves a bigger
  retained scratch binding.
- The in-process run uses the same reclaim=0 setting and does not stall. It differs in memory state (no GEM, HiCache or Mooncake),
  so this is consistent with H1 but does not prove it.

Cheapest serving experiment (one knob): `P_ENV_ADD="HSA_NO_SCRATCH_RECLAIM=1"`. Later -e wins (s3_pd_lib4.sh:144). This forces
large=false and use_reclaim=false (:3158-3162), so scratch is retained per queue.
- If true: the per-collective gaps disappear and a 16k chunk on a 300k+ prompt returns to about 0.4 s. There is a risk of OOM or
  allocation failure at mem 0.92, because retained scratch is bigger.
- If false: the gaps of about 1 s per collective persist unchanged.
- Zero-cost add-on in the same run (no behaviour change): `HSA_ENABLE_QUEUE_FAULT_MESSAGE=1`. ROCr then prints "Failed to map
  requested scratch ... reducing queue occupancy" if the occupancy-reduction tier fires (:3242-3245). It is silent for the other
  tiers.
- Alternative single knob: `HSA_SCRATCH_SINGLE_LIMIT=4294967296` (the vllm#64791 fix). It covers only the first clause of
  "large", so it is less decisive than NO_RECLAIM=1.

Candidate fix that keeps HiCache on: HSA_NO_SCRATCH_RECLAIM=1 on P, or HSA_SCRATCH_SINGLE_LIMIT. If either OOMs, combine it with
P MEM 0.92 -> 0.90. This is config only; no code change is needed.

### H2 (rank 2, inference with FH-read 2H precedent): KFD process-queue eviction per collective
Mechanism, two variants:
- (a) userptr: page migration touches registered host memory (the HiCache host pool via hipHostRegister, pinned buffers, Mooncake
  MRs), and the MMU notifier evicts the process's queues.
- (b) VRAM: a residency request (for example the H1 scratch MakeMemoryResident) makes TTM evict a KFD BO, and the eviction fence
  evicts the process's queues.

Support:
- [2H, read FH] llying: P step 0.35 s -> 24-48 s, with evicted_ms equal to the stall (kb.md).
- [FH] sglang PR #42553: the registered HiCache pool showed a 64 s KFD-eviction stall, and the GTT path showed 0. The code is in
  6be0d75ae pool_host/common.py:421-460.
- [FH] Our earlier 112 s and 31 s whole-P freezes had the same stack.

Against:
- Evictions stop all queues of the process. Yet stream 5 dispatched during gaps #0 and #82, and only RCCL packets are gated
  [FH trace]. That argues against (a) as a per-gap mechanism.
- llying's stalls were single and variable, while ours are regular.
- Variant (b) is possible only as a sub-mechanism of H1.

Cheapest discriminator:
- Read-only sampling, no knob, during a stall: `/sys/class/kfd/kfd/proc/<P1 DP1 pid>/stats_<gpu3 id>/evicted_ms` every 1 s.
  The leader already reads /sys/class/kfd. Add `/proc/vmstat` compact_stall and pgmigrate_success.
  - If true: evicted_ms grows by about 1 s per gap.
  - If false: it stays flat.
- Serving knob for (a): `P_ENV_ADD="HSA_USERPTR_FOR_PAGED_MEM=0"`. This is the PR #42553 GTT host pool, with HiCache kept on.
  Keep 4 ranks x pool within MemTotal/2.
  - If true: the gaps vanish.
  - If false: no change.

Candidate fix that keeps HiCache on: HSA_USERPTR_FOR_PAGED_MEM=0 (GTT HiCache pool); THP off for the engine processes.

### H3 (rank 3, inference): device-bound cause on GPU 3 (firmware or hardware), not rank-bound
- Support [FH]: the API sequences of the two ranks are identical, and only GPU 3 gates.
- Against [FH]: rank, workload and memory are all confounded with the device.
- Experiment: run P1 on a reversed device order, so that TP rank 1 sits on GPU 2. Our scripts expose no knob for this; it needs a
  one-line change to the device list in the script. A cheaper version: check whether other P engines (P0 on GPUs 0,1) also gate
  on their DP1 in the next profile.
  - If the gating follows the device: hardware or firmware.
  - If it follows the rank: software, which favours H1 or H2.

### H4 (demoted): HWS oversubscription or time-slicing, or another process on the GPU
[FH] The leader's census shows at most 7 of 24 queues and one process per GPU. GPU_MAX_HW_QUEUES 5->8 did not help (run result).
No further work unless new evidence appears.

### H5 (ruled out as a stream dependency): HiCache, radix or Mooncake cross-stream waits
[FH trace] 8 waits per 2 steps and 0.57 ms of overlap with the gaps. The pending HIC= (off) run still has value. Its reading:
- If the stall vanishes: suspect HiCache's memory footprint (host registration -> H2, or VRAM/host pressure -> H1), not its
  streams.
- If the stall persists: HiCache is cleared.

### H6 (ruled out): SGLang all_gatherv / reduce_scatterv host-side gating
[FH code + trace] See collectives.md.

## 2. Suggested order
1. Next stalling run: `P_ENV_ADD="HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1"`. The second variable only adds
   logging. In parallel, sample evicted_ms and vmstat read-only. That one run discriminates H1 against H2.
2. If H1 is refuted: `P_ENV_ADD="HSA_USERPTR_FOR_PAGED_MEM=0"` (H2a), then the HIC= diagnostic.
3. If both are refuted: rocgdb-decode the AQL packet at stream 6's read index on DP1 during a gap, and swap the device order (H3).

## 3. Unknown (explicitly open)
- Whether ncclDevKernel_Generic_1 in this image uses scratch at all, and how much. To settle it, read
  private_segment_fixed_size with llvm-readelf --notes on the image's librccl gfx950 code object.
- The exact ROCr version in the image, and whether its scratch logic matches src/ (newer).
- Why only DP1 / GPU 3 gates, and why the gap is about 1.0 s rather than microseconds.
- Whether the AQL packet at the head of stream 6 during a gap is the RCCL dispatch itself or a hidden barrier or wait packet.
- Whether other P engines (P0, P2) show the same gating; only P1 was profiled.
