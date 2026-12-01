# Trace re-analysis: prof_slow2_v3228r31 (P0 of 2P1D, TP2 DPA2), 2026-11-30

Scripts (this dir): load.py (gzip+json -> /var/tmp/yihou/ev{0,1}.pkl), a1.py..a13.py (one question each; run with `python3 -I`).
Time origin T0 = 5180511592176.014 us (profiler span start, DP0). All times below are seconds from T0.
Tags: [FH] = computed from the trace files by the scripts here; [2H] = external, not verified on our stack; [inference] = reasoning.

## 0. Trace frame
- Both files: baseTimeNanoseconds 1790857026000000000, same host clock domain [FH load.py]. Device pid: DP0 -> GPU pid 2, DP1 -> GPU pid 3 [FH].
- Window holds 2 full GPU steps: step[EXTEND bs=1 toks=16384] on GPU stream 6 = 84.929-170.125 and 170.125-256.721 (85.2 s, 86.6 s) [FH a1/a2].
  GPU work before 84.93 was launched before the profiler started and is not recorded (stream 6 first event 84.929 on both ranks) [FH].
- CPU pattern (both ranks): main thread blocks in hipMemcpyWithStream (torch.tensor H2D in deepseek_v4_backend ... init_forward_metadata,
  python stack in a10.py) for 84.75 s (0.177-84.93) and 84.92 s (85.207-170.125); the H2D itself lands on stream 6 at 84.9298 / 170.1254,
  i.e. right after the previous step drains. After it returns the CPU launches the whole step (~1.9k kernels, all 82 RCCL launches) in
  ~0.27 s (84.93-85.20) and blocks again [FH a4/a10]. So every RCCL kernel is enqueued 1.02-86.4 s (DP1) before it starts [FH a4].

## 1. Clock alignment and who gates
- 164 ncclDevKernel_Generic_1 per rank, all on stream 6, all launched by hipModuleLaunchKernel from the main thread [FH a2/a4].
- Pairing collective i on DP0 vs DP1: END times agree to median -0.004 ms (min -0.107, max +0.075 ms) over all 164;
  START times differ by median 1050.6 ms (min 987.4, max 1081.7), DP1 later [FH a3]. The ~equal ends plus the kernels BEFORE each
  collective starting at the same time on both ranks (e.g. Memcpy DtoD 84.934529 DP1 vs 84.935082 DP0) show the clocks are aligned
  to well under 1 ms [FH a3/a6].
- DP0: RCCL kernel dur min/med/max 990.4 / 1051.8 / 1081.8 ms, sum 171.23 s; stream 6 has NO gap >100 ms [FH a2].
- DP1: RCCL kernel dur min/med/max 0.022 / 0.132 / 3.09 ms, sum 0.246 s; stream 6 has exactly 164 gaps >100 ms, sum 171.065 s,
  every one immediately before an RCCL kernel; gap min/p50/max/mean 996.8 / 1050.7 / 1081.7 / 1043.1 ms; step-1 mean 1034.6,
  step-2 mean 1051.6 [FH a8]. => DP0 sits in RCCL waiting for DP1; DP1's RCCL dispatch starts ~1 s after its previous kernel ends.
- Gap does not scale with payload or work: grid-1 tiny gather (#41) gap 1064 ms, grid-32 AG of 32768x5120 ~1000-1070 ms;
  corr(gap, preceding work) = -0.41; kernels between collectives 6..146 with no visible effect [FH a11].

## 2. Per-layer position (DP1 stream 6, python call sites from a12.py)
Per step 82 collectives = 1 all_gatherv (grid 16, deepseek_v4.py:4628 dp_gather_replicate) + 20 x [AG (moe_transport.py:100
dp_gather_replicate -> _dp_gather_via_all_gatherv, grid 32) + RS (moe_transport.py:219 return_output -> reduce_scatterv, grid 32)]
+ 1 all_gatherv grid 1 (deepseek_v4.py:3698 _gather_late_layer_ids) + 20 x [AG + RS] for late layers (bm16 MoE, few tokens).
All via pynccl ncclGroupEnd [FH a12]. Totals: 80 AG + 80 RS + 2 grid16 + 2 grid1 = 164.
Gaps sit before EVERY collective: before AG and before RS, and before the two odd gathers [FH a8/a11].
Kernel immediately before each DP1 gap (count over 164): elementwise_kernel_manual_unroll (AG side, after flydsl_mxfp8_gemm) 80,
gemm2_a4w4 bm128 (RS side, early layers) 40, gemm2_a4w4 bm16 (RS side, late layers) 40, Memcpy DtoD 4 (the grid16/grid1 gathers) [FH a2].
DP0 has the same kernel immediately before each of its RCCL kernels and starts RCCL 0.05-0.2 ms after it [FH a6].

## 3. Runtime API / flows (question 1)
- API sequence right before each RCCL launch is identical on both ranks: <compute launches> -> hipStreamGetCaptureInfo_v2 x2-3 ->
  hipGetFuncBySymbol -> hipModuleLaunchKernel(ncclDevKernel) [FH a7]. No hipStreamWaitEvent / hipEventRecord / hipStreamWaitValue /
  hipMemcpy* between the preceding compute launch and the RCCL launch.
- Totals over the 163 inter-launch intervals (DP1): hipStreamWaitEvent 4, hipEventRecord 52, hipMemcpyAsync 53, hipMemcpyWithStream 1,
  hipEventSynchronize 3, hipMalloc 1 — all in the 85.12-85.21 / 170.31-170.35 scheduler windows (stream 5 prep), not per collective [FH a4/a10].
- During GPU time of the gaps: 162 of 164 DP1 gaps have ZERO runtime calls on any thread except the enclosing blocking
  hipMemcpyWithStream / hipDeviceSynchronize; the other 2 (gap #0 and #82) overlap the CPU launch burst of ~6.4k calls (incl. ~1.7k
  launches onto stream 6 = doorbell rings on that queue) and the RCCL kernel at the queue head still did not dispatch [FH a13].
- Non-main threads: DP1 tid 1916 (Mooncake) 7 calls (hipEventRecord/Synchronize/Destroy at 0.018, 85.126, 170.316), DP0 tid 1908 6 calls [FH a4].
- Flow events (cat ac2g): only runtime-launch -> own kernel pairs (DP1: 3622 to stream 6, 119 to stream 5, 42 to stream 7) plus unpaired
  'f' on CPU; every RCCL kernel has exactly one flow, from its own hipModuleLaunchKernel. No flow links a gap to another stream [FH a9].

## 4. Other streams / memcpy during the gaps (question 4)
- gpu_memcpy (identical on both ranks): stream 5 DtoD 52 (4 B-128 KiB, sum 0.80 MB), stream 5 HtoD 14 (2-128 KiB, sum 1.58 MB),
  stream 6 DtoD 44 (4 B-8 MiB, sum 35.2 MB), stream 6 HtoD 4 (sum 262 KB); max memcpy dur 25.3 us [FH a8]. No D2H at all in the window.
- DP1 GPU events overlapping DP1 gaps: 92, all on stream 5 (DtoD 36, CatArrayBatchedCopy 17, HtoD 14, elementwise 9, index 6,
  alloc_extend 4, get_and_clear_swa_pages 3, write_req_to_token_pool 2, 1 other) and all inside gap #0 / #82 at 85.124-85.19 /
  170.3x, i.e. they run within ~0.1 ms of their CPU launch [FH a8]. Stream 7 (HiCache backup, 42 events) runs at 170.125+ in the
  step boundary, not inside a gap. => GPU 3 was able to dispatch kernels from another queue while stream 6 was held [FH].
- In 162 of 164 gaps no GPU event exists on any DP1 stream [FH a8/a13].

## 5. DP0 vs DP1 differences (question 5)
- Kernel mix on stream 6 (DP0 vs DP1 counts over 2 steps): _prefill_cta_info_kernel 40/4, _prefill_schedule_prep_kernel 38/2,
  pa_mqa_logits_fp4_prefill_kernel_0 36/6, topk_main_kernel<false,2> 40/8, topk_main_kernel<false,0> 0/2 [FH a5]
  => DP0's request runs the sparse indexer on far more layers (longer prefix) than DP1's; total stream-6 kernels 3754 vs 3622.
  DP1 has LESS compute, yet DP1 gates.
- DP1-only CPU events: hipMemcpyAsync DtoD on stream 5 that took 140.9 ms CPU time at 0.019; hipMalloc 33.8 ms at 85.158 [FH a10].
- Stream 5: DP1 119 vs DP0 115 events (one extra get_and_clear_swa_pages, CatArrayBatchedCopy, elementwise, BUnaryFunctor) [FH a5].
- RCCL kernel grid sizes and launch API identical; DP0 = TP rank 0, DP1 = TP rank 1.

## 6. What the trace does NOT show (open)
The thing that holds DP1's RCCL dispatch for ~1 s is below the HIP API and not on any traced stream: no API call, no flow,
no GPU event, CPU main thread is busy-waiting in an unrelated H2D. GPU 3 can run other queues' kernels during a gap.
Unknown: whether the AQL packet at stream 6's read index is the RCCL dispatch or a hidden barrier/scratch/ROCr-internal wait.
Measurements that would answer it (not run):
 1. rocgdb attach to DP1 during a gap and decode stream 6's AQL ring at the read index (method used in ROCm/hrx-system#2880 [2H]),
    plus /sys/kernel/debug/kfd/{hqds,mqds,rls} (root) for queue mapping / runlist oversubscription.
 2. AMD_LOG_LEVEL=4 (or HIP/ROCr debug) on P0 for a few chunks: look for scratch/"Reclaim"/queue events at ~1 s period.
 3. Env A/Bs on DP1's behaviour: HSA_NO_SCRATCH_RECLAIM=1 (or scratch limit envs), HIP_FORCE_DEV_KERNARG=0, NCCL_LAUNCH_MODE/RCCL
    kernel-args path; each is a one-variable run on the existing repro.
 4. Swap rank roles: does the gating follow GPU 3 (device) or TP rank 1 (software)? e.g. CUDA_VISIBLE_DEVICES order swapped.
 5. rocm-smi/amd-smi process list per GPU during the stall: other processes holding queues on GPU 3.
