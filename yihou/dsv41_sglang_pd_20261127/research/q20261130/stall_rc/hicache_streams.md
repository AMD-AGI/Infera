# P prefill stall: GPU-side compute-stream waits (HiCache / radix / DSv4 / DSpark) -- 2026-11-30

Question: can any GPU-side wait of the compute stream (stream 6) on another stream/event explain the ~1.0 s GPU-idle gap on
DP1 before each of the 82 RCCL collectives per chunk? Source = sglang 6be0d75ae (git show), P5 overlay files, trace =
results/prof_slow2_v3228r31/*.trace.json.gz (2 profiled steps).

## Bottom line
- [FH trace] The DP1 trace contains only 8 hipStreamWaitEvent calls in the whole 2-step window (all clustered at step
  boundaries: t=197 ms x3, 273 ms, 85387 ms x3, plus one at warmup), versus 164 gaps. No sglang- or RCCL-issued
  cross-stream wait precedes each collective. RCCL kernels run on stream 6 itself (164/164 on tid 6), launched by
  hipModuleLaunchKernel with no preceding wait.
- [FH trace] All 164 DP1 stream-6 gaps >100 ms are 996.8-1081.7 ms and are ALL followed by ncclDevKernel_Generic_1; the
  preceding kernel varies (elementwise 80, gemm2_a4w4 bm128 40, gemm2_a4w4 bm16 40, Memcpy DtoD 4). DP0 has 0 such gaps; its
  RCCL kernels spin 1004-1022 ms each.
- [FH trace] Streams 5+7 (radix clones, HiCache backup transfer_kernel_impl) are busy 7.29 ms in total over 2 steps; their
  overlap with the 171,065 ms of DP1 gaps is 0.57 ms (2 of 164 gaps touched). They cannot occupy the GPU during the gaps.
- Conclusion limited to: no compute-stream wait on HiCache/radix/DSpark/model alt streams is visible as the cause. What
  delays the dispatch of an already-launched, dependency-free RCCL kernel by ~1 s on DP1 is NOT determined (see Open).

## Inventory of GPU-side waits in the P prefill path (source reads)
| # | site | what waits on what | when active | per layer? | can explain gap? |
|---|---|---|---|---|---|
| 1 | managers/cache_controller.py:82-83 LayerLoadingEvent.wait -> current_stream().wait_event(load_events[layer]); called via LayerDoneCounter.wait_until (:109-112) from deepseek_v4_memory_pool.py:2035-2037 wait_layer_transfer, used by get_unified_kv/_rope (:1373,1377), get_attention_compress_states (:2040), get_indexer_compress_states (:2149) and :2230-2367 getters | compute stream waits for HiCache load-back layer event | only if consumer_index >= 0 (:110), set per batch from batch.hicache_consumer_index (tp_worker.py:640, :544) = tree_cache.ready_to_load_host_cache() (scheduler.py:4810) i.e. a host->device load-back was started for this batch | yes, several calls per layer | [FH trace] no: no per-layer hipStreamWaitEvent in trace; #cached-token 0 batches start no load. torch Event.wait on a never-recorded event issues no API call [2H, torch semantics] |
| 2 | cache_controller.py:1092 start_writing: device_to_host_stream.wait_stream(write_fence_stream) | backup (D2H) stream waits for forward stream | write_through on every insert | per batch | no: direction is backup->compute, not compute->backup |
| 3 | cache_controller.py:1237 start_loading: host_to_device_stream.wait_stream(load_fence_stream) | load stream waits forward | load-back only | per batch | no (direction) |
| 4 | kv/alloc/band.py:742 _wait_on_stream / :1814 wait_signals (kv/alloc/signals.py:107-130 stream.wait_event) and :1819 current_stream().wait_stream(forward_stream) | page moves/frees on the schedule stream wait for host copies touching those pages (kv/storage.py:1001 record_host_transfer) or for the forward | allocator ops (alloc/free/settle), scheduler thread | per batch, not per layer | no: per batch; forward then waits schedule stream once (scheduler.py ~5265 forward_stream.wait_stream(schedule_stream)) |
| 5 | unified_radix_cache.py:2043 restore_kv_cache current_stream().wait_event(restore_done_event) | retraction restore | retraction only | per req | no (not per layer; not in trace) |
| 6 | P5 deepseek_v4.py:1981-2023, 2047-2093, 2216-2311 alt-stream wait_stream/wait_event | attention prepare multi-stream | enable_multi_stream requires get_is_capture_mode() (:2747-2757); low_ratio_multi_stream only decode/target_verify (:2766-2790); alt_streams only on gfx95 dsv41 with SGLANG_OPT_USE_MULTI_STREAM_OVERLAP (:1488-1500) | would be per layer | [FH] inactive in eager prefill extend |
| 7 | memory_pool.py:214-221, :3764-3772 K/V alt_stream copy | set_kv_buffer | get_is_capture_mode() only | per layer | inactive in prefill |
| 8 | MoE alt_stream (P5 deepseek_v4.py:3307-3316) | shared/routed overlap | needs SGLANG_ROCM_USE_MULTI_STREAM (environ.py:1163 default False) on ROCm | per layer | inactive by default (env not verified on the node) |
| 9 | dspark_worker_v2.py:1033 _verify_inputs_ready.record() | record only | - | - | no wait found in this file (grep wait_stream/wait_event/synchronize) |

## HiCache write-through / host registration / SDMA
- [FH] default hicache_write_policy = "write_through" (arg_groups/fields/memory.py:123-129); prefill.py:163-168 treats it as
  write-through cache. Backup runs on device_to_host_stream ordered AFTER the forward (row 2) and uses a kernel
  (transfer_kernel_impl on stream 7 in the trace), not SDMA. Its GPU time is 7.3 ms / 2 steps total (stream 5+7) [FH trace].
- [FH] cudaHostRegister of the host pool (pool_host/common.py:207-272, mlock :343-365) is done at pool init; the only other
  registration-related path is teardown unregister (pool_host/base.py:538-555). No per-forward registration found.
- SDMA: no SDMA copy appears on any stream during gaps (only 4 HtoD + 44 DtoD memcpys on stream 6, all short) [FH trace].

## CPU-side fact (explains py-spy, not the GPU gap)
- [FH trace] DP1: hipMemcpyWithStream, 4 bytes, kind 1 (H2D), duration 84.9 s, starting t=277.6 ms (and one at step 1 of
  84.75 s). This is the synchronous pageable copy at the P5 backend :2296 torch.tensor(tail_lens_cpu, device=...): the host
  thread blocks until stream 6 drains, i.e. until the 82 slow collectives finish. It is a victim, not a cause, of the
  GPU-side delay (the copy is enqueued after the already-launched forward kernels).

## Open (not determined; experiments)
The 164 RCCL kernels on DP1 have no event/stream dependency and the device shows no work from this process for ~1.0 s
before each starts. Candidates, all [inference]:
 a) Work from ANOTHER process on the same GPU (not captured by a per-process torch profile) -- e.g. another engine
    container whose visibility mask includes this GPU, or a Mooncake/GEM helper process. Trace "device" ids are 2 (DP0) and
    3 (DP1), so this profiled engine is P1 (GPUs 2,3) of NP1D (s3_pd_np1d4.sh:4 layout P0 0,1 / P1 2,3 / D 6,7).
    Experiment: during a stall run `amd-smi process` / `rocm-smi --showpids` and `rocm-smi --showpidgpus` on the node;
    system-wide rocprofv3 --kernel-trace (all PIDs) to see what runs on GPU3 in the gap.
 b) HW-queue mapping / HWS runlist oversubscription time-slicing (queue of stream 6 not mapped until a scheduler quantum).
    Experiment: `dmesg | grep -i oversubscri` on the node; count queues: `cat /sys/kernel/debug/kfd/hqds` or
    /sys/class/kfd/kfd/proc/*/queues per GPU; repeat with fewer processes touching GPU3.
 c) Something RCCL-internal on DP1 before the kernel can make progress (kernel appears "started" only when dispatched,
    so this would have to delay dispatch). Experiment: NCCL_DEBUG=TRACE / RCCL_KERNEL_COLL_TRACE_ENABLE=1 on P1 DP1.
 Discriminator: the gap is ~1.00 s constant (997-1082 ms) independent of the preceding kernel, which looks like a fixed
 period/timeout rather than data-dependent work; that is an observation, not a mechanism.
