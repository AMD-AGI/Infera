463: 1. **83% / 87% of PP0's excess time while queueing is attributable to real evictions** (two independent E1 runs `c104-1027T2133` / `c104-1028T0204`, accounting for 23.2% / 25.4% of the scoring window):
464:    beats that overlap an eviction on any stage make up 63% / 65% and carry 94% / 95% of the excess; as a control, circularly shifting the eviction sequence 40 times gives only 76% / 77% (standard deviation 2%, max 80% / 83%).
465:    Beats that do not overlap an eviction have a median of 270 / 268 ms and a p90 of 343 / 335 ms, essentially GPU full speed. The peak of the time-lag scan is at −0.5 to −1 s, consistent with the check below that "slices end later than evictions".
466:    The attribution is computed counterfactually: if the beats that overlap an eviction are charged the mean excess of beats without eviction (24–28 ms / beat), the remainder is the attributed part. The gate (≥ 30% of the excess) is far exceeded.
1165: - **Once the KV pool exceeds 2 GB it is 38% slower**: with the same requests and indices, pool 1.9 GB → 3.71 ms, 2.3 GB → 5.12 ms, 90 GB → 5.12 ms (each request's tokens stored contiguously) / 5.20 ms (fully scattered) /
1166:   5.15 ms (segments of 64) / 5.12 ms (segments of 8192). It has nothing to do with locality or the TLB, only with tensor size: Triton's AMD backend applies 32-bit pointer-range specialization only to tensor arguments whose storage is ≤ 2³¹ bytes,
1167:   generating buffer loads, while larger tensors use global loads with 64-bit addresses; autotune also switches to `BLOCK_N` 32 accordingly. With a large pool, other configurations cannot win it back either (the best is the one autotune picks).
1168: - In production the KV pool of each PP rank is 10.74M tokens, one 6.2 GB tensor per layer (2 GB holds only 3.73M tokens); **the 5.2 ms in the trace is exactly this slow path**.
1198: ### New trace (llr37 + v3, C104, 18:43, 30 steps per stage): prefill's GPU is only 54% busy; the bottleneck is the scheduler thread — on write_back eviction it synchronously waits for "the running forward" to finish
1199: 
1200: **Conclusion**: the actual per-step GPU work of all four stages is very stable (median per-step GPU span PP0 252 ms, PP1 243, PP2 246, PP3 EXTEND about 210 + DRAFT about 21), **with no stalls within a step**;
1201: but the GPU sits idle between two steps, **idle median 155–212 ms, mean 210–230 ms, GPU busy ratio PP0 54%, PP1 52%**. 252 + 210 ≈ 460 ms, which is exactly the mean beat of 499 ms in the scoring window.
1202: While idle, the scheduler thread (CPU) is preparing the next batch, **with 35% of that time blocked in `hipEventSynchronize`** (PP0 30 steps 4.65 s / 13.3 s; PP1 5.0 s / 13.7 s),
1203: almost all of it inside `writing_check` of HiCache write_back eviction; **79% of the time in these synchronizations is spent waiting for the forward currently running on the GPU to finish** (PP0 3.1 / 3.9 s),
1204: while the D2H backup itself after the forward finishes takes only about 4 ms each time. → The scheduler thread cannot run ahead of the GPU; the next batch can be issued only after this batch's forward finishes and eviction, load-back, preparation and PP communication are completed.
1205: **This is larger than the gain of any single kernel**: if the idle time were halved, prefill throughput would be about +25%.
1206: 
1207: **Mechanism (code, image v0522)**:
1208: - `scheduler.py:614-618` sets `cache_controller.write_fence_stream` to `forward_stream` when HiCache is on;
1209: - eviction (`unified_radix_cache.py` `_evict_components`) calls `_execute_and_commit_kv_backup(write_back=True)` for every node to be demoted →
1210:   `writing_check(write_back=True)`: `start_writing(wait_for_forward=True)` makes the D2H stream first wait for all work already submitted on the forward stream
1211:   (`cache_controller.py:843-847`, comment "An evicted SWA page can belong to an unfinished checkpoint"), and then the CPU calls `finish_event.synchronize()` on every ack;
1212: - eviction frees only "just enough" (the shortfall of `allocator/base.py` `evict_to_free_tokens`, the `needed` of the load-back path `_load_back_transfers`),
1213:   so once the device pool is full, almost every step has to evict (PP0: 41 `evict_for_alloc` in 30 steps), and each eviction pays one "wait for the forward to finish".
