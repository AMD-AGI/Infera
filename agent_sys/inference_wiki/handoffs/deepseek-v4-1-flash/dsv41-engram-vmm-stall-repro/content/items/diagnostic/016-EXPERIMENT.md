194: ### 4.4 Deadlock reproduction hangB0 (11-24 13:51, node-004): every cycle has stalls, each accompanied by page migration
195: 
196: Job <allocation>, `pipeline_hang.sh`, best arm (`r4-a4w4p`) + `STEPLOG=1 PROFILE_AT=1`; the loop is idle 150 s → 1 request of 7,500 words →
197: 48 burst requests of 1k–64k words. Startup took 1,517 s (usually about 460 s); after 4 cycles the job was cancelled at 14:43 (`Reason=UserCancel`): the user's
198: GPU-utilization watchdog cancels jobs whose utilization stays below 25% for 45 consecutive minutes, and this loop is idle about 85% of the time; together with the 25-minute startup, that was exactly enough to trigger it.
199: Data: `raw/hang-r4-a4w4p-1124T1351/` (`host-telemetry.txt`, `slow-steps.txt`, `hang-dumps-decode/`).
200: 
201: **1. Kernel parameters of the compute node** (first telemetry line): `kernel.numa_balancing=0`, `vm.compaction_proactiveness=0`, `vm.zone_reclaim_mode=0`,
202: THP `enabled=madvise defrag=madvise`. That is, proactive compaction and NUMA balancing were already off, so "ask the admin to turn off proactive compaction" in section 4.3 does not hold.
203: But there is a lot of **direct compaction** (compaction on the spot when allocating high-order pages, `compact_stall`): 240 times within 10 s after the burst starts, migrating 175k pages; while idle, khugepaged
204: is still collapsing huge pages (`thp_collapse_alloc`).
205: 
206: **2. The stalls are not sporadic; every cycle with load has them.** In the per-step records, cases where the previous step was still running real requests yet the next `execute_model` came more than 5 s later
207: (`scripts/slow_steps.py`; while requests are running or queued the engine issues steps back to back, so such a gap means the previous step's GPU work had not completed):
208: 
209: | leg | Stall window (UTC) | Duration | Page migrations in window | Notes |
210: |---|---|---|---|---|
211: | P (both ranks at once) | 14:23:16–14:24:04, 14:24:04–14:24:52, 14:25:11–14:25:59 | 48.3, 47.7, 48.4 s | 94k, 50k, 46k pages | full step of 16,384 tokens, normally about 0.35 s; in the same period GPU busy is 0 on all 8 GPUs |
212: | P | 14:30:10–14:30:35, 14:34:17–14:34:44 | 24.1, 26.1 s | 24k, 18k pages | first step after 150 s idle |
213: | D rank0 | 14:24:04–14:24:33, 14:24:57–14:25:47, 14:26:04–14:27:39, 14:35:19–14:35:44 | 28.6, 50.0, 95.0, 24.8 s | 50k, 65k, 18k, 11k pages | FULL graph step with 1 request, normally about 4 ms |
214: | D both ranks | 14:30:34–14:31:46 | 71.7 s | 179k pages | |
215: 
216: In total D rank0 stalled for 270 s and each P rank for about 195 s, while the 4 cycles took about 20 minutes altogether. **In cycle 4, the only one without stalls (14:38:15–14:38:52,
217: GPU busy throughout), page migration and direct compaction were both 0.** Of these stalls, only the one over 60 s (D, 14:26–14:27) triggered the watcher:
218: rank0's output-copy thread was busy-waiting in `hipEventSynchronize`, rank1 was waiting for rank0 in the gloo all-reduce of `execute_dummy_batch`,
219: all 8 GPUs were at 0%, and it recovered by itself after about 95 s. The state is exactly the same as the R8 "deadlock", except that it did not exceed vLLM's 300 s.
220: The P log has a few JIT compilations at 14:23:03–14:23:12, but none during the later stalls, so JIT is excluded.
221: 
222: **3. Assessment**: the DP2 "deadlock", the whole-machine stall in R7b and the tens-of-seconds stalls in every cycle here are the same thing, differing only in length; past 300 s vLLM declares it dead.
223: The stalls correspond one-to-one with page migration (direct compaction, khugepaged collapse). Working hypothesis: when migration touches host memory registered with the GPU but not pinned (userptr,
224: about 189 GiB of Engram tables per leg), the MMU notifier makes KFD evict all GPU queues of that process and restore them only after revalidating the whole userptr range; at this scale that takes
225: tens of seconds. This also drags down formal scoring runs (those 3 minutes in R7b invalidated c704).
226: 
227: **4. Next steps (submitted, `pipeline_hang2.sh` + `hang_repro2.py`)**:
228: - The reproduction loop becomes idle 150 s → wake-up request → burst of 480 large requests with a shared prefix (also used to reproduce the connection resets of section 4.2) → 300 s of sustained load
229:   (48 concurrent, 1k–64k words). The GPUs are busy most of the time, so the job will no longer be cancelled by the watchdog; JIT warm-up runs first after startup.
230: - Telemetry now samples every 2 s (`scripts/host_telemetry.sh`) and adds KFD's per-process queue eviction time
231:   `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms` (no root needed): if it grows by tens of seconds during a stall, that directly proves KFD queue eviction.
232: - A/B: hangC0 (baseline, same diagnostic settings as hangB0) vs hangC1 (`THP_OFF=1`: all Python processes in the container
233:   `prctl(PR_SET_THP_DISABLE)`, `instr/thp_off.pth`, no root needed; these processes no longer get THP page-fault allocations, and khugepaged no longer collapses their memory).
234:   Compare stall count and total duration, `compact_stall`, `evicted_ms`.
235: - **Root-cause lead (vLLM source)**: our configuration is `EngramConfig(cpu_offload=True, dp_shared_memory=True)`; each leg has two Engram tables
236:   of 94.42 GiB each in `/dev/shm` files, and each of the two DP ranks calls `cudaHostRegister` on them (`common/engram.py` `share_shm_table`).
237:   These are ordinary movable pages that KFD tracks as userptr, so once direct compaction migrates any of their pages, it triggers the MMU notifier and queue eviction. vLLM has a ready-made
238:   opt-in `VLLM_ROCM_ENGRAM_HIP_VMM=1`: the tables are placed in driver-allocated HIP VMM host memory instead (`amd/ops/engram_host_table.py`, the dmabuf FD
239:   is shared between DP ranks, and the GPU maps it with 2 MiB pages), which is not migrated and is not userptr. The new arm `arms/r4-hipvmm.sh` (enabled on both legs,
240:   numerics unchanged) runs as hangC2, replacing the queued hangC1 (`THP_OFF` kept as a fallback).
241: 
242: ### 4.5 hangC0 (11-24 16:58, node-005): the stalls are KFD queue evictions, triggered by page migration
243: 
244: Job <allocation>, `pipeline_hang2.sh` (reproduction under load), best arm, diagnostic settings as in hangB0; the same machine also had someone else's 4-GPU job. Startup took 2,168 s;
245: after 6 cycles (about 55 minutes) I cancelled it early to free the job slot for hangC2. Data: `raw/hang2-r4-a4w4p-1124T1658/`
246: (`slow-steps.txt`, `host-telemetry.txt.gz`, `repro-1.txt`, `hang-dumps-prefill/`).
247: 
248: **1. Every stall corresponds to a KFD queue eviction of equal length.** `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms` adds the duration of
249: this eviction in one increment when the queues are restored (this round's telemetry summed the values of the 8 GPUs, the table below is already divided by 8; later versions take the per-GPU maximum):
250: 
251: | Stall (per-step records) | Duration | Queue evictions ending in the same window | Page migrations before the trigger |
252: |---|---|---|---|
253: | D both ranks, 17:31:02–17:31:39 (dummy run during startup) | 37.2 s | 36.4 s, 2 processes | 3,758 pages |
254: | P both ranks, 17:38:04–17:39:36 (cycle 1 burst) | 91.8 s | 5 processes, 45, 48, 52, 86, 91.5 s respectively | 147k pages within the 4 s of 17:38:05–07 |
255: | P, 18:12:28–18:15:23 (wake-up request after 150 s idle in cycle 5, took 176 s) | 175.2 s | 5 processes, 85, 90, 167, 176, 198 s respectively | 48k pages from 18:12:28 |
256: 
257: The stalls end exactly in the second the last process is restored (17:39:37, 18:15:24); during the stalls all 8 GPUs are at 0%. The GPU processes of the other user's job on the same machine
258: were hit the same way, evicted repeatedly for 2–15 s during this period, about 225 s in total, so this is a node-wide phenomenon, not limited to our deployment.
259: 
260: **2. Conclusion**: memory compaction migrated pages in host memory registered with the GPU (userptr), and the MMU notifier made KFD evict, for every process that registered this memory,
261: all of its GPU queues; before restoring, it must revalidate the whole userptr range (Engram tables 189 GiB per leg, shmem does not use THP, i.e. about 49.5M 4 KiB pages;
262: UMBP host pool 418 GiB, whose registration alone took the server 59.9 s at startup), hence 45–200 s; if migration continues, the restore has to start over. Beyond 300 s,
263: vLLM declares a "DP2 deadlock". Both states seen in section 4.1 are explained: GPU 0% (queues evicted); in R5 the GPU was at 100%, which can be read as one rank being evicted
264: while the other rank spins waiting for it in a collective.
265: 
266: **3. The connection resets did not reproduce**: in each of the 6 cycles, 480 requests with a 16k-word shared prefix were sent at once, and all succeeded; no listen-queue overflow
267: (ListenOverflows / ListenDrops unchanged), TCPAbortOnData 0–6 times per cycle. The listen backlog of the router port is 128
268: (`ss` Send-Q), below somaxconn 4096, but there was no overflow in this round. So "a few hundred concurrent large requests" alone is not enough to trigger it; the AgentX cases had other conditions
269: (about 1,000 requests, aiohttp client, larger request bodies), to be investigated.
270: 
271: **4. Next step**: hangC2 (`VLLM_ROCM_ENGRAM_HIP_VMM=1`). D does not use UMBP, so D's stalls can only come from the Engram tables: if in hangC2
272: D no longer stalls but P still does, what remains is the UMBP host pool. UMBP can be backed by hugetlb (UMBP has a `hugepages` option, but it needs the admin to reserve
273: huge pages), or the admin sets `vm.compact_unevictable_allowed=0` and we then mlock these two memory regions (memlock is already unlimited in the container).
274: 
275: ### 4.6 hangC2 (11-24 18:40, node-006): with the Engram tables moved to HIP VMM host memory, the GPU stalls disappear
276: 
277: Job <allocation>, `arms/r4-hipvmm.sh` (R4 plus `VLLM_ROCM_ENGRAM_HIP_VMM=1` on both legs), reproduction and diagnostic settings as in hangC0; the same machine again had
278: a job of `other-tenant`. The logs of all four workers confirm "94.42 GiB shared across DP replicas via HIP VMM". After startup plus 4 cycles
279: (about 45 minutes) I cancelled it and gave the slot to the formal scoring run. Data: `raw/hang2-r4-hipvmm-1124T1840/`.
280: 
281: | | hangB0 (`/dev/shm`) | hangC0 (`/dev/shm`) | **hangC2 (HIP VMM)** |
282: |---|---|---|---|
283: | Startup time | 1,517 s | 2,168 s | **617 s** |
284: | Stalls over 5 s | 11 in 4 cycles, 24–95 s | 3 over startup plus 6 cycles, 37 / 92 / 175 s | **0 over startup plus 4 cycles** |
285: | Page migrations in the same period | — | about 34.5M pages (cumulative count) | 16.2M pages in 20 minutes, 64k direct compactions (no fewer than C0) |
286: | Queue evictions of our workers | — | 45–198 s | **0.01–1.7 s**; only a few 2–5 s gaps remain, each matching a brief 1.5–4 s queue eviction |
287: 
288: - Migration happens as usual, and so do queue evictions, but a worker's queue eviction now recovers within milliseconds to 1–2 s: the Engram tables are no longer userptr, so the restore only needs to
289:   revalidate a very small range. This directly confirms the mechanism of sections 4.4–4.5, and shows that the fix can be done on our side, without changing kernel parameters.
290: - Startup dropped from 25–36 minutes to 10 minutes, and Engram table placement from about 100 s to 47 s. The earlier "hung for more than ten minutes while loading weights, NVMe idle"
291:   (section 4 R1b) is very likely the same queue-eviction problem as well.
