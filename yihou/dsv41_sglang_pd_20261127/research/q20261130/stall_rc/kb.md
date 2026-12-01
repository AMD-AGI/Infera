# KB / local-notes search: prior experience with the P prefill stall (2026-11-30)

Scope: agent_sys knowledge repo (local clone /home/yihou/.cache/infera-agent-sys/knowledge, remote sync FAILED: clone
not on main, searched as-is) + local notes under yihou/dsv41_*. Tags: [FH] read first-hand (file:line / URL),
[2H] predecessor record not re-verified, [inference] mine.

## 1. Strongest prior: KFD userptr queue eviction (llying vLLM PD on crusoe MI355X, 11-24..11-25)
Source: yihou/dsv41_sglang_pd_20261127/debug/llying_EXPERIMENT.zh-CN.md (sections 4.4-4.11) and
debug/llying_fb00ff0/HANDOFF.zh-CN.md:55-139. All of it is [2H] (teammate's experiments), read [FH] from those files.
- Symptom (4.4, line ~205): P full 16,384-token step normally ~0.35 s took 24-48 s, both DP ranks, all 8 GPUs 0%;
  D one-request step 4 ms -> 28-95 s; watcher saw a thread in hipEventSynchronize busy-wait, the other rank waiting in
  a collective. Same signature as their "DP2 deadlock".
- Mechanism (4.5, line ~248-262): page migration (direct compaction `compact_stall`, khugepaged THP collapse; node had
  numa_balancing=0, compaction_proactiveness=0) hits host memory registered to the GPU as KFD userptr -> MMU notifier ->
  KFD evicts ALL queues of every process that registered it; restore revalidates the whole userptr range (seconds per
  ~4 GB, tens of seconds for 100+ GiB), restarts if migration continues. Proof: `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms`
  (no root) grew by exactly the stall length; the stall ended the second the last process was restored.
- Unit probe (line ~437-447): after one mprotect of a 64 GiB range: mmap+hipHostRegister evicted_ms +102,281 (GPU read 11 s);
  hipHostMalloc +26,369 (2.0 s) - i.e. hipHostMalloc/torch pinned memory is ALSO userptr; HIP VMM host memory 0.
- Fixes that worked (hangF line ~518: 0 evictions, 0 compact_stall in 84 min): large host buffers moved to HIP VMM host
  memory (Engram `VLLM_ROCM_ENGRAM_HIP_VMM=1`, UMBP pool `instr/umbp_vmm_pool.so` with NUMA interleave, UVA buffers
  `instr/uva_vmm.py`), and `THP_OFF=1` (prctl PR_SET_THP_DISABLE in engine processes, `instr/thp_off.pth`). A co-located
  job's compaction storm still evicted them through remaining userptr (R13, line ~538). Fixes gave stability, not speed
  (+1.8 %, within noise, HANDOFF:139).
- Also (line ~425): GLM-5.2 vLLM saw `amdgpu_amdkfd_restore_userptr_worker hogged CPU ... 65536 times` in dmesg.

How it applies [inference]: our P pins large host memory: HiCache host pool (`--hicache-ratio 1.5`; the base uses the
default mmap + hipHostRegister path per research/q20261130/capacity/angle3.md:177 [2H of FH q8 §4]), torch pinned
buffers, Mooncake registrations. In-process runs (no HiCache/Mooncake) do not stall, which is compatible. BUT the trace
pattern differs from llying's: they saw one long whole-GPU freeze per event with variable length (0.5-200 s); our DP1
shows ~82 short idle gaps per chunk, each 1.00-1.02 s, very regular, each right before an RCCL kernel. Repeated short
evict/restore cycles could look like this, but the regularity is not explained by it. Not established.
Cheap discriminators (no code change): sample evicted_ms of both P worker PIDs (host PID; no shared PID ns needed via
/sys/class/kfd/kfd/proc/<pid>) every 1-2 s during a stall, plus /proc/vmstat compact_stall, thp_collapse_alloc,
pgmigrate_success; dmesg for restore_userptr_worker / evict_process_worker if permitted. If evicted_ms grows ~1 s per
gap -> this mechanism; if flat -> rule it out.

## 2. sglang PR #42553 (GTT host pool) - same mechanism on the HiCache pool [FH]
https://github.com/sgl-project/sglang/pull/42553 (merged 2026-10-12): "avoid page-migration-related GPU stalls" of
the HiCache host pool; registered USERPTR arm: max iteration 64,162 ms with KFD eviction delta 64,159 ms; exact-size GTT
(`hipHostMalloc` with `HSA_USERPTR_FOR_PAGED_MEM=0`) 0.8 ms / 0 ms; GLM-5.2 AgentX C8 +5.1 %. Present in 6be0d75ae:
python/sglang/srt/mem_cache/pool_host/common.py:421-460 [FH]. Opt-in only via `HSA_USERPTR_FOR_PAGED_MEM=0` (must be set
before HIP init); GTT cap = MemTotal/2 node-wide shared by all ranks (pdx-hicache README:294-305 [2H]).
Note the conflict with llying's probe (hipHostMalloc still userptr there): the PR's GTT arm relies on the env var making
hipHostMalloc non-userptr; llying's probe did not set it [inference from both texts]. Our r21 prepared an "h3g" arm
(scripts/go_r21host.sh:3,30) but it was not run (angle3.md:177 [2H]).

## 3. Our own earlier sightings of the same stack [FH files, 2H events]
- research/mooncake_retry_knobs.md:77-84: s6-p16d8 c2048 p3 (v3-027) ~3 min prefill stall at point start; all 8 GPUs 0%;
  py-spy DP0/DP1/DP3 in rocr BusyWaitSignal::WaitRelaxed under _build_late_layer_tail_metadata (:2266 in that overlay);
  resumed by itself. "Same stack as the earlier s3w chunk-131072 prefill collapse and the same HSA wait signature as the
  20:48Z startup hang on this node." Cause not established.
- research/why_half/L2_prefill_rate.md:114-135: same event = one 112.4 s gap on all 4 ranks, `#new-token 16384,
  #cached-token 0`; another 31.1 s freeze in a profiling window (00:06:28-59), no error lines. Cause unknown.
- research/why_half/L3_sglang_code.md:36-46: the `torch.tensor(tail_lens_cpu, device=...)` H2D is pageable and blocking;
  SGLang's own comments (utils/device.py:619-620, dspark_worker_v2.py:856-857) say a pageable copy waits for the whole
  in-flight GPU work. So py-spy at :2296 only shows where the CPU first waits on the GPU; it is the observer, not
  necessarily the cause [inference consistent with the profile: CPU is ~1 s ahead].
- So the stall predates P5 / bounded-replay-specific changes in our history only as far as these records show; no
  record of evicted_ms or vmstat having been sampled during any of them.

## 4. Other KB items with partial relevance
- pdx-same-node-hip-ipc README:180-205, 330-340 [2H]: CLR maps all streams onto GPU_MAX_HW_QUEUES (default 4)
  normal-priority AQL queues, every packet with the barrier bit -> false dependency: a copy stream queues behind a
  200 ms kernel on the shared HW queue (10.9 -> 200.6 ms); GPU_MAX_HW_QUEUES=16 alone did nothing because torch streams
  take queues first. Relevant only as a reminder that cross-stream waits can be false; our 5->8 test already stalled.
- pdx-case-v0521-samenode README:134-137 [2H]: fresh-stack ~9 ms/step whole-GPU idle gap "cross-stream dependency
  wait", mechanism open.
- pdx-case-best-stack-llr37 README:308, 404-407 and pdx-hicache README:253-256 [2H]: HiCache write_back eviction
  synchronizes on the scheduler thread (`writing_check`, hipEventSynchronize 35 % of the PP0 scheduler span). We use
  the default write policy here (not checked in this note); a stall of seconds per kernel is much larger than that.
- pdx-hicache README:316-323 [2H]: HiCache index H2D (`move_indices`, ~2 MB) took ~160 ms in a PP trace; "suspected
  pageable copy queueing", not established.
- pdx-hicache README:213-216 [2H]: teardown/startup cost scales with pinned host memory (USERPTR revalidation suspected).

## 5. Gaps
- No KB item records a regular ~1.0 s per-collective gap. Nothing found for "BusyWaitSignal" in the KB.
- Search terms run: prefill stall hicache, busy wait signal, rccl gap, dp attention gather stall, long context prefill
  slow, hicache write_back, mooncake gem allocator, swa prefix tails, chunked prefill slow long prompt; all hits are
  yihou/draft pdx-* / kbk-* handoffs; no swa-prefix-tails or bounded-replay item exists.
