# L3 - SGLang PD prefill code path, one batch end to end, per-batch time (s6-p16d8)

Written 2026-11-29 by lens 3 of the "why half" analysis. Tags: [FH] = I read the code line / log / counter at the given
pointer; [2H] = arithmetic, inference, or a teammate's record I did not re-run. Nothing here was run on a GPU. Times UTC.

Code: SGLang 6be0d75 = the image's `git log -1` (debug/p_bootstrap_queue.md), read from
`yihou/dsv41_sglang_pd_20261127/debug/sglang_6be0d75/python/sglang/` (`srt/...` unless noted `kernels/...`). The run also
loads the AMD_GEM overlay for `srt/disaggregation/mooncake/{utils,conn}.py` (`debug/gem_overlay.diff`; s3.log
"gem=1 ... conn.py=3541002f7d16"; p0 log "AMD_GEM: KV cache allocated from amdgpu GEM BOs") [FH]. vLLM: `dsv41_vllm_pd_20261119/
source/vllm` @ 7a62ca0. Run data: crusoe NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s6-p16d8*` and
`llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544` (our vLLM R5 repro), read via spur_remote.sh (grep/awk only).

## 0. Headline (observations only)

1. **Per-batch cadence.** In the c1536 profiling window (log stamps 21:41:00-22:39:00, 3480 s), every one of the 16 P ranks
   ran 1.90-1.94 prefill batches/s, i.e. ~518 ms per batch, with mean 15.3-15.7k new tokens and 2.25-2.56 requests per
   batch, giving 29.1-30.4k new tok/s per P GPU [FH: awk over "Prefill batch" lines of p0/p1/p2/p3 server.log; table §1].
   vLLM P (R5 repro, all non-dummy steps): full-chunk (>=16,000 tok) step cadence 357.6 / 361.3 ms (rank 0 / 1), mean
   over all steps 307 ms x 12.5-12.7k tok = ~40.7k tok/s per P GPU [FH: steplog-p/steps-r{0,1}-*.csv, cols dt_ms, toks].
   Per P GPU the vLLM/SGLang prefill-rate ratio is ~1.36x [2H]; L2 gives 1.32-1.43x depending on the vLLM reference.
2. **This 1.36x is not the 2.25x.** 16 of 24 SGLang GPUs are P (0.667) vs 2 of 4 in vLLM (0.5). Uncached prefill per GPU of
   the whole deployment: SGLang 16 x 30.0k / 24 = 20.0k tok/s; vLLM 2 x 40.7k / 4 = 20.4k tok/s [2H]. So per deployed GPU
   the two compute about the same uncached tokens per second; the score gap tracks uncached tokens per request
   (SGLang ~11.1k vs vLLM ~5.0-5.2k, i.e. hit 0.91 vs ~0.96) [2H; L1_accounting.md and L2_prefill_rate.md derive the same
   from counters]. Why SGLang computes ~2.1x more uncached tokens per request is outside this lens (router / radix / no
   host tier) and is not settled here.
3. **Where the P scheduler thread spends its time now.** Deltas of `sglang:scheduler_stage_seconds_total` on p0 over the
   c1536 metric dumps (21:13 -> 22:50, ~5,820 s incl. warmup and drain), per rank: run_batch 4,047-4,119 s (~70%),
   get_next_batch_to_run 1,293-1,330 s (~23%), process_batch_result 103-169 s, idle 107-113 s; ~8,970-9,256 batches per
   rank logged in the same span -> ~450 ms in run_batch and ~147 ms in get_next_batch per batch [FH metrics_before_0 /
   metrics_after_0.txt; batch count from p0 log 21:13:30-22:50:00] [2H divisions]. In the earlier PD-A run (MoRI, bounded
   replay OFF, c256) the split was process_batch_result 70%, run_batch 14% (sglang_pd_code.md §3) [FH file].
   Interpretation is limited (§4): a CPU-side counter cannot say whether run_batch time is Python kernel launch or a wait
   on the GPU.
4. **A whole-stream host sync sits at the start of every prefill forward when bounded replay is ON.**
   `deepseek_v4_backend_hip_radix.py:2266` builds `tail_lens = torch.tensor(tail_lens_cpu, dtype=torch.int32,
   device=device)` (pageable host list -> device, blocking) inside `_build_late_layer_tail_metadata`, which
   `init_forward_metadata` calls for every non-draft extend batch when `enable_decoder_swa_bounded_replay` is on
   (`:2181-2195`) [FH]. SGLang's own code says such a copy synchronizes: `utils/device.py:619-620` (`async_h2d`: "staged in
   pinned memory so the copy is enqueued on the current stream instead of synchronizing like a pageable copy") and
   `speculative/dspark_components/dspark_worker_v2.py:856-857` ("a list index or a pageable copy here would wait for the
   whole target forward") [FH]. A py-spy during the c2048 p3 stall (22:57:38-22:58:22) recorded DP0/DP1/DP3 in rocr
   `BusyWaitSignal::WaitRelaxed` under `_build_late_layer_tail_metadata` at `deepseek_v4_backend_hip_radix.py:2266`
   [2H: teammate record, research/mooncake_retry_knobs.md "s6-p16d8 c2048: p3 ... prefill stall"]. What this costs per
   batch (GPU idle between batch N's end and batch N+1's first kernel) is **not measured**.

## 1. Measured per-batch shape (P, c1536 window 21:41:00-22:39:00, 3480 s) [FH log awk; 2H divisions]

| engine | DP rank | batches/s | req/batch | new tok/batch | #cached-token/batch | new tok/s | #queue-req mean | #inflight-req mean |
|---|---|---|---|---|---|---|---|---|
| p0 (A) | 0..3 | 1.922-1.931 | 2.25-2.56 | 15,589-15,662 | 152,971-181,561 | 29,993-30,244 | 12.3-16.0 | 2.4-3.0 |
| p1 (A) | 0..3 | 1.926-1.943 | 2.25-2.47 | 15,535-15,674 | 156,961-166,508 | 29,927-30,383 | 11.1-18.5 | 2.4-2.9 |
| p2 (B) | 0..3 | 1.903-1.927 | 2.26-2.51 | 15,311-15,681 | 153,022-180,980 | 29,130-30,067 | 12.5-14.1 | 2.4-2.8 |
| p3 (C) | 0..3 | 1.913-1.940 | 2.27-2.41 | 15,416-15,578 | 147,076-158,145 | 29,805-30,082 | 9.5-13.9 | 2.6-2.8 |

- 35-41% of batches carry exactly 16,384 new tokens (the per-rank chunk, `chunked_prefill_size 16384` in server_args,
  log "chunked prefill size is adjusted from 65536 to 16384") [FH]. One log line per batch: `report_prefill_stats` is
  called once from `process_batch_result_disagg_prefill` (`disaggregation/prefill.py:1321`) [FH].
- `#cached-token` is `adder.log_hit_tokens` (`managers/schedule_policy.py:1026`, printed `metrics_reporter.py:760`) =
  prefix hits of requests admitted by the adder; whether a continuing chunked request's earlier chunks are counted is not
  checked, so it is not the same quantity as vLLM's steplog `ctx_sum` (vLLM full steps: ctx_sum 340-356k, 2.7-2.8 req/step)
  [FH both; definitions differ - do not compare as context per step].
- All 4 DP ranks of an engine run at the same cadence (rank spread <=1.3% in batches/s) [FH table]. This is expected because
  every forward is gated by DP-wide collectives (§3); it also means the step time is the max over the 4 ranks.
- Per-request P time split on p0 (c1536 metric window incl. warmup, 43.5k requests) [FH per_stage / queue_time deltas]:
  bootstrap 0.67 s, waiting (queue_time) 6.72 s, prefill_forward 1.50 s, prefill_transfer_kv_cache 2.04 s;
  `kv_transfer_total_mb` mean 224.6 MB/request [2H divisions]. On d0, `decode_transferred` mean 8.5-10.4 s per rank [FH].
  (Queue analysis belongs to L8; listed only to place the per-batch time in context.)

## 2. One prefill batch, end to end (P role, overlap scheduler ON, DSPARK ON, DPA4, bounded replay ON)

Config facts [FH p0 server.log server_args line 22]: `disable_overlap_schedule False`, `speculative_algorithm DSPARK`
(num_draft_tokens 6), `enable_dp_attention True`, `moe_a2a_backend none`, `cuda_graph_backend_prefill disabled` (eager),
`enable_decoder_swa_bounded_replay True`, `chunked_prefill_size 16384`, `schedule_policy shortest-prefill-first`,
`max_running_requests 512`, `optimistic_prefill_attempts 0`, `enable_two_batch_overlap False`, `kv_cache_dtype fp8_e4m3`,
`page_size 256`; DSV4 pool `unified=False`. Env [FH runs/s6-p16d8/s3_pd_lib.sh:94-117]: `SGLANG_DP_USE_GATHERV=1`,
`SGLANG_DP_USE_REDUCE_SCATTER=1`, `SGLANG_SHARED_EXPERT_TP1=1`, `SGLANG_DP_SHARED_EXPERT_LOCAL=1`,
`SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true`, `SGLANG_OPT_HIP_FLYDSL_MXFP8=1`, `GPU_MAX_HW_QUEUES=5`, Mooncake + AMD_GEM.

### 2.1 Loop skeleton (`disaggregation/prefill.py:892-1048` `event_loop_overlap_disagg_prefill`)
Per pass: `ingest_requests` -> `move_bootstrapped` -> (if `len(result_queue) < 2`) `get_next_disagg_prefill_batch_to_run`
-> `run_batch` (launch N+1) -> `process_batch_result` of the OLDEST result (N) -> `process_disagg_prefill_transfer_queue`
-> `launch_batch_sample_if_needed` [FH :929-1048]. So the CPU is at most one forward ahead of the GPU.
- The three "poll while waiting" modes are off: `_supports_result_wait_polling` requires `spec_algorithm.is_none()`
  (`:824-836`), and continuous input polling additionally requires `attn_dp_size == 1` (`:838-850`) [FH]. With DSPARK on P,
  the wait for result N is the blocking path, and intake / bootstrap polling / transfer retirement run once per pass.
- WAR barrier: `is_war_barrier_enabled()` is True only on CUDA, with unified memory, or with `SGLANG_ENABLE_WAR_BARRIER`
  (`managers/utils.py:69-76`) -> off here (HIP, unified=False) [FH].
- Streams: scheduler runs on `schedule_stream`, redrawn if it aliases `forward_stream` (`managers/scheduler.py:2096-2106`);
  run_batch makes `forward_stream.wait_stream(schedule_stream)` and launches the forward on `forward_stream`
  (`:5268-5269`) [FH]. Anything in the forward that blocks the host on `forward_stream` therefore waits for batch N.

### 2.2 Intake and bootstrap (CPU)
- `move_bootstrapped` (`prefill.py:592-650`) polls every sender and all-reduces poll states over the attention TP and CP
  CPU groups (`:614-618`, `disaggregation/utils.py:540-551`). `all_reduce_flags` returns early when the group's world size
  is 1 (`utils.py:507-517`); with DPA4 on TP4 attn_tp = attn_cp = 1, so these are **not** cross-rank barriers here [FH;
  attn_tp=1 is 2H from tp4/dp4]. Same for `resolve_waiting_queue_bootstrap` (`:711-738`) and the transfer-queue poll
  (`:1353`).
- Requests in `Bootstrapping` never leave the queue with `optimistic_prefill_attempts=0` (`:579-590, 623-631`); a P
  metadata slot (pool = 2 x per-rank MR = 256) is taken in `finalize_bootstrap` (`:513-538`) [FH; sizing per
  debug/p_bootstrap_queue.md].

### 2.3 Batch formation (CPU; `get_next_disagg_prefill_batch_to_run`, `prefill.py:747-781`)
1. `resolve_waiting_queue_bootstrap` (no-op collective, §2.2).
2. `process_prefill_chunk` (`:1570-1616`): under overlap the continuing chunked request's KV send is deferred
   (`req.tmp_end_idx`, `:1595-1600`) to `process_batch_result`.
3. `get_new_batch_prefill` (`managers/scheduler.py:4380`) -> `SchedulePolicy.calc_priority` (`schedule_policy.py:207-262`).
   For shortest-prefill-first it runs `_compute_prefix_matches` over **every waiting request on every batch formation**:
   `prefix_ids = r.origin_input_ids + r.output_ids` (a new Python list of the full prompt, ~120k ints) and a radix
   `match_kv_cache` per request (`:353-373`, list at `:360`), then a sort (`:413-422`) [FH]. With 9.5-18.5 waiting per rank
   (table §1) that is ~1-2M list elements built per batch [2H]. Its share of the ~147 ms/batch get_next time is
   **not measured**.
4. `ScheduleBatch.prepare_for_extend` (`managers/schedule_batch.py:2350+`): host->device copies use pinned memory +
   `non_blocking=True` (lines ~2375-2386 of that function) [FH grep].
5. `dp_attn_adapter.maybe_prepare_mlp_sync_batch` (`prefill.py:777`) -> `prepare_mlp_sync_batch_raw`
   (`managers/scheduler_components/dp_attn.py:586-800`). Under the overlap scheduler the group is `tp_group.cpu_group`
   (gloo) unless `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` (`:676-686`). The exchange is gather-to-rank-0 +
   broadcast over the 4 ranks (`exchange_sync_rows`, `:69-89`), then one `.cpu()` of the gathered tensor (`:306`, a host
   tensor already on the gloo path). **This is cross-rank barrier #1: every rank blocks here until the slowest rank has
   formed its batch.** Its wait is recorded in `sglang:dp_attention_sync_wait_seconds` only when
   `SGLANG_ENABLE_METRICS_DP_ATTENTION=1` (`dp_attn.py:59, 774-791`; `environ.py:489` default False); in s6 all
   `dp_attention_*` counters are 0 over the run [FH metrics deltas].

### 2.4 Launch (`Scheduler.run_batch`, `managers/scheduler.py:5224-5450`)
1. Early send of the device-cached prefix before the forward (`:5243-5251` -> `prefill.py:1618-1657`); it records an event
   on `forward_stream` so the Mooncake worker waits for batch N's writes (`:1652-1656`), not the scheduler [FH].
2. `forward_stream.wait_stream(schedule_stream)` (`:5268-5269`), then `model_worker.forward_batch_generation` = DSPARK
   `_forward_prefill` (`speculative/dspark_components/dspark_worker_v2.py:803-883`):
   - `place_prefill` (`dspark_kv_inject.py:65-82`): pinned `.to(non_blocking=True)` copies [FH].
   - target forward (`target_worker.forward_batch_generation`, CaptureHiddenMode.FULL) -> ModelRunner:
     a. `_prepare_eager_forward_batch` -> `ForwardBatch.prepare_mlp_sync_batch` (`model_executor/model_runner.py:1819-1829`).
        With bounded replay and DP sync it gathers every rank's late-layer row count with a second gloo
        `all_gather_single` over `tp_group.cpu_group` (`model_executor/forward_batch_info.py:1938-1953`). **Cross-rank
        barrier #2, inside run_batch, once per prefill batch.** `global_num_tokens_gpu` is written by a kernel or a pinned
        copy (`:1925-1936`) [FH].
     b. eager forward (no prefill graph): `attn_backend.init_forward_metadata` (`deepseek_v4_backend_hip_radix.py:2181-2195`):
        `_build_forward_metadata` (`:2088-2179`; `max_seq_len` from the CPU `seq_lens_cpu`, `:2105`, host-only) ->
        `_init_forward_metadata_prefill_from_batch` (`:2202-2239`) -> `init_forward_metadata_prefill` (`:1162-1315`: triton
        `ExpandPrefillCausally`, `exact_num_tokens` proven from the CPU length mirror "without a D2H sync", `:1222-1239`);
        then `_build_late_layer_tail_metadata` (`:2241-2309`): `late_layer_tail_layout` uses one pinned `async_h2d`
        (`kernels/ops/attention/dsv4/attn_metadata_kernels.py:462-505`, copy at `:490`) or, for a single-request batch,
        `torch.full/arange(device=)` (no host copy) [FH]; **but `:2266` `torch.tensor(tail_lens_cpu, device=device)` is a
        pageable blocking copy -> host waits for `forward_stream`, i.e. for batch N to finish** (§0 item 4). Called for
        every non-draft extend batch with bounded replay on (`:2190-2195`).
     c. 43 decoder layers eager (DSv4 model: `models/deepseek_v4.py`; late layers on per-request 128-token tails per
        bounded replay). Per layer with DPA + `moe_a2a none`: tokens of all 4 DP ranks are gathered (`all_gatherv`, sizes
        from the CPU `global_num_tokens_cpu`, `layers/dp_attention.py:892-940`) and "the MoE downstream runs on the
        WHOLE `global_tokens` buffer (M = global_tokens.shape[0])" (`:936-940`), then reduce-scatter
        (`SGLANG_DP_USE_REDUCE_SCATTER`, aiter symmetric-memory kernel on HIP, `environ.py:1076-1080`) [FH]. These are
        device collectives = **cross-rank lockstep #3 on the GPU, twice per MoE layer**. Routed experts: aiter `fused_moe`
        MXFP8 act x FP4 weight (`models/deepseek_v4.py:3270-3272`); the p0 log shows the tuple for 32768 tokens as
        "using 2stage default" (untuned) and tuned flydsl kernels for 1..16384 [FH p0 server.log `[aiter] [fused_moe]`
        lines]. How M is bucketed when the gathered buffer is ~62k rows is not checked here (aiter_moe_tuning.md covers
        tuning).
     d. Inside attention, conditional syncs I found (not on the common path for ~120k ISL):
        `layers/attention/dsv4/low_ratio_backend_hip.py:478-488` `_extend_k_slots` (pageable `torch.tensor(...,
        device=)` x2, `int(counts.sum())` D2H, `repeat_interleave` without `output_size`) runs only if some request is
        "identity" (`seq_len // ratio <= index_topk`, `:531-542`) [FH]; `sparse_prefill_utils.py:438-440`
        `self.seq_lens.tolist()` only if `seq_lens_cpu is None` [FH]. OPUS sparse prefill
        (`deepseek_v4_backend_hip_radix.py:3106-3166`) uses CPU mirrors only; it is skipped on the late-layer tail
        (`:3121`) [FH].
   - `self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, ...)` (`dspark_worker_v2.py:834`) is a no-op by default
     (`SGLANG_SPEC_TP_SYNC="init"` = {DSPARK_MEM, DFLASH_MEM}; `spec_tp_sync.py:42, 62, 141-144`; `environ.py:1793`) [FH].
   - draft KV inject (`:869-879`), pinned copies for SWA valid-from (`:852-866`) [FH].
3. Back in run_batch: `copy_done` event; on HIP `batch_result.copy_to_cpu(...)` on the forward stream ("Cross-stream sync
   costs more than the tiny D2H it overlaps", `:5329-5341`) [FH].

### 2.5 Result processing of batch N (`process_batch_result_disagg_prefill`, `prefill.py:1076-1330`)
- `copy_done.synchronize()` (`:1100`) then `next_token_ids.tolist()` (`:1130`) - host waits for N's D2H. Under the order
  in §2.1 this runs after run_batch(N+1), whose `:2266` copy already waited for N, so this wait should be short; measured
  process_batch_result is 103-169 s per rank over ~9,000 batches (~11-19 ms/batch) [FH counter; 2H division].
- KV send per chunk: non-last chunks via `send_kv_chunk(..., end_idx=req.tmp_end_idx)`; last chunk with state tensors
  (`:1257, 1300-1306`; `_send_kv_chunk` `:1686-1978`). With Mooncake `supports_host_tensor_indices = True`
  (`mooncake/conn.py:3615`), page indices go through `async_d2h` into pinned memory plus a recorded event
  (`prefill.py:1729-1745, 1946-1950`; `utils/device.py:639-648`) - **no scheduler-thread sync on the send path** [FH].
- `add_transfer_request` (`mooncake/conn.py:3373-3430`) enqueues to one of `SGLANG_DISAGGREGATION_QUEUE_SIZE` (4,
  `environ.py:813`) FastQueues chosen by `sum(dst session ports) % 4` (`:3405-3410`) [FH].

### 2.6 Transfer worker (threads inside the scheduler process)
- 4 worker threads (`mooncake/conn.py:363-388`) + per-queue executors of `min(max(4, cpu/2//8), 12) // 4` threads
  (`:335-358`). A worker waits on the early-send / indices events with `event.synchronize()` in its own thread
  (`:2800-2811`), converts indices to numpy, builds per-layer `(src, dst, len)` block lists in Python
  (`set_transfer_blocks` / `process_layers`, `:1311-1345`) and issues one `batch_transfer_sync` for all layers
  (`_transfer_data`, `:834-841`). The AMD_GEM overlay keeps this batched path (`gem_overlay.diff:78-79, 88`) [FH].
- These threads share the GIL with the scheduler thread that launches the eager forward. Scheduler process CPU on p0:
  11,612-12,353 CPU-s per rank over ~5,820 s (~2.0-2.1 cores) [FH `scheduler_process_cpu_seconds_total` delta; 2H
  division]. The DP controller of p0 used 5,840 CPU-s (~1 core, busy-poll loop per sglang_pd_code.md §3) [FH]. Whether
  GIL contention lengthens kernel launch is **not measured** (needs `py-spy dump --native` / `py-spy record --gil` on the
  scheduler PID during load).

### 2.7 D side at bootstrap (for completeness; detailed in sglang_pd_code.md §1.4)
D preallocates the whole prompt's KV when it admits the request from the prealloc queue (decode radix off ->
`decode_prefix_len = 0`), then publishes its indices; P computes only after that (`optimistic_prefill_attempts=0`)
[FH sglang_pd_code.md §1.2-1.4; `prefill.py:579-590`]. At c2048 the D transfer queues held ~340-362 requests per engine
while P waiting held ~150-160 per engine (mooncake_retry_knobs.md queue time-average) [FH file]. Effect on P per-batch time:
none on the code path (prealloc is on D); it affects which requests P may batch.

## 3. Every host-device sync and cross-rank barrier on the per-batch P path

| # | where (file:line) | kind | when | blocks |
|---|---|---|---|---|
| B1 | `dp_attn.py:676-686, 69-89, 246-323` MLP-sync gather+broadcast (gloo, tp cpu group, 4 ranks) | cross-rank CPU barrier | every batch formation (also idle ranks) | scheduler thread until slowest DP rank formed its batch |
| B2 | `forward_batch_info.py:1938-1953` late-layer row all_gather (gloo) | cross-rank CPU barrier | every prefill batch, bounded replay on, sync group > 1 | scheduler thread inside run_batch |
| B3 | `dp_attention.py:928-940` all_gatherv + reduce-scatter per MoE layer; dp-lm-head gather | GPU collectives | every layer | GPU lockstep across 4 ranks (step time = slowest rank) |
| S1 | `deepseek_v4_backend_hip_radix.py:2266` pageable `torch.tensor(..., device=)` | host waits for forward_stream (batch N) | every non-draft extend with bounded replay | scheduler thread at start of forward N+1 |
| S2 | `prefill.py:1100` `copy_done.synchronize()` (+ `:1130` `.tolist()`) | host waits for N's D2H | every batch result | scheduler thread; measured ~11-19 ms/batch total in process_batch_result |
| S3 | `dp_attn.py:306` `.cpu()` of gathered info | host copy | every batch formation | none on gloo path (tensor already on host) |
| S4 | `low_ratio_backend_hip.py:478-488` | pageable H2D + `int(counts.sum())` D2H | only if a request is "identity" (short context) | host, per low-ratio layer |
| S5 | `sparse_prefill_utils.py:438-440` `.tolist()` | D2H | only if `seq_lens_cpu is None` | host |
| S6 | `mooncake/conn.py:2800-2811` `event.synchronize()` | host waits | per KV chunk, in a transfer worker thread | that worker thread only (GIL released during the wait is not verified) |
| - | `move_bootstrapped` / `resolve_waiting_queue_bootstrap` / transfer-queue poll all-reduces | would be CPU barriers | every pass | **no-op here** (attn tp/cp world size 1, `disaggregation/utils.py:512`) |
| - | `is_disagg_prefill_batch_result_ready` all_reduce (`prefill.py:1050-1074`) | CPU barrier | only with wait-polling modes | **off** with DSPARK (`:824-836`) |
| - | WAR barrier (`scheduler.py:2114-2125`) | stream wait | | **off** on HIP without unified memory (`managers/utils.py:69-76`) |
| - | DSPARK target TP broadcast (`dspark_worker_v2.py:834`) | collective | | **off** by default (`spec_tp_sync.py:42, 62`) |

Pointers [FH] for every row; "blocks" column is code reading, not a measured duration.

## 4. What the counters can and cannot say about per-batch time

- run_batch ~450 ms/batch and process_batch_result ~11-19 ms/batch [2H from §0 item 3]. With S1 at the start of each
  forward, any host wait for the previous batch lands inside run_batch, so a large run_batch share is what S1 predicts
  [2H inference]. The same counter share would also result if eager kernel launch of one DSv4 prefill forward (target +
  DSPARK draft inject) took most of a batch on the CPU. The counter cannot distinguish the two.
- If S1 is where the host waits, the GPU is idle from the end of batch N until batch N+1's first kernel: the rest of
  `init_forward_metadata` after `:2266` plus launch latency [2H]. The scheduler's get_next_batch (~147 ms/batch, incl.
  B1) and process_batch_result run while batch N+1 is on the GPU, and are hidden only if N+1's GPU time exceeds them plus
  the launch of N+1 [2H]. None of these durations is measured.
- Differential (not an A/B): bounded replay OFF (PD-A, MoRI, c256) -> process_batch_result 70% / run_batch 14%; bounded
  replay ON (s6, Mooncake, c1536) -> run_batch 70% / process_batch_result ~3% [FH both counters]. Bounded replay is one of
  several differences (transport, load, layout), so this does not isolate S1.
- vLLM P for comparison: full-chunk cadence ~358-361 ms with 102-106 ms spent inside `execute_model` per full step
  (steplog `cpu_ms`, defined as "time spent inside execute_model", `instr/vpd_steplog.py:10-11`) [FH], under async
  scheduling ("Disabling NCCL for DP synchronization when using async scheduling", R5 prefill.log) [FH]. SGLang's
  `run_batch` (~450 ms/batch) is not the same measurement (it includes any host wait inside the forward).

## 5. vLLM prefill step, contrasted (code + R5 repro)

| aspect | vLLM P (llying R5/R14) | SGLang P (s6) | pointer |
|---|---|---|---|
| parallel | DP2 x TP1, MoE TP over 2 ranks (AG+RS) | TP4 DPA4 EP4, `moe_a2a none`, gatherv + RS, MoE on the gathered buffer | vllm_pd_code.md §1.2, G15; `dp_attention.py:936-940` [FH] |
| per-step DP sync | `coordinate_batch_across_dp` -> one `all_reduce` (gloo under async scheduling) | B1 (gather+broadcast) + B2 (late rows all_gather) per batch | `vllm/v1/worker/dp_utils.py:57-75, 150-188, 190+`; §3 [FH] |
| CPU/GPU overlap | async scheduling, depth 2 (`async_scheduling_depth` default 2) | overlap loop, <=2 forwards in flight; S1 host sync at forward start with bounded replay | `vllm/config/scheduler.py:270-277`; `prefill.py:949`; §3 [FH] |
| sync policing | `VLLM_GPU_SYNC_CHECK=warn|error` debug gate reports GPU<->CPU syncs on the step thread; DP code marks allowed syncs with `gpu_sync_allowed()` | none found | `vllm/utils/gpu_sync_debug.py:369-394`; `vllm/envs.py:97, 713`; `dp_utils.py:163-166` [FH] |
| bounded replay | ON, eager prefill steps (`DecoderReplayLayers`) | ON (`--enable-decoder-swa-bounded-replay`) | `vllm/models/deepseek_v41/amd/model.py:713-753`; server_args [FH]. vLLM's replay metadata path was not read for syncs (open) |
| graphs | eager prefill (`VLLM_USE_BREAKABLE_CUDAGRAPH=1`) | eager (`cuda_graph_backend_prefill disabled`) | vllm_pd_code.md §1.2; server_args [FH] |
| routed MoE | a4w4 | a8w4, 32768-token tuple untuned | BASELINE §2; p0 log [FH] |
| KV send | whole request after P finishes (D pulls, 1 NIC, 10 sender threads) | per chunk after each forward, 4 queues by dst port sum, batched per chunk | vllm_pd_code.md §1.3; §2.5-2.6 [FH] |
| step cadence (16k) | 358-361 ms | ~518 ms per batch (all batches, mean 15.6k new tok) | §0 [FH] |

## 6. Open questions and the measurement that settles each

1. **How long is the GPU idle per prefill batch, and where?** A torch-profiler (or rocprofv3 kernel-trace + HIP API)
   capture of one P rank over ~20 batches in steady load (c1536), showing: gap between batch N's last kernel and N+1's
   first kernel; host time blocked in `hipMemcpy`/`hipStreamSynchronize` at `deepseek_v4_backend_hip_radix.py:2266`;
   kernel-launch density during the forward (CPU-bound launch shows as short kernels separated by gaps).
   Cheaper first step: `py-spy dump --native` sampling (e.g. 200 samples) of one P scheduler PID; fraction of samples in
   `BusyWaitSignal`/`hipMemcpy*` under `init_forward_metadata` vs in Python launch frames.
2. **Is S1 worth removing?** A/B with `:2266` replaced by `async_h2d(tail_lens_cpu, dtype=torch.int32, device=device)`
   (the helper the same file family already uses, `utils/device.py:618-622`), same servers, compare P batches/s per rank
   and `run_batch` vs `process_batch_result` seconds. No prediction is made here.
3. **How much does B1 cost?** Re-run with `SGLANG_ENABLE_METRICS_DP_ATTENTION=1` and read
   `sglang:dp_attention_sync_wait_seconds` plus `dp_attention_token_imbalance_ratio` / `dp_attention_pairs_total` (context
   imbalance across the 4 ranks) per batch.
4. **How much of get_next_batch (~147 ms/batch) is shortest-prefill-first matching** (`schedule_policy.py:353-373`) vs B1
   vs `prepare_for_extend`? py-spy record of the scheduler thread, or an A/B with `--schedule-policy fcfs` reading
   `scheduler_stage_seconds_total{category="get_next_batch_to_run"}` per batch (policy also changes which requests batch
   together, so read both the stage time and batches/s).
5. **GIL contention from Mooncake transfer workers** (4 threads + executors in the scheduler process): `py-spy record --gil`
   or `--idle` on a P scheduler PID; compare launch time per batch at low vs high transfer load.
6. **MoE shape:** what M does `fused_moe` see per layer under gatherv (~62k rows?) and which tuned/default kernel does it
   pick? Log the actual `fused_moe` input shape once per step (or read a profiler trace). Tuning itself: aiter_moe_tuning.md.
7. **The larger factor is outside this lens:** uncached tokens per request 11.1k vs ~5.0k (§0 item 2). Settles with the
   router / radix / host-tier lenses (L1, L2 Q1, L8).
