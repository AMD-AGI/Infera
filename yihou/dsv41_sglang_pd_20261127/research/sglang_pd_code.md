# SGLang PD code path (sglang 6be0d75ae) for DeepSeek-V4.1-Flash, plus a time split of our PD-A run

Lens b of the 2026-11-27 SGLang-PD research. Written 2026-11-27. Evidence tags: [FH] = I read the code, data file or
official page at the given pointer; [2H] = second-hand or inferred. Nothing here was run on a GPU.

## 0. Sources and how to read the pointers

- Code: full `python/sglang/srt` + `sgl-model-gateway` of commit `6be0d75ae060699396a6cab5f356ef499b90de5a`
  (2026-11-11), extracted read-only with `git -C /home/yihou/dev/git.16-19/sglang archive 6be0d75ae ...` into
  `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/debug/sglang_6be0d75/`.
  The partial copy at `yihou/dsv41_vllm_pd_20261119/source/sglang_6be0d75/` is byte-identical for the files it has
  (`cmp` on decode.py, prefill.py, mori/conn.py, server_args.py) [FH]. All `file:line` below are relative to
  `python/sglang/srt/` unless they start with `sgl-model-gateway/`.
- Run data (our PD-A screen, the 136,868 point): openai NFS
  `/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/s3a10-p4d4-c256/{p0,d0}/server.log, cmd.txt` and
  `.../runs/s3a10f-p4d4-c256/bench/{benchmark.log,metrics_before_{0,1}.txt,metrics_after_{0,1}.txt}`
  (`_0` = prefill :6100, `_1` = decode :6200). Parsers: `debug/scripts/{prom_delta,prom_agg,sgl_log_bins}.py`.
- Windows used: AIPerf warmup 01:06:40-01:23:34, profiling 01:23:34-01:43:34 (benchmark.log lines 370, 443, 890) [FH].
  Prometheus deltas span the dump times 01:04 -> 01:46 (file mtimes), i.e. ~2520 s incl. warmup and drain
  (the P scheduler stage counters sum to 10,081 s over 4 ranks = 2,520 s/rank) [FH]. Log bins use 01:24-01:44.

## 1. Request path, end to end

### 1.1 Router (sgl-model-gateway, launched as `sglang_router.launch_router --pd-disaggregation`)
- `execute_dual_dispatch_internal` sends the prefill request and the decode request **concurrently** from one handler
  task (`tokio::select!` over both futures) [FH sgl-model-gateway/src/routers/http/pd_router.rs:680-800].
- Bootstrap fields are injected per request: `bootstrap_host/port` of the chosen prefill worker and a random
  63-bit `bootstrap_room` [FH pd_router.rs:253-314; pd_types.rs:60-63].
- With `--dp-aware` every engine is registered once per DP rank; the worker adds `data_parallel_rank` to the body
  [FH sgl-model-gateway/src/core/worker.rs:1090-1118], and the decode body also gets `disagg_prefill_dp_rank`
  (the prefill worker's rank) [FH pd_router.rs:316-337, 750-753].
- Optional `--decode-dispatch-limit N`: per-prefill-worker semaphore that delays choosing/sending the decode leg
  [FH sgl-model-gateway/src/routers/http/decode_gate.rs; router_args.py:403-407]. Not set by us or by IX.
- Engine side: `maybe_external_dp_rank_routing` sends to the router-chosen rank whenever `routed_dp_rank` is set;
  `--load-balance-method follow_bootstrap_room` (`room % dp`) is only the fallback
  [FH managers/data_parallel_controller.py:853-890].
- Policies we use: prefill `cache_aware`, decode `round_robin`. IX disagg c192+/c256 overrides use decode
  `power_of_two` with `SGLANG_ROUTER_P2C_LOAD_METRIC=least_requests`
  [FH notes/ix/dsv4_sgl_disagg/disagg-umbp-dspark.yaml:505-511; sgl-model-gateway/src/policies/power_of_two.rs:15-39].

### 1.2 Prefill server (disaggregation_mode=prefill)
Queues, in order: **bootstrap queue -> waiting queue -> running/chunked batch -> inflight (transfer) queue**.
- Intake: `PrefillBootstrapQueue.add` creates a KV sender per request and parks it in the bootstrap queue
  [FH disaggregation/prefill.py:496-559].
- `move_bootstrapped` polls all senders each loop. A request in state `Bootstrapping` (decode has not yet sent its
  destination indices) is released to the waiting queue only if `can_prefill_before_bootstrap`, i.e.
  `optimistic_prefill_attempts > 0` or policy `prefill_complete` [FH prefill.py:579-590, 623-634]. In our run
  `optimistic_prefill_attempts=0` (server_args in p0/server.log) [FH], so **a prefill forward starts only after the
  decode side has preallocated KV and sent metadata** (state `WaitingForInput`, prefill.py:635-645). A metadata-buffer
  slot is also required (pool = 2 x max_running_requests per rank, managers/scheduler.py:1705-1709) [FH].
- Scheduler loop: overlap loop `event_loop_overlap_disagg_prefill`, at most 2 forwards in flight
  (`len(self.result_queue) < 2`) [FH prefill.py:892-1048, 949]. The "poll while waiting" options
  (`SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING`, `SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING`,
  `SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING`) require `spec_algorithm.is_none()`
  [FH prefill.py:824-876; environ.py:770-774]; with DSPARK on the prefill server they are off, so intake, the
  bootstrap poll and the transfer-queue poll run once per loop pass, after `process_batch_result`, which itself
  waits on `copy_done.synchronize()` [FH prefill.py:1100].
- Batch build: `get_next_disagg_prefill_batch_to_run` -> `get_new_batch_prefill` -> DP-attention MLP-sync
  (`dp_attn_adapter.maybe_prepare_mlp_sync_batch`) [FH prefill.py:747-781]. Chunk size is divided by attn-DP:
  65536/4 = 16384 tokens per rank per forward [FH arg_groups/parallel_hook.py:342-352; p0 log
  "chunked prefill size is adjusted from 65536 to 16384"]. DP attention also multiplies
  `schedule_conservativeness` by 0.3 [FH parallel_hook.py:330-335].
- KV send granularity: **per chunk, after that chunk's forward, not per layer**. Non-last chunks are sent from
  `process_batch_result` (overlap) with `end_idx=req.tmp_end_idx`; the last chunk is sent with `last_chunk=True`
  [FH prefill.py:1257, 1300-1306, 1570-1616]. A cached prefix can be sent early before the forward
  (`SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX`, default True) [FH prefill.py:1618-1657; environ.py:831].
  State tensors (SWA window, DSA/indexer tail, DSV4 request state, request row) ride only the final segment
  [FH prefill.py:1747-1900, 1929-1978].
- Inflight (transfer) queue: polled by `process_disagg_prefill_transfer_queue`; on `Success` the request is
  finished, its **prefill KV is released only now** (`request_retirer.release`), and the metadata slot is freed
  [FH prefill.py:1337-1467, 1420]. So prefill KV occupancy = running + inflight.
- PD prefill does not use `--enable-prefill-delayer` / `--prefill-decode-interval` in our launcher (they are
  colocated knobs in #5034) [FH scripts/sgl/s3_pd_lib.sh:94-95; s2_ix5034_c256.sh:31-33].

### 1.3 KV transfer
What is sent [FH prefill.py:353-494; disaggregation/utils.py:1809-1862; mem_cache/deepseek_v4_memory_pool.py:1402-1470]:
- KV regions = DSv4 compression-ratio buckets (C4 KV, C4 indexer, C128 KV; plus a rope region under
  `SGLANG_DSV4_UNIFIED_KV_FP8`) for target and, appended, the DSpark draft KV; state entries per
  `storage.wire_entries()` (SWA or SWA_RING, DSA/DSA_TAIL, DSV4_REQUEST_STATE, REQUEST_ROW, ...); aux metadata
  (first token, DSpark seed) via `MetadataBuffers`.
- Our run used the non-unified pools: P log `DSV4 memory calculation: unified=False, unified_fp8=False,
  bytes_per_full_token=1673.31, swa_fixed=107.80 GB, full_token=27209472` [FH p0/server.log].
- Range sent: from `decode_prefix_len` to the end of the prompt. With decode radix cache disabled (default for
  decode; "Radix cache is disabled for decode server" in d0 log) `decode_prefix_len = 0`
  [FH arg_groups/pd_disaggregation_hook.py:98-127; prefill.py:523-538], so **every turn ships the whole prompt
  KV, even when prefill only computed the uncached suffix**.

MoRI backend (what PD-A used) [FH disaggregation/mori/conn.py]:
- Prefill side: `SGLANG_MORI_TRANSFER_SHARDS` (default 8) synchronous worker threads per rank, request -> shard by
  `room % shards` (line 827). Each worker takes a chunk, waits on its CUDA event, submits, then **blocks until that
  chunk's RDMA completes** (`engine.wait_all`, poll 1000 ms SLA tick) before taking the next one
  (lines 536-579, 624-663, 766-783; environ.py:1005-1011). Env comment: shards are "the bound on outstanding
  (posted-but-not-completed) transfers" [FH environ.py:1002-1005].
- Submission is a per-layer loop of `batch_write` over contiguous runs (lines 1400-1434 MLA path, 1421/1449);
  state via `send_state`, aux via ZMQ TCP unless `SGLANG_MORI_SEND_AUX_RDMA=1` (lines 1544-1628; environ.py:989).
- IOEngine RDMA backend: `SGLANG_MORI_QP_PER_TRANSFER` (4), `SGLANG_MORI_POST_BATCH_SIZE` (-1 auto),
  `SGLANG_MORI_NUM_WORKERS` (4), poll mode POLLING (lines 453-497; environ.py:992-1001).
- Decode side: one decode thread + heartbeat thread (lines 1011-1046).
Mooncake backend [FH disaggregation/mooncake/conn.py]:
- `SGLANG_DISAGGREGATION_QUEUE_SIZE` (default 4) FastQueues, each with one worker thread and a thread pool of
  `min(max(4, cpu/2//8), 12) // queue_size` (lines 335-397); a request goes to queue
  `sum(dst session ports) % queue_size` (lines 3402-3406), so all traffic to one decode destination is serialised on
  one queue. Transfers use `batch_transfer_sync` (lines 839, 2027).
Deferred release on failure: decode holds an aborted request's KV until prefill acks or 30 s
(`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE[_TIMEOUT]`) [FH environ.py:836-841].

### 1.4 Decode server (disaggregation_mode=decode)
Queues, in order: **prealloc queue -> transfer queue -> waiting queue -> running batch** (+ retracted queue).
- `DecodePreallocQueue.add` creates a receiver; the prefill DP rank comes from `disagg_prefill_dp_rank` (router) or
  a cache; otherwise a blocking HTTP `query_prefill_dp_ranks` may run inside the scheduler loop (prefetched one
  cycle ahead) [FH disaggregation/decode.py:1106-1157, 1181-1199, 1529-1636].
- `move_preallocated` (FIFO) stops at the first request that does not fit: metadata slots, req-pool rows, then the
  token budget [FH decode.py:1638-2015, 1754, 1778, 1874]. Budget = available tokens minus
  max(`num_reserved_decode_tokens` (512) x active requests, largest running request's remaining
  `min(max_new_tokens, 4096)`), minus retracted demand [FH decode.py:630-640, 2667-2808; environ.py:695].
- Req-pool rows: per-rank `max_running_requests // attn_dp` (+1 pad) [FH mem_cache/kv_cache_configurator.py:3151-3154];
  extra rows for in-transfer requests default to 0 when per-worker MR > 32 [FH pd_disaggregation_hook.py:129-143].
  With MR 256 / DP4 that is 64 rows per rank shared by running + transfer + prealloc (d0 log: `max_running_requests=64`,
  server_args `disaggregation_decode_extra_slots: 0`) [FH].
- Destinations are published one loop later under overlap (`SGLANG_ENABLE_DISAGG_DECODE_DEFERRED_PUBLISH`, default
  True) to avoid a D2H readback behind the forward [FH decode.py:2017-2070; environ.py:842-844].
- `process_decode_queue` each pass: deferred releases, publish, resume retracted, **no new preallocation while any
  request is retracted**, then (every `disaggregation_decode_polling_interval`, default 1) prealloc + poll transfers
  [FH decode.py:4497-4547, 4520]. Arrived requests go to `waiting_queue`, then into a "prebuilt" batch merged into
  the running batch, capped by `min(req_to_token_pool.size, max_running_requests)` [FH decode.py:4341-4420, 4366].
- Overlap decode loop [FH decode.py:4069-4144]. Spec decode DSPARK with
  `--speculative-dspark-block-size 5` -> `speculative_num_draft_tokens 6` (server_args in log) [FH].
- DSv4.1 + PD + DSpark requires static ragged verify, Mooncake/NIXL/MoRI, DCP=1, CP=1 on decode
  [FH arg_groups/deepseek_v4_hook.py:438-463]. `--enable-decoder-swa-bounded-replay` auto-resolves to False for PD
  on ROCm ("PD on ROCm has not been run with it") [FH deepseek_v4_hook.py:503-519; both logs "resolved to False"].

## 2. Every queue and how to observe it

| queue | role | Prometheus (`/metrics`, needs `--enable-metrics`) | log field | stage histogram `sglang:per_stage_req_latency_seconds{stage=}` (interval measured) |
|---|---|---|---|---|
| bootstrap | P | `sglang:num_prefill_bootstrap_queue_reqs` | `#bootstrap-req` (Prefill batch) | `prefill_bootstrap` = bootstrap-queue entry -> waiting-queue entry |
| waiting | P | `sglang:num_queue_reqs`; `sglang:queue_time_seconds` (waiting entry -> first forward) | `#queue-req`, `#pending-token` | (`prefill_waiting` not exported) |
| forward / chunks | P | `sglang:prefill_effective_tokens_total`, `sglang:cached_tokens_total` | `#new-seq`, `#new-token`, `#cached-token`, `input throughput` | `prefill_forward` (last forward entry -> prefill finished), `chunked_prefill` (per chunk) |
| inflight (transfer) | P | `sglang:num_prefill_inflight_queue_reqs`; `sglang:kv_transfer_{latency_ms,speed_gb_s,total_mb}` | `#inflight-req`, `#optimistic-req` | `prefill_transfer_kv_cache` = transfer-queue entry -> transfer done |
| prealloc | D | `sglang:num_decode_prealloc_queue_reqs`; `sglang:kv_transfer_{bootstrap,alloc}_ms`; `sglang:pending_prealloc_token_usage` | `#prealloc-req` | `decode_prepare`, `decode_bootstrap` = prealloc entry -> transfer-queue entry |
| transfer | D | `sglang:num_decode_transfer_queue_reqs`; `sglang:prealloc_{full,window,swa}_token_usage` | `#transfer-req`, `pre-allocated usage` | `decode_transferred` = transfer-queue entry -> KV arrived |
| waiting | D | `sglang:num_queue_reqs` | `#queue-req` (Decode batch) | `decode_waiting` = arrived -> first decode forward |
| running | D | `sglang:num_running_reqs`, `sglang:gen_throughput`, `sglang:full_token_usage`, `sglang:spec_accept_length` | `#running-req`, `full token usage`, `accept len`, `gen throughput (token/s)`, `cuda graph` | — |
| retracted | D | `sglang:num_retracted_reqs`, `sglang:num_retracted_requests_total` | `#retracted-req` | — |
| failures | P/D | `sglang:num_transfer_failed_reqs_total`, `sglang:num_bootstrap_failed_reqs_total`, `sglang:num_decode_deferred_kv_release_reqs`, `sglang:decode_deferred_kv_release_seconds` | ERROR lines "Prefill transfer failed" / "Decode transfer failed" | — |
| scheduler CPU | P/D | `sglang:scheduler_stage_seconds_total{category}` (recv_requests, process_input_requests, get_next_batch_to_run, process_queue, run_batch, process_batch_result, sanity_check_cache, idle, other), `sglang:scheduler_idle_seconds_total`, `sglang:scheduler_process_cpu_seconds_total`, `sglang:process_cpu_seconds_total{component}` | — | — |

Pointers [FH]: metric names observability/metrics_collector.py:380-1160 (queue gauges 623-746, queue_time 888,
per_stage 935-941, stage seconds 1127-1136); stage intervals observability/req_time_stats.py:210-250, 837-956,
1094-1147; log lines managers/scheduler_components/metrics_reporter.py:756-772 (Prefill batch) and 956, 1015-1036
(Decode batch, printed every `decode_log_interval`=40 forwards). Per-stage observation flags: only stages with
`metrics_is_observed=True` are exported (req_time_stats.py:138-250).

## 3. Time split of our PD-A run (s3a10, FAST 1200 s screen, c256, MoRI ionic_0..3)

Per-request means over the Prometheus window (~11.4k requests, ~10.8k of them in the profile phase) [FH metrics_*]:

| segment | mean | source |
|---|---|---|
| P bootstrap queue | 0.152 s | P `prefill_bootstrap` 1726 s / 11,379 |
| P waiting queue (to first forward) | 6.63 s | P `queue_time_seconds` 75,483 s / 11,384 |
| P forward (all chunks) | 2.35 s | P `prefill_forward` 26,731 s / 11,383 |
| P inflight (KV transfer) | 0.797 s | P `prefill_transfer_kv_cache` 8,792 s / 11,032; `kv_transfer_latency_ms` mean 800 |
| D prealloc (decode_bootstrap) | 0.048 s | D 550 s / 11,379; `kv_transfer_alloc_ms` mean 48 |
| D transfer queue (`decode_transferred`) | 10.1 s | D 111,502 s / 11,032 |
| D waiting -> first decode forward | 0.0002 s | D `decode_waiting` |

The P segments (0.15 + 6.63 + 2.35 + 0.80 = 9.9 s) add up to about the D transfer-queue time (10.1 s) [FH arithmetic].
D-side `sglang:time_to_first_token_seconds` mean 12.3 s, e2e mean 21.7 s; P e2e mean 12.8 s [FH metrics_after_*].

Queue depths, log-line means per rank, profile window 01:24-01:44 [FH sgl_log_bins.py on server.log]:
- P: `#queue-req` 2.1, `#bootstrap-req` 0.09, `#inflight-req` 3.9, `#running-req` 0, `#new-seq` 2.9 per batch,
  `#new-token` 12.4k per batch (cap 16,384), `#cached-token` 274k per batch, input throughput 16.4k tok/s per rank.
- D: `#running-req` 18.4 (row cap 64), `#transfer-req` 7.7, `#prealloc-req` 0, `#queue-req` 0, `#retracted-req` 0,
  full token usage 0.17 (pool 27.68M tokens/rank), accept len 3.51, cuda graph True, gen throughput 2,188 tok/s per rank.
Token mix: P prompt 1.488e9 tokens, cached 1.368e9, uncached 1.20e8 (mean 10.5k per request); prompt mean 130.7k
tokens [FH P metrics]. KV transfer mean 225.2 MiB per request (`kv_transfer_total_mb`, MiB per
observability/req_time_stats.py:1042), the same order as 130.7k tokens x 1673.31 B/token [FH].
Scheduler time split (all 4 ranks, ~2520 s each) [FH `scheduler_stage_seconds_total`]:
- P: process_batch_result 7048 s (70%), run_batch 1433 s (14%), get_next_batch 1285 s (13%), idle 128 s (1.3%).
- D: process_batch_result 4303 s (43%), get_next_batch 3411 s (34%), idle 943 s (9.4%), process_queue 414 s (4.1%),
  run_batch 396 s, recv_requests 285 s.
- DP controller process CPU: 2533 s (P) and 2536 s (D) over the ~2520 s window [FH `process_cpu_seconds_total`];
  its loop is a non-blocking `zmq` recv with no sleep [FH managers/data_parallel_controller.py:910-918].

Failures [FH p0/server.log, metrics]: 351 prefill transfer failures, **all on P DP1**, all
"KV transfer failed: Work Request Flushed Error", continuous from 01:33:26 to 01:43:38 (first 01:33:26, ~40/min
after), i.e. the second half of the profile window. D shows 376 failed transfers and 376 deferred KV releases with
mean hold 30.2 s (= the 30 s timeout). The cause of the first failure on DP1 is not in the log lines I grepped
(open question 2).

## 4. Our launch vs #5034 colocated vs IX SGLang disagg recipe

Ours: `scripts/sgl/s3_pd_lib.sh` + `s3_pd_a_p4d4.sh`, actual argv in `runs/s3a10-p4d4-c256/{p0,d0}/cmd.txt` [FH].
#5034: `scripts/sgl/s2_ix5034_c256.sh:28-35` [FH]. IX disagg: `notes/ix/dsv4_sgl_disagg/disagg-umbp-dspark.yaml`
(DeepSeek-V4-**Pro**, multi-node 1P1D, 8+8 GPUs at c192+) [FH].

| knob | #5034 colocated (4 GPU) | ours PD-A P (GPUs 0-3) | ours PD-A D (GPUs 4-7) | IX disagg c256 (P / D, 8+8 GPU, V4-Pro) |
|---|---|---|---|---|
| parallel | TP4 DPA4 EP4, dp-lm-head, local-control-broadcast | same | same | TP8 DP8 EP8 megamoe a8w4 / TP8 DP8 (EP1 baseline MoE) |
| MoE a2a | none (+SHARED_EXPERT_TP1, DP gatherv/reduce-scatter env) | same | same | P megamoe (`MORI_SHMEM_MODE=STATIC_HEAP`, gatherv/RS off) / D gatherv/RS on |
| mem-fraction-static | 0.85 | 0.85 | 0.85 | 0.92 / 0.92 |
| chunked-prefill-size | 65536 (16384/rank) | 65536 (16384/rank) | default (4096/rank, log) | 65536 (8192/rank) / — |
| max-running-requests | 256 | 256 | 256 (64/rank) | 512 / 512 ("2x CONC") |
| cuda graph decode | max-bs 128 | (128, unused) | max-bs 64 | — / explicit `cuda-graph-bs-decode` list |
| prefill cuda graph | disabled | disabled | disabled | `disable-cuda-graph: true` on P |
| schedule-policy | shortest-prefill-first | shortest-prefill-first | fcfs | default |
| prefill delayer / interval | `--enable-prefill-delayer`, watermark 0.85, `--prefill-decode-interval 40` | not set | not set | not set |
| decoder SWA bounded replay | on | auto -> False (ROCm PD) | auto -> False | not set |
| swa-prefix-tails / swa-full-tokens-ratio | 12288 / default (0.8) | 12288 / 0.8 | 12288 / 0.8 | — / 0.15 |
| DSpark | block 5 (6 draft tokens), SIMULATE_ACC_LEN 3.51 | same | same | block 3, num-draft-tokens 4 |
| KV layout | default (log: unified=False) | same | same | `SGLANG_DSV4_UNIFIED_KV_FP8=1`, `SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton`, page-size 256, fp8_e4m3 |
| load-balance-method | total_requests | follow_bootstrap_room (+FORCE_QUERY_PREFILL_DP_RANK=1) | same | round_robin |
| router | cache_aware, dp-aware | prefill cache_aware, decode round_robin, dp-aware | | consistent_hashing + decode power_of_two (P2C least_requests), dp-aware |
| transfer | — | MoRI, ionic_0..3, QP_PER_TRANSFER 4, NUM_WORKERS 4, `MORI_IO_QP_MAX_SEND_WR=16384` | same | MoRI, 8 rdma devices, `MORI_IO_QP_MAX_SEND_WR=32767` |
| optimistic prefill / prefix store | — | 0 / none | — | P: UMBP external linker + `optimistic-prefill-attempts 2`, `enable-cache-report` |
| stream-interval / tokenizer workers | 1 / 2 | 1 / 2 | 1 / 2 | 20 / 8 |
| PD timeouts | — | BOOTSTRAP/WAITING 3600 | same | same + `SGLANG_HEALTH_CHECK_TIMEOUT=600` |

Notes [FH]: IX env `SGLANG_ENABLE_SPEC_V2` and `SGLANG_DISAGGREGATION_NUM_PRE_ALLOCATE_REQS` do not occur anywhere in
6be0d75 `python/sglang/srt` (grep), so they are inert on our image. In 6be0d75 optimistic prefill is gated only by
PP and HiCache mode, not by the external linker (arg_groups/serving_hook.py:520-556), unlike the IX recipe comment.

## 5. Code-level items that can cap PD throughput (each is a code fact; the throughput effect is unmeasured unless a number is given)

1. Prefill waits for decode preallocation before computing (optimistic_prefill_attempts=0)
   [prefill.py:579-590, 623-645]. Measured cost here small: P bootstrap 0.15 s, D prealloc 0.048 s.
2. Full-prompt KV shipped every turn because decode radix is off (decode_prefix_len=0)
   [pd_disaggregation_hook.py:98-127; prefill.py:523-538]. Measured 225 MiB and 0.80 s mean per request, P inflight
   3.9/rank; P keeps the request's KV until the transfer finishes [prefill.py:1420].
   `--disaggregation-decode-enable-radix-cache` exists (EXPERIMENTAL with DP attention, allowed with DSPARK)
   [arg_groups/fields/disagg.py:91-94; pd_disaggregation_hook.py:99-119].
3. KV transfer starts after each chunk's forward, not per layer; the last chunk's KV + all state go after the last
   forward [prefill.py:1257, 1300-1306, 1929-1978].
4. MoRI: per shard, submit then block until completion before the next chunk (8 shards per rank by default)
   [mori/conn.py:536-579, 624-663, 766-783, 827; environ.py:1005-1011]; per-layer submit loop [mori/conn.py:1400-1434].
5. Mooncake: one serial queue per destination session group, 4 queues by default [mooncake/conn.py:335-397, 3402-3406].
6. With DSPARK on P, intake / bootstrap poll / transfer-queue poll happen once per loop pass, after a blocking
   `copy_done.synchronize()` [prefill.py:824-876, 1100]. P stage time: process_batch_result 70%.
7. Decode rows: 64/rank shared by running + transfer + prealloc (extra_slots 0) [pd_disaggregation_hook.py:129-143;
   kv_cache_configurator.py:3151-3154]. Measured use 18.4 + 7.7 = 26 of 64.
8. Decode admission reserves 512 tokens per active request and blocks all new preallocation while any request is
   retracted [decode.py:2719-2724, 4520]. Measured: prealloc queue 0, no retractions.
9. D scheduler CPU: get_next_batch 34% + process_batch_result 43% of loop time; stream_interval 1 (IX uses 20).
10. DP controller busy-poll ~1 core per engine [data_parallel_controller.py:910-918; process CPU 2533 s / 2520 s].
11. Decode can block on an HTTP `query_prefill_dp_ranks` when the router does not supply the prefill rank
    [decode.py:1575-1636]; dp-aware router supplies it [pd_router.rs:316-337].
12. A broken RDMA rail fails every transfer of that P rank until restart (351 x "Work Request Flushed Error" on P DP1),
    and each failure holds decode KV 30 s [environ.py:840-841; D `decode_deferred_kv_release_seconds` mean 30.2 s].

## 6. Open questions (with the measurement that would answer them)
1. Where does the P waiting time (6.6 s mean, queue 2.1/rank) come from: forward rate vs arrival rate? Measure P
   forward time per batch (`run_batch` + GPU time via `forward_execution_seconds_total`, which was not in the dump)
   against arrival rate per rank, or rerun with one more P rank (P:D ratio change) and compare `queue_time_seconds`.
2. What started the DP1 rail failure at 01:33:26? Read the first non-flushed MoRI/ionic error on P DP1 and D DP1
   (`grep -n "01:33:2" p0/server.log d0/server.log` without the "Flushed" filter, and `dmesg`/ionic counters).
3. How much of the 136,868 score is lost to the DP1 failures (half the profile window)? Rerun the same config and
   compare per-rank `kv_transfer_*_count` and the score.
4. Does decode radix (`--disaggregation-decode-enable-radix-cache`) cut `kv_transfer_total_mb` toward the uncached
   10.5k tokens/request and lower P inflight occupancy, and what does it cost in D KV usage? Needs an A/B.
5. Is MoRI shard-serial completion visible in `prefill_transfer_kv_cache` (0.80 s mean) vs the RDMA time of 225 MiB?
   Needs per-chunk submit/complete timestamps (MoRI debug log) or an A/B on `SGLANG_MORI_TRANSFER_SHARDS`.
6. Effect of optimistic prefill (`--optimistic-prefill-attempts N`), prefill delayer, decode `stream-interval`, and
   unified fp8 KV on this workload: each needs its own A/B; none was run.
