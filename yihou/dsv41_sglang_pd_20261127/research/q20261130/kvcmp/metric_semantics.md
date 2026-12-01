# KV metric semantics: SGLang PD vs vLLM PD (DSv4.1-Flash, MI355X) — what each number really measures

Date 2026-11-30. Scope: PD disaggregation only; prefill (P) and decode (D) engines read separately.
Tags: [FH] = read by me in the cited code line / log line / file; [2H] = arithmetic or inference from [FH] values (formula shown).
Token-hit definitions are in `../q6_cache_hit.md` and are reused here, not redone.

Sources (pinned):
- SG = SGLang image source 6be0d75ae060699396a6cab5f356ef499b90de5a, read from
  `yihou/dsv41_sglang_pd_20261127/debug/sgl6be/python/sglang/srt/` (byte-identical to `git -C ../sglang show 6be0d75ae:python/sglang/srt/<f>`
  for metrics_collector.py and metrics_reporter.py, checked with diff) [FH].
- VS = vLLM source `yihou/dsv41_vllm_pd_20261119/source/vllm` HEAD 7a62ca0. The reference image is
  `v0.34.0rc1.dev897+g9c1d45c21` (prefill.log:40); VS is not commit-identical to the image (q1_umbp.md §a.4). Its metrics are served by the
  Rust frontend (`prefill.log:32` "Launching Rust frontend ... vllm-rs"), which copies the Python `SchedulerStats` fields 1:1
  (VS `rust/src/engine-core-client/src/metrics.rs:362-396`) [FH], so the scheduler-side Python definitions below apply.
- KB = agent_sys knowledge clone `~/.cache/infera-agent-sys/knowledge` (local branch, sync failed; read as is), handoffs
  `pdx-measurement-discipline` (§metric-semantics), `pdx-kv-transfer` (§transfer-metric-semantics), `pdx-hicache` (watchout),
  `pdx-bottleneck-localization` (watchout), `pdx-decode-kv-capacity`; same text in `~/.claude/skills/pd-agentx-tuning/handoffs/`.
- Data: SGLang r22 = crusoe `runs/s12-v3120r22-p3log-c768f` (P4D4 c768, P DPA4 + D DPA4) and its aiperf export
  `runs/s12-v3120r22-p3log-c768f-c768/bench/aiperf_artifacts/server_metrics_export.csv` (copied to `scratch/sgl_r22_sme.csv`);
  vLLM ref = `llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544` (1P1D, P DP2 + D DP2, c640) and its
  `agentx-c640/result/conc_640/aiperf_artifacts/server_metrics_export.csv` (copied to `scratch/vllm_ref_sme.csv`).
  Aggregation helpers: `scratch/sme_gauges.py`, `scratch/sme_counters.py`. aiperf gauge columns (avg/p50/max) are statistics over the
  scrapes in its profiling window; counter `total` = delta over that window. aiperf's scrape interval was not read (not established).

## 0. Answer in five lines
1. SGLang `token_usage` and vLLM `kv_cache_usage_perc` both exclude evictable prefix-cache pages (they count only referenced KV), but they
   are NOT the same quantity for DSv4.1: SGLang = max over separate pools (full, window_128 SWA), rounded to 0.01; vLLM = fraction of ALL
   blocks of one shared block pool (all KV groups). Never compare their values directly.
2. Neither usage gauge shows how much prefix cache is resident. SGLang has it (`kv_evictable_tokens`; r22 P: device pool 79.9 % resident
   while `token_usage` reads 0.02); vLLM exports no resident/evictable gauge.
3. On D, both usages include KV reserved for in-flight P->D transfers. In SGLang r22 that reservation is 70 % of the used full pool
   (`prealloc_full_token_usage` 0.219 of `full_token_usage` 0.312). SGLang D allocates before P computes (policy `early`); vLLM D receives
   the request only after P finished. So SGLang D "transfer queue" also contains P queue + P compute time, while vLLM D "waiting" does not.
4. `sglang:cache_hit_rate` is a last-prefill-batch ratio (q6); use `cached_tokens_total{cache_source}/prompt_tokens_total`. On D, SGLang
   `cached_tokens_total` repeats P's numbers (device total identical, host 10.79 M vs 10.74 M), so summing endpoints double counts.
5. HiCache host gauges/counters: `hicache_host_used_tokens` ~= device `kv_evictable_tokens` in r22 (65.9 M vs 65.5 M per rank), and
   `load_back_tokens_total{pool=kv}` (17,152) is ~630x smaller than host-hit tokens (10.8 M) in the same window — the unit/meaning of the
   load-back token counter for DSv4 pools is not established. vLLM UMBP exports only transfer counters (no occupancy gauge).

## 1. SGLang metrics (6be0d75)

General: every scheduler gauge is `multiprocess_mode="mostrecent"` (SG `observability/metrics_collector.py:380-529`) and labelled per
scheduler (`dp_rank`/`tp_rank`; with DPA4 each DP rank is its own scheduler with its own radix tree and pool; per-rank values differ in r22,
e.g. hicache_host_used avg 65.85/67.21/63.73/66.92 M) [FH export]. Gauges are written only at report points, not continuously:
- P: once per prefill batch, `report_prefill_stats()` (SG `managers/scheduler_components/metrics_reporter.py:722-891`; called per prefill
  batch per q6 §1.1) [FH].
- D: once every `decode_log_interval` decode forwards (`metrics_reporter.py:927`; value 40 in r22 server_args) [FH].
- Idle path `_maybe_log_idle_metrics` republishes when the running gauge is stale or every 30 s (`metrics_reporter.py:1503-1545`) [FH].
  This fixes the KB trap "prefill num_running_reqs = stale last-batch snapshot" for the idle case only (KB bottleneck-localization watchout #6).

### 1.1 Pool usage gauges (device KV)
Definition chain [FH]: `pool_stats.update_scheduler_stats()` (SG `managers/scheduler_components/pool_stats_observer.py:172-195`), from
`_get_window_token_info()` (`:367-427`, used because DSv4 has window sub-pools).
- `kv_available_tokens` = free slots of the **full** pool (`:193`, `full.available`).
- `kv_evictable_tokens` = slots held only by the radix tree (prefix cache, refcount 0) (`:194`, `tree_cache.full_evictable_size()` `:376`).
- `kv_used_tokens` = capacity - available - evictable (`:377,195`) = KV locked by running/queued/sending requests.
- `full_token_usage` = kv_used / full capacity (`:389`).
- `window_*` / `swa_*` = the same three quantities and ratio for the window_128 SWA pool (`:394-416`, `:178-187`).
- `token_usage` = `round(max(full_token_usage, every window usage), 2)` (`:115-120,176`). For DSv4 it reports whichever pool is fuller,
  rounded to 0.01.
- `num_used_tokens` = `max(full_num_used, every window num_used)` in absolute tokens (`:107-113,174-175`). A max of token counts from
  pools of very different capacity (full 82.5 M vs SWA 0.97 M per P rank), so `num_used_tokens` and `token_usage` can describe different
  pools. r22 P: num_used avg 467.5 k = kv_used (full pool) while token_usage 0.0194 tracks swa 0.0184 (full is 0.0057) [FH export].
- `max_total_num_tokens`, `_swa`, `_window` = pool capacities. DSv4 startup log: P `DSV4 pool sizes: full=82510336, swa=968448,
  c4=20627584, c128=644612` and `bytes_per_full_token=1673.31` (p0/server.log:370-371); D `full=92113152, swa=297984`
  (d0/server.log:374-375) [FH]. The c4/c128 compressed pools are sized from `full` (82,510,336/4 = 20,627,584; /128 = 644,612 [2H]) and
  have no separate usage gauge. `page_size` 256, `num_pages` 3.223e5 (P) [FH export]; 82,510,336 / 256 = 322,306 pages [2H].
- `kv_cache_memory_usage_gb` reads 0 on all ranks in r22 [FH export] — not usable here.
- `mamba_*` = 0 (no SSM layers) [FH export].
KB traps that still apply: "kv_used_tokens is non-evictable usage; resident = used + evictable; ~100 % resident is not exhaustion"
(pdx-measurement-discipline §metric-semantics). Confirmed by the code above [FH].

### 1.2 PD queue gauges
[FH] `_update_queue_stats` (`metrics_reporter.py:1442-1454`), `_update_decode_queue_stats` (`:1456-1498`):
- `num_running_reqs`: P = requests in the **current prefill forward batch** ("running_batch is never populated in PD prefill",
  `:856-861`), so it is a batch size, not an in-flight count. D = `len(batch.reqs)` of the decode batch at the report (`:1069-1071`).
- `num_queue_reqs` = WAITING list (P: bootstrapped, waiting for prefill compute; D: waiting queue, 0 throughout r22) (`:1444-1446`).
- `num_prefill_bootstrap_queue_reqs` (P) = PD_BOOTSTRAP list: waiting for D handshake/allocation before P may compute (`:1449-1451`).
- `num_prefill_inflight_queue_reqs` (P) = PD_SENDING list: forward done, KV send not yet confirmed (`:1452-1454`).
- `num_decode_prealloc_queue_reqs` (D) = waiting for D KV allocation (`:1458-1460`).
- `num_decode_transfer_queue_reqs` (D) = KV already allocated on D, waiting for P's KV to arrive (`:1461-1463`). With
  `disaggregation_decode_allocation_policy='early'` (r22 server_args) D allocates at bootstrap, before P computes, so this queue also
  holds requests that are still queued or computing on P. KB: decode "transferred" wait starts at `send_metadata` before the prefill
  forward and covers prefill queue + forward + transfer (pdx-kv-transfer §transfer-metric-semantics, row 4; that is GLM-5.2 /
  v0.5.21 code, not re-read for 6be0d75).
- `num_decode_host_receive_queue_reqs` = 0 unless host-receive threshold < 1 (`:1467-1474`); `num_decode_deferred_kv_release_reqs` (`:1464-1466`).
- `prealloc_full_token_usage` = KV slots privately held by requests in the **transfer queue** (excluding host-staged) / full capacity
  (`disaggregation/decode.py:2648-2665`; `metrics_reporter.py:1475-1483`); `prealloc_window_token_usage` / `prealloc_swa_token_usage`
  likewise per window (`:1485-1498`). Written in the same call as the pool gauges on D (`:1016` then `:1081`), so the two can be
  subtracted per report.
- The log field `pre-allocated usage` is a different number: `num_tokens_pre_allocated / max_total_num_tokens` (`:1017`).
- `pending_prealloc_token_usage`: declared (`metrics_collector.py:694-697`) and exported (`:1783`), never assigned anywhere (only the
  dataclass default 0.0 at `:156`) -> always 0 [FH grep]. KB recorded the same dead gauge on v0.5.21 (pdx-measurement-discipline).
- `decode_sum_seq_lens` = sum of sequence lengths in the decode batch, set only at decode reports (`metrics_reporter.py:1077`).

### 1.3 Prefix hit metrics
Reuse q6 §1.1-1.2 (code-verified there): `cache_hit_rate` = hit ratio of the last prefill batch on that rank, device+host, chunk
continuations logged with 0 hits; it is "prefill-owned" and decode reports do not reset it (`metrics_reporter.py:1074-1076`) [FH].
Token-level, comparable counters: `prompt_tokens_total`, `cached_tokens_total{cache_source=device|host|storage}` (per finished request,
`metrics_collector.py:2185-2216`) [FH]; `prefill_effective_tokens_total{mode=input|device_hit|host_hit|storage_hit}` (per prefill batch,
retraction-corrected, `metrics_reporter.py:829-850`) [FH]. `realtime_tokens_total{mode=prefill_compute|prefill_cache|decode}` (per batch,
`:814-821`) [FH].
New trap found here: the D endpoint (port 6200) exports `cached_tokens_total{device}` = 975,667,xxx and `{host}` ~= 10.79 M, the same as P
(975,667,xxx / 10.74 M) [FH export], while D's own `prefill_effective_tokens` are all 0. So D re-reports P's per-request cached tokens; a
sum over endpoints (what aiperf's `srv prefix_cache_hit` does, q6 §1.4) counts every hit twice (ratio unchanged because prompt_tokens is
also counted on both). How D obtains them is not established (D tokenizer-manager path not read).

### 1.4 HiCache host-tier metrics (P only; HiCache off on D)
- `hicache_host_total_tokens` = host pool `logical_size`; `hicache_host_used_tokens` = logical_size - available (`metrics_reporter.py:1207-1221`).
  Written at the same report points as the device gauges (`:889,1122,1545`). r22 host pool: 483,459 pages x 256 = 123.8 M tokens/rank
  (p0/server.log:447 `pages=483459`; export `hicache_host_total_tokens` 1.238e8) = 1.5 x full pool (hicache_ratio 1.5) [FH/2H]. Host
  'swa' pool is only 5,674 pages (p0/server.log:439), i.e. 1.45 M tokens [2H].
- `hicache_backup_tokens_total{pool}` / `hicache_backup_bytes_total`: D->H writes counted at write-ack (`mem_cache/unified_radix_cache.py:4218-4231`).
- `load_back_tokens_total{pool}` / `load_back_bytes_total`: H->D completions counted at load ack (`unified_radix_cache.py:4278-4286`);
  token count per pool = `len(op.device_indices)` for the anchor pool plus per-sidecar host indices
  (`mem_cache/hybrid_cache/hybrid_cache_controller.py:1137-1147`) [FH].
- `evicted_tokens_total` = device slots freed by eviction (backed up or dropped) (`metrics_collector.py:2631-2637`, inc
  `mem_cache/base_prefix_cache.py:507`); `hicache_dropped_tokens_total{reason}` = destroyed without host copy (`:2703-2711`).
- Code-doc trap: "Every TP rank reports the same logical count ... read one rank rather than summing ranks" (`metrics_collector.py:2648-2652,
  2688-2692`). With DPA4 each DP rank has its own tree, so summing over dp_rank is a sum of distinct trees [2H, inference from distinct per-rank values].
- KB traps (pdx-hicache watchout #6-#7): a full host pool is normal; judge by used / load_back / backup / evicted / dropped counters and
  computed prompt tokens; host hits need device space and async copies.
- r22 observations (profiling window, sums over 4 P ranks) [FH export]: host_used avg 65.93 M/rank (53.3 % of total [2H]); device
  `kv_evictable_tokens` avg 65.45 M/rank; backup_tokens{kv} 92.4 M, {swa} 4.22 M; backup_bytes 2.38e13; load_back_tokens{kv} 17,152,
  {swa} 26,368; load_back_bytes 8.31e9; evicted 295,424; dropped 0 (both reasons); cached_tokens{host} 10.74 M.
  Inconsistencies, not explained: (a) load_back_tokens{kv} 17,152 vs host-hit tokens 10.7-10.8 M (factor ~630 [2H]);
  (b) backup_bytes / backup_tokens{kv} = 2.38e13 / 9.24e7 = 257.6 kB per "token" [2H], vs bytes_per_full_token 1673.31 (p0/server.log:370).
  Both are consistent with these counters not being in logical-token units for DSv4's paged V4 pools (e.g. page indices), but that is a
  hypothesis. **Not established.** Settle by reading `_num_tokens_by_pool` inputs for the DSv4 host pool group (is `op.device_indices`
  page- or token-granular) and by a single-request probe: one request with a known host-only prefix, read the counter delta.
  Until then use `cached_tokens_total{host}` (per-request) for host-tier volume, not `load_back_tokens_total`.

### 1.5 KV transfer metrics (P)
`kv_transfer_latency_ms`, `kv_transfer_total_mb`, `kv_transfer_speed_gb_s` are histograms observed per request at transfer completion
(`disaggregation/prefill.py:1444-1452` -> `observability/req_time_stats.py:1015-1055`). Latency = backend `transfer_latency_s` if set,
else `completion_time - prefill_transfer_queue_entry_time` with the code comment "This only capture the last chunk time" (`:1028-1036`);
speed = whole-request MB / that latency (`:1041-1048`), i.e. a ratio, not link bandwidth [FH]. Same reading as KB
pdx-kv-transfer §transfer-metric-semantics ("never compute bytes / wait as bandwidth"). The prefill gauges `kv_transfer_speed_gb_s/latency`
in `stats` carry only the last request's value (`metrics_reporter.py:880-881`). `kv_transfer_bootstrap_ms` / `kv_transfer_alloc_ms`
are separate histograms (`metrics_collector.py:1531-1537`).

## 2. vLLM metrics (VS; image build differs, see header)
General: `SchedulerStats` is built once per engine-core step (`v1/core/sched/scheduler.py:2745-2752` -> `make_stats` `:3415-3460`) and
published per engine (= DP rank, label `engine=0/1`) [FH]. Gauges `mostrecent` (`v1/metrics/loggers.py:633-641`).

### 2.1 `vllm:kv_cache_usage_perc`
= `1 - free_blocks / (num_gpu_blocks - 1)` (`v1/core/block_pool.py:912-923`, via `kv_cache_manager.py:228-235`, set at
`scheduler.py:3452`) [FH]. "Free" includes cached blocks with ref_cnt 0: freed cached blocks are appended to the free queue and only
removed from it when touched by a hit (`block_pool.py:815-837,774-792`) [FH]. So it counts referenced blocks only (prefix cache excluded),
like SGLang `kv_used`. Differences from SGLang:
- One BlockPool per coordinator shared by all KV-cache groups (`v1/core/kv_cache_coordinator.py:123`), so the ratio mixes all groups
  (SWA, compressed, ...) by block count; SGLang reports pools separately and takes a max. HiSparse (separate host pool,
  `single_type_kv_cache_manager.py:2920-2955`) is off in the ref: the log says "GPU KV cache size", not "GPU + host"
  (prefill.log:373; `kv_cache_utils.py:1129-1131`) [FH].
- On P it also counts blocks of finished requests whose KV is still being pulled by D (`_connector_finished` delay-free,
  `scheduler.py:3199`; freed on `finished_sending`, `:3738-3758`) [FH]; those requests are in neither running nor waiting.
- On D it counts blocks allocated to requests in WAITING_FOR_REMOTE_KVS (receiving from P) (`scheduler.py:3172-3183`) [FH].
- No resident/evictable gauge exists; the `kv_block_*` histograms are sampled and empty in the ref (all buckets 0) [FH export].
- "GPU KV cache size: 38,199,294 tokens" (P, prefill.log:343/373; D 40,722,895, decode.log:811) is `max_concurrency x max_model_len`
  (`kv_cache_utils.py:1107-1115,1124-1131`), a group-aware derived figure, not the raw block count [FH]. Usage is a block fraction, so
  usage x 38.2 M is not "tokens in use" [2H].

### 2.2 Queue gauges
- `num_requests_running` = `len(self.running)` per step (`scheduler.py:3066-3072,3446-3448`).
- `num_requests_waiting` = waiting + kv_holding_waiting + async_kv_waiting, minus nothing (skipped/deferred added back in the
  exporter) (`scheduler.py:3068-3071,3447-3449`; `loggers.py:1167-1171`; Rust `metrics.rs:364-369`) [FH]. kv_holding_waiting =
  waiting requests that already hold KV blocks, e.g. started async KV loads (`scheduler.py:240-246,1088-1092`).
- `num_requests_waiting_by_reason{capacity|deferred}` and `num_requests_kv_fetch_by_stage{waiting_to_start|in_progress|completed_waiting}`
  (async KV load stage; on P = UMBP load, on D = P->D pull) (`loggers.py:1172-1180`; descriptions in export) [FH].
- vLLM PD dispatch is serial: router posts P (max_tokens=1), waits for the reply, then posts D (`../vllm_pd_code.md:82`, citing
  infera `IR/disagg.rs:433-503`) [2H, from that note]. So vLLM D waiting never contains P queue/compute time.

### 2.3 Prefix / connector counters
Reuse q6 §1.3: `prefix_cache_queries/hits` (device, per admitted request), `external_prefix_cache_queries/hits` (connector; query =
residual after the device hit; P = UMBP `external_unspecified`, D = P->D `p2p`), `prompt_tokens_cached_by_source`,
`prompt_tokens_by_source{local_compute|local_cache_hit|external_kv_transfer}` [FH export]. P local_compute = 137,771,253 + 142,092,809
over prompt 7,103,102,974 -> 3.94 % computed [2H].
UMBP connector (`distributed/kv_transfer/kv_connector/v1/umbp/stats.py:19-126`): `umbp_transfer_{submitted,completed,failed,bytes}_total`
by operation load/store, objects and bytes only; no capacity/occupancy metric [FH]. Ref values [FH export] and derived [2H]:
- engine0 load 775,127,062,528 B / 4,159,121 objects = 186,368 B/object = 128 x 1,456 B; engine0 load bytes / external hits
  532,367,488 = 1,456.0 B/token; engine1 639,103,023,104 / 438,944,384 = 1,456.0. So one UMBP object = one 128-token block at
  1,456 B/token on a TP1 P rank. Store: 4,556 GB (e0) + 4,249 GB (e1) = 24.4 M + 22.8 M objects; 0 failed.
- UMBP pool occupancy is only in `umbp.log` (DRAM=428199 MiB, q1_umbp.md §a.6); not exported as a time series.

## 3. Comparability table (PD, per engine role)

| quantity | SGLang | vLLM | like for like? |
|---|---|---|---|
| referenced-KV fraction | `full_token_usage` / `swa_token_usage` (per pool) | `kv_cache_usage_perc` (all groups, one pool) | **No** (pool split, max, rounding vs mixed block fraction). Compare trends only. |
| `token_usage` | max(pools), 2 decimals | — | No counterpart. |
| resident prefix cache | `kv_evictable_tokens` (+used) | none | SGLang only. |
| D KV reserved for incoming transfer | `prealloc_full_token_usage` (transfer queue) | inside `kv_cache_usage_perc` (WAITING_FOR_REMOTE_KVS blocks), not separable | Partly; SGLang's includes P queue+compute time (early policy). |
| D running | `num_running_reqs` (decode batch at report) | `num_requests_running` | Yes (both per DP rank, requests in decode). |
| D requests waiting for KV | `num_decode_transfer_queue_reqs` (+prealloc queue) | `num_requests_waiting` / `kv_fetch_by_stage` | Not same span: SGLang starts at bootstrap (before P compute), vLLM after P finished. |
| P running | `num_running_reqs` = last prefill batch size | `num_requests_running` (chunked prefills in flight) | No (batch snapshot vs list length). |
| P waiting | `num_queue_reqs` + `num_prefill_bootstrap_queue_reqs` | `num_requests_waiting` (incl. UMBP async loads) | Roughly; SGLang splits out bootstrap; vLLM has no bootstrap stage (serial dispatch). |
| P sending | `num_prefill_inflight_queue_reqs` | none (finished, blocks delay-freed) | SGLang only. |
| token hit, total | `cached_tokens_total{device+host}/prompt_tokens_total` (P endpoint only) | `(prefix_cache_hits + external_prefix_cache_hits)/prefix_cache_queries` (P) | **Yes** (q6). |
| device-tier hit | `cached_tokens_total{device}` / prompt | `prefix_cache_hits/queries` | Yes. |
| 2nd-tier hit | `{host}` / prompt | `external_prefix_cache_hits` / prefix_cache_queries | Yes as share of prompt (not ext/ext_queries). |
| computed prompt tokens | `prefill_effective_tokens{mode=input}` | `prompt_tokens_by_source{local_compute}` | Yes (both per batch/admission). |
| last-batch hit gauge | `cache_hit_rate` | none | Do not use. |
| host tier occupancy | `hicache_host_used/total_tokens` | none (umbp.log only) | SGLang only. |
| host tier traffic | `hicache_backup_*`, `load_back_*` (units for DSv4 not established) | `umbp_transfer_bytes{load,store}` | Bytes only, and only after the SGLang unit question is settled. |
| KV transfer latency | `kv_transfer_latency_ms` (last chunk -> success) | `mooncake_xfer_time_seconds` (not read) | Not established. |

## 4. Numbers in each engine's own semantics (profiling windows; different windows and concurrency, see q6 caveats)

| metric (mean of per-rank window averages unless noted) | SGLang r22 P (4 ranks) | SGLang r22 D (4 ranks) | vLLM ref P (2 engines) | vLLM ref D (2 engines) |
|---|---|---|---|---|
| referenced-KV usage | full 0.0057, swa 0.0184, token_usage 0.0194 (max 0.07) | full 0.312 (max 0.474), swa 0.302, token_usage 0.333 | kv_cache_usage 0.034 / 0.033 (max 0.35) | 0.596 / 0.593 (max 0.84) |
| resident device prefix cache | (0.4675 M + 65.45 M) / 82.51 M = **0.799** [2H] | evictable 0 (no radix on D) | not exported | — |
| D transfer reservation | — | prealloc_full 0.219 = 70 % of used full pool (0.219/0.312) [2H]; running KV ~0.093 [2H] | — | not separable |
| running | 2.23 (= batch size) | 60.1 (x4 = 240) | 3.45 / 3.35 | 208.6 / 208.1 (x2 = 417) |
| waiting / queues | queue 79.5, bootstrap 10.5, inflight 1.9 | transfer 98.6 (x4 = 394), prealloc 0, queue 0 | waiting 28.5 / 30.3 (kv_fetch in_progress 0.58 / 0.49) | waiting 3.79 / 3.76 (in_progress 2.31 / 2.31) |
| KV per running decode req | — | decode_sum_seq_lens 8.53 M / 60.1 = 142 k tokens [2H] | — | not exported |
| host tier | used 65.93 M / 123.8 M = 0.533 | off | UMBP occupancy not exported | off |
| token hit (counters, window) | (975.67 M + 10.74 M) / 1,153.48 M = 0.855 [2H] (q6 log-window value 0.911; window differs) | (repeats P) | (5,851.9 M + 971.3 M) / 7,103.1 M = 0.961 (q6) | p2p only |
| computed share | 96.81 / (96.81 + 975.67 + 10.82) M = 8.9 % [2H] | — | 3.94 % [2H] | 28 k tokens = 1 recomputed token/request (`prompt_tokens_by_source{local_compute}` 28,329 vs 28,329 requests) [FH] |

Values [FH] from `scratch/sme_gauges.py` / `scratch/sme_counters.py` over the two exports unless marked [2H].

## 5. Traps (KB + new), one line each
- KB: dead gauge `pending_prealloc_token_usage` (still dead in 6be0d75, §1.2).
- KB: `cache_hit_rate` last-batch; v0.5.22 changed hit-counter semantics; recompute from per-request cached/prompt (pdx-measurement-discipline).
- KB: decode gauges refresh only at decode reports (every 40 forwards); check std/min/max against log lines once per stack.
- KB: Prometheus histograms are cumulative and include warm-up; difference two snapshots (bottleneck-localization watchout #6).
- KB: kv_transfer speed is size / last-chunk interval, not link bandwidth (pdx-kv-transfer).
- KB: `--hicache-size`/ratio counts the KV pool only; aux host pools on top (pdx-hicache watchout #2). r22 P has 7 V4 host pools
  (swa, c1, c1_indexer, c1_indexer_scale, c2, c2_indexer, c2_indexer_scale) (p0/server.log:439-513).
- New: `token_usage` (max of pools, 2-decimal) and `num_used_tokens` (max of absolute counts) can come from different pools on DSv4.
- New: SGLang D re-exports P's `cached_tokens_total`; aiperf endpoint sums double count.
- New: SGLang D transfer queue and `prealloc_*` include P-side waiting (early allocation); vLLM D waiting does not (serial dispatch).
- New: vLLM `kv_cache_usage_perc` mixes all KV groups in one block pool; "GPU KV cache size" in the log is concurrency x max_model_len.
- New: SGLang `load_back_tokens_total` / `hicache_backup_tokens_total` units for DSv4 not established (§1.4).
- `kv_cache_memory_usage_gb` reads 0 in r22; `is_cuda_graph`-style gauges sampled ~0 (KB) — prefer counters.

## 6. Open (not established) and the measurement that settles each
1. Units of SGLang `load_back_tokens_total` / `hicache_backup_tokens_total` on DSv4 (§1.4): code read of the DSv4 host pool group's
   `op.device_indices` granularity + one-request probe.
2. Why host_used (65.9 M) ~= device evictable (65.5 M) and the host pool stays ~53 % full: per-rank time series of host_used,
   evictable, backup, evicted over the run (gauges.txt does not scrape the hicache/kv_* series; add them to the 5 s scraper).
3. How SGLang D gets `cached_tokens`: read the D tokenizer-manager / decode `meta_info` path.
4. vLLM resident prefix cache on P: not exported; would need `--kv-cache-metrics` sampling enabled or a block-pool dump.
5. vLLM image vs VS commit: line numbers matched for UMBP (q1); metric code not diffed against the image build.
6. P2D2 runs (s14-v3228r23-*): not read here; the same scripts apply to their exports (P :6100/:6300, D :6200/:6400).
