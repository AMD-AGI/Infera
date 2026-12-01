# Q6: SGLang vs vLLM prefix-cache hit rate (definitions + comparable numbers)

Date 2026-11-30. All numbers below were computed by me from the named files (first-hand) unless marked otherwise.

## TL;DR

| quantity (token-level, prefill engines only) | vLLM ref (1P1D c640, 1124T1544) | SGLang s12-v3120r22-p3log-c768f |
|---|---|---|
| device/GPU-local hit                          | 0.824 | 0.896 |
| second tier (vLLM UMBP external / SGLang HiCache host) | +0.137 | +0.014 |
| **total hit = cached / prompt tokens**        | **0.961** | **0.911** |
| workload theoretical hit (aiperf trace line)  | 0.966 | 0.956 |
| gap to theoretical                            | 0.5 pp | 4.5 pp |
| miss fraction (tokens prefill must compute)   | 3.9 % | 8.9 % (2.3x vLLM) |

- The "~0.68-0.71" SGLang number is the window mean of the **per-batch gauge** `sglang:cache_hit_rate`; it is not a token-level
  hit rate and is not comparable with anything vLLM reports. In this run the gauge's profiling-window mean is 0.43 while the
  token-level hit is 0.910 (same window, same P logs).
- The real gap: SGLang total hit 0.911 vs vLLM 0.961, i.e. SGLang prefill recomputes 8.9 % of prompt tokens vs 3.9 %.
  Almost all of vLLM's advantage comes from its second tier (UMBP external, +13.7 pp); SGLang HiCache host hits add only
  +1.4 pp. Why SGLang's host tier contributes so little is **not established** (needs host-tier capacity/eviction/load-back
  counters, see "Open").
- Caveats on comparability: different windows (vLLM profiling 3630 s at c640; SGLang FAST profiling ~448 s at c768 after a
  ~41 min warmup), different concurrency, different P parallelism. The theoretical hit differs (0.966 vs 0.956) for the same
  reason. Compare each engine to its own theoretical: gap 0.5 pp (vLLM) vs 4.5 pp (SGLang).

## 1. Metric definitions (from code)

### 1.1 SGLang `sglang:cache_hit_rate` (gauge) — per prefill batch, token ratio, device+host
Source tree: `yihou/dsv41_sglang_pd_20261127/debug/sgl6be/python/sglang/srt/` (image commit 6be0d75).
- Gauge definition: `observability/metrics_collector.py:404-408` (`name="sglang:cache_hit_rate"`, `multiprocess_mode="mostrecent"`),
  set at `:1719` from `stats.cache_hit_rate`.
- Value: `managers/scheduler_components/metrics_reporter.py:829-839,865`, inside `report_prefill_stats()` (`:722`), which is called
  once per prefill batch (`disaggregation/prefill.py:1321`, `managers/scheduler_components/batch_result_processor.py:640`):
  ```
  effective_input_tokens = log_input_tokens - reprocessed_log_input_tokens
  effective_hit_tokens   = log_hit_tokens   - reprocessed_log_hit_tokens
  cache_hit_rate = effective_hit_tokens / (effective_input_tokens + effective_hit_tokens)
  self.stats.cache_hit_rate = cache_hit_rate
  ```
  So the gauge = token hit ratio **of the last prefill batch** on that DP rank. A separate 'recent' window
  (`_CacheHitRateWindow`, `metrics_reporter.py:80-98`) feeds only the load inquirer, not this gauge.
- Numerator `log_hit_tokens += prefix_len` (`managers/schedule_policy.py:1026`). `prefix_len` is the whole matched prefix, and
  it is split afterwards into device/host/storage by `split_cached_prefix_by_tier(prefix_len, host_hit_len, ...)`
  (`schedule_policy.py:1053-1063`, `managers/schedule_batch.py:199-224`) => **host HiCache hits are included** in the gauge.
- Chunk continuations log zero hits: `schedule_policy.py:1022-1025`
  `if is_chunked_continuation: prefix_len = 0` while their extend tokens still go into `log_input_tokens`. Every later chunk of a
  long, partly-uncached prompt therefore produces a batch with gauge value 0.
- Consequence: a time-average of this gauge is a scrape-sampled, batch-weighted average with zero-valued chunk batches; it is
  biased low relative to the token-level hit. aiperf itself documents this and avoids the gauge when counters exist
  (`venv-agentx/.../aiperf/server_metrics/accumulator.py:723-729`: "per-batch gauge ... gives misleading values").

### 1.2 SGLang token-level counters (the comparable ones)
- `sglang:prompt_tokens_total` and `sglang:cached_tokens_total{cache_source=device|host|storage}`:
  `observability/metrics_collector.py:2016-2020, 2190-2216`, incremented once per finished request with that request's
  `prompt_tokens` and `cached_tokens` (split by `cached_tokens_details`). Ratio cached/prompt = token-level hit incl. HiCache.
- Per-request `meta_info.cached_tokens` and `cached_tokens_details {device, host}` appear in the P server.log JSON
  `request.finished` events (seen in `runs/s12-v3120r22-p3log-c768f/p0/server.log`); same quantity.
- `sglang:prefill_effective_tokens_total{mode=input|device_hit|host_hit|storage_hit}` (`metrics_collector.py:1092,1644-1660`) is the
  per-batch accumulation of the same split, retraction-corrected.

### 1.3 vLLM
Source: `yihou/dsv41_vllm_pd_20261119/source/vllm`.
- `vllm:prefix_cache_queries` / `vllm:prefix_cache_hits` (`vllm/v1/metrics/loggers.py:675-693`, inc at `:1184-1189`):
  recorded once per request at admission, `queries += request.num_tokens`, `hits += num_new_local_computed_tokens`
  (`vllm/v1/core/sched/scheduler.py:1573-1576`, `vllm/v1/core/kv_cache_manager.py:276-285`, `vllm/v1/metrics/stats.py:138-155`;
  preempted requests go to separate preempted_* fields). = GPU-local (HBM) prefix hits over all prompt tokens.
- `vllm:external_prefix_cache_queries` / `_hits` (`loggers.py:699-721`, inc at `:1196-1202`):
  `queries = request.num_tokens - num_new_local_computed_tokens` (`scheduler.py:1243-1246`), `hits = num_external_computed_tokens`
  (recorded at `scheduler.py:1551-1569` or on deferred load `:3291-3305`). I.e. the external query is only the residual after
  the GPU hit. On the P engine this is the UMBP tier (`source=external_unspecified`); on the D engine it is the P->D KV transfer
  (`source=p2p`).
- Therefore the correct total for a P engine is **(gpu_hits + ext_hits) / prefix_cache_queries**, not an average of the two
  ratios and not ext_hits/ext_queries. The code doc says so too: `vllm:prompt_tokens_cached_by_source` "sums to
  vllm:prefix_cache_hits + vllm:external_prefix_cache_hits" (`loggers.py:796-803`); and in the data
  `vllm:prompt_tokens_cached` (P, engine 0) = 3,565,415,552 = 3,033,048,064 + 532,367,488 exactly.
  Consistency check: engine 0 queries - gpu_hits = 670,138,741 vs ext_queries 670,138,485 (diff 256 tokens).
- Router `infera_prefix_cache_blocks_hit` / `infera_prefix_cache_blocks`: `infera/server/metrics.py:135-145, 377-384`; per pick,
  blocks the router's index credits to the picked worker / request blocks. It is a router-side estimate; which index it reads
  (GPU tree only or also UMBP) I did not trace — not established. Numerically it equals the GPU-local rate (below).

### 1.4 aiperf client lines (both runs print them)
`venv-agentx/.../aiperf/server_metrics/accumulator.py:708-765`:
- `srv prefix_cache_hit` = vLLM `prefix_cache_hits/queries` (GPU-local only), or for SGLang `cached_tokens/prompt_tokens`
  (device+host). So the client's "82.4 % vs 91.5 %" compares vLLM GPU-only with SGLang device+host — not like for like.
- `ext_cache_hit` = sum over **all endpoints** of external hits/queries, so for vLLM PD it mixes in the decode engine's P->D
  p2p "hits" (~100 %). Recomputed: (532.4+438.9+3566.6+3536.5)M / (670.1+581.0+3566.7+3536.5)M = 0.9665 = the printed 96.6 %.
  It is not the UMBP hit rate (that is 0.776, below).
- `trace theoretical_prefix_cache_hit` = from the dataset's `theoretical_prefix_cache_hit_blocks`
  (`aiperf/common/models/dataset_models.py:255,441`); exact aggregation over the window not read in detail.

## 2. vLLM reference numbers
File: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/agentx-c640/result/conc_640/aiperf_artifacts/server_metrics_export.csv`
(counter `total` column = delta over the profiling window). P = :31300, D = :31301; engines 0/1 = DP ranks.

| P engine | prefix_cache_queries | prefix_cache_hits | ext_queries | ext_hits | GPU hit | ext hit (of residual) | total |
|---|---|---|---|---|---|---|---|
| 0 | 3,703,186,805 | 3,033,048,064 | 670,138,485 | 532,367,488 | 0.8190 | 0.7944 | 0.9628 |
| 1 | 3,399,916,169 | 2,818,878,976 | 581,036,681 | 438,944,384 | 0.8291 | 0.7555 | 0.9582 |
| sum | 7,103,102,974 | 5,851,927,040 | 1,251,175,166 | 971,311,872 | **0.8239** | 0.7763 | **0.9606** |

- D engine: prefix_cache_queries = 0, prefix_cache_hits = 0; external hits/queries ~ 100 % (p2p KV transfer from P) — excluded.
- Router (role=prefill): 45,649,983 / 55,465,078 blocks = **0.8230** (≈ GPU-local 0.8239). role=decode: 0.
- Cross-check of the denominator: profile_export.jsonl profiling phase: 56,038 requests, sum input_sequence_length =
  7,060,301,751 vs P prefix_cache_queries 7,103,102,974 (+0.6 %; counter window vs request window).
- Client log (`agentx.log`): `trace theoretical_prefix_cache_hit=96.6%`, `srv prefix_cache_hit=82.4% ... ext_cache_hit=96.6%`.
- This run is not in results/ledger.csv (no hit_theo row for it); 96.6 % above is from the client log. Other vLLM rows (e*-series,
  c128-c384) in the ledger have hit_gpu 0.83-0.97 and hit_theo 0.950-0.980.

## 3. SGLang numbers (s12-v3120r22-p3log-c768f, newest run with request logs)
Files: P log `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s12-v3120r22-p3log-c768f/p0/server.log` (5,846 `request.finished`
events with dp_rank); client `runs/s12-v3120r22-p3log-c768f-c768/bench/aiperf_artifacts/profile_export.jsonl` (note: the bench dir
is `...-c768f-c768/`, not `...-c768/`). profile_export was still growing (mtime 04:17Z, P events up to 04:17:28Z) when read.

- Join by rid: `affinity2.py` joined 0 requests. P rids are 32-hex (e.g. `00e99a77234c40919076dcf3420b961f`); client
  x_correlation_id / x_request_id are dashed UUIDs and none match, even with dashes stripped. So the router did not propagate
  the client id as rid in this run. I used a time-window selection instead: P events with `request_finished_ts` inside the
  client's profiling window [min request_start, max request_end] = 04:09:10.26Z .. 04:16:38.22Z (warmup window ends 04:09:09.91Z).

| window | P requests | prompt tokens | cached tokens | hit | device | host |
|---|---|---|---|---|---|---|
| warmup (03:28:24-04:09:09Z) | 1,783 | 302,359,495 | 80,818,944 | 0.267 | 80,818,944 | 0 |
| **profiling** | 3,958 | 464,465,905 | 422,927,616 | **0.9106** | 416,244,224 (0.896) | 6,683,392 (0.014) |
| all events | 5,846 | 775,382,856 | 506,510,592 | 0.653 | 499,418,368 | 7,092,224 |

- Profiling per DP rank: 0.9107 / 0.9050 / 0.9039 / 0.9205.
- 3,958 P events vs 3,527 client profiling records: P counts requests that finished prefill in the window but had not yet finished
  on the client when profile_export was read; client sum ISL for profiling = 401,826,912.
- Cross-check from P "Prefill batch" log lines in the same window (2,578 batches, all 4 DP ranks):
  token-weighted cached/(new+cached) = **0.9101** (matches 0.9106); **mean of per-batch ratios = 0.512**; 1,089 of 2,578 batches have
  `#cached-token: 0` (per-batch ratio histogram by decile: 0.0-0.1: 1,090; 0.9-1.0: 878; 0.8-0.9: 398; rest < 120 each). That the
  zero batches are chunk continuations is consistent with `schedule_policy.py:1022-1025` but I did not verify it batch by batch.
- Gauge window means (`analysis/gmean.py` over `runs/s12-v3120r22-p3log-c768f/gauges.txt`, mean over the 4 DP label sets):
  port 6100 (P) `sglang:cache_hit_rate` profiling window = **0.4287** (n=348); warmup+profiling = 0.0816; port 6200 (D) = 0.
  The ~0.68-0.71 figure quoted in the question is from other runs; I did not reproduce its window. Whatever its value, it is this
  per-batch gauge and is biased low vs the token-level hit (0.43 gauge vs 0.91 token-level here).
- Client log (`bench/client.log`): `trace theoretical_prefix_cache_hit=95.6%`, `srv prefix_cache_hit=91.5%` (04:16:38) -> 91.0 %
  (04:17:38, drifting as the post-window tail is added). 91.5 % is cached_tokens_total/prompt_tokens_total summed over all
  endpoints; whether the D endpoint contributes to these counters in SGLang PD is not established (the P-only figure 0.911 agrees).

### hit_theo in results/ledger.csv (SGLang rows)
- Colocated #5034 c256 (s2-*): 0.9716-0.9722.
- PD c768 FAST/official (s3*, s4*, s8*, s9*, s12*): 0.9555-0.9650; e.g. s12-v3037r20-p3-c768f-c768 0.96343,
  s12-v3248b-base 0.96328, s4z official c768 0.96481. HRRN/LPM/mw variants with low throughput: 0.9575-0.9596.
- PD c1024-c2048 (s5/s6/s10): 0.9599-0.9676.
- The ledger has no hit_gpu/hit_pq/hit_ext values for any SGLang row (columns empty), only hit_theo.
- vLLM ref run: not in ledger; client log says 0.966.

## 4. Conclusion (what the true gap is)
- Comparable definition: token-level hit on the prefill engine = (all prefix tokens served from any cache tier) / (prompt tokens),
  counted once per request at admission. vLLM: (prefix_cache_hits + external_prefix_cache_hits) / prefix_cache_queries on P.
  SGLang: sum cached_tokens / sum prompt_tokens over P requests (= sglang:cached_tokens_total / sglang:prompt_tokens_total).
- vLLM ref 0.961 (theo 0.966); SGLang 0.911 (theo 0.956). True gap 5.0 pp in hit, i.e. SGLang P computes 8.9 % of prompt tokens
  vs 3.9 % for vLLM (2.3x the uncached prefill tokens per prompt token).
- Split: device tier SGLang 0.896 > vLLM 0.824; second tier vLLM UMBP +0.137 vs SGLang HiCache host +0.014.
- The 0.68-0.71 (and 0.43 here) gauge numbers are not hit rates in this sense; they are dominated by zero-valued chunk batches.

## Open (not established; the measurement that would answer it)
1. Why HiCache host hits are only 1.4 % of prompt tokens: need per-window `sglang:hicache_host_used_tokens/total_tokens`
   (client showed cpu_kv_usage 53.7-54.9 %, i.e. host not full), host eviction counters, and per-request
   `materialized_host_hit_len` vs device-evicted prefix length; also whether DP-rank routing sends a session's next turn to a
   rank whose host tier lacks it (the affinity2 join would answer this once rid = x_correlation_id is propagated).
2. How much of the SGLang miss is window/warm-up effect: SGLang FAST profiling is ~7.5 min after 41 min warmup (warmup hit
   0.267); a full official-length SGLang run with the same token-level computation is needed.
3. What index the infera router's blocks_hit uses (code path in the router policy not traced).

## 2026-11-30 ~05:20Z addendum (leader, first-hand): where SGLang's computed prompt tokens come from (r22)
- `analysis/missmix.py` on `R/s12-v3120r22-p3log-c768f/p0/server.log`, events 04:09:10Z..end (10,534 requests, hit 0.855 over this
  longer window incl. stall tail): requests with cached_tokens == 0 are 16.4% of requests and hold **80.7% of all computed tokens**
  (mean 78k computed each); partial hits (>= 0.9) hold ~10%.
- Client profiling phase: 1,272 turn-0 requests, total ISL 27.4M (mean 21.6k) -> first turns explain at most ~20% of the zero-hit
  computed tokens; the rest are later turns that got no cache at all.
- `analysis/isljoin.py` (join P events to aiperf turns by exact prompt length, offset 0, 7,586 unique joins): for profiling turns > 0
  whose previous turn was also joined: **same DP rank 92.3% of turns, zero-hit 0.4%, token hit 0.973; rank switch 7.7% of turns,
  zero-hit 54.5%, token hit 0.440, and the switch turns hold 60% of those turns' computed tokens** (29.0M vs 19.2M).
- So in this run most of the extra prompt compute comes from the router moving a session to another P DP rank. Why the router moves
  them (cache_aware balance threshold vs load, dp-aware rank choice) is not established; next: router config/code read + router log.
- Code facts read (sglang 6be0d75): host SWA pool is sized at hicache-ratio x device SWA (log: device swa 968,448 tokens; host 'swa'
  5,674 pages); `window_reprefill_tail_tokens` = one sliding window per match under decoder SWA bounded replay (small vs 110k ISL).
- Router code (sglang 6be0d75 `sgl-model-gateway/src/policies/cache_aware.rs:387-500`, defaults `router_args.py:59-63`): a request
  leaves its cache-matched worker in two cases: (a) `is_imbalanced` = (max_load - min_load) > balance_abs_threshold (64) AND
  max_load > min_load x balance_rel_threshold (1.5) -> min-load worker regardless of cache; (b) prefix match_rate <=
  cache_threshold (0.3) -> min-load worker. The router tree is pruned every eviction_interval_secs (60) to max_tree_size (2^26).
  Our router cmd sets none of these (defaults). Which of (a)/(b) produced r22's 7.7% switches is NOT established: the router log
  has no per-request decisions at INFO. Experiment: router-only variant with --balance-abs-threshold / --balance-rel-threshold
  raised and --max-tree-size raised, measured with isljoin.py (switch rate, zero-hit share) - planned for r24.
