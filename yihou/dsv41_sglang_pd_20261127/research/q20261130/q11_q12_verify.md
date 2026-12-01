# q11 / q12 adversarial verification (2026-11-30)

Method: code re-read at `git -C /home/yihou/dev/git.16-19/sglang show 6be0d75ae:python/sglang/srt/<path>`; numbers re-derived
with an independent helper (does not import q12qt.py): `research/q20261130/scratch/q12verify.py`, NFS copy
`/shared_nfs/yihou/dsv41_vllm_pd_20261119/analysis/q12verify_v2.py` (v1 crashed on empty CSV `sum` cells; v2 = v1 + `or 0`).
Inputs: r20 `runs/s12-v3037r20-p3-c768f/{gauges.txt,p0,d0}/server.log`, `runs/s12-v3037r20-p3-c768f-c768/bench/aiperf_artifacts/
{profile_export.jsonl,server_metrics_export.csv}`; r22 the same under `s12-v3120r22-p3log-c768f`; r24 `runs/s14-v3228r24-base-p2d2/d0/server.log`.
Histogram quantiles: cumulative buckets summed over DP ranks, linear interpolation, first bucket lower bound 0.

## q11 verdicts

| # | claim in q11 | verdict | evidence |
|---|---|---|---|
| 1 | `--max-running-requests` is server-wide, floor-divided by `attn_dp_size`, never by `tp_size` | confirmed | [FH] `mem_cache/kv_cache_configurator.py:3151-3154` `requested_per_worker = max(1, max_num_reqs // self.attn_dp_size)`, `min(.., token_capacity // 2)`; unified path `:3298-3300`; no `tp_size` division of this flag in `git grep` (other divisions: `pp_size` for pp micro-batch `managers/scheduler.py:1310`, not relevant at pp=1) |
| 2 | `--dp-size N --enable-dp-attention` -> `attn_dp_size=N, dp_size=1` | confirmed | [FH] `arg_groups/parallel_hook.py:54-60`; r20 D server_args `'attn_dp_size': 4`, r24 `'attn_dp_size': 2, 'dp_size': 1, 'tp_size': 2` |
| 3 | per-rank value reaches the scheduler and is what the log prints | confirmed | [FH] `kv_cache_configurator.py:3212` -> `model_runner.py:1040` -> `tp_worker.py:579` -> `scheduler.py:1283`, printed `:1336-1341` on tp_rank 0; r20 D log line 929 `max_running_requests=256` (server_args 1024); r24 D line 564 `=320` (server_args 640); no "was reduced" warning in r20 D (grep count 0) |
| 4 | `--cuda-graph-max-bs-decode` is per DP rank, divided by nothing | confirmed | [FH] `arg_groups/cuda_graph_hook.py:72-73` -> `decode.max_bs`; list `:534-566` (spec branch `1..8, 10..32/2, 40..64/4, 72..256/8, 272..max_bs/16`, + max_bs); r20 log line 488 list ends `248, 256`, r24 line 339 ends `304, 320` |
| 5 | if the flag is NOT given, default max_bs capped by GLOBAL max_running_requests | confirmed | [FH] `arg_groups/memory_hook.py:85, 184-190` (`> cfg.max_running_requests`, no attn_dp division) |
| 6 | runtime clip to `req_to_token_pool.size` (per rank, excludes extra slots); alignment = `attn_tp_size` only with gathered buffer | confirmed | [FH] `model_executor/runner/base_cuda_graph_runner.py:84, 100-120`; `layers/dp_attention.py:1433-1453`; decode pool `size=max_num_reqs` `kv_cache_configurator.py:1620-1626` (q11 cited `:1565-1581`, which is the hybrid-mamba builder; correct DSv4 path is `_build_decode_req_pool :1606-1627`) |
| 7 | graph key under DPA = max over DP ranks of per-rank REQUEST count | confirmed | [FH] `decode_cuda_graph_runner.py:991-1013` uses `_max_dp_batch_size` (`:942-948`, `original_global_num_tokens_cpu`); that list is the pre-spec-scaling source (`model_executor/forward_batch_info.py:863`), whose decode entry is `local_batch.batch_size()` (`managers/scheduler_components/dp_attn.py:612-613`) - a request count despite the field name; `require_mlp_tp_gather` True when `moe_dense_tp_size is None` (`dp_attention.py:1355-1358`, server_args None) |
| 8 | decode admission gates: slot gate `decode.py:1778`, metadata gate `:1754`, running gate `:4366` `min(req_to_token_pool.size, max_running_requests)`; metadata buffer = 2 x pool size | confirmed | [FH] same lines; `scheduler.py:1661-1669`; pool `_alloc_size = size + pre_alloc_size + 1` `decode.py:255`, `available_size = len(free_slots)` `:276-277`; metadata index freed when transfer completes `decode.py:3816-3817` |
| 9 | extra-slot default 0 unless per_worker <= 32 | confirmed | [FH] `arg_groups/pd_disaggregation_hook.py:133-143`; r20 server_args `'disaggregation_decode_extra_slots': 0` |
| 10 | r20 D: running p50 37-40 / p90 47-51 / max 82; running+transfer p90 163-183 / max 193; 0 eager of 3301 samples; prealloc/queue 0 | confirmed | [FH] q12verify: per rank running p50 37/39/40/37, p90 47/49/50/51, max 63/82/74/82; run+xfer p90 183/165/169/163, max 193/174/182/181; lines 824+827+827+823 = 3301, all `cuda graph: True`; `#prealloc-req`, `#queue-req` 0 in every line |
| 11 | r22 D: running p50 33-37 / p90 48-51 / max 140; run+xfer p90 226-244 / max 247; 0 eager of 2012 | confirmed | [FH] q12verify r22: p50 37/35/37/33, p90 48/50/51/48, max 116/128/124/140; run+xfer p90 236/244/230/226, max 240/247/241/238; 4 x 503 = 2012 lines, all graph |
| 12 | "#transfer-req p50 107-145 per rank" (r20 + r22) | wrong (minor) | [FH] r20 p50 126/111/116/107, r22 140/143/132/136 -> range 107-143 |
| 13 | r24 row (19 lines, ramp): prealloc 49-53, full token usage 0.99, running+transfer 178-209 | confirmed for the lines read, now stale | [FH] r24 d0 log now has 102 Decode lines (run was in progress at q11 time); first lines `#running-req: 2 ... full token usage: 0.99 ... pre-allocated usage: 0.99, #prealloc-req: 53, #transfer-req: 207`. q11's r24 table row must be recomputed on the finished log |
| 14 | "at those samples the KV token pool, not the 320 slot cap, is what is full" | partly verified | [FH] `full token usage` = `(capacity - available - evictable)/capacity` of the full KV pool (`managers/scheduler_components/pool_stats_observer.py:324-327`), so 0.99 = KV pool full is code-backed. NOT cited: the prealloc gate that blocks on KV tokens (q11 cites only the slot and metadata gates; token allocation is inside `_pre_alloc`, `decode.py:2919+`). "is what blocks" is inference, not shown |
| 15 | MoE hook reads graph size per DP rank | confirmed | [FH] `arg_groups/moe_hook.py:766-769` |
| 16 | cookbook: server-wide and floor-divided by `attn_dp_size`; graph covers 1..N/attn_dp_size | confirmed | [FH] `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx:993, 1000` |
| 17 | DSv4 default max_running_requests 256 global | confirmed | [FH] `arg_groups/deepseek_v4_hook.py:221-226` |
| 18 | upstream main divides the default max_bs cap by attn_dp_size | unverifiable (not checked here) | q11 tags it [2H] from `gh search code`; not in 6be0d75ae |
| 19 | "graph 256 = cap so no eager path exists" | overstated | bs-wise true (key <= per-rank pool <= max_bs), but `can_run` also returns False on other conditions, e.g. spec `num_tokens_per_req != captured_req_width` (`decode_cuda_graph_runner.py:985-989`) and `require_mlp_sync` (`:1015+`). Correct statement: no eager fallback caused by batch size; observed 0 eager samples |
| 20 | recommended values: P4D4 `1024 / 256 / extra 128`; P2D2 `640 / 320 / extra 160` | consistent with code; effect unverified | [2H] per-rank cap 1024//4=256, 640//2=320 = graph max (larger values are clipped, `base_cuda_graph_runner.py:112-119`); extra slots raise only `_alloc_size` (prealloc/transfer room), not running cap or capture list; metadata buffer 512 >= 384, 640 >= 480; 128 x 4 MiB = 0.5 GiB at ctx 1,048,576 x int32. "no throughput change is predicted" (q11 sec. 5) is a prediction without an experiment - should be stated as "not measured" |
| 21 | `--max-running-requests` must not be given per-rank values | confirmed | follows from #1 |

## q12 verdicts - 8 load-bearing numbers (independent re-derivation)

Client window [FH profile_export.jsonl, profiling, not cancelled, no error]: 18,119 requests, 01:34:03-01:54:32 UTC, 1229.5 s,
lambda 14.737 req/s - confirmed. Throughput 208,814 tok/s/GPU r20, 110,518 r22 (total 1,670,512 / 884,145) - confirmed
[FH `bench/inferencex_result.json` `request_metrics.throughput`].

| # | number (q12) | re-derived | verdict | source |
|---|---|---|---|---|
| 1 | P `queue_time_seconds` n 18,197, mean 7.84 s, p50 0.072, p90 0.88, p99 265 s | 18,197 / 7.8423 / 0.0721 / 0.8803 / 264.75 | confirmed | server_metrics_export.csv buckets; gauges.txt delta in window gives n 18,126 mean 6.70 s (q12 already notes 6.69 and the window offset) |
| 2 | D `decode_transferred` n 18,166, mean 8.47, p50 1.31, p90 2.83, p99 243 s | 18,166 / 8.4675 / 1.3063 / 2.8282 / 242.6 | confirmed | csv per_stage |
| 3 | P `prefill_forward` mean 1.19, p50 1.11, p90 1.39, p99 7.7 s | 1.1890 / 1.1088 / 1.3879 / 7.675 | confirmed | csv per_stage |
| 4 | P `prefill_transfer_kv_cache` mean 0.229, p50 0.026, p90 0.50, p99 0.85 s; `kv_transfer_latency_ms` 231 / 33 / 694 / 975 | 0.2286 / 0.0255 / 0.5042 / 0.850; 231.4 / 33.2 / 693.5 / 975.2 | confirmed | csv |
| 5 | P `prefill_bootstrap` mean 0.055, p50 0.8 ms, p90 0.30 s; D `decode_bootstrap` 1.2 / 1.3 / 1.6 ms; D TTFT 8.53 / 1.57 / 3.19 s; client TTFT 8.20 / 1.62 / 3.34 / 212 s | 0.0549 / 0.0008 / 0.2955; 1.2 / 1.3 / 1.6 ms; 8.5295 / 1.566 / 3.191; 8.19 / 1.62 / 3.34 / 212.0 | confirmed | csv; profile_export |
| 6 | Little (238 scrapes, sum over DP ranks): P waiting 344.5 (p90 482, max 489) -> 23.38 s; D transfer 367.9 (506 / 517) -> 24.97 s; D running 154.9 (188 / 281) -> 10.51 s; P inflight 10.5 -> 0.71 s; P bootstrap 0.9; D prealloc 0 | identical to 0.1 | confirmed | gauges.txt |
| 7 | P log per rank: `#queue-req` mean 83-89 / p90 117-124 / max 124-130; `#inflight-req` 2.5-2.7 / 4-5 / 13-18; `#bootstrap-req` 0.18-0.21 / 1 / 9-13; `#running-req` 0 | 83.3-88.9 / 117-124 / 124-130; 2.47-2.74 / 4-5 / 13-18; 0.18-0.21 / 1 / 9-13; 0 | confirmed | p0/server.log, 2,473-2,474 lines per rank |
| 8 | D log per rank: `#running-req` 35.9-38.1 / 47-51 / 63-82; `#transfer-req` 84-98 / 117-141 / 123-149; `#prealloc-req`, `#retracted-req`, `#queue-req` 0 | 35.88-38.12 / 47-51 / 63-82; 83.8-98.1 / 117-141 / 123-149; all 0 | confirmed | d0/server.log, 823-827 lines per rank |

## q12 queue definitions vs code

| queue / field | q12 definition | verdict | code |
|---|---|---|---|
| `#bootstrap-req` / `num_prefill_bootstrap_queue_reqs` | len of `disagg_prefill_bootstrap_queue.queue` (PD_BOOTSTRAP) | confirmed | `metrics_reporter.py:770, 1448-1451`; enter `scheduler.py:3822-3825`; leave `prefill.py:592-648` (WaitingForInput + metadata buffer) |
| `#queue-req` (P and D) / `num_queue_reqs` | len of `waiting_queue` (WAITING) | confirmed | `metrics_reporter.py:763, 1035, 1443-1446` |
| `#inflight-req` / `num_prefill_inflight_queue_reqs` | len of `disagg_prefill_transfer_queue` (PD_SENDING) | confirmed | `metrics_reporter.py:771-772, 1452-1454`; `scheduler.py:1603`; leave on `KVPoll.Success` `prefill.py:1415-1424` |
| `#optimistic-req` | count of `pending_bootstrap` reqs in the batch | confirmed (value 0) | `metrics_reporter.py:774` |
| P `#running-req` (log) = 0, P gauge `num_running_reqs` = current forward batch size | confirmed | `metrics_reporter.py:762` (prefill_stats) vs `:853-861` (gauge = `batch.reqs`, comment "running_batch is never populated in PD prefill") |
| `#prealloc-req` / `#transfer-req` / `#retracted-req` | lens of prealloc queue, transfer queue, prealloc `retracted_queue` | confirmed | `metrics_reporter.py:1018-1022, 1456-1463` |
| `pre-allocated usage` | `num_tokens_pre_allocated / max_total_num_tokens` | confirmed | `metrics_reporter.py:1017` |
| D log/gauge cadence: once per 40 decode forwards | confirmed | `metrics_reporter.py:926-928`; `fields/observability.py:140-143`; D queue gauges updated inside that path (`:1015-1016`), so D gauges are 40-step snapshots |
| `queue_time_seconds` = wait before FIRST forward, one sample per request; P stage `prefill_waiting` not observed; D `decode_waiting` observed with the same delta | confirmed | `observability/req_time_stats.py:863-884`, `:178-183`, `:236-240`, `:330-334` |
| `prefill_bootstrap` (bootstrap entry -> waiting entry), `decode_transferred` (transfer entry -> waiting entry) | confirmed | `req_time_stats.py:837-861` (first entry only) |
| `prefill_forward`, `chunked_prefill` | confirmed | `req_time_stats.py:903-922` |
| `prefill_transfer_kv_cache` = last-chunk send stamp -> Success poll | confirmed | `req_time_stats.py:1102-1114`; stamp `prefill.py:1257-1258`; finish `:1424` |
| `kv_transfer_latency_ms` = backend latency else completion - transfer entry ("only the last chunk") | confirmed | `req_time_stats.py:1028-1036` |
| `decode_prepare`, `decode_bootstrap`, D `kv_transfer_bootstrap_ms` / `kv_transfer_alloc_ms` split at bootstrap_done | confirmed | `req_time_stats.py:1116-1147`; bootstrap_done `decode.py:1464-1466`; transfer entry `decode.py:2433-2435`; waiting entry `:3525`; running `:4403-4405` |
| `fake_output` | confirmed | `req_time_stats.py:1149-1155` |
| `decode_loop` / `decode_forward` not observed | confirmed | `req_time_stats.py:184-191` (no `metrics_is_observed`), gate `:331` |
| "D transfer stage spans P bootstrap-exit + waiting + forward + inflight" | inference [2H], consistent | P leaves bootstrap only after D's poll state WaitingForInput (`prefill.py:633-638`), D stamps transfer entry at publish (`decode.py:2433-2435`); Little closure 0.9+344.5+11.5+10.5 = 367.4 vs 367.9 [FH gauges]. Not a per-request measurement |

Name-only explanations found: none in q12 (every field it explains has a code cite). In q11 one: "KV token pool ... is what is full"
leaned on `full token usage` without a code cite (now backed by `pool_stats_observer.py:324-327`, see q11 #14), and the KV-token
prealloc gate is still uncited. q12 open item 6 (inflight Little 0.71 s vs histogram 0.229 s) remains open; not resolved here.

Noticed, out of scope: P log line 344 reports `max_running_requests=128` for the P4 prefill engine.
