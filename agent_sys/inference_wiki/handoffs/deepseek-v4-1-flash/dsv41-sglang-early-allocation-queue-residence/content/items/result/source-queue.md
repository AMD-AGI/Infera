# Q12 - SGLang PD queue TIME distribution, best config r20-p3 (2026-11-30)

Replaces q10 (which used /metrics queue lengths only). Scope: PD disaggregation, sglang image commit 6be0d75ae
(`lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, run_point.log). Code cites are `git show 6be0d75ae:python/sglang/srt/<path>`.

Run: `runs/s12-<recorded-node>-p3-c768f` (P4D4 on one node: P TP4 DPA4 EP4 SPF + HiCache 1.5, D TP4 DPA4; c768; 208.8k tok/s/GPU).
Client profiling window 01:34:03-01:54:32 UTC (1229.5 s), 18,119 ok requests, lambda = 14.737 req/s [FH profile_export.jsonl via
`q12qt.py client`]. Per-request P data: `runs/s12-<recorded-node>-p3log-c768f` (same stack + P `--log-requests json`), but r22 ran at
110.5k tok/s/GPU (-47 %; inferencex_result.json 884,145 vs 1,670,512 total tok/s) and 8.3 req/s, so its times are NOT the best
config's; it is used only to validate what each stage measures. Tags: [FH] first-hand read, [2H] arithmetic/inference.

## 1. Main result: per-stage time, r20-p3, client profiling window

Histogram deltas over the window, summed over the 4 DP ranks (aiperf `server_metrics_export.csv`, profiling phase only; my own
deltas from `gauges.txt` agree for every histogram it contains, e.g. D kv_transfer_alloc_ms n 18,605 mean 1.143 ms both, P
kv_transfer_latency_ms 231.4 vs 231.3 ms; P queue_time mean 7.84 vs 6.69 s, the windows differ by ~11 s at the end [FH]).
Quantiles = linear interpolation inside buckets (per_stage buckets are x1.62 apart, so +-30 %); "<1 ms" = all mass in the first bucket.

| leg | stage (where the request waits) | metric (stage label) | n | mean | p50 | p90 | p99 |
|---|---|---|---|---|---|---|---|
| P | P-a bootstrap queue (waits for D's destination) | per_stage `prefill_bootstrap` | 18,605 | 0.055 s | 0.8 ms | 0.30 s | 0.74 s |
| P | ... same, bootstrap_done - entry | `kv_transfer_bootstrap_ms` (P) | 18,166 | 53 ms | 0.8 ms | 143 ms | 854 ms |
| P | P-b waiting queue (prefill input) | `queue_time_seconds` (P) | 18,197 | **7.84 s** | 0.072 s | 0.88 s | **265 s** |
| P | P-c prefill forward, all chunks + gaps | per_stage `prefill_forward` | 18,186 | 1.19 s | 1.11 s | 1.39 s | 7.7 s |
| P | ... one chunk | per_stage `chunked_prefill` | 9,936 | 0.58 s | 0.46 s | 1.10 s | 1.37 s |
| P | P-d inflight (KV send until Success polled) | per_stage `prefill_transfer_kv_cache` | 18,166 | 0.229 s | 0.026 s | 0.50 s | 0.85 s |
| P | ... | `kv_transfer_latency_ms` | 18,166 | 231 ms | 33 ms | 694 ms | 975 ms |
| D | recv -> prealloc queue | per_stage `decode_prepare` | 18,605 | 0.15 ms | <1 ms | <1 ms | <1 ms |
| D | D-a prealloc queue (handshake + KV alloc) | per_stage `decode_bootstrap` | 18,605 | 1.2 ms | 1.3 ms | 1.6 ms | 2.6 ms |
| D | ... handshake / alloc split | `kv_transfer_bootstrap_ms` / `kv_transfer_alloc_ms` (D) | 18,605 | 0.06 / 1.14 ms | | | - / 2.9 ms |
| D | D-b transfer queue (KV allocated, waits for P) | per_stage `decode_transferred` | 18,166 | **8.47 s** | 1.31 s | 2.83 s | **243 s** |
| D | D-c waiting queue | per_stage `decode_waiting` = `queue_time_seconds` (D) | 18,166 | 0.24 ms | <1 ms | <1 ms | <1 ms |

Little's-law residence (KB method, `handoff:bottleneck-localization`): mean over 238 5-s scrapes of the gauge summed over DP ranks,
divided by lambda 14.737 [FH gauges.txt via `q12qt.py little`]:

| gauge | mean requests | p90 | max | residence s |
|---|---|---|---|---|
| P `num_prefill_bootstrap_queue_reqs` | 0.9 | 2 | 22 | 0.06 |
| P `num_queue_reqs` (waiting) | 344.5 | 482 | 489 | **23.38** |
| P `num_running_reqs` (current batch) | 11.5 | 15 | 27 | 0.78 |
| P `num_prefill_inflight_queue_reqs` | 10.5 | 15 | 30 | 0.71 |
| D `num_decode_prealloc_queue_reqs` | 0.0 | 0 | 0 | 0.00 |
| D `num_decode_transfer_queue_reqs` | 367.9 | 506 | 517 | **24.97** |
| D `num_running_reqs` | 154.9 | 188 | 281 | 10.51 |

Closure checks [2H]: D running residence 10.51 s vs client latency-TTFT 10.17 s (0.34 s apart; KB saw 0.05-0.28 s on GLM).
P bootstrap + waiting + running + inflight = 367.4 vs D transfer 367.9: every request in D's transfer queue sits somewhere on P.
Not closed: P waiting 23.4 s (Little) vs 7.84 s (histogram) - explained by censoring (section 4); P inflight 0.71 s (Little) vs
0.229 s (histogram) - not explained (open item 6 in section 4).

The 5-s gauges (section 1) agree: P waiting 344.5 (logs 4 x ~87), D transfer 367.9 (logs 4 x ~89).

## 4. What is not observable, and the caveats that change how to read the numbers

1. Censoring of the waiting-queue tail. `queue_time_seconds` gets one sample when a request reaches its first forward
   (`req_time_stats.py:868-874`). In the window 18,605 requests left P's bootstrap queue but only 18,197 reached a forward [FH];
   the P waiting queue grew from ~40 (bins 32-36) to ~480 (bins 46-50) [FH]. The waits of the ~400+ requests still queued at the
   end are in no histogram; Little's residence (23.4 s) and the histogram mean (7.84 s) therefore measure different things, and
   neither is a steady-state per-request mean because the queue was still growing [2H]. Client records are likewise only requests
   that completed (request_accounting: 18,119 profiled, 5 errors; no cancelled records) [FH].
2. Router (sglang-router :8000) time: no server histogram. Client TTFT mean 8.20 s vs D tokenizer TTFT 8.53 s cannot be subtracted
   (different populations: client = started and finished in window; D = first token in window). r22 ISL join: router -> P receive
   mean 0.054 s, p50 8 ms, p99 1.6 s [FH r22 only].
3. P tokenizer -> scheduler -> bootstrap entry: stage `prefill_prepare` is defined without `metrics_is_observed`
   (`req_time_stats.py:210-213`), so no histogram; only meta_info `api_server_dispatch_finish_ts` (r22: mean 8 ms).
4. Per-request D stage times: D ran without `--log-requests`; D has histograms only.
5. Per-request decode running time: `decode_loop` is not observed (`req_time_stats.py:188-191`); only ITL and D e2e.
6. Inflight split: `prefill_transfer_kv_cache` = last-chunk send -> Success seen by the poll in the P loop (`prefill.py:1258` ->
   `:1424`), so wire time and poll lag are not separable. Little's residence of the inflight gauge (0.71 s) is 3x the histogram mean
