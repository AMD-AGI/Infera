# Q12 - SGLang PD queue TIME distribution, best config r20-p3 (2026-11-30)

Replaces q10 (which used /metrics queue lengths only). Scope: PD disaggregation, sglang image commit 6be0d75ae
(`lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, run_point.log). Code cites are `git show 6be0d75ae:python/sglang/srt/<path>`.

Run: `runs/s12-v3037r20-p3-c768f` (P4D4 on one node: P TP4 DPA4 EP4 SPF + HiCache 1.5, D TP4 DPA4; c768; 208.8k tok/s/GPU).
Client profiling window 01:34:03-01:54:32 UTC (1229.5 s), 18,119 ok requests, lambda = 14.737 req/s [FH profile_export.jsonl via
`q12qt.py client`]. Per-request P data: `runs/s12-v3120r22-p3log-c768f` (same stack + P `--log-requests json`), but r22 ran at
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
| D | first output (prebuilt batch) | per_stage `fake_output` | 18,166 | 0.5 ms | <1 ms | <1 ms | <1 ms |
| D | TTFT at D tokenizer | `time_to_first_token_seconds` (D) | 18,166 | 8.53 s | 1.57 s | 3.19 s | 253 s |
| D | per output token (D running) | `inter_token_latency_seconds` | 17.1 M | 11.1 ms | 10.5 ms | 14.8 ms | 60 ms |
| client | TTFT | profile_export (profiling, ok) | 18,119 | 8.20 s | 1.62 s | 3.34 s | 212 s |
| client | latency - TTFT | profile_export | 18,119 | 10.17 s | 4.24 s | 23.6 s | 88.6 s |

Served P waiting-queue time, cumulative share [FH buckets]: <=0.1 s 87.3 %, <=1 s 90.5 %, <=10 s 96.4 %, <=100 s 98.2 %,
<=300 s 99.1 %. Total queue-time sum 142,700 s (7.842 x 18,197); the 0.87 % (~158) served requests above 300 s carry >= 47,400 s,
i.e. >= 33 % of it [2H lower bound, 158 x 300 s].

TTFT decomposition (means; the populations differ slightly, see section 4):
- P chain = bootstrap 0.055 + waiting 7.84 + forward 1.19 + inflight 0.229 = 9.31 s; waiting is 84 % of it, forward 13 % [2H].
- D: prepare + prealloc + waiting + fake_output = ~2 ms; D transfer 8.47 s (spans the P chain, early allocation, see 2.2);
  D tokenizer TTFT 8.53 s; client TTFT 8.20 s [FH].
- Medians: sum of P stage p50s 1.21 s (0.0008 + 0.072 + 1.11 + 0.026; a sum of medians, not a median) vs D transfer p50 1.31 s,
  D TTFT p50 1.57 s, client p50 1.62 s [2H]. The median request's TTFT is mostly the prefill forward; the mean is mostly the
  waiting-queue tail.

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

## 2. Queue catalogue (P and D), with the code that moves requests and stamps times

### 2.1 Prefill leg
| state | list (ListKind) | enters | leaves | log field | gauge | time stamp -> histogram |
|---|---|---|---|---|---|---|
| tokenizer / router arrival | - | `tokenizer_manager.py:1918` dispatch | scheduler recv `schedule_batch.py:799` | - | - | `request_received_ts`, `api_server_dispatch_finish_ts` in meta_info only |
| P-a bootstrap queue | `disagg_prefill_bootstrap_queue.queue` (PD_BOOTSTRAP, `prefill.py:296`) | `scheduler.py:3822` add + `:3825` stamp `prefill_bootstrap_queue_entry_time` | `prefill.py:592-648` `move_bootstrapped` when poll = WaitingForInput (D sent its destination) and a metadata buffer exists (`finalize_bootstrap` `:523-530` stamps `bootstrap_done_time`) | `#bootstrap-req` (`metrics_reporter.py:770`) | `num_prefill_bootstrap_queue_reqs` (`:1449`) | `set_wait_queue_entry_time` -> `prefill_bootstrap` (`req_time_stats.py:846-856`); `kv_transfer_bootstrap_ms` = bootstrap_done - entry (`:1062-1085`) |
| optimistic path | same | - | `prefill.py:623-629` only if `optimistic_prefill_attempts` > 0 or policy prefill_complete; server_args: 0 / 'early' [FH p0 log] | `#optimistic-req` (`metrics_reporter.py:774`) = 0 | - | - |
| P-b waiting queue | `waiting_queue` (WAITING) | `move(...)` `prefill.py:648` | first forward (`set_time_batch(..."set_forward_entry_time")` `scheduler.py:4788`) | `#queue-req`, `#pending-token` (`metrics_reporter.py:763-764`) | `num_queue_reqs` (`:1444`) | `queue_time_seconds` observed at first forward (`req_time_stats.py:868-874`); stage `prefill_waiting` exists but `metrics_is_observed=False` (`:178-182`) |
| P-c forward / chunking | batch / `chunked_reqs`, `prefill_launched_reqs` | forward entry | `process_batch_result_disagg_prefill` `prefill.py:1153` `set_prefill_finished_time` (non-chunked or last chunk) | the `Prefill batch` line itself (`#new-seq`, `#new-token`, `#cached-token`); P `#running-req` is `prefill_stats.num_running_reqs` = 0 here | `num_running_reqs` = current batch size (`metrics_reporter.py:855-861`) | `prefill_forward` = finish - last_forward_entry (`req_time_stats.py:915-922`); `chunked_prefill` per chunk (`:903-913`) |
| P-d inflight (KV sending) | `disagg_prefill_transfer_queue` (PD_SENDING, `scheduler.py:1603`) | `prefill.py:1215-1218` move, `:1257` `send_kv_chunk(last_chunk=True)`, `:1258` stamp | `process_disagg_prefill_transfer_queue` `:1415-1424` poll = Success -> release KV, stamp; streamed to client `:1455` | `#inflight-req` (`metrics_reporter.py:772`) | `num_prefill_inflight_queue_reqs` (`:1452`) | `prefill_transfer_kv_cache` (`req_time_stats.py:1106-1114`); `kv_transfer_latency_ms` = backend latency if set else completion - transfer entry, "only the last chunk" (`:1028-1036`) |

### 2.2 Decode leg
| state | list | enters | leaves | log field | gauge | time stamp -> histogram |
|---|---|---|---|---|---|---|
| D-a prealloc queue | `disagg_decode_prealloc_queue.queue` (`decode.py:469`) | `scheduler.py:3827` add, `:3829` stamp | handshake poll WaitingForInput `decode.py:1464-1466` (`bootstrap_done_time`); KV + slots allocated and destination published `:2425-2435` (or deferred publish `:1960-1966`) -> `set_decode_transfer_queue_entry_time` | `#prealloc-req`, `pre-allocated usage` (`metrics_reporter.py:1017-1018`) | `num_decode_prealloc_queue_reqs` (`:1458`) | `decode_prepare` = recv -> prealloc entry (`req_time_stats.py:1116-1122`); `decode_bootstrap` = prealloc entry -> transfer entry (`:1124-1132`); D `kv_transfer_bootstrap_ms` / `kv_transfer_alloc_ms` split at bootstrap_done (`:1134-1142`) |
| D-b transfer queue | `disagg_decode_transfer_queue.queue` (`decode.py:3268`) | as above | `move_transferred` `:3572` -> `_commit_transfer_to_req` `:3525` stamps `set_wait_queue_entry_time`; called from `process_decode_queue` `:4538` every loop (`polling_interval` 1, server_args) | `#transfer-req` (`metrics_reporter.py:1019`) | `num_decode_transfer_queue_reqs` (`:1461`) | `decode_transferred` = transfer entry -> waiting entry (`req_time_stats.py:849-856`). With policy 'early' and optimistic 0 the D allocation precedes P's bootstrap exit, so this stage spans P bootstrap-exit + waiting + forward + inflight (D transfer gauge = sum of P gauges, section 1) |
| host receive | (threshold < 1 only) | - | - | `#host-receive-req` (`:1020-1021`), not printed: threshold 1.0 | - | - |
| retracted | `retracted_queue` (`decode.py:542`, `:1139`) | memory retraction | `move_resumed` `:1331`, `process_decode_queue` `:4519` | `#retracted-req` (`metrics_reporter.py:1022`) | `num_retracted_reqs` | re-entry restamps wait (`scheduler.py:3830-3833`) |
| D-c waiting queue | `waiting_queue` | `move_transferred(self.waiting_queue)` | `get_new_prebuilt_batch` `decode.py:4403-4405` `set_forward_entry_time` | decode `#queue-req` (`metrics_reporter.py:1032-1036`) | `num_queue_reqs` | `decode_waiting` and `queue_time_seconds` both (`req_time_stats.py:868-884`) |
| D first output | prebuilt batch | forward entry | `batch_result_processor.py:167` `set_decode_prebuilt_finish_time` | - | - | `fake_output` (`req_time_stats.py:1149-1155`) |
| D-d running | `running_reqs` | `decode.py:4403` | finish | `#running-req`, token usage, `gen throughput`, `accept len` (`metrics_reporter.py:956`) | `num_running_reqs` | `decode_loop` stage NOT observed (`metrics_is_observed=False`, `req_time_stats.py:188-191`); per token only `inter_token_latency_seconds` (tokenizer) |

Log cadence [FH code + log]: `Prefill batch` is printed per prefill forward per DP rank (`report_prefill_stats`, `metrics_reporter.py:722-800`);
r20: 120.7 lines/min/rank in profiling. `Decode batch` once per `decode_log_interval` = 40 decode forwards per rank
(`:926-927`; server_args 40); r20: 40.3 lines/min/rank, i.e. 1.49 s per 40 steps = 37 ms/step [2H]. Log timestamps are whole
seconds (UTC, same clock as gauges.txt epochs). Per-request duration string `convert_to_duration` (`req_time_stats.py:1160-1270`,
bootstrap/queue/forward on P; prealloc/transfer/queue/forward on D) is logged only with `--enable-request-time-stats-logging`
(`output_streamer.py:377`, `schedule_batch.py:1658`); it was False in r20/r22 [FH server_args].

## 3. Queue LENGTH over time (r20-p3 logs, 2-min bins, all DP ranks)

Origin = first warmup request 01:02:51 UTC; profiling = +31.2..+51.7 min. Value = sum over the 4 ranks of each rank's mean over the
lines in the bin [FH `q12qt.py batch`]. Warmup requests are prefill-only (OSL 1 for all 1,578 non-null warmup records), so D printed
no Decode batch line between +2 and +30 min (its gauges stay frozen then; q10's 716 transfer-req plateau).

| bin min | phase | P lines/rank | P queue-req | P bootstrap-req | P inflight-req | P new-seq per fwd (rank mean) | D running-req | D prealloc-req | D transfer-req | D gen tok/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-2 | warmup | 172 | 696 | 0.0 | 4.0 | 1.56 | 7.6 | 0 | 765 | 1,524 |
| 4-6 | warmup | 229 | 410 | 0.0 | 0.8 | 1.12 | - | - | - | - |
| 10-12 | warmup | 231 | 178 | 0.0 | 0.4 | 1.06 | - | - | - | - |
| 18-20 | warmup | 167-214 | 23 | 0.0 | 0.2 | 1.03 | - | - | - | - |
| 22-24 | warmup | 252 | 298 | 0.0 | 1.4 | 1.19 | - | - | - | - |
| 28-30 | warmup | 145-247 | 21 | 0.0 | 0.3 | 1.04 | - | - | - | - |
| 30-32 | warmup/prof | 103-336 | 26 | 0.2 | 7.7 | 2.25 | 41 | 0 | 52 | 6,009 |
| 32-34 | profiling | 245 | 41 | 0.7 | 10.9 | 2.84 | 122 | 0 | 65 | 12,196 |
| 34-36 | profiling | 242 | 37 | 0.6 | 9.0 | 2.57 | 137 | 0 | 57 | 13,300 |
| 36-38 | profiling | 234 | 349 | 1.5 | 13.6 | 3.32 | 221 | 0 | 372 | 17,019 |
| 38-40 | profiling | 246 | 424 | 0.7 | 9.8 | 2.67 | 173 | 0 | 446 | 15,115 |
| 40-42 | profiling | 241 | 441 | 0.8 | 11.1 | 2.94 | 168 | 0 | 465 | 14,818 |
| 42-44 | profiling | 242 | 444 | 0.9 | 10.8 | 2.91 | 153 | 0 | 468 | 14,044 |
| 44-46 | profiling | 236 | 449 | 0.7 | 10.7 | 2.91 | 145 | 0 | 474 | 13,750 |
| 46-48 | profiling | 242 | 468 | 0.8 | 11.1 | 2.96 | 156 | 0 | 492 | 14,201 |
| 48-50 | profiling | 240 | 483 | 0.7 | 10.7 | 2.91 | 169 | 0 | 507 | 15,091 |
| 50-52 | prof(part) | 214 | 463 | 0.5 | 7.8 | 2.37 | 130 | 0 | 491 | 12,361 |

Profiling-window per-rank line stats (mean / p90 / max / fraction of lines > 0) [FH]: P `#queue-req` 83-89 / 117-124 / 124-130 /
1.00; P `#bootstrap-req` 0.18-0.21 / 1 / 9-13 / 0.15-0.18; P `#inflight-req` 2.5-2.7 / 4-5 / 13-18 / 0.92-0.96; P `#optimistic-req`
0; P `#new-token` mean 16,195-16,217 per forward (max 16,384 = the logged chunked_prefill_size / max_prefill_tokens, p0 server.log
line 344); P `#pending-token` 17.7-22.0 M per rank. D `#running-req` 35.9-38.1 / 47-51 / 63-82 (per-rank cap 256, d0 server.log line
929); D `#prealloc-req`, `#retracted-req`, `#queue-req` 0 in every line; D `#transfer-req` 84-98 / 117-141 / 123-149; D full token
usage 0.25-0.28, pre-allocated usage 0.19-0.23; accept len 3.51.
Caveat: P lines are event-sampled (one per forward), D lines every 40 steps; both are snapshots at the report, not time averages.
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
   (0.229 s); I do not know why. Measurement that would settle it: per-request stamps for `move(..., disagg_prefill_transfer_queue)`
   (`prefill.py:1215`) vs `set_prefill_transfer_queue_entry_time` (`:1258`) vs Success, e.g. `--enable-request-time-stats-logging`.
7. P bootstrap vs D prealloc: D finishes handshake + allocation in 1.2 ms (p99 2.6 ms) but P's bootstrap stage is 55 ms mean
   (p90 0.30 s, p99 0.74 s) [FH]. The gap (D publish -> P poll sees WaitingForInput -> metadata buffer -> finalize) has no own stamp.
8. HiCache wait inside P waiting: meta_info has `storage_prefetch_wait` / `storage_staging_wait` per request (r22 JSON); r20 has only
   `load_back_duration_seconds` (132 events, mean 12.6 ms) [FH].
9. r22 per-request validation (same stack + logging, slower run): per-request P waiting mean 9.14 s vs r22 histogram 9.87 s; forward
   1.776 vs 1.775 s; after-prefill (request_finished_ts - prefill_finished_time) 0.346 vs `prefill_transfer_kv_cache` 0.331 s [FH].
   So meta_info `queue_time`, `forward_entry_time`, `prefill_finished_time` reproduce the stage histograms. Not reconciled: r22
   per-request pre-forward time (`forward_entry - received - queue_time`) mean 9.59 s vs r22 `prefill_bootstrap` 4.85 s
   (populations: received-in-window-and-finished vs exited-bootstrap-in-window). In r22, after P finished, the client saw the first
   token p50 5 ms later, mean 3.2 s, p99 41.6 s (7,772 ISL-joined requests) [FH r22 only].

## 5. Findings (observations, no mechanism claimed)

- Where the time goes, r20 profiling window: of the P chain mean 9.31 s, the P waiting queue is 7.84 s (84 %); its median is 72 ms,
  90.5 % of served requests waited <= 1 s, and the >300 s tail (0.87 %) carries >= 33 % of all served waiting time.
- D-side queues are empty in time: prealloc 1.2 ms (no `#prealloc-req` ever > 0), waiting 0.24 ms, first output 0.5 ms, no
  retractions. D's transfer queue (8.47 s mean, 368 requests) is the same requests that are on P (gauge sums match within 0.5).
- P inflight (KV send) 0.229 s mean, 0.85 s p99; `#inflight-req` 2.5-2.7 per rank. P bootstrap 0.055 s mean.
- The P waiting queue grew during profiling (~40 -> ~480 summed over ranks) while every prefill forward carried ~16.2k of a 16,384
  new-token budget; D ran 36-38 requests per rank (cap 256) at 25-28 % full-token usage.
- Median TTFT 1.6 s ~= prefill forward 1.1 s + small queues; mean TTFT 8.2 s is set by the waiting-queue tail.
- Noticed, out of scope: the P command line passes `--chunked-prefill-size 65536`, but server_args and the P log report
  chunked_prefill_size = max_prefill_tokens = 16384 (p0 server.log line 344).

## 6. Commands (helper: `research/q20261130/scratch/q12qt.py`, NFS copy `$N/analysis/q12qt.py`, md5 cb3cff89)

```bash
R=~/.claude/skills/machine-pool/scripts/spur_remote.sh; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
RN=$N/runs/s12-v3037r20-p3-c768f; B=$N/runs/s12-v3037r20-p3-c768f-c768/bench/aiperf_artifacts
$R "cd $N/analysis; python3 -I q12qt.py client $B/profile_export.jsonl"                              # phases, lambda, client TTFT
$R "cd $N/analysis; python3 -I q12qt.py hist $B/server_metrics_export.csv $RN/gauges.txt $B/profile_export.jsonl"  # section 1
$R "cd $N/analysis; python3 -I q12qt.py little $RN/gauges.txt $B/profile_export.jsonl 6100 6200"    # Little residence
$R "cd $N/analysis; python3 -I q12qt.py batch $RN/p0/server.log $RN/d0/server.log $B/profile_export.jsonl 120"  # section 3
R22=$N/runs/s12-v3120r22-p3log-c768f; B22=$N/runs/s12-v3120r22-p3log-c768f-c768/bench/aiperf_artifacts
$R "cd $N/analysis; python3 -I q12qt.py reqs $R22/p0/server.log $B22/profile_export.jsonl"         # per-request P stages + ISL join
$R "cd $N/analysis; python3 -I q12qt.py hist $B22/server_metrics_export.csv"                       # r22 histograms
```
Code: `git -C /home/yihou/dev/git.16-19/sglang show 6be0d75ae:<path>`; `req_time_stats.py` copy in `scratch/src_req_time_stats.py`.
KB used: pd-agentx-tuning `references/bottleneck-diagnosis.md` sections 1-3, `handoffs/bottleneck-localization` (Little's law,
closure, request-tracing), llm-pd-bottleneck-finder + sglang sub-skill (five states, counter mapping).
