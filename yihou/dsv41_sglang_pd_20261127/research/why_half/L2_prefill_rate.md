# L2 - SGLang prefill throughput per P GPU now (s6-p16d8: bounded replay ON, Mooncake, P16D8)

Written 2026-11-29 ~05:00Z. Lens 2 of the "why half" analysis. Tags: [FH] = read from a log / counter / code line at the
given pointer; [2H] = arithmetic or inference on [FH] numbers. All times UTC (server-log stamps line up with the aiperf
client clock: profiling starts 21:40:17.9 in client.log and the boundary batches log at 21:40:18-19 [FH]).

## 0. Headline (numbers only)

| quantity | vLLM PD (BASELINE §2) | SGLang s6-p16d8 c1536 | SGLang s6-p16d8 c2048 | tag |
|---|---|---|---|---|
| uncached prefill tok/s per P GPU, window avg | 42.8k (R14), 38.9-40.0k (repro) | **29.9k** (engines 29.7-30.0k) | **31.0k** (engines 30.8-31.2k) | [FH logs; vLLM FH steplog via BASELINE] |
| full-chunk (16k) cadence per rank, p50 | 346 ms step (repro), R14 mean 332 / p50 347 ms | **507 ms** (p10 484, p90 551) | **502 ms** (p10 482, p90 533) | [FH; definitions differ, §1] |
| back-to-back rate at full chunks | 16,384/346 ms = 47.4k | 16,384/507 ms = 32.3k | 32.6k | [2H] |
| window avg / back-to-back | 92% step time of wall (steplog) | 92.5% | 95% | [2H] |
| computed (uncached) fraction of client input | 4.29% (R14), 4.08% (repro) | **8.98%** | **9.37%** | [FH llying_latest.md:87; 2H for SGLang, §4] |

**Result of the decomposition (§4, [2H], identity closes within 1%):** vLLM/SGLang score = 503,150/223,695 = 2.25x =
(P GPU share 0.50/0.667 = 0.75) x (uncached rate per P GPU 42.8k/29.9k = 1.43) x (computed fraction of input
8.98%/4.29% = 2.09). The per-P-GPU prefill rate is now a 1.25-1.43x factor (it was ~2.7x in BASELINE, PD-A, bounded replay
OFF). The larger factor in this decomposition is that SGLang computes ~2.1x more uncached tokens per input token. Why it
does is outside this lens and is **not measured here** (open question Q1).

## 1. Sources, windows, method

- Logs [FH]: crusoe NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s6-p16d8/{p0,p1}/server.log`,
  `runs/s6-p16d8-b/p2/server.log`, `runs/s6-p16d8-c/p3/server.log` (one server lifetime 20:48Z -> 00:5xZ covers both
  points; run_point.log: "server NOT stopped").
- Windows [FH client.log "Phase profiling ... started" / "sending complete"]: c1536 21:40:17.9-22:40:18.0Z;
  c2048 23:22:21.5Z-00:22:21.6Z (11-28/29). Filter used: log stamp in [21:40:18, 22:40:18) and [23:22:22, 00:22:22),
  i.e. 3600 s each. Warmup windows: c1536 21:15:19-21:40:17, c2048 22:52:36-23:22:21.
- Parser: `research/why_half/L2_scripts/l2_prefill.py` (run on the login node via stdin, read-only); output
  `L2_scripts/l2_out.json` (per window / engine / DP rank). Gap-by-bucket numbers in §2c came from an awk one-liner over
  the same lines (window starts trimmed by 12-13 s to drop the boundary gap).
- Line semantics [FH code, sglang 6be0d75 = image source per sglang_pd_code.md §0]:
  - In PD prefill, `report_prefill_stats` is called once per processed batch from the result-processing path
    (`disaggregation/prefill.py:1321`), and logs per DP rank.
  - `#new-token` = `log_input_tokens` (raw extend tokens of the batch); `#cached-token` = prefix hit, set to 0 for chunked
    continuations (`managers/schedule_policy.py:1021-1028`), so `cached+new` per batch is a **lower bound** on context.
  - `input throughput (token/s)` = (new + replay tokens) / time since the previous prefill log on that rank
    (`managers/scheduler_components/metrics_reporter.py:736-743`). I use gap = new/thr as the per-rank batch-to-batch
    interval. `#replay-token` (encoder-SWA replay) was 0 in every window line [FH], so gap is exact up to float rounding.
  - The chunk is 16,384 per DP rank: "DP attention is enabled. chunked prefill size is adjusted from 65536 to 16384"
    (p0 server.log 20:48:01) and server_args `max_prefill_tokens=16384` [FH]. P pool per rank: max_total_num_tokens
    82,510,336, SWA 968,448, max_running_requests 128 per rank (p0 log 20:51:51-53) [FH].
- Definition difference vs vLLM: vLLM's 346 ms is a steplog step duration for full 16,384-token chunks; the SGLang number
  is the interval between consecutive result-processing log lines on one DP rank (overlap scheduler; includes CPU-side
  scheduling). They measure the same cadence only if both engines are back-to-back busy; flagged wherever compared.
- Per-GPU: every SGLang P engine is TP4 DPA4 EP4 on 4 GPUs; one DP rank = one GPU's attention/batch; engine uncached
  rate / 4 = per P GPU. vLLM P is DP2 x TP1, one rank = one GPU. So "per DP rank" and "per GPU" coincide for both.

## 2. Per-P-GPU rate, cadence, batch sizes

### 2a. Rate per engine and per rank [FH l2_out.json]

| window | engine | uncached tok/s (engine) | per P GPU | rank min / max | batches/rank | `#queue-req` mean/rank | `#inflight-req` mean/rank | reqs per batch |
|---|---|---|---|---|---|---|---|---|
| c1536 | p0 | 120,154 | 30,038 | 29,945 / 30,124 | 6,919-6,946 | 13.5 | 2.71 | 2.37 |
| c1536 | p1 | 120,193 | 30,048 | 29,859 / 30,301 | 6,931-6,999 | 14.9 | 2.59 | 2.33 |
| c1536 | p2 | 118,734 | 29,683 | 29,051 / 29,987 | 6,844-6,925 | 13.4 | 2.64 | 2.40 |
| c1536 | p3 | 119,270 | 29,818 | 29,759 / 29,961 | 6,882-6,962 | 12.3 | 2.64 | 2.33 |
| c1536 | all 16 GPUs | 478,350 | **29,897** | | | | | |
| c2048 | p0 | 124,180 | 31,045 | 30,924 / 31,199 | 7,060-7,083 | 44.5 | 2.78 | 2.54 |
| c2048 | p1 | 124,756 | 31,189 | 30,543 / 31,746 | 7,026-7,164 | 45.0 | 2.64 | 2.38 |
| c2048 | p2 | 123,917 | 30,979 | 30,687 / 31,487 | 7,036-7,119 | 44.9 | 2.58 | 2.38 |
| c2048 | p3 | 123,178 | 30,795 | 30,346 / 31,615 | 6,988-7,122 | 45.9 | 2.56 | 2.39 |
| c2048 | all 16 GPUs | 496,031 | **31,002** | | | | | |

- Cross-check: the task's gauge time-averages (P waiting ~149-161 per engine = ~37-40/rank, inflight 11-13 per engine) are
  consistent with the log's per-rank 41-48 / 2.6-2.8 at c2048 [2H; log values are sampled at batch time].
- P has a backlog: `#queue-req >= 1` on 88-93% of batches per rank at c1536 and 92-96% at c2048 [FH l2_out.json backlog_n/n].
  c2048 tripled the per-rank queue (13 -> 45) and raised the rate by 3.7% (29.9k -> 31.0k) [2H]. I read this as "P runs
  near its back-to-back rate in both points"; the 3.7% is roughly the ramp-up loss difference (§3a).
- DP-rank imbalance is small: per-rank rates within -2.1%/+1.4% of the engine mean at c1536 (worst p2: 29,051 vs 29,987),
  within -2.0%/+2.4% at c2048 [2H on FH].
- Batch-level hit `cached/(cached+new)` = 0.911 (c1536), 0.907 (c2048), ranks 0.898-0.921 [FH]; harness "gpu(token)"
  0.9077, theoretical 0.9676 (c1536 run_point.log) [FH].

### 2b. Batch-size distribution [FH l2_out.json hist; all ranks pooled]

| window | batches >= 16,000 new tokens | batches 12,288-16,000 | batches < 12,288 | tokens in batches < 16,000 | tokens in batches < 12,288 |
|---|---|---|---|---|---|
| c1536 | 85.2% | ~9-12% per rank | ~3-6% per rank | 10.7% | **1.1%** |
| c2048 | 86.7% | ~7-15% per rank | ~2-5% per rank | 10.6% | **0.8%** |

- Mean new tokens per batch 15.3-16.0k per rank; reqs per batch 2.2-2.7 [FH]. For comparison vLLM R14 tokens/step mean
  14,469 (p50 16,384), repro mean 11,171 [FH llying_latest.md:81]. SGLang P batches are as full as or fuller than vLLM's.
- Batches < 12,288 tokens occur almost only when that rank's queue is empty (§2c: c1536 q>0 & <12,288 = 21 batches of
  ~110k). The 12,288-16,000 bin at q>0 has mean ~15.8k (e.g. p0/DP0: 9,140,481 tok / 578 batches) [FH]; consistent with
  page-rounded admission (`compute_charge` uses the rounded extend length unless `exact_chunk_fill`,
  `schedule_policy.py:983-985`) [FH code; that this is the cause is 2H]. Upper bound on the fill loss: 1 - 15.5k/16.384k
  ~ 5% [2H].
- Mean context per batch (lower bound, cached+new) 162-183k tokens per engine [FH/2H]; vLLM ctx_sum p50 252k for its
  full chunks [FH RD §2a]. SGLang's full-chunk batches are 1.47x slower with no larger (logged) context.

### 2c. Cadence by batch size and queue state [FH awk over window lines, all engines pooled; gap in s]

| window | bucket | rank queue | n | gap p10 | gap p50 | gap p90 |
|---|---|---|---|---|---|---|
| c1536 | >= 16,000 | q>0 | 92,014 | 0.484 | **0.507** | 0.551 |
| c1536 | 12,288-16,000 | q>0 | 10,160 | 0.488 | 0.512 | 0.555 |
| c1536 | >= 16,000 | q=0 | 2,084 | 0.283 | 0.387 | 0.830 |
| c1536 | < 1,024 / 1-4k / 4-8k / 8-12k | q=0 | 1,497 / 2,729 / 1,104 / 474 | 0.04-0.12 | 0.34-0.39 | 1.19-1.32 |
| c2048 | >= 16,000 | q>0 | 95,284 | 0.482 | **0.502** | 0.533 |
| c2048 | 12,288-16,000 | q>0 | 10,649 | 0.485 | 0.508 | 0.537 |
| c2048 | >= 16,000 | q=0 | 2,377 | 0.310 | 0.432 | 0.549 |
| c2048 | < 12,288 (all buckets) | q=0 | 4,012 | 0.12-0.21 | 0.36-0.40 | 1.03-1.11 |

- Small batches show a ~0.35-0.40 s p50 gap, close to the full-chunk 0.50 s [FH]. With DP attention all 4 ranks run each
  forward together (MoE EP4), so a rank's small batch shares a forward with other ranks' full chunks; the per-batch cost
  of a small batch alone is therefore not separable from these lines [2H]. What part of the 507 ms is fixed per-forward
  cost vs per-token cost is **not measured** (Q2).
- Per-rank line count is 6,844-7,164 per 3600 s = mean 0.50-0.53 s per logged batch [FH/2H], matching the gap p50.

### 2d. Idle gaps and stalls [FH]

- Gaps > 2 s inside the windows: the largest ones (7-171 s) are all the first line at the window start
  (21:40:18-20, 23:22:22), i.e. the gap began in the warmup->profiling drain, not inside the window [FH, awk listing].
  Excluding those, in-window idle > 2 s is: c1536 p3 21:52:18 ~5 s (DP2, DP3); c2048 p3 00:06:28 -> 00:06:59 **31.1 s on
  all 4 ranks with `#queue-req` 48-55 per rank** (an engine-wide freeze with backlog). No other engine has a gap > 5 s in
  either window.
- p3 00:06 freeze: no non-HTTP log line from p3 between 00:06:28 and 00:06:59 except two shortest-prefill-first notices
  (00:06:08, 00:06:16); no WARN/ERROR/timeout line in that minute [FH grep]. Cost: 31 s x ~124k tok/s ~ 3.8M uncached
  tokens ~ 0.2% of the window's total [2H]. Cause unknown (Q3).
- Stall 22:55:52 -> 22:57:44 (p3, c2048 **warmup**, not a profiling window): one 112.4 s gap on all 4 ranks (line at
  22:57:44, `#new-token` 16384, `#cached-token` 0, q 56-68 per rank) [FH]. 5 s gauges (`runs/s6-p16d8/gauges.txt`) show
  p3 `num_queue_reqs` (sum of ranks) frozen at 250 and `num_prefill_inflight_queue_reqs` frozen at 2 from 22:55:55 to
  22:57:42, then draining again (247 at 22:57:48 ... 182 at 22:59:19) [FH]. Other engines in 22:55:00-22:59:30: max gap
  0.68-2.2 s [FH]. p3 log in that interval has only three shortest-prefill-first notices and /metrics HTTP lines; no
  error/timeout [FH]. The task's "22:58:45" end is not what the batch lines show; batches resume at 22:57:44.
  (In the same gauge rows d0/d1 report 0 running/transfer/prealloc; I did not check whether that is real or a gauge-label
  issue.) Separately, p3 logs Mooncake "Sync batch data transfer timeout after ~30.4-30.9 s" at 22:12:15 and 23:08:36-37,
  followed by "Prefill transfer failed ... KVTransferError: Decode instance ..." on DP2 at 23:08:37-53 [FH], both outside
  the profiling windows.
- Profiling-start ramp: all four engines drop to 9.9-19.5k tok/s per GPU for the first 4-5 minutes of the c1536 window
  (21:41-21:44/45) and to 15.7-24.4k for 23:23-23:26 at c2048 [FH per-minute series]. In those minutes p0/DP0 has
  `#queue-req` 0.0-0.4 and 6.0-9.3k new tokens per batch, then q jumps to 14-19 at 21:45 (c1536) and to 37-70 at 23:27-28
  (c2048) [FH]. Warmup ends with in_flight=1 (client.log 21:40:17, 23:22:20) [FH], i.e. the closed loop starts the
  profiling window nearly empty. Minute p50 per GPU is 31.1-31.4k (c1536) and 31.6-31.9k (c2048) [FH] vs window averages
  29.9k / 31.0k: the ramp costs ~4.5% (c1536) and ~2.5% (c2048) of the window rate [2H]. Whether vLLM's runs see the same
  ramp was not checked (Q5).

## 3. Comparison with vLLM (same metric where possible)

| | vLLM | SGLang c1536 | SGLang c2048 | ratio vLLM/SGLang | tag |
|---|---|---|---|---|---|
| uncached tok/s per P GPU | 42,844 (R14 rank mean), 38.9-40.0k (repro) | 29,897 | 31,002 | 1.25-1.43 | [FH both; 2H ratio] |
| full-chunk interval p50 | 346 ms (repro step) / 347 ms (R14 p50) | 507 ms | 502 ms | 1.45-1.47 | [FH; definitions differ §1] |
| steady-minute p50 per GPU | - | 31.1-31.4k | 31.6-31.9k | 1.23-1.38 vs vLLM avg | [FH; 2H] |
| P waiting per rank | 27-29 (repro), ~70 (R14) | 12-15 | 44-46 | | [FH] |
| tokens per batch, mean | 14,469 (R14), 11,171 (repro) | ~15.5k | ~15.8k | | [FH] |
| context per full batch | ctx_sum p50 252k | >= 162-179k mean (lower bound) | >= 162-183k | | [FH/2H] |
| prefill step composition | R14 rank-0 5.38 s profile: comm 42%, routed MoE ~830 ms, sparse MLA 256 ms, shared ~250 ms | **no SGLang P trace exists** | | | [FH BASELINE §2] |

Change since BASELINE (PD-A, bounded replay OFF, MoRI, P4D4 c256, openai node): back-to-back per rank 17.5k -> 32.3k
(+85%), full-chunk gap 0.92 s -> 0.507 s, window avg per GPU 10.4-13.6k -> 29.9-31.0k [FH both; 2H ratios]. Several
things changed at once (bounded replay ON, Mooncake vs MoRI, crusoe vs openai node, load c256 -> c1536, P per-rank
`max_running_requests` 128 vs 64); this lens cannot attribute the +85% to any one of them.

## 4. Score arithmetic: what if SGLang P GPUs ran at vLLM's per-GPU rate

Identity [2H]: input tok/s per GPU = (P GPUs / all GPUs) x (uncached tok/s per P GPU) / (computed fraction of input f),
where f = uncached tokens / client input tokens, and input is ~99% of the score.

- SGLang c1536: client input = qps 43.1428 x ISL 123,534.5 = 5.330M tok/s (run_point.log) [FH]; uncached 478,350 tok/s
  [FH logs] -> f = 8.98%. (16/24) x 29,897 / 0.0898 = 222.0k input tok/s/GPU; score 223,695 [FH] -> identity holds.
- SGLang c2048: input 45.4993 x 116,301.7 = 5.292M tok/s; uncached 496,031 -> f = 9.37% [2H on FH]. ISL fell 6%, f rose,
  rate +3.7%, score -0.6%.
- vLLM R14: 0.5 x 42,844 / 0.0429 = 499k vs score 503,150 [2H on FH llying_latest.md:80-87] -> identity holds.
- Engine-counter cross-check of f (p0, c1536 server lifetime incl. warmup, metrics_after_0.txt): prompt_tokens_total
  5.677G, cached_tokens_total{device} 5.102G, uncached_prompt_tokens_histogram_sum 0.575G -> 10.1% [FH counters, 2H].
- Floor from the trace: theoretical hit 0.9676 -> f >= 3.24% [FH run_point.log; 2H]. SGLang f = 2.8x the floor;
  vLLM 4.29% = 1.33x its floor (theo 0.967) [2H].

What-ifs at P16D8, holding everything else fixed (qps limited by P only; D and transfer assumed to keep up, which is
**not established** - see Q4) [all 2H]:

| scenario | uncached/P GPU | f | score tok/s/GPU |
|---|---|---|---|
| measured c1536 | 29.9k | 8.98% | 223,695 |
| P rate = vLLM repro | 38.9-40.0k | 8.98% | ~291-299k |
| P rate = vLLM R14 | 42.8k | 8.98% | ~320k |
| f = vLLM (4.08-4.29%), SGLang rate | 29.9k | 4.08-4.29% | ~468-492k |
| both at vLLM values | 38.9-42.8k | 4.08-4.29% | ~610-700k (P16D8 gives P 2/3 of GPUs vs vLLM's 1/2) |
| measured SGLang rate and f, but at P:D 1:1 | 29.9k | 8.98% | ~166k |

So raising only the per-P-GPU rate to vLLM's would give ~1.3-1.43x (~290-320k), not 2.25x. Closing the remaining
factor needs f (uncached tokens per input token) to fall [2H]. The last rows need D-side output at ~2.2-3.1x today's
qps; D gen today is ~20.5-20.9k tok/s per D engine (task figures) and its capacity at higher qps is unmeasured.

## 5. Open questions (each with the measurement that settles it)

- **Q1 (largest factor in §4): why does SGLang compute 8.98-9.37% of input vs vLLM 4.08-4.29% (trace floor 3.24%)?**
  Facts on record: no host KV tier on SGLang P (HiCache off) vs vLLM UMBP tier serving 0.568 of input [FH BASELINE §2];
  P radix evicts ~45-57M tokens per rank over the c1536 server lifetime (`sglang:evicted_tokens_total`,
  metrics_after_{0,1,2}.txt) with an 82.5M-token full pool and a 968,448-token SWA pool per rank [FH]; router is
  `cache_aware` with `--dp-aware`, no session key [FH BASELINE §2]. Settles with: per-request first-turn vs later-turn
  cached-token split (per-request log or `--enable-request-time-stats-logging`, joined to aiperf session/turn ids), which
  separates (a) wrong-rank/engine routing of a session's next turn, (b) eviction (full vs SWA pool; compare evicted tokens
  with a run at larger `swa-prefix-tails`/SWA ratio), (c) page/chunk granularity, (d) retries after transfer failure.
- **Q2: what is inside the 507 ms full-chunk interval (vs vLLM 346 ms)?** No SGLang P trace exists. Settles with: torch
  profiler / rocprof trace of ~10 P forwards at c1536 steady state (attention, indexer, routed MoE A8W4, shared expert,
  all-reduce/all-gather of TP4 MoE-EP4, DSPARK draft prefill, scheduler CPU / `process_batch_result` sync, idle), compared
  with llying's R14 rank-0 profile. A P-only A/B for a8w4 vs a4w4 MoE (BASELINE lever) and for DPA4/EP4 vs smaller TP
  would split it further.
- **Q3: p3 engine-wide freezes (112 s in warmup 22:55:52-22:57:44; 31 s in c2048 profiling 00:06:28-00:06:59) with a
  backlog and no log line.** Settles with: py-spy dump of the 4 p3 scheduler PIDs during a freeze (or SGLang soft-watchdog
  stack dump), plus Mooncake transfer-engine logs at that time on p3 and d1.
- **Q4: would D and the transfer path carry 1.3-2.2x today's qps?** Out of this lens; the task numbers show D decode
  transfer queue ~340-362 per engine at c2048. Settles with: a run where P is made artificially faster (e.g. shorter ISL
  trace at equal session count) and D/transfer queues are watched, or the D/transfer lens.
- **Q5: does vLLM's measured window also include a 4-5 min empty-start ramp?** Settles with: per-minute computed tok/s from
  the vLLM steplog over its profiling window (`research/data/vllm_p_steplog_ts.json` if it has per-minute series).
- **Q6: per-batch fixed cost.** Under DP attention a small batch shares its forward with other ranks; to get the
  fixed-vs-per-token split, log forward start/end per rank (or `LOG_FORWARD_ITERS` + sub-second timestamps) and fit
  forward time vs max-rank tokens.
