# L4 - Decode side and speculative decoding (SGLang s6-p16d8 vs vLLM llying R14 / repro R5)

Written 2026-11-29. Tags: [FH] first-hand (pointer given), [2H] arithmetic / inference / second-hand.
Read-only analysis; no runs. Windows: SGLang c1536 profiling 2026-11-28 21:40:18-22:40:18Z, c2048 23:22:21Z-00:22:21Z
(client.log "Phase profiling (profiling) started" lines [FH]).

## 0. Answer in five lines (observations, not a causal verdict)
1. SGLang D is not saturated: D `#queue-req` = 0 in every Decode batch line (24,348 lines, both windows), `#prealloc-req` ~0
   (non-zero in 1 of 12,303 lines at c1536 and 357 of 12,045 at c2048), cuda graph True in 100% of lines, KV full usage
   0.24-0.43 mean (max 0.56), running ~85-96 per rank vs graph cap 256 [FH decode lines]. D running equals arrival rate x decode
   residency (Little) [2H]. So D load is set by the request rate coming out of P.
2. Going c1536 -> c2048 (+33% lanes) raised D running per rank only ~5% (88 -> 94) and D gen tok/s +4.6% (42.3k -> 44.2k), while the
   D transfer queue per rank went 34 -> 96 [FH]. The extra lanes landed in the P queue / D transfer queue, not in decode [2H].
3. Per step, SGLang D is slower than vLLM D at equal per-rank batch: engine-level fit step = ~26.5 ms + ~0.36 ms x reqs/rank
   vs vLLM 21.1 ms + 0.335 ms x reqs (R14). At 94 reqs/rank: ~60.7 ms vs ~52.6 ms (+15%) [2H fits on FH data; step definitions differ].
   This does not gate the score today because D is not the saturated stage [2H, follows from 1].
4. Spec decoding is identical by construction: both sides simulate acceptance 3.51 (SGLang `SGLANG_SIMULATE_ACC_LEN=3.51`,
   vLLM synthetic 3.51); logged SGLang accept len 3.508-3.512, accept rate 0.50 [FH]. AL is not a source of the gap.
5. GPU split: SGLang D = 8 of 24 GPUs (33%) vs vLLM 2 of 4 (50%). Per D GPU SGLang carries 5.67 req/s vs vLLM 7.72 req/s (73%);
   per P GPU 2.84 vs 7.72 req/s (37%) [2H from FH qps]. The per-GPU qps gap (1.89 vs 3.86) is concentrated on the P side, and
   SGLang already gives a larger share of GPUs to P than vLLM does.

## 1. Data used
- SGLang D logs: crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s6-p16d8-b/d0/server.log` (12,118 Decode batch lines) and
  `runs/s6-p16d8-c/d1/server.log` (12,525) [FH]. Parsed to `why_half/L4_data/decode_lines.txt` (one row per line: engine, date,
  time, DP, running, #full token, full usage, #window_128 token, window usage, accept len, accept rate, pre-allocated usage,
  #prealloc-req, #transfer-req, #retracted-req, cuda graph, gen tok/s, #queue-req). Scripts `why_half/L4_data/scripts/decode_stats.py`
  (per rank) and `decode_engine.py` (per engine, per 5 min); outputs `decode_stats.out`, `decode_engine.out`.
- Decode batch line is emitted every `decode_log_interval`=40 decode forwards per rank; `gen throughput` = tokens generated since the
  last line / wall time since the last line [FH `debug/sglang_6be0d75/python/sglang/srt/managers/scheduler_components/metrics_reporter.py:926-937`].
  Accept len = accepted tokens / spec forwards over the same 40 forwards (:960). `pre-allocated usage` = sum of `extend_end` of
  transfer-queue requests / `max_total_num_tokens` (:1017, `disaggregation/decode.py:2641-2646`).
- D server args [FH d0 server.log:23 and :928]: max_running_requests 1024 per engine -> `max_running_requests=256` per rank,
  `max_total_num_tokens=92,113,152` per rank, cuda_graph_max_bs_decode 256, DSPARK block 5 (`speculative_num_draft_tokens` 6),
  `disaggregation_decode_allocation_policy='early'`, decode radix off, extra slots 0, `num_reserved_decode_tokens` 512,
  stream_interval 1, `moe_a2a_backend 'none'`, mem 0.85, swa_prefix_tails 0. Env [FH `runs/s6-p16d8/s3_pd_lib.sh:99`]:
  `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.
- Client: `runs/s6-p16d8-c{1536,2048}/bench/aiperf_artifacts/profile_export_aiperf.json` [FH]. D stage histograms:
  `runs/s6-p16d8-c2048/bench/metrics_{before,after}_{3,5}.txt` (engine_type decode) [FH].
- vLLM: `research/llying_latest.md` section 3 (R14 and repro steplog/compare rows) and `research/run_data_timesplit.md` section 1 [FH there].

## 2. SGLang D per rank (window means; 4 ranks per engine) [FH decode_stats.out]

| metric | c1536 d0 | c1536 d1 | c2048 d0 | c2048 d1 |
|---|---|---|---|---|
| running / rank, mean (p50, p90, max) | 88-93 (94-99, 111-118, 146-171) | 85-88 (90-92, 105-112, 140-146) | 94-96 (99-101, 115-117, 135-148) | 92-95 (97-99, 112-119, 134-149) |
| mean step (= span / (40 x intervals)) | 60.0 ms | 57.0 ms | 60.2 ms | 59.3 ms |
| per-line step est. (running x AL / gen) p50 (p10, p90) | 61.6 (40, 67) ms | 59.5 (40, 65) ms | 62.3 (46, 67) ms | 61.0 (46, 66) ms |
| gen tok/s per engine (time-weighted) / per GPU | 21,121 / 5,280 | 21,158 / 5,289 | 22,115 / 5,529 | 22,096 / 5,524 |
| accept len (mean) / accept rate | 3.508 / 0.50 | 3.512 / 0.50 | 3.512 / 0.50 | 3.510 / 0.50 |
| full token usage mean (p90, max) | 0.24-0.27 (0.30-0.34, 0.42) | 0.24-0.26 (0.31-0.33, 0.36) | 0.36-0.42 (0.44-0.50, 0.56) | 0.39-0.43 (0.47-0.51, 0.55) |
| pre-allocated usage (transfer-queue KV) mean | 0.09-0.11 | 0.10-0.11 | 0.22-0.27 | 0.25-0.28 |
| #transfer-req / rank mean (p90) | 34-36 (45-49) | 34-35 (45-50) | 91-104 (120-130) | 95-101 (121-137) |
| #prealloc-req mean (max) | 0 (4) | 0 (0) | 0-0.1 (14) | 0.1-3.5 (71) |
| #queue-req (D waiting) | 0 | 0 | 0 | 0 |
| running + transfer / rank mean (max) | 123-127 (256) | 120-121 (192) | 186-200 (258) | 189-194 (259) |
| cuda graph False lines | 0 | 0 | 0 | 0 |

- Both D engines: 42,279 output tok/s at c1536, 44,210 at c2048 [FH sum]; client output_token_throughput 41,530 / 43,405 tok/s [FH aiperf].
- Client ITL p50 16.82 / 17.14 ms [FH aiperf] = mean step / AL: 60.0/3.51 = 17.1 ms [2H, consistent].
- Little check (c2048) [2H]: D arrival per rank = 45.36 qps / 8 ranks = 5.67 req/s; client decode_duration mean 16.6 s [FH];
  5.67 x 16.6 = 94 = measured running per rank. Client effective_decode_concurrency 753 = 8 x 94 [FH aiperf].
- The first 5 min of each profiling window has low D load: engine running total 135-176 (vs ~360-460 after), gen 12.7-14.8k tok/s
  per engine (vs ~21-24k) [FH decode_engine.out, 5-min idx 0]. Cause not read here (P side or client phase transition); it is ~1/12
  of the window [2H].

## 3. Step-time model (SGLang D) vs vLLM D

Engine-level fit (4 ranks of an engine reported at the same forward index; step = sum(running x AL) / sum(gen); points with engine
total running >= 256) [2H on FH data, decode_engine.out]:

| run | fit | per-rank-equivalent slope |
|---|---|---|
| c1536 d0 / d1 | 26.8 + 0.0915 x total / 26.2 + 0.0908 x total ms | 0.366 / 0.363 ms/req |
| c2048 d0 / d1 | 27.0 + 0.0887 x total / 24.5 + 0.0938 x total ms | 0.355 / 0.375 ms/req |

Binned medians (engine total running -> step) agree: 160-191 -> ~40 ms, 352-383 -> 60-61 ms, 448-479 -> 67-68 ms, 512+ -> ~75 ms [FH].
Small-batch points (total 32-63 -> 23 ms) sit below the line, so the relation is not purely linear across the whole range [FH bins].

vLLM D (R14): dt = 21.1 ms + 0.335 ms x reqs per rank on decode-only steps, mean reqs 180, mean dt 81.5 ms; repro 19.6 + 0.359 x reqs
[FH llying_latest.md:92]. DP2 x TP1, FULL decode graphs to 288 reqs [FH llying_latest.md:44].

| per-rank reqs n | SGLang step (26.5 + 0.364 n) | vLLM step (21.1 + 0.335 n) | SGLang / vLLM | output tok/s per GPU (n x 3.51 / step) SGLang / vLLM |
|---|---|---|---|---|
| 94 (SGLang today) | 60.7 ms | 52.6 ms | 1.15 | 5.4k / 6.3k |
| 204 (vLLM today) | 100.8 ms (extrapolated) | 89.4 ms | 1.13 | 7.1k / 8.0k |
| 256 (SGLang graph / slot cap) | 119.7 ms (extrapolated) | 106.9 ms | 1.12 | 7.5k / 8.4k |

[2H. SGLang observed per-rank max is ~171; rows 204 and 256 are extrapolations. Definition differences: SGLang step = wall time per
spec round from the 40-forward log interval (includes scheduler overhead, idle gaps, rare non-decode work); vLLM step = per-step
recorder on decode-only steps. vLLM D also mixes "prefill-schedule-interval 2" KV-load steps, excluded from its fit. SGLang engine
= 4 GPUs with MoE EP4 via gather/reduce-scatter (`moe_a2a_backend none`, `SGLANG_DP_USE_GATHERV=1 SGLANG_DP_USE_REDUCE_SCATTER=1`
[FH s3_pd_lib.sh:98]); vLLM D MoE parallel layout over its 2 ranks was not read by me.]

Observed per D GPU today: SGLang 5.28-5.53k output tok/s at 94 reqs/rank, 60 ms steps; vLLM R14 ~7.58k at 204 reqs/rank, 83.8 ms
steps [FH/2H llying_latest.md:89-93]. Of the 1.4x per-D-GPU gap, most is batch size (94 vs ~180-204), the remainder is the ~15%
per-step difference at equal batch [2H].

## 4. Is D under-loaded because of P, or slow per step?

- D-side counters say D admits work as fast as it arrives: D waiting queue 0, prealloc queue ~0, running well below the 256/rank
  cap, KV <= 0.56, graphs always on [FH section 2]. The running count is what Little's law predicts from qps and decode residency
  [2H section 2]. A D that limited throughput would show a D waiting queue, a prealloc backlog, KV near 1.0, or running at the cap;
  none appears.
- D residency per request is shorter in SGLang (decode_duration mean 16.6 s, ITL 17 ms) than in vLLM (409 / 15.44 = 26.5 s,
  ITL p50 27.6-29.1 ms) [FH aiperf; 2H division from run_data_timesplit.md:35-38]. In a closed loop with P saturated, D speed
  changes lane occupancy, not qps [2H].
- So: the observed D under-load is upstream-rate-driven; the per-step slowness (+15% at equal batch) is real on these fits but
  is not on the critical path at current load [2H]. It would start to matter once P delivers ~1.4-2x the current rate per D GPU.
- Settling measurement for "D has headroom" beyond extrapolation: a D-capacity probe (e.g. the same P16 with one D engine, or
  a decode-only replay at 150-256 reqs/rank with the d0 graph config) giving measured step vs n above 171/rank.

## 5. Does early D pre-allocation reserve D KV / slots that could otherwise run?

Mechanism [FH]: `disaggregation_decode_allocation_policy='early'` (server args); the router sends the D leg concurrently with the
P leg (vllm_pd_code.md G3: `pd_router.rs:780-800`); D pre-allocates on arrival in `pop_preallocated`
(`debug/sglang_6be0d75/python/sglang/srt/disaggregation/decode.py:1639-1800`), gated by metadata-buffer slots,
`req_to_token_pool.available_size()` (:1778) and a KV token budget that counts running requests as retractable (:1663-1683).
vLLM dispatches the D leg only after the P reply (serial; vllm_pd_code.md:43, :82), so its D holds no KV for P-queued requests.

Observed [FH]:
- D transfer-stage residency (transfer-queue entry -> KV arrived, `decode_transferred`), c2048 bench before->after deltas:
  d0 (metrics_*_3) 1,379,883 s / 93,695 req = 14.7 s; d1 (metrics_*_5) 1,403,559 s / 94,003 req = 14.9 s mean per request
  [2H division]. This delta covers warmup + profiling of c2048. `decode_bootstrap` (prealloc entry -> transfer entry) 0.60 / 0.90 s.
- Transfer-queue holders occupy 0.22-0.28 of the D KV pool (~20-26M tokens per rank) at c2048, 0.09-0.11 at c1536.
- Slots: running + transfer per rank reaches 255-259 = the 256/rank `max_running_requests` in 448 of 12,045 c2048 lines (3.7%),
  coinciding with `#prealloc-req` > 0 (357 lines, max 71; clustered 23:27-23:31Z and 00:07-00:08Z). c1536: 1 line.

Reading [2H]:
- Reserved KV does not stop running requests: D waiting queue is 0 and KV usage stays <= 0.56, so no request with arrived KV waits.
- Reserved slots do bind for ~3.7% of c2048 log lines: then new arrivals cannot pre-allocate on D. In SGLang the P side needs the D
  destination before it can send, so this can delay P-side handoff for those requests; with ~150 requests waiting per P engine
  the effect on P utilisation is probably small, but not measured.
- Forward-looking: if P were fixed so that D ran ~200 reqs/rank (vLLM-like), early allocation plus a transfer queue of
  ~100/rank would exceed the 256/rank slot and graph cap. Levers already in the code: `--disaggregation-decode-allocation-policy
  prefill_complete`, router `--decode-dispatch-limit`, higher D `max_running_requests` / `cuda-graph-max-bs-decode`,
  `--disaggregation-decode-extra-slots` (vllm_pd_code.md G3; server args show extra_slots 0). Untested.
- Settling measurement: c2048 A/B with `prefill_complete` (or dispatch limit) on the same layout, comparing D running/rank,
  P bootstrap-queue time, and score.

## 6. Decode share of the 24 GPUs vs vLLM's 2 of 4

| | SGLang c2048 (24 GPUs) | vLLM R14 / repro (4 GPUs) |
|---|---|---|
| D GPUs / share | 8 / 33% | 2 / 50% |
| qps total (per GPU) | 45.36 (1.89) [FH aiperf] | 15.44 repro (3.86) [FH run_data_timesplit.md:33] |
| req/s per D GPU | 5.67 | 7.72 |
| req/s per P GPU | 2.84 | 7.72 |
| output tok/s per D GPU | 5.53k | 7.36k (repro) / 7.58k (R14) |
| decode concurrency per D GPU | 94 | 204 |
| output tok/s per total GPU | 1.84k | 3.68k (repro) / 3.79k (R14) |
[2H divisions]

- Score ~ qps x ISL / GPUs with input 99% of the score; ISL means are close (116.3k c2048, 125.99k vLLM repro) [FH aiperf], so the
  per-GPU score ratio tracks per-GPU qps [2H].
- Per D GPU SGLang carries 73% of vLLM's request rate; per P GPU 37% [2H]. The D share of GPUs is lower in SGLang than in vLLM, so
  D GPU count is not where the 2.25x is spent.
- Could D shrink? With the step model above, one 4-GPU D engine at the 256/rank cap gives ~7.5k tok/s/GPU = ~30k tok/s < the 44.2k
  needed [2H extrapolation]; the asymptote of n x 3.51 / (26.5 + 0.364 n) is ~9.6k tok/s/GPU, so 4 D GPUs cannot carry today's rate
  under this model. ~6 GPUs would (44.2k / 7.5k = 5.9), but engine granularity is 4 GPUs (TP4 DPA4); TP2 decode crashed earlier
  (BASELINE 3c). A 22-GPU layout would raise per-GPU score by at most 24/22 = +9% at equal qps [2H]. Not measured.

## 7. Open questions (with the measurement that settles each)
1. SGLang D step above 171 reqs/rank (is the +0.36 ms/req slope still linear up to 256?) -> D-capacity probe (P16D4 or decode-only
   replay at 150-256 reqs/rank), step from Decode batch lines.
2. Source of the ~15% per-step gap at equal batch (26.5 vs 21.1 ms intercept; MoE EP4 gather/RS vs vLLM's D layout; DSPARK draft
   path; scheduler overhead) -> torch/rocprof trace of one D rank at ~94 reqs/rank, plus vLLM D trace at the same n; compare
   per-kernel and CPU gaps. Only worth doing after P stops being the limiter.
3. Why D load is ~40% of steady state in the first 5 min of both profiling windows -> P-side Prefill batch lines and client
   per-lane start times over 21:40-21:45Z / 23:22-23:27Z.
4. Effect of early pre-allocation on P handoff when the 256 slot cap binds (3.7% of c2048 lines) -> P `prefill_bootstrap`
   histogram per 5 min vs D `#prealloc-req`; A/B `prefill_complete`.
5. vLLM D MoE layout (TP over 2 ranks vs EP) for the per-step comparison -> `llying_repro/.../decode.cmd` and decode.log
   parallel-config dump.
6. Real (non-simulated) DSPARK acceptance on this workload is unknown on both sides; both runs use 3.51 synthetic, so the score
   comparison is like-for-like but neither number is a real-acceptance number.
