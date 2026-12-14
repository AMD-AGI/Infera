# E1 / host-tier family on llr37-v3, C104 (teammate runs, second-hand)

Stack: llr37 = our best stack (llr35 at C104). v3 = the teammate's PP chunk-wait prefill patch. 4+4: prefill
TP1xPP4 (chunk 8192, `--pp-async-batch-depth 1`, MTP 3/1/4, `SGLANG_PP_COMM_OVERLAP=1`, HiCache write_back
250 GB/rank) -> decode TP4/DPA4 (mem 0.95, kernel overlay, custom all-reduce, tuned BF16 GEMM CSVs). Simulated
acceptance length 2.99. 3600 s scored window, full stack restart per run. Columns follow the teammate's
`summarize_points` output.

## Headline metrics

| Run | Date (scored window) | tok/s/GPU | vs base | output tok/s/GPU | qps | done / dropped | intvty p50 / p90 | ITL p50 / p90 (ms) | TTFT p50 / p90 / mean (s) | E2E p90 (s) | API hit (theoretical) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 2026-10-27 16:58-17:58 | 48,360 | ref | 401.2 | 3.206 | 11,624 / 5 | 66.2 / 57.4 | 15.1 / 17.4 | 6.23 / 14.74 / 8.97 | 45.3 | 96.10 % (96.64 %) |
| HC500 | 2026-10-27 19:53-20:53 | 49,909 | +3.2 % | 415.3 | 3.312 | 12,006 / 5 | 65.0 / 56.5 | 15.4 / 17.7 | 4.78 / 13.36 / 7.19 | 44.3 | 96.28 % (96.57 %) |
| E1 | 2026-10-27 21:56-22:56 | 49,807 | +3.0 % | 410.3 | 3.270 | 11,858 / 5 | 65.5 / 57.8 | 15.3 / 17.3 | 5.32 / 12.50 / 7.56 | 43.8 | 96.05 % (96.61 %) |
| HC500+E1 | 2026-10-28 00:23-01:23 | 50,574 | +4.6 % | 418.1 | 3.335 | 12,100 / 5 | 63.9 / 56.7 | 15.7 / 17.6 | 4.67 / 12.87 / 6.70 | 43.6 | 96.29 % (96.58 %) |
| E1-r2 | 2026-10-28 02:27-03:27 | 49,631 | +2.6 % | 409.7 | 3.267 | 11,852 / 9 | 65.1 / 58.3 | 15.4 / 17.2 | 5.69 / 13.87 / 8.04 | 45.0 | 96.08 % (96.65 %) |
| HC300+E1 | 2026-10-28 04:52-05:52 | 49,583 | +2.5 % | 412.4 | 3.285 | 11,913 / 7 | 64.8 / 57.5 | 15.4 / 17.4 | 5.61 / 14.04 / 7.84 | 44.4 | 96.18 % (96.55 %) |

## Prefill and decode logs (scored window)

| Run | full-chunk beat median (ms) | beat p10 / p50 / p90 / p99 | uncached prefill tok/s | waiting mean | bins with a queue | decode running total median | decode prealloc-wait / transfer-wait |
|---|---|---|---|---|---|---|---|
| base | 380 | 257 / 381 / 940 / 1,633 | 15,076 | 6.27 | 82 % | 47 | 6.8 / 21.6 |
| HC500 | 382 | 254 / 382 / 917 / 1,565 | 14,741 | 4.04 | 65 % | 48 | 5.1 / 18.4 |
| E1 | 328 | 232 / 328 / 820 / 1,504 | 15,624 | 4.92 | 78 % | 50 | 4.8 / 19.6 |
| HC500+E1 | 324 | 235 / 326 / 898 / 1,755 | 14,991 | 3.16 | 63 % | 52 | 4.8 / 17.3 |
| E1-r2 | 321 | 231 / 323 / 836 / 1,588 | 15,522 | 4.94 | 78 % | 50 | 6.0 / 20.2 |
| HC300+E1 | 331 | 235 / 332 / 869 / 1,603 | 15,107 | 4.90 | 75 % | 51 | 5.9 / 19.8 |

## Prefill `/metrics` counters, PP0 (whole deployment lifetime)

| Run | computed tokens | device hit | host hit | evictions (per step) | eviction total / avg | evicted / step | load-back / step | backup tokens / time | host used / total (tokens) |
|---|---|---|---|---|---|---|---|---|---|
| base | 84.8M | 998M | 520M | 12,005 (1.16) | 1,686 s / 140 ms | 57K | 50K | 513M / 254 s | 21.7 / 21.7M |
| HC500 | 82.7M | 988M | 576M | 12,073 (1.20) | 1,388 s / 115 ms | 64K | 57K | 433M / 211 s | 43.4 / 43.4M |
| E1 | 86.0M | 1,022M | 537M | 1,153 (0.11) | 525 s / 456 ms | 58K | 51K | 539M / 266 s | 21.7 / 21.7M |
| HC500+E1 | 82.9M | 984M | 599M | 1,262 (0.12) | 495 s / 392 ms | 66K | 59K | 451M / 215 s | 43.4 / 43.4M |
| E1-r2 | 86.2M | 992M | 563M | 1,200 (0.11) | 550 s / 459 ms | 61K | 53K | 554M / 275 s | 21.7 / 21.7M |
| HC300+E1 | 83.9M | 1,007M | 547M | 1,167 (0.11) | 545 s / 467 ms | 61K | 53K | 549M / 264 s | 26.0 / 26.0M |

Eviction total time per PP stage (s), PP0 / PP1 / PP2 / PP3:
base 1,686 / 1,492 / 1,693 / 1,329; E1 525 / 355 / 409 / 381; E1-r2 550 / 359 / 429 / 397;
HC500 1,388 / 1,175 / 1,309 / 1,053; HC500+E1 495 / 320 / 377 / 351; HC300+E1 545 / 353 / 438 / 383.
`dropped` (KV destroyed without host backup) = 0 in all runs. Steps = computed tokens / 8192.

## Prefill trace summaries (torch profiler)

| Trace | Steps | GPU busy | idle before step | scheduler blocked | top blocking call |
|---|---|---|---|---|---|
| base, PP0 | 30 | 54 % | median 155-212 ms (across stages) | 4,714 ms / 13,330 ms (35 %) | hipEventSynchronize in writing_check via evict_for_alloc, 3,700.8 ms x42 |
| base, PP1 | 30 | 52 % | (as above) | 37 % | same sync site |
| E1, PP0 | 120 | 56 % | - | 9,864 ms / 48,337 ms (20 %) | hipMemcpyWithStream in early-send `kv_to_page_indices`, 4,947.3 ms x54; evict_for_alloc sync 950.5 ms x14 |
| E1, 4 stages aligned | 87 | busy 263 / 248 / 251 / 255 ms per step | 220 / 237 / 246 / 246 ms per step | own launch delay 56 / 99 / 55 / 31 ms per step | idle split PP0: pp recv 68, sync 43, pp send 41, evict/load-back 37 ms per step |
