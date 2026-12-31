355: ## a25 (a22 with prefill changed to chunk 4096 + threshold 2048) = **56,342 tok/s/GPU**, +0.6% vs a22, +5.1% vs the a8 config on the same node, +5.6% vs sglang (11-24 22:38, node-001, single run)
356: 
357: | node-001 (single run each) | a22 B (chunk 8192 + threshold 4096) | **a25 B (chunk 4096 + threshold 2048)** | sglang P4D4 |
358: |---|---|---|---|
359: | tok/s/GPU | 56,004 | **56,342** | 53,351 |
360: | Steady state from 300 s / 300–1800 s | 58,914 / 60,593 | **59,250 / 60,779** | — |
361: | Interactivity p50 / p90 | 69.7 / 65.2 | **70.4** / 64.3 | 69.9 / 60.8 |
362: | ITL p50 / p90 (ms) | 14.4 / 15.3 | **14.2** / 15.5 | 14.3 / 16.4 |
363: | TTFT p50 / p90 / p99 / mean (s) | 2.37 / 5.61 / 17.3 / 3.13 | **2.03 / 5.56 / 16.7 / 2.95** | 4.20 / 9.23 / — / 5.65 |
364: | Prefill engine TTFT / queueing / compute (s) | 1.77 / 0.64 / 0.87 | **1.66** / 0.71 / **0.69** | — |
365: | Decode engine TTFT / queueing (s) | 1.06 / 0.68 | **0.99 / 0.62** | — |
366: | Mean prefill segment of requests with < 2,048 uncached tokens (s) | 1.61 | **1.47** | — |
367: | 300 s window containing minute 42 (the 950k-token request) | 59,609 | 58,282 | — |
368: | Prefill log stalls | 0 | 0 | — |
369: 
370: - Halving the chunk cut prefill compute / pipeline time 0.87 → 0.69 s, and threshold 2048 added only 0.07 s of queueing; client mean TTFT −0.18 s, estimated at +0.5% by "about 3% per second of TTFT", measured +0.6%.
371:   The difference from a22 is at the edge of single-run fluctuation (about 0.5%) but the mechanism is consistent; a25 is provisionally taken as the current best configuration, and later runs all build on it.
372: - Gate: a25 only ran the shadow-comparison gate (S side, Triton part); the two prefill parameters only change scheduling, not numerics. Config `once/score-a25-B.env`.
373: - Next, a27 (<allocation>, pinned to node-001, B only): a25 + decode `--gpu-memory-utilization 0.97` (KV +4%, `once/score-a27-B.env`), score expected around 01:00.
374: 
375: ## a22 (combination: a8 config + prefill threshold 4096 + the third version of Triton top-k) = **56,004 tok/s/GPU**, **+4.5%** vs the a8 config on the same node, +2.9% vs threshold only (11-24 20:43, node-001, single run)
376: 
377: | node-001 (same node) | a19 A (a8 config) | a19 B (+ threshold 4096) | a20 B (+ chunk 4096) | **a22 B (+ threshold 4096 + Triton top-k)** | sglang P4D4 |
378: |---|---|---|---|---|---|
379: | tok/s/GPU | 53,610 | 54,449 | 54,036 | **56,004** | 53,351 |
380: | Steady state from 300 s | 56,262 | 57,185 | 56,741 | **58,914** | — |
381: | Interactivity p50 / p90 | 65.0 / 60.7 | 65.2 / 60.5 | 64.7 / 60.5 | **69.7 / 65.2** | 69.9 / 60.8 |
382: | ITL p50 / p90 (ms) | 15.4 / 16.5 | 15.4 / 16.5 | 15.5 / 16.5 | **14.4 / 15.3** | 14.3 / 16.4 |
383: | TTFT p50 / p90 / mean (s) | 2.50 / 6.85 / 3.87 | 2.44 / 6.14 / 3.33 | 2.08 / 6.37 / 3.48 | 2.37 / **5.61 / 3.13** | 4.20 / 9.23 / 5.65 |
384: | Prefill engine TTFT / queueing / compute (s) | 2.26 / 1.15 / 0.82 | 1.84 / 0.70 / 0.87 | 2.02 / 1.17 / 0.58 | 1.77 / **0.64** / 0.87 | — |
385: | Decode engine TTFT / queueing (s) | 1.23 / 0.79 | 1.19 / 0.81 | 1.15 / 0.74 | **1.06 / 0.68** | — |
386: | Decode FULL step median (ms) / samples with some rank's KV > 95% | 45 / 33% | 46 / 30% | — / 33% | **42 / 24%** | — |
387: 
388: - **Combined, the two gain more than the sum of their individual gains** (+1.6% and +1.4% → +4.5%): in a18, with Triton alone, faster decode pushed requests back to prefill sooner (prefill queueing +0.12 s, cancelling out half);
389:   with threshold 4096, prefill queueing instead keeps falling (0.70 → 0.64 s), so the gain from faster decode is kept. Decode-side KV is also looser (KV-full samples 30% → 24%, decode queueing 0.81 → 0.68 s).
390: - **Relative to sglang P4D4: throughput +5.0%, ITL p50 flat (14.4 vs 14.3), p90 better (15.3 vs 16.4), interactivity p50 flat, p90 better (65.2 vs 60.8), TTFT mean 3.13 vs 5.65 s.**
391: - Gate clean (GSM8K 31/32, longctx 32/32, garbled output 0); real acceptance 3.476 (3 runaway responses; 3.342 after removing them, within the normal range of 3.34–3.38; see the gate re-analysis below).
392: - Config: `once/score-a22-B.env` (`p4d4-pair3.sh`, `S_TOPK=1 S_TOPK_IMPL=triton`, `S_P_ARGS="--long-prefill-token-threshold 4096"`, the rest = a8 config).
393: - **Pair on a second node, node-002 (a24, single run each): B 53,462 vs A (a8 config) 53,418, only +0.1%**. But side B was hit by a prefill stall unrelated to the configuration:
394: 
395:   | node-002 | a24 A (a8 config) | a24 B (a22 config) |
396:   |---|---|---|
397:   | tok/s/GPU | 53,418 | 53,462 |
398:   | 300–1800 s (before the stall) | 57,617 | **59,433 (+3.2%)** |
399:   | Second half | 54,801 | 53,478 (−2.4%) |
400:   | ITL p50 / p90, interactivity p50 / p90 | 15.5 / 16.5, 64.7 / 60.7 | **14.5 / 15.5, 69.0 / 64.3** |
401:   | TTFT mean, prefill engine TTFT / queueing / compute (s) | 4.01, 2.36 / 1.23 / 0.85 | 4.81, 3.17 / 1.20 / 1.03 |
402:   | Prefill log stalls (`scripts/engine_stalls.py`) | +42 min 50 s | +35 min 40 s, **+49 min 91 s** |
490: - **Shadow-comparison result (a25 S side = a23 after fixing the reader thread, <allocation>, node-001, 11-24 21:05; `results/a25/S/shadow-lines.txt`): Triton top-k is exact row by row on production logits**.
491:   Totals over the 4 decode ranks for the whole gate:
492: 
493:   | | Target-model layers | Draft layer |
494:   |---|---|---|
495:   | Rows compared (of which length ≥ 2,048) | 7,158,144 (1,958,880) | 345,224 (93,276) |
496:   | Triton-selected values differ from vLLM built-in (inexact) / float bits differ / wrong count / duplicate or out of range | **0 / 0 / 0 / 0** | **0 / 0 / 0 / 0** |
497:   | Rows with ties at the k-th largest | 1,308 (0.07% of rows ≥ 2,048) | 13 |
498:   | Selection differs only on tied elements: Triton vs built-in / aiter vs built-in / Triton vs aiter | 733 / 790 / 591 | 7 / 9 / 8 |
499: 
500:   The three implementations differ from each other only in which tied elements they pick, at frequencies of the same order (the aiter currently in use and the vLLM built-in actually differ the most); 0 rows have a k-th largest of 0 (gate contexts about 14k).
501:   This gate itself is clean (real acceptance 3.481, 4 runaway responses). **The Triton top-k correctness issue is hereby closed.**
502: - Refit over 15 gates (adding a22 B, a21 B2; `results/gate-accept/fit-1124-1915.txt`): off 3.366, Triton all layers 3.358, target layers only 3.350, draft layer only 3.341,
503:   between-group difference ≤ 0.7%, per gate ±0.4%; the conclusion is unchanged.
