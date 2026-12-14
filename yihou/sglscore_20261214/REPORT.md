# New InferenceX SGLang score: DSv4.1-Flash MI355X (2026-12-14)

Analysis by teammate sglscore (read-only; no runs). Saved by the lead from the teammate's message.

## Bottom line
- The new result is **InferenceX #5503**, merged 2026-12-12 04:55Z (author 1am9trash, co-author wunhuang). It was published from sweep **run 48606278809** (head a4231832, 2026-12-10); the ingest comment reports 15 new benchmark rows in production.
- It is a **single-node aggregated** recipe (`dsv41flash-fp4-mi355x-sglang-agentic-dspark`, `disagg: false`), **not P/D**. No DSv4.1 MI355X SGLang P/D config is merged; #5589 (ours) is OPEN.
- The higher score comes from **two new points**: DEP2 (TP2, EP2, attention DP2, HiCache DRAM) at c128 and c256. c256 gives **382,077 tok/s/GPU**. The previous result (#5029, run 43344632854) topped out at 181,052 at c64.
- At the 13 concurrencies both runs measure, throughput moved between −1.5% and +3.3%. The InferenceX staged-run check found 9 of 15 new points dominated by a replaced point, all within 3% on E2E except TP2 c8.
- The new c256 beats our #5589 c768 on tok/s/GPU (+28%) and TTFT (1.1 s vs 12.6 s), and loses on TPOT (23.3 vs 14.9 ms). Engine cache hit is 0.959 for them and 0.532 for us.

## Headline table
All rows use the same dataset (`semianalysis_cc_traces_weka_062126`, 393 entries), a ~3600 s window, and theoretical cache hit ~0.967.

| Result | Topology (GPUs) | Conc | tok/s/GPU | out tok/s/GPU | TTFT p50/p90 s | TPOT p50 ms | Intvty p50/p90 | E2E p90 s | Engine hit |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| **New #5503** (run 48606278809) | TP2 EP2 aDP2 HiCache (2) | 256 | **382,077** | 2,919 | 1.11 / 2.33 | 23.3 | 42.9 / 40.3 | 58.2 | 0.959 |
| New #5503 | TP2 EP2 aDP2 HiCache (2) | 128 | 255,413 | 2,119 | 0.71 / 1.43 | 16.7 | 60.0 / 50.2 | 40.5 | 0.959 |
| New #5503 | TP2 aDP2 (2) | 64 | 178,317 | 1,288 | 0.71 / 2.55 | 10.8 | 92.7 / 72.1 | 26.9 | 0.966 |
| Prev #5029 (run 43344632854) | TP2 DP2-attn (2) | 64 (max) | 181,052 | 1,319 | 0.75 / 2.45 | 10.3 | 97.4 / 73.3 | 26.2 | 0.966 |
| Ours #5589 attempt 3 (run 49083567384) | 2P TP2/EP2/DPA + 1D TP4/EP4/DPA (8) | 768 | 297,895 | 2,294 | 12.6 / 34.9 | 14.9 | 67 / 47 | 59.2 | 0.532 |
| Ours #5589 | same | 896 / 1024 | 278,676 / 272,613 | 2,212 / 2,215 | 19.0 / 22.8 (p50) | 14.1 / 14.0 | 71 / 71 (p50) | — | 0.523 / 0.525 |

Matched points, new vs previous, tok/s/GPU:

| Topology | Change by concurrency |
|---|---|
| TP2 | c1 +2.4%, c2 −2.0%, c4 −2.5%, c8 −0.3%, c16 +0.3%, c32 +0.4% |
| TP4 | c1 +0.9%, c2 −1.4%, c4 +1.7%, c8 +3.3%, c16 +0.3% |
| DP2 | c32 −0.3%, c64 −1.5% |

- TTFT p50 is lower at most low-concurrency points (for example TP2 c1: 0.42 s to 0.15 s).
- TP2 c8 regressed: p90 TTFT +78%, p90 E2E +26%. This comes from lowering max-running-requests from 16 to 2, a trade the author says was deliberate.
- Sessions per GPU: new c256 = 128, ours c768 = 96.

## Config diff

| Item | Prev #5029 | New #5503 (DEP2 c128/c256) | Ours #5589 attempt 3 |
|---|---|---|---|
| Image | sglang-rocm v0.5.23-rocm10-mi35x-20261111 | v1.0.0-rocm10-mi35x-20261209 @sha256:acf04a5e (sglang 03f956eadd) | v0.5.23-20261111 |
| Serving | single node, aggregated | single node, aggregated | P/D: 2P x TP2 + 1D x TP4 (8 GPUs) |
| Parallelism | TP2, DP2 attention, EP1 | TP2, `attn-dp-size 2`, **`ep-size 2`**, dp-lm-head | P TP2/EP2/DP2, D TP4/EP4/DPA |
| Max concurrency | 64 | **128, 256** (new rows) | 768 / 896 / 1024 |
| Speculative decoding | DSPARK block 5, real acceptance | same | DSPARK block 5, **`SGLANG_SIMULATE_ACC_LEN=3.51`** |
| KV offload | none | **HiCache DRAM**, ratio 2.7, io direct, `page_first_direct`, write_back | HiCache on P, ratio 1.5 |
| Engram | env host table, per rank | `engram-config` cpu, per_node; c256 adds `SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1` | env host table, per rank |
| Router | Python `sglang-router`, cache_aware, dp-aware | **`sgl-router` session_aware** on `x-smg-routing-key`, dp-aware, 14400 s timeouts; aiperf sets the key from the correlation id | Infera router 0.3.4, kv-aware |
| Scheduler | per point | shortest-prefill-first; prefill-decode-interval 10 (c128) / 12 (c256); prefill delayer (low watermark 0.7); load balance by total_requests | P shortest-prefill-first; D max-running 1024 |
| max-running / CUDA-graph batch | — | equal to conc (128/256); graph bs 64/128 | P 512/128, D 1024/256 |
| Chunked prefill | — | 24576 / 32768 (12k/16k per rank) | P 32768 |
| mem-fraction | — | 0.85 | P 0.85, D 0.84 |
| Kernel env flags (DEP2) | — | MEGA_MHC, FP4 indexer OPUS prefill + rowgroup, RADIX_TOPK, Q_ROPE_QUANT, INDEX_K_PAGE8, SILU_MXFP8_FLYDSL, DP gather FP8, routed MXFP8 gather, RAGGED_VERIFY static, OPUS_SPARSE_PREFILL 0 | a subset (INDEX_K_PAGE8, DP gatherv/reduce-scatter, shared-expert TP1) |
| Low-concurrency points | monokernel-backend amd | `enable-amd-monokernel` + 7 DSpark fold envs; lower caps at TP2 c2/c8 and TP4 c2 | — |
| Tokenizer | fastokens on c32 only | fastokens on all points | fastokens |
| Workload / metric | AgentX cc-traces-weka-062126 | **unchanged**; the infx code change only rescales the KV-pool report by `dp_size*attn_dp_size` (`infx/results/agentic/backends/sglang.py`), which does not affect throughput or latency | same |

## Attribution (ranked)
1. **The new DEP2 + HiCache points at c128/c256 carry the whole headline gain.**
   - Evidence: `amd-master.yaml` gains one search-space row in the #5503 diff.
   - Run 48606278809's `results_bmk` has c128 = 255k and c256 = 382k. The previous run stops at c64 = 181k.
   - The gain comes from going further up the throughput-latency curve (TPOT p50 rises from 10.8 ms at c64 to 23.3 ms at c256). It is not a faster engine at fixed load.
2. **Which part of the DEP2 recipe carries the gain has not been measured.**
   - There is no earlier CI run of this point to compare against: the old image never had an EP2 + HiCache point.
   - EP2, HiCache, the kernel env flags, the v1.0 image and sgl-router session_aware all changed together.
   - The only router evidence is second-hand: the commit message says the Python router on SGLang 1.0 split sessions across DP ranks (c256 316k vs 395k). No CI artifact found contains that number. The five other sweep runs on the branch (48475380984, 48604603030, 48605958658, 48777691654, 48923267115) have no `results_bmk`.
3. **The v1.0 image and recipe port show no measurable throughput change at existing points** (−2.5% to +3.3%, one run each). The lower TTFT at low concurrency can't be pinned to one change, because the image, fastokens and the DSpark fold envs changed together.
4. **No workload or metric change was found.** Loader, window and theoretical cache hit are identical.

## Compared with ours (#5589)
- Same dataset and metric. Their c256 vs our c768:
  - tok/s/GPU +28%, output tok/s/GPU +27%
  - TTFT p50 about 11x lower
  - engine overall cache hit 0.959 vs 0.532
  - TPOT p50 1.56x worse (23.3 vs 14.9 ms)
- The setups differ, and none of these differences has been measured as the cause:
  - 2 GPUs aggregated vs 8 GPUs P/D
  - 128 vs 96 sessions per GPU
  - v1.0 vs v0.5.23 image
  - real acceptance vs simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.51` in our attempt3 config)

## Open questions and the measurement that would settle each
- **Image vs recipe at DEP2:** run the #5503 c256 override on v0.5.23-20261111 (old flag spellings).
- **Router contribution:** run c256 with the Python `sglang-router` and with `sgl-router` session_aware on the same image, in CI.
- **Our 0.53 vs their 0.96 cache hit:** compare the engines' cached/prompt token windows. This is already an open item in our ci_5589 README.
- **Does our P/D beat DEP2 at equal load per GPU:** run four DEP2 replicas (8 GPUs) at c1024 against our 2P1D at c1024, on the same image.

## Sources
- PR https://github.com/SemiAnalysisAI/InferenceX/pull/5503: merge 0e1c6e8c, the perf-changelog entry, the staged-run verification comment (F3 FAIL / F4 WARN) and the ingest comment.
- Companion cookbook PR sgl-project/sglang#56967, merged.
- Runs: new 48606278809 and previous 43344632854 (`results_bmk/agg_bmk.json`).
- Local copies: `/var/tmp/yihou/sglscore_20261214/{new_bmk,old_bmk}/agg_bmk.json`; table script `/var/tmp/yihou/sglscore_20261214/scripts/tab.py`; InferenceX clone `/var/tmp/yihou/sglscore_20261214/repo/ix`.
- Our data: `yihou/dsv41_router_infera_20261210/dsv41_router_infera.packup_20261210/results/ci_5589/`.
