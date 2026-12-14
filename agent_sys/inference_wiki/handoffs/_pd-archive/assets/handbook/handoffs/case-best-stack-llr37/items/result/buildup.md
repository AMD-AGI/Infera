# llr37 build-up: kept steps llr1 -> llr37 (GLM-5.2, simulated acceptance)

AgentX total tok/s per GPU over 8 GPUs, 3600 s, single runs unless noted. Source: the run ledger section A.

Each step is one variable vs the previous best. Steps below about 1 % are inside the noise band and are **not
individually established**: llr6, llr13, llr14, llr35, and llr10 (neutral).

| step | run | change | conc | score | delta vs previous | status |
|---|---|---|---|---|---|---|
| 1 | llr1 | reproduce the teammate's 4+4 kit (PP4xTP1 prefill, DPA4 decode, R2 on) | C80 | 37,392 (teammate 37,310) | — | base |
| 2 | llr3 | `index_share_for_mtp_iteration` true, both legs | C80 | 37,743 | +0.9 %, TPOT -3.4 % | kept |
| 3 | llr5 | KF decode kernels (sparse MLA, indexer logits, MoE) | C80 | 40,777 | +8.0 % | kept |
| 4 | llr6 | decode custom all-reduce on | C80 | 40,937 | +0.4 %, TPOT -4.8 % | kept (hazard) |
| 5 | llr7 | decode `SGLANG_OPT_USE_TOPK_V2=false` (KF top-k engages) | C80 | 41,679 | +1.8 % | kept |
| 6 | llr10 | decode mem 0.93 | C80 | 41,453 | neutral, TTFT p90 -8 % | neutral-kept |
| 7 | llr11 | prefill `--pp-async-batch-depth 1` | C80 | 42,506 | +2.5 % | kept (hazard) |
| 8 | llr13 | decode `--stream-interval 30` | C80 | 42,892 | +0.9 % | neutral-kept |
| 9 | llr14 | decode `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | C80 | 43,043; config mean 42,689 (3 runs) | +0.35 % | neutral-kept |
| 10 | llr21/21r/22 | prefill `SGLANG_PP_COMM_OVERLAP=1` | C80 | mean 43,399 | +1.7 % vs llr14 mean; TTFT p90 6.8 vs 9.5 s | kept (hazard) |
| 11 | llr23 | concurrency 80 -> 88 | C88 | 44,233 | +1.9 % | kept |
| 12 | llr24 | concurrency 96 | C96 | 44,432 | +0.45 % | kept |
| 13 | llr27 | MTP K5 -> K3 (EAGLE 3/1/4, sim 2.99) | C96 | 46,565 | +4.8 % vs llr24 | kept |
| 14 | llr29 | + draft experts online FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) | C96 | 47,014 | +1.0 % vs llr27 | kept |
| 15 | llr32 | + aiter BF16 GEMM csv #1 (75 shapes) | C96 | 47,447 | +0.9 % | kept |
| 16 | llr33 | decode mem 0.93 -> 0.95 | C96 | 47,957 | +1.1 % | kept |
| 17 | llr35 | + aiter BF16 GEMM csv #2 (49 FP8-draft shapes) | C96 | 47,843 (llr35r 47,950; mean 47,897) | -0.2 % | neutral-kept |
| 18 | llr37 | concurrency 96 -> 104 | C104 | 48,713; mean of 3 48,204 | +1.7 % vs 47,897 | kept |

Notes:
- Draft FP8 alone on K5 (llr26) gave 45,066 (+1.4 % vs llr24).
- The K3 delta mixes a real step-time gain with an acceptance modeling choice: 2.99 at K3 vs 3.61 at K5.
- Decode step p50 went 55.3 ms (llr24) -> 42.3 ms (llr35). Per-run deltas: K3 -10.7 ms, draft FP8 -1.3 ms,
  GEMM retune -1.2 ms.
- K3 also freed decode graph memory: verify graph 10.51 -> 7.46 GB per rank; free memory after verify capture
  10.42 -> 13.47 GB. Decode mem 0.95 then ran on K3 (llr33), where on K5 (llr8, C80, with KF + custom AR) it had
  failed with "HSA out of resources". That the freed graph memory is the reason is an inference.
