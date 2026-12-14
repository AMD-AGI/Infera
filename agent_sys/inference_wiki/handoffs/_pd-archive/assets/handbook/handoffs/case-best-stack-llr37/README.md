# Best stack llr37 (48,204 mean of 3 at C104) and its composition

## Purpose

This case documents the best GLM-5.2 PD-AgentX stack reached in the campaign. "llr37" is the label of the best-stack
run: the llr35 stack run at concurrency 104 (C104). Its three C104 runs scored 48,713 / 48,103 / 47,795 total
tok/s per GPU, mean **48,204**, spread about +-1 %. The best single run is llr51 (llr37 + decode mem 0.96) at 48,806.
llr51 was never replicated.

The shape is "4+4" cross-node 1P1D on MI355X:
- `<prefill-node>`: one prefill instance, PP4 x TP1, chunk 8192, HiCache 250 GB per rank with write_back,
  shortest-prefill-first, `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1`.
- `<decode-node>`: one decode instance, TP4 / DP4 attention-DP (DPA4). It runs EAGLE MTP 3/1/4, an FP8 draft MoE,
  the kernel team's decode overlay (KF), custom all-reduce on, `SGLANG_OPT_USE_TOPK_V2=false`, mem 0.95, and two
  mounted aiter BF16 GEMM tuning csvs.
- Router: kv-aware (overlap weights 20/2) + session affinity on the prefill pick + R1 (prefill guard released at
  completion) + R2 (decode input demand on).

The node records what is in the stack, what each piece was measured to give, what the stack looks like at its
operating point, and what was tried on top of it and rejected. It also records why the stack is **not deliverable as
is**:
- All scores use simulated MTP acceptance (2.99 at K3), so they are timing-only. With real acceptance the stack
  garbled (a teammate's bisect, second-hand; see `best-stack-garble`).
- For InferenceX publication, the KF overlay, the FP8 draft, the mounted GEMM csvs and the engine-file patch are not
  allowed (a teammate's compliance review, second-hand).

Transferability: **[specific]**. The numbers are GLM-5.2 / MI355X / this image only. The **composition method**
transfers: reproduce the best external kit first, stack one variable at a time, re-find the concurrency peak after
each big change, replicate the best, and keep a correctness-safe twin measured next to it.

Takeaway for a new model:
- Use this stack as a checklist of lever families, in the order they paid off on GLM-5.2, not as a recipe:
  1. shape (PP prefill + DPA decode, cross-node);
  2. router (R2);
  3. decode kernels (+8.0 %);
  4. prefill pipelining (pp-async +2.5 %, comm overlap +1.7 %);
  5. concurrency;
  6. MTP depth (K5 -> K3, +4.8 %);
  7. draft quantization (+1.0 %);
  8. GEMM tuning of shapes that fell back to untuned (+0.9 %);
  9. decode KV memory (+1.1 %);
  10. concurrency again (+1.7 %).
- Three of the knobs that made the 48k number were correctness hazards in the teammate's bisect (second-hand):
  prefill PP comm overlap, prefill `--pp-async-batch-depth 1` (without the chunk-wait fix) and decode custom AR.
  Our own "garble-free" sweep removed only overlap and custom AR (pp-async 1 stayed on, no fix applied). It peaked
  at 44,245 (C88, single run) and was unstable: 37,919-44,245. Its correctness was not checked.

## Tree position

- Parent handoff: `glm52-case-study` (GLM-5.2 case study: the 20.7k -> 48.2k climb). Ancestors:
  `glm52-case-study` -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no tree node of their own):
  - the stack composition per leg (exact knobs);
  - the build-up table llr1 -> llr37 (the kept steps);
  - the C104 replicates and the measurement accounting;
  - the operating-point profile (decode / prefill counters, KV pools, teammate trace);
  - the tail experiments on top of llr37 (rejected / neutral / open);
  - the cost of the "garble-free" settings (correctness not checked);
  - the teammate's prefill HiCache family on llr37 + patch v3 and its prefill profile (second-hand);
  - the compliance status of each stack item (second-hand).
- Cross-links (edges from tree.final.json):
  - `caveat -> best-stack-garble`: the stack garbles under real acceptance. That handoff carries the bisect, the
    chunk-KV race and patch v3.
- Related tree nodes that explain the individual pieces (elsewhere in the tree, not edges; some are handoffs,
  others are covered inside their parent handoff):
  - `shape-4plus4-pp4-dpa4`, `prefill-pp4-tp1`, `pp-async-batch-depth`, `pp-comm-overlap`, `prefill-chunk-size`,
    `prefill-spf`, `hicache-write-policy`, `hicache-evict-headroom`;
  - `router-kv-aware-recipe`, `router-r1-guard-release`, `router-r2-decode-demand`;
  - `kf-decode-overlay`, `topk-v2-gating`, `fused-indexer`, `aiter-gemm-retune`;
  - `mtp-depth`, `draft-quantization`, `index-share-for-mtp`;
  - `decode-mem-fraction`, `decode-kv-capacity`, `hsa-oor-headroom`, `decode-max-running-graph-bs`;
  - `concurrency-sweep`, `noise-replicates`, `case-llrepro-48k` (the phase that built this stack),
    `case-rejected-ledger`, `case-open-items`.

## How to run

`items/command` holds the full launch recipe in placeholder form, plus the checks to run before trusting a score.

### The stack (llr37), per leg

| leg | knob | value in llr37 | piece it belongs to |
|---|---|---|---|
| prefill | parallel layout | `--tp-size 1 --pp-size 4`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`, `--disable-overlap-schedule`, EP1 | PP4 prefill (kit) |
| prefill | chunk | `--chunked-prefill-size 8192 --max-prefill-tokens 8192` (kit default 16384) | chunk 8192 (kit) |
| prefill | memory | `--mem-fraction-static 0.88` | kit |
| prefill | scheduling | `--schedule-policy shortest-prefill-first` | SPF (kit) |
| prefill | HiCache | `--enable-hierarchical-cache --hicache-size 250 --hicache-ratio 1.5 --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first`, env `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` | HiCache (kit) |
| prefill | PP pipelining | `--pp-async-batch-depth 1`; env `SGLANG_PP_COMM_OVERLAP=1` | llr11 / llr21 (correctness hazard) |
| prefill | engine file | patched `deepseek_v2.py` mounted read-only (reads `config.hidden_size` on middle PP stages) | kit patch (not upstream) |
| both | MTP | `--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` (the prefill needs the same flags so it ships draft KV) | K3 (llr27) |
| both | index share | `--json-model-override-args {"index_share_for_mtp_iteration":true}` | llr3 |
| both | KV / attention | `--kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton` | kit |
| both | kit flags | `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` | kit (not isolated; see Watch out) |
| decode | parallel layout | `--tp-size 4 --dp-size 4 --enable-dp-attention`, EP1, DCP1 | DPA4 (kit) |
| decode | memory | `--mem-fraction-static 0.95` (kit 0.92, last-wins) | llr33 |
| decode | graphs / running | `--max-running-requests 256 --cuda-graph-max-bs-decode 256`; effective per-DP-rank bound 64 | kit |
| decode | frontend | `--tokenizer-worker-num 4`, `--stream-interval 30`, env `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | kit / llr13 / llr14 |
| decode | custom all-reduce | `--disable-custom-all-reduce` removed (kit hook `DECODE_CUSTOM_AR=1`) | llr6 (correctness hazard) |
| decode | kernels | KF overlay on `PYTHONPATH`, env `${KF_PREFIX}_KF_SPARSE=1 ${KF_PREFIX}_KF_INDEXER=1 ${KF_PREFIX}_KF_MOE=1`, `SGLANG_OPT_USE_TOPK_V2=false` | llr5 / llr7 |
| decode | draft quantization | env `SGLANG_GLM_NEXTN_MOE_PTPC=1` (draft experts online FP8; existing flag) | llr26 / llr29 |
| decode | GEMM tuning | two aiter BF16 tuned csvs mounted into `aiter/configs/model_configs/` (75 rows + 49 rows) | llr32 / llr35 |
| decode | simulated acceptance | `SGLANG_SIMULATE_ACC_LEN=2.99`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` | measurement waiver |
| transfer | Mooncake | all 8 RDMA NICs in `MC_TE_FILTERS` / `--disaggregation-ib-device`, GID index 1, dma-buf on, `MC_DISABLE_HIP_TRANSPORT=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18 MC_MAX_MR_SIZE=1073741824`, bootstrap / waiting timeouts 1800 s | kit |
| router | policy | `--router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on` | kit (R1, R2) |
| load | AgentX | C104, 3600 s, 10 warm-up requests per lane | llr37 |

### Procedure (for a new model)

0. Before a costly run (a new stack item, a kernel, a shape change), do the cheap analysis in `## Open directions`:
   read the stage counters, the code path and upstream issues, and write down which hypotheses the run should
   separate. Skip the run if the analysis already decides it.
1. Reproduce the strongest known external kit on your nodes first. Here a teammate's 4+4 kit gave 37,392 vs his
   37,310. Record its exact launch line (`engine-config.env`, router startup).
2. Stack one variable per run against the current best. Use the order of the build-up table under Result as a
   priority prior:
   - structural / kernel levers first;
   - then MTP depth and draft precision;
   - then GEMM shapes and memory.
3. After every big change, re-find the concurrency peak. On GLM-5.2 it moved C80 -> C96 -> C104, and C108 / C112
   were already past the knee.
4. When the best point looks found, replicate it at least twice. The llr37 single run was 1.1 % above its
   3-run mean.
5. Keep a correctness-safe twin of the stack and measure it at its own concurrency peak, so the price of each unsafe
   flag is known (`best-stack-garble`). Verify the twin with real acceptance (prompts longer than the chunk, at
   concurrency 1 and high); on GLM-5.2 the "garble-free" twin was timed but never correctness-checked, and it still
   carried `--pp-async-batch-depth 1`.
6. Tag stack items with their publication compliance as you add them (see the compliance table under Result).
7. When several consecutive one-knob changes land inside the noise band (as llr41 / llr50 / llr52 did at C104),
   step back: re-check which leg binds and look at the structural options in `## Open directions` instead of the
   next small knob. Keep some budget for exploratory runs.

### Measurement and decision rule

- Score = AgentX total tok/s per GPU over all 8 GPUs, as reported in the JSON. It counts replayed input tokens,
  including cache hits. For llr37: input 48,310.33559 + output 402.95180.
- Keep a change only if it beats the current mean by more than the spread (about +-1 % here) **and** the stage
  counters move the right way: qps, decode step p50, prefill PP0 batches/s, prealloc-wait, TTFT. Treat a gain with
  flat qps and a shifted ISL (as llr51) as "candidate, replicate".
- Quick log greps worth doing before trusting a score (a minimum bar, not a checklist to polish; they catch
  silent no-ops, e.g. llr22's fused-indexer switch whose patch target did not exist):
  - the PP4/TP1 and TP4/DPA4 layouts, and 3/1/4 MTP flags on both roles (a mismatch is a correctness issue);
  - the overlay's `[<prefix>-kf] installed: ['INDEXER', 'MOE', 'SPARSE']` line on the decode processes;
  - aiter merged the csvs (0 "not found tuned config" lines);
  - the transfer-timeout count.

## Result

All scores: AgentX total tok/s per GPU (8 GPUs), 3600 s, simulated acceptance (3.61 at K5 before llr27, 2.99 at K3
from llr27 on). They are timing-only, with no correctness claim. Single runs unless noted. The run-to-run spread is
about +-1 % at C104 (3 runs: 47,795-48,713) and +-0.1 % at C96 (llr35 / llr35r 47,843 / 47,950). Evidence class:
experiment (own) unless marked. Detailed tables: `items/result/buildup.md`, `items/result/runs.csv`.

### Headline

| run | conc | score | reference | delta | status |
|---|---|---|---|---|---|
| llr37 | C104 | 48,713 | C96 stack mean 47,897 (llr35 / llr35r) | +1.7 % | kept (best) |
| llr37r | C104 | 48,103 | 2-run mean 48,408 | — | replicate |
| llr37r2 | C104 | 47,795 | drift control after the garble-free runs | — | replicate |
| **llr37 x3** | C104 | **48,204 mean** | spread +-1 % | +0.6 % vs 47,897 (computed) | **base** |
| llr51 | C104 | 48,806 | C104 mean 48,204 | +1.2 % | open (not replicated) |

Accounting for the llr37 run (from the raw JSON):
- 11,627 profiled records; 1,155 warm-up records dropped; 5 error records;
- QPS 3.20894;
- TTFT p50 / p90 5.97246 / 14.97585 s; mean TPOT 15.03 ms.

### Build-up (kept steps, llr1 -> llr37; from the run ledger)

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
  failed with "HSA out of resources". That the freed graph memory is the reason is an inference; llr8 and llr33
  differ in more than MTP depth.

### Operating point of llr37 (C104, own counters)

| quantity | value |
|---|---|
| decode per DP rank: running mean / p50 / p90 | 11.4-12.6 / 11-12 / 18-20 |
| decode KV token usage mean / max | 0.92 / 1.00 (all 4 ranks) |
| decode prealloc-wait fraction (bins with prealloc requests > 0) | 0.56-0.58 |
| decode step p50 / p90 | 42.6-42.8 / 51.8-52.3 ms |
| decode KV pool per rank | 3,043,840 tokens, 135.22 GB + 2.01 GB draft (fp8_e4m3) |
| decode verify graph after capture | mem 7.76 GB, avail 7.56-7.69 GB; 27 captured bs (1-8, 10-32 step 2, 40-64 step 4) |
| prefill PP0 | 1.93 batches/s, new 15,309 tok/s, cached 391,450 tok/s, hit 0.962 |
| prefill PP0 new tokens per batch mean / p50 | 7,917.88 / 8,162 (chunk 8192) |
| prefill PP0 queue-req mean / frac > 0 | 6.50 / 0.89 |
| prefill KV pool per PP stage | 10,738,496 tokens, 108.97-124.45 GB |
| qps / TTFT p50 / TPOT (ledger) | 3.209 / 6.0 s / 15.0 ms |
| ISL by 10-min bucket (mean) | 94,239 (first bucket) to 161,349 (peak bucket) tokens; bucket p90 up to 316,186 |

At C104 the decode KV usage is 0.92 with prealloc-wait 0.58, and the prefill PP0 queue is non-empty in 89 % of
samples (the bottleneck window covers 46.9 min of the run). Reading: both legs look near saturation (inference from
these counters, not a controlled test); C108 and C112 measured worse: -1.8 % and -5.3 % vs the 48,204
mean of 3 (-2.2 % vs the 2-run mean 48,408 for C108; -6.3 % vs the 48,713 single run for C112).

### Tail experiments on top of the stack

One variable each.

| run | change | conc | score | reference | delta | status |
|---|---|---|---|---|---|---|
| llr38 | prefill chunk 8192 -> 16384 | C96 | 46,862 | 47,897 (C96 mean) | -2.2 % | rejected: PP0 batches 1.93 -> 1.34/s, KV transfer p50 2.0 -> 3.0 s |
| llr39 | concurrency 104 -> 112 | C112 | 45,668 | 48,713 (llr37) | -6.3 % | rejected: decode KV 0.95, prealloc-wait 0.90, GPU prefix hit 0.43 -> 0.39 |
| llr43 | concurrency 104 -> 108 | C108 | 47,322 | 48,408 (2-run mean) | -2.2 % | rejected: prealloc-wait 0.73, TTFT p50 8.0 s |
| llr40 | decode `--enable-dp-lm-head` | C104 | 46,898 | 48,408 | -3.1 % | rejected: step p50 42.4 -> 43.0 ms |
| llr41 | decode `--enable-dp-attention-local-control-broadcast` | C104 | 48,027 | 48,408 | -0.8 % | neutral |
| llr42 | KF fused decode indexer (rows <= 48; bit-identical 48/48) | C104 | 47,674 | 48,408 | -1.5 % | not kept: step p50 42.4 -> 43.1 ms |
| llr50 | decode `ROCM_QUICK_REDUCE_QUANTIZATION=INT4` | C104 | 48,010 | 48,204 | -0.4 % | neutral (activation not logged) |
| llr51 | decode mem 0.95 -> 0.96 | C104 | 48,806 | 48,204 | +1.2 % | open: qps 3.208 flat, ISL 120.8 k, prealloc-wait 0.58 -> 0.51 |
| llr52 | decode DP controller blocking poll instead of busy-poll | C104 | 47,402 | 48,204 | -1.7 % | neutral in the ledger; step p50 42.3 ms unchanged |
| llr53 | prefill mem 0.88 -> 0.91 | C104 | not run | — | — | open (stopped at start, machines released) |
| llr17b | prefill chunk 8192 -> 4096 (earlier C80 stack, decode mem 0.92) | C80 | 42,225 | 43,043 (llr14) | -1.9 % | rejected (-1.1 % vs the llr14 config mean 42,689); with decode mem 0.93 (llr17) the run crashed |

Other checks on the stack (own):
- Router: no circuit-breaker-open events in the llr37 / llr37r router logs, so `--breaker-failure-threshold` was left
  at 3 (not run).
- Prefill GEMM shapes: with PP4 x TP1 and chunk 8192 the prefill logged 3,523 distinct untuned BF16 GEMM shapes in 6
  (N, K) classes (M 1-8192; harvested from llr45, the overlap-off run). TP1 adds the 24576 x 6144 class compared with
  a TP4 prefill. A bucketed retune was planned, not run.

Earlier side tests on the C96 stack:

| run | change | conc | score | reference | delta | status |
|---|---|---|---|---|---|---|
| llr36 | decode mem 0.96 | C96 | 47,861 | 47,843 (llr35) | +0.04 % | neutral |
| llr34 | MXFP4 draft instead of FP8 | C96 | 47,282 | 47,447 (llr32) | -0.3 % | neutral; real acceptance lower |
| llr31 | per-rank graph cap 64 -> 80 (K3) | C96 | 46,406 | 46,565 (llr27) | -0.3 % | neutral |
| llr28 | MLA bmm per-M configs (3 JSONs) | C96 | 44,847 | 44,432 (llr24) | +0.9 % | neutral (inside the +-0.9 % spread) |

### Cost of the "garble-free" settings (own runs, still simulated acceptance)

"Garble-free" = PP comm overlap off and decode custom AR off. These runs still had `--pp-async-batch-depth 1` without
the chunk-wait fix, which the teammate's bisect also found to break long prompts (second-hand). Their output
correctness was never checked; they measure throughput cost only.

| run | change vs llr37 | conc | score | reference | delta | note |
|---|---|---|---|---|---|---|
| llr44 | prefill `SGLANG_PP_COMM_OVERLAP` off | C104 | 41,457 | 48,408 | -14.4 % | PP0 1.93 -> 1.61 batches/s, TTFT p50 6.3 -> 9.2 s |
| llr45 | llr44 + decode custom AR off | C104 | 42,186 | 41,457 | +1.8 % | step p50 40.5 -> 43.4 ms |
| llr45r | replicate of llr45 | C104 | 37,919 | 42,186 | -10 % | 17 transfer timeouts (1800 s) |
| llr46 | llr45 at C96 | C96 | 42,543 | — | — | — |
| llr47 | llr45 at C112 | C112 | 39,475 | — | — | prealloc-wait 0.94 |
| llr48 | llr45 at C88 | C88 | 44,245 | 48,204 | -8.2 % | best garble-free point; single run; decode KV 0.81, prealloc-wait 0.23 |

The garble-free stack is prefill-bound by its counters (PP0 1.5-1.7 batches/s vs 1.93 on llr37), and its peak moved
down to C88 or lower.

`Decode transfer failed ... timed out after 1800 s` lines:
- overlap on: llr37 3, llr37r 4, llr37r2 2;
- overlap off: llr44 12, llr45 14, llr46 5, llr47 21, llr45r 17, llr48 1 (1-21 per run).

This is a correlation only; the mechanism was not measured.

### Teammate's prefill HiCache family on llr37 + patch v3 (second-hand, C104, single runs except E1)

The teammate's patch v3 fixes the PP chunk-KV race; its throughput cost is unmeasured (one 48,360 run on another node
pair, no same-node A/B). On that base, the teammate varied only the
prefill HiCache knobs:

| variant | score | delta vs base | qps | TTFT p50 s | TPOT p50 ms |
|---|---|---|---|---|---|
| base (llr37-v3) | 48,360 | — | 3.206 | 6.23 | 15.1 |
| E1 `SGLANG_EVICT_HEADROOM_TOKENS=524288` | 49,807 / 49,631 (2 runs) | +3.0 / +2.6 % | 3.270 / 3.267 | 5.32 / 5.69 | 15.3 / 15.4 |
| `--hicache-size 500` | 49,909 | +3.2 % | 3.312 | 4.78 | 15.4 |
| hicache 500 + E1 | 50,574 | +4.6 % | 3.335 | 4.67 | 15.7 |
| hicache 300 + E1 | 49,583 | +2.5 % | 3.285 | 5.61 | 15.4 |

HiCache 500 GB per rank exceeds the InferenceX DRAM budget. These runs are not part of the llr37 stack, and they ran
on a different node pair than our runs (the base 48,360 vs our C104 2-run mean 48,408 is a cross-pair comparison).
They show that at C104 prefill-side cache knobs still move the score: the prefill queue was non-empty in 82 % (base)
to 63 % (HC500 + E1) of bins; TPOT stayed 15.1-15.7 ms.

Prefill profile of the same base (teammate, second-hand, single runs):
- One 4-GPU PP4 prefill instance delivered 14,741-15,624 uncached tok/s across the family.
- PP0 beat (step) time grows with the cached context of the batch: p50 367 ms at 0-50 k cached tokens to 438 ms at
  > 400 k (correlation only). The median batch was about 8,185 new tokens, about 105 k cached tokens, 2 sequences.
- PP0 per-step GPU work about 245 ms with 155-212 ms median idle between steps; HiCache write_back evicted on almost
  every step (12,005 evictions).
- PP0 module shares from a 30-step trace: MoE 23 %, DSA indexer 22 %, sparse MLA 19 %, scheduler IO 17 %, linear
  15 %. These totals include profiler stall artifacts; the steady per-step sparse MLA time (about 100 ms) is the
  more reliable figure.
- A "no write fence" HiCache patch (D->H backup not waiting for the running forward) was prepared but never measured.

### Compliance of the stack items (teammate's InferenceX publish plan; second-hand, inference)

| item | status for publication |
|---|---|
| KF kernels via an import hook (monkeypatch) | not allowed |
| FP8 draft MoE (`SGLANG_GLM_NEXTN_MOE_PTPC=1`; NextN is published BF16) | not allowed |
| aiter GEMM csvs mounted into the image | not allowed (waiver needed) |
| replaced `deepseek_v2.py` (engine patch) | not allowed |
| `index_share_for_mtp_iteration` true | questionable (FLOP reduction) |
| K3, decode mem 0.95, `--stream-interval 30`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`, `--pp-async-batch-depth 1` (with the fix), HiCache 250 GB per rank | allowed |

## Environment

See `items/env/environment.md`. In short:
- 2 nodes x 8 MI355X (gfx950, 288 GB HBM); 4 GPUs used per node.
- Mooncake RDMA over 8 RDMA NICs per node.
- `${IMAGE}`: an SGLang v0.5.22-based ROCm image (reported `0.5.22.dev20261018+g8dee3f6bdb`, ROCm 7.2 base) built
  from Infera source `fdbafb60`, plus local patches. Mooncake source `faae8dd4` + 2 RDMA diffs.
- Model GLM-5.2-MXFP4.
- Benchmark InferenceX `918524ff` AgentX, trace `cc-traces-weka-062126`.

## Watch out

- **Not correct as measured.**
  - Scores use simulated acceptance (2.99 at K3), and the stack garbled under real acceptance in the teammate's
    bisect (second-hand; `best-stack-garble`): prefill PP comm overlap and pp-async (chunk-KV race), plus decode
    custom AR. Rare "bad start" outputs (1-3 % of 200-question probes, mostly with custom AR) were not reproduced on
    1,319 questions.
  - The "garble-free" runs (llr44-llr48) were never correctness-checked and still had pp-async 1; do not treat
    44,245 as a correct baseline.
  - On a single TP4/DP4 server, the kit's `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` together with
    custom AR gave garbage output. Which flag is responsible was not isolated, and the e2e runs carry these flags.
- **Acceptance is a modeling choice.** Real K3 acceptance on the same model differs from the simulated 2.99:
  2.61 greedy on AgentX-style synthetic prompts, 3.24 greedy on coding prompts (small samples). The K5 -> K3 gain
  partly depends on this choice.
- **Many stack items were never isolated.** Steps under about 1 % (custom AR, stream interval, clip estimation,
  csv #2, decode mem 0.93) sit inside the noise band. The kit's own defaults (SPF, HiCache settings, chunk,
  router weights) were inherited, not re-measured on this stack.
- **Single runs.** Only C96 (2 runs) and C104 (3 runs) were replicated. llr51 (48,806) is unreplicated; its qps was
  flat and its ISL moved +1.5 %.
- **Mix drift.** The closed-loop AgentX mix varies by more than 3 % run to run. Judge by qps, TTFT/TPOT, stage
  histograms and ISL, not by the score alone.
- **Metadata mismatch.** The AgentX JSON reports the prefill as TP4/PP1. The actual worker is PP4/TP1, so report the
  real topology next to the raw JSON. The 8-GPU denominator is correct.
- **Memory knobs are coupled to MTP depth.** Decode mem 0.95 failed with HSA out of resources at K5 + KF + custom AR
  (llr8). It ran at K3, where the verify graph was about 3 GB smaller (that this is the cause is an inference).
  Re-check memory knobs after any speculative or graph change.
- **The concurrency peak is stack-specific.** It is C104 for this stack, but C88 or lower for the garble-free settings.
- **Not publishable as is.** See the compliance table. Four items need replacement or a waiver before an InferenceX
  submission.
- **Transfer timeouts.** Every run had some 1800 s KV-transfer timeouts (2-4 with overlap on). The root cause is open
  (`transfer-timeouts`).

## Open directions

GLM-5.2 numbers are priors, not rules. At C104 most tail changes landed inside the +-1 % band (llr41, llr50, llr52).
- **Not tried / not isolated:** llr51 replicate, prefill mem 0.91 (llr53), bucketed prefill GEMM retune (3,523 untuned
  shapes; teammate: tuning the main TP1 shapes saves < 1 ms/stage/step), E2 no-write-fence (prepared, unmeasured), E4
  no early send, HiCache load timing (P26), P17 (`case-open-items`). Steps under 1 %, the kit flags (fused-qk-norm-rope,
  aiter-allreduce-fusion), SPF / HiCache / router 20/2 defaults were never isolated. Open causes: 1800 s timeouts, the
  llr40 prefix-hit drop.
- **Could flip on another model (inference):** K3 and decode mem 0.95 rest on simulated acceptance 2.99 and a ~3 GB
  smaller verify graph; chunk 8192 and the C104 peak sit on a ~120 k mean ISL and the PP iteration period; KF and the
  GEMM csvs are gfx950 + this image.
- **Structural options if this stalls:** both legs looked near saturation (decode KV 0.92 / prealloc-wait 0.58,
  prefill queue non-empty 89 %). Try P:D > 1 or DEP decode (`shape-pd-ratio-instances`; 2P1D won above ~C88 for a
  teammate, untested here), prefill cache mechanics (`hicache-evict-headroom`, E1 +2.6-3.0 % second-hand), decode
  prefix reuse (`context-resend-decode-radix`), decode layout (`decode-dpa-vs-dcp`), async CPU KV tier (in `hicache`).
- **Cheap analysis before a GPU run:**
  - Counters: which leg queues (PP0 queue fraction, decode KV, prealloc-wait) and the decode step ms by busiest-rank
    running (analyze_pd_logs). It was invariant to prefill knobs here, so a decode tweak cannot show up while the
    prefill binds, and vice versa.
  - Code (LSP/serena): `process_prefill_chunk` (non-final chunk send vs wait event, for any CPU-run-ahead knob);
    `writing_check` / `evict_for_alloc` in `unified_radix_cache.py` and the write fence in `cache_controller.py`.
  - Trace: a ~30-step PP0 scheduler-thread trace. Here 35 % of its span was `hipEventSynchronize` in eviction,
    which pointed at E1, not GEMM work.
  - Upstream: search sglang issues/PRs on PP chunk-KV ordering, HiCache write_back eviction and EAGLE + decode radix
    (GLM-5.2 example: GTT host pool PR #42553, `hicache`).
  - Decisive vs unnecessary: an op win that does not move decode step p50 in the real run is not an e2e candidate
    (llr42: bit-identical, step 42.4 -> 43.1 ms, -1.5 %); a score gain with flat qps (llr51) needs a replicate.

## Mechanism (evidenced)

- K3 vs K5: decode step p50 55.3 -> 44.6 ms (llr24 -> llr27); verify graph memory 10.51 -> 7.46 GB per rank.
  Measured in the runs (what each step-time component is was not profiled).
- FP8 draft and GEMM retune: step p50 44.6 -> 43.3 ms (llr29) and 43.3 -> 42.1 ms (llr32). aiter logged that it merged
  the csv; llr35 has 0 untuned BF16 GEMM lines.
- Decode mem 0.95: KV tokens per rank 2.92 M -> 3.04 M (+4.2 %), prealloc-wait 0.44 -> 0.36 (llr33).
- Teammate trace on llr37 + v3 (second-hand):
  - prefill GPU busy 52-54 %;
  - the PP0 scheduler thread spends 35 % of its span blocked in `hipEventSynchronize` inside HiCache write_back
    eviction (`writing_check`); that this sync waits for the running forward comes from the teammate's code read
    of the write fence, not from a removal experiment (the no-fence patch was not measured);
  - decode step time vs the busiest rank's running count is invariant to prefill knobs (@16 running 42-43 ms,
    @24 51-52 ms).
- Why llr40 (dp-lm-head) lowered prefill prefix hit 0.43 -> 0.33: not explained.

## Sources

- Run ledger (master table of applied / measured optimizations), sections A, A2, F.
- Pack-up llrepro-c104-conc (2026-10-27): README, llr37 site env, worker / up scripts, llr37 result files (raw JSON,
  bneck, decode / prefill key lines, ISL series).
- Pack-up llrepro-c104-tail (2026-10-28): README (llr37r2, llr50-llr53), sites.
- Pack-up llrepro-k3-fp8-gemm-mem (2026-10-27): README, notes (K3 graph memory, csv #2).
- Pack-up llrepro-garblefree-sweep (2026-10-28): README (llr40-llr48).
- Patch inventory (2026-10-27): public reproduction guide, sections 1-4; config findings.
- Teammate's prefill-opt notes (2026-10-27/28): llr37-v3 result files, trace summaries (second-hand).
- Teammate's InferenceX publish plan, section 5.8 (second-hand).
- Weekly report 10-19..10-26, main results.
