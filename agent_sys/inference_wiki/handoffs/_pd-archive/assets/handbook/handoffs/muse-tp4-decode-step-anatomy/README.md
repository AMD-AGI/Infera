# Muse Spark TP4/EP4 C40 verify-step anatomy (1106 image): VERIFY 42.6 ms at bs 26, MoE at the HBM ceiling

## Purpose

What it is: a measured decomposition of one speculative (DFlash) decode cycle of Muse Spark 816B-A42B MXFP4 served
colocated (no PD split) as TP4/EP4 on GPUs 0-3 of one MI355X node, at the InferenceX #4881 C40 operating point on the
`muse-spark-open-mi355-1106` image (+ `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` + FOOWW). Every operator family is placed
against a measured ceiling (attainable HBM read 6.30 TB/s, link-bound all-reduce, FLOP rate), and the lines that were
pursued from it are recorded with their bounds: the small-M dense GEMM kernel line (K1, Step 0, D1/D2/D3, LDS reuse;
closed), prefill collectives and prefill GEMM tuning (parked by bound), and the closed-loop concurrency trade-off
(C48 / C56; not a lever). It is the "where does the step go, and what is left" reference of the Muse 1106 campaign.

When it applies: a MoE model whose decode/verify step is an expert-weight streaming pass (64 local experts per rank,
few rows per expert) with dense projections at 80-256 rows, TP all-reduces per layer, and a closed-loop agentic
benchmark (AgentX: score = qps x mean ISL). Read it before choosing kernel work on such a step, and before raising
client concurrency.

Transferability: procedure **[agnostic]**; numbers **[specific]** (Muse Spark MXFP4 + DFlash 8 draft tokens, simulated
acceptance AL 4.05, TP4/EP4 colocated on MI355X; proposed layout tag `[layout:colocated]`, not yet defined in the map).
Muse numbers are per-GPU total tok/s of a colocated instance and are not comparable to GLM-5.2 PD tok/s/chip.

Takeaway for a new model:
1. Put every operator family next to its own ceiling before ranking it. Here the largest family (MoE MXFP4, 12.66 ms
   = 29.7 % of VERIFY) had ~0 kernel headroom (6.1-6.3 TB/s vs 6.30 attainable); the second (full attention 9.72 ms)
   was at 81 % of attainable; the real gaps were dense small-M GEMMs (8.51 ms vs a ~2.3 ms byte floor) and the
   all-reduce wait (~2 ms of 6.08 ms was imbalance, not transfer).
2. "Far from the byte floor" is not "kernel-fixable". The <= 128-row dense GEMMs were measured (rocprofv3) at 7-13 %
   occupancy and 7-14 % MFMA utilisation (not compute-bound); every launch config, aiter FlyDSL bpreshuffle kernel and a
   Triton re-tiling prototype stayed at <= ~2 TB/s, and a traffic model bounds row-tiled kernels at <= ~2.9 TB/s on the
   weight bytes. The remaining LDS-reuse design was bounded at ~-0.8..-1.0 ms/step for ~1.5-2 weeks and closed.
3. A fused finalize + all-reduce turns per-rank MoE imbalance into AR time: a rank's AR time tracked its deficit to the
   slowest rank (corr 1.00). Measure the wait separately from the transfer before optimising the AR.
4. In a closed loop, a batch-flat MoE cost does not make concurrency a lever: C48 gave +0.6 % and C56 -5.1 % because
   tokens/request fell 151.9k -> 139.5k -> 122.6k. Lower per-step time, not more sessions.
5. Profile at the served batch. The in-server capture landed at bs 26 (208 rows), above the median 14 running
   requests and above the 128-row FP8 small-M cap, so the dense-GEMM paths in the trace differ from the median step's.

## Tree position

- Parent handoff: `case-muse-agentx-colocated` (knowledge map section 2.15).
- Ancestors: `case-muse-agentx-colocated` -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline (see `## Sub-items`): S1 wall-time split, S2 in-server VERIFY/DRAFT anatomy, S3 kernel
  ceilings, S4 all-reduce and EP-imbalance wait, S5 the closed small-M dense GEMM line (no node of its own;
  covered here), S6 prefill (EXTEND) chunk anatomy and bounds, S7 closed-loop
  concurrency trade-off (no node of its own; covered here for
  C40/C48/C56).
- Cross-links:
  - `analogue-of -> decode-step-anatomy` (same method on the GLM-5.2 PD decode leg; different model, layout, metric).
  - `feeds -> muse-ep4-expert-placement` (the EP-imbalance wait measured here, 1.39 ms/step, is what the static EP4
    expert permutation removed in-server: 0.72 ms/step; e2e +1.0 % one run).
  - `related -> concurrency-sweep` (S7: closed-loop concurrency peaks where per-session progress, not per-step tokens,
    is maximal).
  - `related -> kernel-ab-protocol` (predicted savings below ~1 % e2e were not run as e2e A/Bs).
- Siblings worth reading with it: `muse-fooww-prefix-reuse` (why prefill is near its floor with FOOWW), `case-muse-agentx-colocated`.

## Propose reason

Layout tags: `layout:aggregated`, `mix`.

The reference 1106 recipe used a smaller device set and different effective batch shape. Rank the real VERIFY, DRAFT and EXTEND costs before carrying any previous kernel changes over.

## How to run

Goal: for a new model and stack, know (a) the decode vs prefill share of wall time and the served batch, (b) the
per-family split of one verify step at the served batch, (c) each family's distance to a measured ceiling, (d) which
gap is a kernel problem and which is imbalance or the operating point. `items/command` holds the commands in
placeholder form (it is a recipe, not a turnkey launcher; the tools live in the Muse phase-3 tool tree `${KIT}`).

Procedure (as run on Muse; order by cost, skip what you already know):
0. No GPU: split wall time from the TP0 scheduler log (`logsplit.py`: each "Decode batch" line closes 40 steps;
   least squares on decode steps / running / context + prefill count / new tokens). Read running-per-step median and
   p10-p90 and context per request; compute byte floors per family from the model config and per-rank shapes.
1. One GPU, 1106 image, graph replay with rotated weight copies beyond the 256 MB MALL: attainable HBM read
   (`hbm_bench.py`), MoE kernel at served rows with uniform and correlated routing (`moe_a4_tp4_bench.py`), full
   verify attention at the served length mix (`full1106_bench.py --hkv 4 --page 128`), dense projections at
   M 64-256 on every route (`dense_m5_bench.py`), EXTEND attention (`ext1106_bench.py`).
2. In-server profile under the real C40 load: wait for >= 12 running on TP0 (3 x 10 s samples), then a bounded
   torch profile of 20 steps on all 4 ranks (20-30 steps worked on 1106; 50/60-step captures hung or wrote no traces).
   Take a second capture that contains EXTEND chunks. Group kernels on the compute stream into families; cross-check
   per-call times against the micros (they agreed within 2-7 % for the dense GEMMs).
3. Four GPUs: AR micro (`ar_bench.py`: aiter new / naive / RCCL at verify bytes), fused finalize + AR micro
   (`far_bench.py`), prefill reduce-scatter micro (`rs_bench.py`). Compare to in-server per-call medians per rank; the
   excess is waiting (`ep_trace_cmp.py` computes per-layer expert-time spread and its wait cost).
4. Small-M GEMM gap: Step 0 before any build (`split_time.py` split timing; rocprofv3 occupancy / MFMA / VALU / LDS
   counters, one counter group per pass; aiter alternatives), then only a design whose measured bound clears the bar.
5. Concurrency: same-node 3600 s official runs at C40 / C48 / C56; read per_gpu together with completed requests and
   tokens/request (= per_gpu x GPUs x 3600 / requests) and TTFT.

Decision rules used:
- A family at >= ~95 % of its attainable ceiling is not a kernel target; only fewer bytes (precision) or more rows per
  byte would help.
- A predicted saving below ~1 % e2e (~0.4 ms of a ~40 ms step) is not worth an e2e A/B on its own (TP4 node-to-node
  spread of the base was 0.7 %).
- Before building a kernel, its bound must come from a measurement of the limiting mechanism (counters, a
  traffic decomposition), not from the byte floor alone.

## Result

All Muse Spark MXFP4 + DFlash (8 draft tokens, simulated acceptance AL 4.05), TP4/EP4 on GPUs 0-3, 1106 image,
page 128, FP8 KV, base = InferenceX #4881 C40 recipe + reclaim0 + FOOWW unless stated. Status of every row is `info`
(measurements) except the closed lines, marked. n = 1 per profile; micros are single runs on one GPU / one node.

### A. Wall time and served batch (scheduler-log fit, no profiler)

| | InferenceX C40 log (scored hour) | ours, + FOOWW (42 min before a crash) |
|---|---|---|
| windows / R^2 | 2076 / 0.85 | 1507 / 0.87 |
| decode / prefill share of wall time | 67 % / 33 % | 78 % / 22 % |
| running requests per step, median (p10-p90) | 14 (8-20) | 15 (7-23) |
| context per running request, median | 189k | 176k |
| decode step, windows without prefill, running 1-8 / 9-16 / 17-24 | 21.3 / 27.3 / 35.8 ms | 19.9 / 26.6 / 35.7 ms |
| fit: fixed per step / per running request / per M context tokens | 13.1 / 0.72 / 2.14 ms | 15.6 / 0.71 / 2.27 ms |

The step has a large batch-independent part (~13-15 ms) and grows ~1 ms per extra running request [A].

### B. In-server VERIFY step at bs 26 (profile p1, 2026-11-11, 4 ranks, 19 DRAFT + 19 VERIFY, no EXTEND)

All captured steps bs 26 (208 verify rows), 5.92M context tokens (227k/request). Cycle 44-46 ms = DRAFT 2.41 + VERIFY
42.62 + ~0.7 ms gaps; GPU busy 99.3 %. TP1-3 VERIFY sums within 0.01 ms of TP0.

| family | ms/step | % VERIFY | kernels (ms/step, calls/step) | ceiling |
|---|---|---|---|---|
| MoE MXFP4 (60 layers) | 12.66 | 29.7 | `_expert_a4` 12.38 (120), `_route_quant_a4` 0.28 (60) | at the read ceiling: ~48 of 64 experts x 26.7 MB at 6.2 TB/s |
| MoE BF16 (layers 0, 61) | 2.53 | 5.9 | flydsl gate_up 1.66 (2), down 0.85 (2) | ~82 % of a 1.05 ms/layer byte floor |
| full attention (16 layers) | 9.72 | 22.8 | `muse_verify_fly` 9.48 (16 x ~593 us), seg_reduce 0.16, plan 0.09 | 48.5 GB -> 7.7 ms; 5.1 TB/s = 81 % of attainable |
| SWA attention (46 layers) | 1.36 | 3.2 | `muse_verify_fly` 0.99 (46 x 21.5 us), reduce_norm_gate 0.37 | latency-bound |
| dense GEMMs | 8.51 | 20.0 | QKV 2.72, joint router/pooler 2.56, unpooler 1.82, O 1.20, LM head 0.20 | ~2.3 ms of weight bytes at 6.3 TB/s |
| all-reduce | 6.08 | 14.3 | `cross_device_reduce_2stage` 3.20 (65), `muse_finalize_allreduce` 2.88 (60, incl. finalize) | transfer ~3.6 ms; rest is waiting (Table D) |
| norms / rope / elementwise | ~1.8 | 4.2 | fused_norm_residual 1.06 (124), qk_rope_cache 0.28, elementwise 0.27 | |

DRAFT 2.41 ms: GEMMs 1.33, AR 0.40 (10 calls), draft attention 0.18, conv/norm 0.11. Full per-kernel CSV:
`items/result/verify_tp4_bs26.csv`.

### C. Kernel ceilings (micros, one GPU, 1106 image)

- Attainable HBM read (streaming Triton read of 4 GB): **6.30 TB/s** (8 TB/s spec).
- MoE compact A4, one layer, 64 local experts: 6.1-6.3 TB/s at bs 4-24 (97-100 % of attainable); bs 20 -> 64 grows
  only 277 -> 300 us/layer (uniform routing). In-server 211 us/layer at 208 rows vs 264 us in the uniform micro.
- Full verify attention (`full_fly_bal`, 1106 default): 4.6-4.8 TB/s from bs 12 (73-77 % of attainable) in the micro;
  in-server 81 %. Headroom <= ~1.2-1.5 ms/step incl. rank skew.
- Dense projections (GEMM/MoE note summary): 77-150 us/layer, 4.8-9.3 ms/step, at **17-60 % of their weight-read floor**
  at 80-256 rows. At 112 rows (median step) the four projections are 84 us/layer = 5.2 ms/step vs a 29.4 us/layer
  floor. Step-0 counters at 112 rows (rocprofv3, eager, median per dispatch):

| kernel | waves / launch | occupancy % | MFMA util % | VALU busy % | LDS bank conflicts |
|---|---|---|---|---|---|
| QKV `_fp8_rowmajor_partial` | 1,152 | 7.6 | 8.2 | 3.2 | 0 |
| joint `_joint_fp8_partial` | 2,304 | 7.4 | 6.6 | 2.8 | 0 |
| unpooler `_rowmajor_partial` | 2,048 | 13.4 | 13.5 | 6.2 | 0 |
| O `_rowmajor_partial` | 2,048 | 12.2 | 8.1 | 5.3 | 0 |
| MoE `_expert_a4` (reference, 6.2-6.6 TB/s) | 29,696 | 39.1 | 3.8 | 16.9 | 2.2M |

### D. All-reduce: transfer vs wait (4-GPU micro + 4-rank trace)

| bytes per call | 1.84 MB (112 x 8192) | 3.41 MB (208 x 8192) |
|---|---|---|
| aiter new (sglang default, 2stage) | 21.2 us | **37.0 us** |
| aiter naive | 24.5 us | 39.6 us |
| RCCL | 37.1 us | 52.2 us |

- 37.0 us equals the in-server attention-out AR after SWA layers: that AR is bare transfer. Above 1 MB, ~9.2 us/MB +
  ~4.4 us [A], ~160 GB/s per GPU of 2stage traffic. No faster existing route; `open_fp8_quant=True` was not engaged by
  this call path (identical times and errors).
- Fused finalize + AR micro: 22.3 us at 208 rows (4-5 us faster per layer than unfused; bitwise equal); in-server
  38.5-45.1 us median. A rank's finalize-AR time tracks its deficit to the slowest rank's expert time (corr 1.00):
  deficit 0-5 us -> 24.2 us, 15-30 -> 46.1, 30-60 -> 66.2, > 60 -> 94.4 us.
- Budget at bs 26: attention-out AR 62 x ~37 us = 2.3 ms + full-attention rank-skew wait 0.35-0.8 ms; finalize-AR
  60 x ~22 us = 1.3 ms + EP-imbalance wait 1.39 ms. Sum ~5.4-5.8 vs 6.08 measured [A].
- Full-attention rank skew is GPU-specific: per-rank median us/layer 593/621/571/621 on one node, 627/613/635/627 on
  another (the slow rank differs by node). No lever identified.
- EP imbalance -> `muse-ep4-expert-placement`: per-layer expert-time spread 43.9 -> 23.2 us, wait 1.39 -> 0.72 ms/step,
  finalize-AR per step (TP0) 2.88 -> 2.13 ms (different node / bs mix; not a clean A/B).

### E. Small-M dense GEMM line (status: closed / rejected)

| step | what | result | bound / decision |
|---|---|---|---|
| r6 csvs (e2e) | BF16 tuned hipBLASLt rows (gemm-r6-det) | 50,570.4 vs 50,581.5 (0.0 %) | the median step (<= 128 rows) uses FP8 small-M / row-major paths, not the tuned BF16 rows |
| K1 | QKV fp8w at M 32-128: 174-224 launch configs; fused split-K reduction; aiter CK / bpreshuffle / Triton a8w8 / `_scaled_mm` | best -9 % (19.9 -> 18.0 us at M 112, ~0.12 ms/step); fused split-K slower (21.3 us); aiter routes slower | parked: tuning exhausted |
| Step 0a | split timing at 112 rows | QKV 18.47 = partial 15.43 + sum 2.48; joint 30.63 = 23.56 + epilogue 7.00; unpooler 21.95 = 18.37 + 3.16; O 12.55 (one launch); BN/2 and SK 1 probes slower | reduce launches 13-14 % |
| Step 0b | rocprofv3 counters (Table C) | low occupancy / MFMA / VALU, 0 LDS conflicts | "too few waves / bytes in flight"; compute-bound refuted |
| D3 | 86 aiter FlyDSL bpreshuffle kernels on the QKV, same FP8 operands | all 14-16 % slower than the served fp8w (21.57 vs 18.53 us at 112 rows); CK tuner OOM-killed at 64 GB | negative (CK / cktile untested) |
| D2 | fold split-K reduce into the GEMM launch (sketch) | not built | <= ~0.35 ms/step at 112 rows; parked |
| D1 | Triton row-tiled QKV prototype, ~1,200 configs, bitwise equal, graph-capturable | best 18.44 us (2.05 TB/s) vs fp8w 18.6; bar was >= 3.5 TB/s (<= 10.8 us) | no-go: activation re-read per N tile (66 MB at BN 64) gives >= ~87 MB/call -> <= ~2.9 TB/s on weights [A] |
| LDS reuse | one WG/CU, activation K-slice in LDS, on-chip split-K reduce (paper) + overlap pre-test | bound -2.3 ms/step on paper; pre-test: W+X overlap passes (8.25 us vs 7.61 / 2.90 alone) but split-K partial writes add +3.3 us (11.58 us = 3.26 TB/s) | revised ~-0.8..-1.0 ms/step for ~1.5-2 weeks -> closed |

Not applied (precision changes, user decision pending): FP8 QKV above 128 rows (-0.9..-1.6 ms/step), quantizing BF16
expert layers 0/61 (<= -2 ms/step), fewer AR bytes.

### F. Prefill (EXTEND) chunk anatomy and bounds (profile p3, 2 chunks of 16,384 tokens)

E1 bs 3, mean prefix ~82k, 502.7 ms; E2 bs 2, one chunk on a ~54k prefix, 462.0 ms.

| per 16k chunk, TP0 compute stream (ms) | E1 | E2 | share E1 |
|---|---|---|---|
| full-layer attention `muse_extend_fly` (16) | 136.3 | 98.0 | 27 % |
| MoE a4w4 + BF16 layers 0/61 + finalize | 88.7 | 88.0 | 18 % |
| dense GEMMs (CK a8w8, 6 calls/layer, + Cijk MX) | 84.5 | 84.1 | 17 % |
| collectives on the compute stream | 83.6 | 83.7 | 17 % |
| SWA attention (Gluon, 46) | 19.0 | 17.6 | 4 % |
| norms / elementwise / casts / rope / quant / copies | ~47 | ~47 | 9 % |
| compute-stream idle inside the step | 36.9 | 36.8 | 7 % |

- Full-layer attention is the only prefix-dependent part; FlyDSL extend runs at 1.31-1.45 PFLOP/s in the micro and
  ~1.35 in-server (~53-57 % of a measured 2.5 PF/s FP8 GEMM rate); no design for more was established.
- Collectives: ~144 ms per chunk in total, ~110 ms exposed (~23 %). The bulk is the MoE-output reduce-scatter
  (16,384 x 4096 bf16, 134 MB, 0.74-1.27 ms/layer). RS micro: RCCL 757.6 us vs aiter 685.0 us (link-bound ~133-147
  GB/s/GPU); aiter -9.6 % = ~4.5 ms/chunk = ~0.2 % e2e [A] -> parked. In-server calls above 0.76 ms wait for the
  slowest rank's prefill MoE. Ulysses prefill OFF at TP4: 49,224.6 vs 50,485.2 (-2.5 %, one pair) -> kept on.
- Dense prefill GEMMs: 79.5 ms per chunk at 1.82 PF/s average (36 % of 5 PF/s) on default CK instances; tuned CK /
  bpreshuffle / 3 PF/s ceiling = -14 / -21 / -31 ms per chunk -> <= ~0.45-1.4 % e2e upper bounds [A, second-hand
  rates from aiter's tuned tables] -> parked.
- With FOOWW, prefilled tokens ~= the new tail of each turn (first match 96.8 % cached); recoverable first-match
  truncation <= ~7 % of prefill tokens -> <= ~2 % e2e upper bound [A].

### G. Closed-loop concurrency trade-off (official 3600 s, same node, base without FOOWW)

| C | per_gpu | vs C40 | completed requests | tokens/request [A] | TTFT p50 / p95 s |
|---|---|---|---|---|---|
| 40 | 47,995.1 | - | 4,550 | 151.9k | 1.41 / 3.36 |
| 48 | 48,266.5 | +0.6 % | 4,981 | 139.5k | 1.76 / 5.92 |
| 56 | 45,528.0 | -5.1 % | 5,346 | 122.6k | 1.96 / 10.45 |

TP8 on 1106 (out of scope after the goal reset, for the same mechanism): C96 44,306.3 (-1.9 %), C112 45,190.5 /
45,144.3, C128 40,804.0 (-9.7 %); tokens/request 117.8k / ~116.5k / 109.3k [A]. Phase 2 TP8 on the 1020 image: C112
+1.7-1.9 % vs C96, C128 -16.6 % (collapse). One run per point at TP4; decision: C40-C48 is the plateau.

## Environment

- Hardware: one node of 8 x AMD Instinct MI355X (gfx950); TP4 serving on GPUs 0-3; micros on one spare GPU (or GPUs
  4-7 for 4-GPU micros) of the same or another node, while a TP4 server ran on GPUs 0-3 (noted per run).
- Image: `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2`
  (1020 image + 14 overlay layers: FlyDSL / Gluon verify and extend, FP8 dense / joint router-pooler, fused finalize + AR,
  compact A4 MoE); aiter commit 4ad99832 (as read from the image).
- Model: Muse Spark MXFP4 (`${MODEL_DIR}`, HF main `c7bc74fd`), DFlash draft (`${DRAFT_DIR}`, `46c90f41`): 62 layers,
  all sparse MoE (256 experts top-8, expert hidden 4096, layers 0 and 61 BF16), 16 full-attention (NoPE) + 46 SWA
  (window 2048) layers, hidden 8192; per rank 64 local experts, 32 Q / 4 KV heads.
- Serving: TP4 / EP4, page 128, HiCache 310 GB/rank, swa_full_tokens_ratio 0.2, shortest-prefill-first, max-running 80,
  cuda-graph-max-bs-decode 80, chunk 16384, prefill-decode-interval 24, stream-interval 20, mem 0.86 (honored),
  `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`, `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`.
- Benchmark: AgentX replay (InferenceX harness), official 3600 s, 10 warmups/lane, metric per-GPU total tok/s.
- Details and artefact locations: `items/env/environment.md`.

## Watch out

- **Batch point.** The in-server anatomy is at bs 26 (208 rows); the median step has 14 running (112 rows), where QKV
  runs the FP8 small-M kernel and O / unpooler run row-major split-K instead of hipBLASLt. Family shares move.
- **Profiles are not scores.** The diagnostic load under a profile (`infx1106-tp4-prof-f-load-v3139p2`, 900 s screen,
  warmup 2) printed 25,946.6; such loads are excluded from every decision.
- **Micro vs in-server.** MoE in-server (211 us/layer) is faster than the uniform-routing micro (264 us): real routing
  touches fewer experts. Dense micros agreed within 2-7 %.
- **Single runs.** C48 / C56 are one run each; every micro and profile is n = 1.
- **"Far from floor" is not "fixable".** Check counters / traffic before building (Table C, E).
- **Simulated acceptance (AL 4.05)** sets verify rows; no correctness claim.
- Full list: `items/watchout`.

## Open directions

- Not measured: the VERIFY family split at the median step (bs 12-16) in-server; FlyDSL extend attention's limiter
  (no ISA / counter read); per-link xGMI rate (is 37 us at 3.4 MB the link ceiling); why one GPU per node runs full
  attention ~8 % slower; CK / cktile bpreshuffle at the QKV shape.
- Bigger levers left are structural or precision changes (user decision): FP8 QKV > 128 rows, BF16 expert layers 0/61,
  AR bytes; or more rows per expert pass without slowing per-session progress.

## Sub-items

### S1. Wall-time split
Table A. Decode dominates (67-78 %); FOOWW shifts time from prefill to decode.

### S2. In-server VERIFY / DRAFT anatomy
Table B, `items/result/verify_tp4_bs26.csv`.

### S3. Kernel ceilings
Table C: MoE at ~100 % of attainable read; attention 73-81 %; dense 17-60 % of floor.

### S4. All-reduce and EP-imbalance wait
Table D. Transfer has no faster route; the ~2 ms of waiting is imbalance (EP and attention skew).

### S5. Closed small-M dense GEMM line
Table E. Status rejected; reopen only with a design that removes the activation re-read and split-K partial traffic.

### S6. Prefill (EXTEND) bounds
Table F. Prefill compute is near its floor with FOOWW; collectives and GEMM tuning are worth <= ~0.2 % / <= ~1 % e2e.

### S7. Closed-loop concurrency
Table G. Per-step gains from more running requests are given back as shorter mean ISL.

## Feed back

The C40 evidence priced small-M work and peer wait, then fed the EP4 histogram work. Once FOOWW reopened concurrency, C56/C58 needed a new prefill-centered profile. Treat these C40 windows as a fixed operating-point observation.

## Sources

- Muse phase-3 pack-up (2026-11-12): README headline / rejected tables, notes "Mechanisms" and "Rejected lines",
  REPRODUCE §4, environment, results summary_json, configs (`infx1106-tp4-prof-f-v3006p1`, `infx1106-tp4-prof-f-v3139p3`,
  `infx1106-tp4-prof-ep4-v026p1`, `infx1106-tp4-c40-o139nr`, `infx1106-tp4-c48-o139nr48`, `infx1106-tp4-c56-o139nr56`).
- KF2 phase-3 analysis §1, §2, §5, §7, §9-§12, §14, §15 (log split, byte floors, micros, in-server profiles, AR and EP).
- GEMM phase-3 notes: TP4_GEMM_MOE §0, §1, §6; SMALLM_DESIGN §1, §4, §8 (Step 0); EXTEND_GEMM; d1qkv VERDICT and
  LDS_REUSE_SCOPE (incl. pre-test).
- Campaign working process 2026-11-11..12 (C48 / C56 decisions, line closures); phase-3 plan; WHY_47K (operating
  point, simulated acceptance 4.05); phase-2 pack-up 2026-11-10 (TP8 C112 / C128 history).
