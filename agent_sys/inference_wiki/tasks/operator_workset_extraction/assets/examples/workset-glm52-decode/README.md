# GLM-5.2 decode operator workset (phase 2): profile -> distribution-weighted operator workset

## Purpose

Completed diagnostic/reproduction procedure and selected observed outputs.

Worked example of **operator extraction**: turning decode-loop profiles into an *operator workset* that a kernel optimizer (a human, an agent, KernelForge) can work on one operator at a time. The workset holds, per operator: a definition (axes, dtypes, inputs/outputs, a torch reference), the shapes it is called with at the live operating point, how often per decode iteration, the probability of each shape, and the operator's share of the iteration.

Instance: GLM-5.2-MXFP4 decode leg of a PD deployment (TP4 / attention-DP4 / EP1, EAGLE MTP steps 5 / draft tokens 6 / topk 1, DSA sparse attention, fp8 KV, MI355X / gfx950), built 2026-10-15 (dataset) and measured 2026-10-19 (four batch-size support points). Output: a FlashInfer-Trace ("fib", flashinfer-bench) dataset with **13 definitions / 80 workloads**, a per-operator share table weighted over a batch distribution, and an expected decode iteration of **59.4 ms** (TPOT ~16.4 ms at simulated accept length 3.61). It was the direct input (shapes, blobs, scored-case weights) of three later KernelForge campaigns (handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer, handoff:kf-campaign-moe-mxfp4); the three after them (fused indexer, DCP sparse, DCP indexer) generated synthetic inputs inside their drivers instead.

## Environment

Original recorded handoff: `workset-glm52-decode`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| s8_isl230k | t_iter 52.55 ms | bs_graph 8, P 2.0 % |
| s10_isl210k | t_iter 56.64 ms | bs_graph 10, P 42.3 % |
| s12_isl180k | t_iter 61.46 ms | bs_graph 12, P 48.7 % |
| s14_isl155k | t_iter 63.18 ms | bs_graph 14, P 6.9 % |
| c12_isl110k | t_iter 58.53 ms | s12_isl180k 61.46 ms |
| smk_c12_isl110k | t_iter 58.72 ms | c12_isl110k 58.53 ms |
| live kfa1 (KF off) | mean per-rank bs 5.38, bs<=8 88.3 % (7158 samples) | assumed mean 9 |
| live kfb2 (KF on) | mean per-rank bs 4.60, bs<=8 92.9 % (8468 samples) | assumed mean 9 |
| MoE workset reference vs production | 13.0 / 12.8 dB (bs10 / bs12) | aiter-rule oracle 46.3 / 50.7 dB |

## How to run

The 8-step recipe (model-agnostic shape; GLM-5.2 instance in the right column). `items/command` has the commands
with placeholders.

| # | step | output | GLM-5.2 instance | trap it guards |
|---|---|---|---|---|
| 1 | **Pin the deployment** from the running server's `server-info` JSON | layout, spec config, KV dtype/page, backends, captured graph bs list, `max_total_num_tokens` | TP4/DP4/EP1, EAGLE 5/6/1, fp8_e4m3 KV page 64, `attention_backend=dsa`, `dsa_{prefill,decode}_backend=triton`, `dsa_topk_backend=sgl-kernel`, `speculative_attention_mode=prefill`, `--disable-custom-all-reduce`, graph bs 1..8,10,12,...,64, 2,226,368 tokens/rank | requested != ran: read back resolved args, not the launch line |
| 2 | **Write the iteration structure** (which forwards one decode step pays, in which mode) | phases + calls/iteration per op | draft DECODE x4 (1 tok/req) -> TARGET_VERIFY (6 tok/req) -> DRAFT_EXTEND_V2 (6 tok/req); verify and extend take the **prefill** attention path (`deepseek_v2.py:dispatch_attn_forward_method`) | an MTP model's "decode" is mostly verify-phase prefill-like shapes |
| 3 | **Batch model -> kernel shapes** | per-rank B distribution -> bs_graph distribution -> rows per op | bs_graph = snap_up(max over DP ranks of B) (DP padding MAX_LEN + captured list); verify/extend T = 6 bs_graph; MoE/router rows G = 4 T (DP all-gather); draft decode T = bs_graph, G = 4 bs_graph | **measure B live** (Result 3): the assumed N(9, 5/3) was wrong |
| 4 | **Context model** for context-dependent ops only | per-request context samples | only the DSA indexer depends on context: lognormal median 236,928, p90 555,093, per-rank cap 2,169,216 (fitted to one decode log that later disappeared) | keep the source log with the workset |
| 5 | **Measure each bs_graph support point** with the in-process decode bench (pdx:tools; handoff:tool-inprocess-step-bench) | graph-ON profiler window (time) + eager window in the same run (launching op + Input Dims) + shape capture + DeviceTimer | 4 points s8/s10/s12/s14 + context control c12 + one repeat; 36 measured iterations, 5 warmup, graph-ON window iters 12-14, eager window 22-23, shape capture 23 | gate every point on `graph_execution_counts` (target = draft = draft_extend = 34 of 36 here), not on the flag |
| 6 | **Attribute kernels to definitions** (`analyze_sweep.py`) | us/iteration per (phase, definition) per point; weighted = sum_b P(b) value(b) | eager kernels classified by launching op + dims; graph-ON time split by eager proportions; draft decode (invisible in graph-ON traces) = eager split scaled to the DeviceTimer graph-ON median | audit unclassified / generic kernel names before trusting shares |
| 7 | **Generate the dataset** (`gen_workset.py`) | definitions + workloads + blobs + meta | 13 definitions / 80 workloads; regeneration byte-identical (56 files) | value-sensitive inputs as blobs |
| 8 | **Validate** | structure + every reference executes; then "reference == production" on real tensors | `flashinfer-bench validate --disable-gpu` 13/13 ok; references 80/80 ok (max 11.6 s / 54 GB per workload); reference-vs-production was done only later, per KF task | "reference executes" is not "reference is right" (Result 5) |

Cheap analysis before any GPU time (do these first; each can change what you measure):

1. **Live batch distribution.** From the target deployment's decode log or `/metrics`, histogram per-rank running
   requests at the target concurrency (`live_batch_hist.py`), then derive bs_graph (padding rule + captured list —
   read `DpPaddingMode` and the cuda-graph runner's max-DP-batch logic in the engine version you run). If the
   distribution's support is not where you would measure, nothing downstream is valid.
2. **Code path per op at each row count.** Read the dispatch for the op (serena/LSP: e.g. `Indexer.forward_cuda`
   in sglang) for thresholds that switch kernels by row count or mode. GLM-5.2: DECODE / TARGET_VERIFY calls with
   1..48 rows go to the gfx950 fused indexer (`gfx950_fused_indexer.py` `MAX_ROWS = 48`; gate
   `dsa_indexer.py` `_gfx950_fused_decode`, which also declines for draft-extend, forced-unfused top-k, CP, LoRA,
   page size != 64) and return before `_get_topk_paged` — a definition built on the paged path never sees them.
   Split a definition wherever the production kernel changes.
3. **Production numerics.** For each quantized op, read the production quantizer (aiter source) and write the
   reference from it; test bit-exactness on real tensors before export (`moe_mxfp4_oracle_fix.py`).
4. **Non-kernel share.** Read off the profile what is communication / glue and state it; decide whether a different
   lever (custom all-reduce, fusion, layout) is the better target than any kernel (pdx:decode-step-anatomy).
5. **Upstream.** Search flashinfer-bench for existing definitions of the op (the indexer definition follows upstream
   `dsa_topk_indexer_fp8_h64_d128_topk2048_ps64`, here with 32 heads), and the engine's issues/PRs for the op's
   kernel (GLM-5.2 examples, opened later: sglang #47278 sparse MLA, from the KF campaign that used this workset;
   #47276 gfx950 fused indexer, from a later campaign with synthetic driver inputs). Search:
   `gh pr list -R sgl-project/sglang --search "<kernel or op name> gfx950" --state all`.

Decision rule (guidance): an operator is worth a KF campaign when its weighted share at the **live** distribution
times a plausible speedup clears the e2e noise band (~3 % run/node spread on GLM-5.2 PD AgentX). The fused indexer
was picked by step-count share instead; its expected saving (~0.57 ms, ~1.4 % of a ~40 ms iteration) stayed below the
noise band and no e2e change was measurable (handoff:kf-campaign-fused-indexer).

## Interface

The retained [generator](items/codes/gen_workset.py) produces a FlashInfer-Trace dataset of operator definitions and JSONL workloads. The [procedure](items/command) prepares the workload data, verifies axes and uses the reference adapter. Each workset records its exact input shapes and numerical contract.

## Boundary

1. Measure rank-local batch and pad policy before weighting cases. Validate the numerical reference independently of whether it executes.
2. Separate communication waits from local compute. Inspect draft graph coverage and map generic GEMM names back to the actual module and shape.
