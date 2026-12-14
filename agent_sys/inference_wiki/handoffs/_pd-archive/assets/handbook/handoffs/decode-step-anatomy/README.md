# Decode step anatomy and operator cost model

## Purpose

What it is: a measured decomposition of one decode step of an MTP (EAGLE / NextN) speculative-decoding decode leg
into its forward passes and its operator groups, plus a per-call cost table that lets you predict what a kernel win
is worth before running end to end. It is the "where does the decode time go" reference behind the kernel work
(`kf-decode-overlay`) and the method node for profiling under graphs (`kernel-profiling-graphs`).

When it applies: any PD decode leg that runs speculative decoding with CUDA/HIP graphs, and especially a MoE model
with DP attention (all-gather before the MLP, reduce-scatter after) and top-k sparse attention (DSA-style indexer +
sparse MLA). Read it when the decode is the limiter (see `decode-bound-diagnosis`) and you must pick which kernels to
work on.

Transferability: **[arch:MTP+MoE+DSA]**. The procedure (iteration sequence -> live step anatomy -> fixed-batch
graph-mode profile with an eager shape twin -> op-group cost model -> context and batch scaling) is model-agnostic;
the numbers are GLM-5.2-MXFP4 on MI355X at one small batch point.

Takeaway for a new model:
1. One EAGLE iteration on the decode leg is: draft DECODE x4 at 5 speculative steps (1 token/request each; the
   general "num_steps - 1" count is our inference from this one capture) -> TARGET_VERIFY
   (draft_tokens tokens/request) -> DRAFT_EXTEND (draft_tokens tokens/request). With
   `speculative_attention_mode=prefill`, verify and draft-extend run on the **prefill** attention backend (code read).
   So the decode leg's dominant forward is extend-shaped (T = draft_tokens x B rows per rank, and G = dp_size x T
   rows at the MoE under DP attention); kernels tuned only for 1-token decode miss it.
2. In a profiled replicate (llr7r) of the then-best live stack (llr7, see Result) the verify graph took at most 42.3 ms of a 50.93 ms step (83 %);
   draft 4.12 ms, draft-extend 2.21 ms, measurable idle ~0.86 ms (1.7 %). Kernel work must target verify-shaped batches.
3. Inside verify (graph ON, B = 4 requests/rank, context 110K): routed MoE 35.5 %, sparse-MLA path 18.4 %, DP-attention
   collectives (RCCL, custom all-reduce off) 13.4 %, o_proj 10.0 %, DSA indexer ~9.8 %. By tensor shapes, only the indexer
   (21 of 78 layers) depends on context length; everything else depends on batch rows only (timing vs context was
   measured only in contaminated eager runs).
4. Never cost-model a graph deployment from an eager profile: eager inflated verify 1.56x (51.7 vs 33.1 ms) and
   created a 2.8 ms "glue" phase that is 0.04 ms under graphs.
5. The shares above were measured at B = 4/rank (the p50 running/rank of the 2026-09 C40 deployment the bench
   matched), below the later live regime (~10-12 running/rank). The production-batch
   breakdown inside the verify graph was never obtained (the live verify graph had 0 kernel records in the one torch
   trace taken, and the planned B = 8..14 offline sweep was not run). Treat the shares as a ranking, not as the production profile.

## Tree position

- Parent handoff: `decode` (Decode leg).
- Ancestors: `decode` -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline: none are separate tree nodes; this handoff's own subsections (see `## Sub-items`) are
  S1 iteration structure and the decode-side "prefill" dispatch, S2 live step anatomy, S3 verify operator cost model,
  S4 eager vs graph phase shares, S5 context scaling (indexer only), S6 the MTP draft step, S7 small fill/copy tail.
- Cross-links:
  - `feeds -> kf-decode-overlay` (the custom decode kernel overlay targeted the sparse MLA, indexer logits/top-k and
    MoE groups ranked here, at verify row counts).
  - `measured-by -> kernel-profiling-graphs` (how the graph-mode ranking + eager shape twin was taken, and why the
    live verify graph could not be profiled).
- Siblings worth reading with it: `decode-collectives` (the 13.4 % collective share), `decode-dp-balance` (ranks run in
  lockstep; the offline bench handoff states from a code read that DP attention + CUDA graph pads every rank to the
  max batch, but the live-trace report lists the padded rows as UNKNOWN - not re-verified here), `mtp-depth` (K changes T = draft_tokens x B), `moe-kernel-roofline`,
  `kernel-ab-protocol`.

## How to run

Goal: for a new model, know (a) the forward sequence and the rows each kernel sees, (b) how the live step splits
into graph segments and idle, (c) the operator-group shares and per-call costs inside the dominant forward, (d) what
scales with context and what with batch. `items/command` holds the commands in placeholder form.

Knobs / tools (as used on GLM-5.2):
- Live server torch trace: `POST /start_profile` on the decode server with
  `{"num_steps":40,"activities":["CPU","GPU"]}` during the steady phase of the benchmark.
- Offline fixed-batch decode bench (an in-repo tool that drives SGLang's `TpModelWorker` + `EAGLEWorkerV2` directly,
  real weights and EAGLE, synthetic KV, simulated acceptance): `--batch-size <global B> --input-len <C>
  --accept-length <sim>`, `--disable-cuda-graph` for the eager twin, `--profile --profile-start-step N
  --profile-num-steps 3 --profile-ranks 0`, plus a shape-capture step; the deployment decode flags copied verbatim
  (`--tp-size 4 --ep-size 1 --enable-dp-attention`, `--speculative-num-steps 5 --speculative-num-draft-tokens 6
  --speculative-eagle-topk 1`, `--kv-cache-dtype fp8_e4m3`, `--dsa-prefill-backend triton --dsa-decode-backend triton
  --dsa-topk-backend sgl-kernel`, `--json-model-override-args '{"index_share_for_mtp_iteration":true}'`,
  `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion --disable-custom-all-reduce`).
- Engine fact to check by code read: `deepseek_v2.py:dispatch_attn_forward_method` (sglang `a9fb1c3238`) and the
  resolved `speculative_attention_mode` in the server-info dump.

Procedure (a suggested order, not a checklist: skip what you already know for the new model; the two measurement
hazards in step 4 are the only parts worth treating as firm):
0. Cheap analysis first (no GPU): read the dispatch and graph-replay code paths and the decode log listed under
   `## Open directions`, and write down the named hypotheses the profile should separate (e.g. "verify is MoE-bound at
   the production batch" vs "collective-bound"). A full profile campaign (steps 2-6) costs GPU hours; run it when it can
   discriminate between those hypotheses or when no anatomy exists yet for this model.
1. Dump the decode server args (server-info) and read which attention backend each forward mode dispatches to
   (TARGET_VERIFY / DRAFT_EXTEND under `speculative_attention_mode=prefill` -> prefill backend).
2. Run one smoke of the offline bench with a shape-capture step and write down the per-iteration sequence and token
   counts: draft DECODE x(K-1) (B tokens), TARGET_VERIFY (T = draft_tokens x B), DRAFT_EXTEND (T); MoE/MLP rows
   G = dp_size x T under DP attention; which layers run the indexer.
3. Live anatomy: take a 40-step torch trace of the decode server in steady state; per step, measure the step period,
   draft span, verify-graph window (bounded by the next same-stream kernel when the graph itself has no kernel
   records), draft-extend span, non-graph kernels, and idle gaps (draft end -> verify launch, between steps).
   Also read the running requests per rank and the verify row histogram from the decode log.
4. Offline time ranking at a fixed (B, C): graph ON, profiler on 3-5 iterations, rank 0. Measurement hazards: check
   that `graph_execution_counts` equals the step count (a "graph on" run silently ran eager once), and avoid running
   two profiles concurrently on one node (it contaminated the eager pair here). Then an eager twin at the same B and C
   for kernel -> op -> shape attribution.
5. Group the graph-ON verify kernels into op groups (routed MoE incl. router/sort/top-k/shared-append; sparse-MLA path
   incl. absorb bmm and rope/KV write; collectives; o_proj incl. its GSU tail; indexer incl. its projections, rope,
   Hadamard, quant, top-k; q_b; norms; qkv_a) and divide by calls/iteration to get per-call costs.
6. Scaling: repeat step 4 eager at 2x context (same B) and at a higher B (same C); record which tensors change shape.
   Then time the graph-ON profile at the batch the live log shows (the step we did not complete, see Result).
7. Use the table: predicted verify saving of a kernel change = calls/iteration x (old - new per-call time); convert to
   step time with the live anatomy (verify share of step). A predicted saving below the run-to-run noise of the e2e
   score (~3 % on AgentX) is usually not worth an e2e run on its own; an op speedup also need not carry to e2e (the
   overlay fused indexer was 1.36-1.40x faster per op and -1.5 % e2e, `fused-indexer`).

What to read / decision rule:
- If verify is > ~80 % of the step and the GPU is busy (99-100 %), the lever is kernels inside verify at verify row
  counts; host-overhead fixes are bounded by the measured idle (here 1.7 %).
- Rank candidates by group share x achievable speedup at the **production** batch and context. If the indexer is
  < 10 % at the p50 context, context-length optimisations come after MoE / attention / collectives.
- Re-profile after changing MTP depth, draft precision, DP size or custom all-reduce: each changes T, G or the
  collective path.

## Result

All GLM-5.2-MXFP4 on MI355X, decode TP4 / attention-DP4 / EP1, EAGLE 5/1/6, simulated acceptance 3.61 (no correctness
claim). Status of every row is `info` (measurements, not levers). Evidence class: experiment unless stated.

Run labels: `llr7` = the 41,679 tok/s/chip stack of 2026-10-24 (a teammate's 4+4 kit: PP4 prefill + DPA4 EAGLE decode,
plus the custom decode kernel overlay, decode custom all-reduce on, `SGLANG_OPT_USE_TOPK_V2=false`); `llr7r` = its
replicate with a torch profile (scored 38,935, perturbed by profiling). `p1g2` = offline decode-bench point B = 16
global (4/rank), ISL 110,000, graph ON (30/30 replays), 5 profiled iterations; `p1` / `p2` = the eager twins at ISL
110,000 / 240,000 (ran concurrently on two GPU halves of one node, so their absolute times are contaminated).

### A. Live step anatomy (llr7r, C80, 40 steps x 4 ranks, rank 0 shown, 2026-10-24)

| segment | p50 / mean (ms) | note |
|---|---|---|
| step period | 50.93 / 50.49 (p10 48.72, p90 52.41) | |
| draft span | 4.31 (graph kernels 4.12) | |
| idle, draft end -> verify launch | 0.56 (0.49-0.64) | CPU blocks in a `.item()` in the attention-variant select of EAGLE verify prep |
| verify graph | <= 42.3 / 42.5 | 0 kernel records; bounded by the next same-stream kernel; same on all ranks within 0.25 ms |
| post-verify non-graph | ~0.25 | verify-commit, argmax, draft-extend metadata |
| draft-extend span | 2.38 (graph 2.21) | |
| between-step idle | p50 0.019, mean 0.30, max 2.53 | |
| measurable idle | ~0.86 per step (1.7 %) | up to ~1.5 ms (~3 %) if the GPU starts only when the launch call returns [inference] |

Recorded kernels outside verify, 6.88 ms/step: MoE 2.97, dense GEMM 1.27, RCCL + custom AR 0.77, memcpy/fill/index
0.67, indexer ~0.54 (+0.09 metadata), sparse MLA 0.25, norm/rope/quant 0.16, sampling 0.14. GPU util 99-100 %.
Batch regime (llr7r log): 10.22-11.63 running per rank; context ~180k tokens per request. Verify rows per step
(llr7 log): 33.3 % <= 48, 65.2 % 49-128, 1.6 % > 128. Per-rank bs in the trace: 11.95 / 10.70 / 6 / 8.88 with the
verify window equal on all ranks within 0.03 ms (lockstep).

### B. Phase shares per speculative iteration, eager vs graph (B = 4/rank, ISL 110K, rank 0, 2026-10-08)

| phase | eager p1 us/iter (share) | graph ON p1g2 us/iter (share) | eager -> graph |
|---|---|---|---|
| TARGET_VERIFY | 51,738.2 (79.4 %) | 33,079.6 (94.9 %) | -36.1 % (eager = 1.56x) |
| draft DECODE x4 | 6,906.9 (10.6 %) | not visible in the graph-ON trace | - |
| DRAFT_EXTEND_V2 | 3,345.8 (5.1 %) | 1,517.7 (4.4 %) | -54.6 % |
| draft glue (outside steps) | 2,843.4 (4.4 %) | 36.6 (0.1 %) | ~vanishes |
| none | 348.1 (0.5 %) | 229.3 (0.7 %) | |

Iteration kernel time with graphs ~38.4 ms = verify 33.1 + draft decode x4 ~3.6 (DeviceTimer minimum, not median) +
draft extend 1.5. Eager absolute times are contaminated (concurrent runs); the ratio is indicative.

### C. TARGET_VERIFY operator-group cost model (p1g2, graph ON, 33,079.6 us/iter = 100 %)

| op group | kernels included | us/iter | % verify |
|---|---|---|---|
| routed MoE | gemm1 a4w4 6,818.8 + gemm2 a4w4 3,320.0 + sort/quant 403.5 + grouped top-k 363.4 + router gate 502.3 + append-shared 334.1 | 11,742 | 35.5 |
| sparse-MLA path | split-K 4,089.5 + reduce 553.0 + absorb bmm x2 1,070.9 + rope/cat/KV write 359.9 | 6,073 | 18.4 |
| collectives (RCCL all-gather / reduce-scatter, custom AR off) | 158 calls | 4,435.5 | 13.4 |
| o_proj (bf16 GEMM n6144 k16384) | hipBLASLt main 2,779.4 + GSU tail 514.2 | 3,293.6 | 10.0 |
| DSA indexer | logits 1,077.9 + 4 top-k kernels 786.7 + weights proj, rope, Hadamard, wq_b, wk, act_quant, K quant+cache, k_norm, mul, fill | ~3,233 | ~9.8 |
| q_b_proj (bf16 n16384 k2048) | | 1,358.1 | 4.1 |
| norms (add_rmsnorm+quant, fused q/kv-a rmsnorm) | | 1,104.8 | 3.3 |
| fused qkv_a (bf16 n2624 k6144) | | 821.2 | 2.5 |

Grouping and per-call division are arithmetic over the kernel table; the 89.3 us fill-buffer is assigned to the
indexer by call count only [inference]. Per-call costs (us): MoE gemm1 90.9 per layer, gemm2 44.3, sparse MLA split-K
52.4, o_proj 42.2, RCCL 28.1 per collective, q_b 17.4, indexer logits 51.3 per indexer layer, top-k 37.5 per indexer
layer, qkv_a 10.5, absorb bmm 6.9. Full CSV: `items/result/verify_cost_model.csv`.

Iteration-level view of the same run (verify + draft, ~38.4 ms = 100 %, workset grouping): MXFP4 routed MoE (verify,
75 layers) 27.4 %, RCCL 13.7 %, sparse MLA 12.5 %, o_proj 9.1 %, glue elementwise/argmax 6.9 %, indexer logits+top-k
5.1 %, q_b_proj 3.8 %, draft bf16 MoE 3.3 %, MLA absorb bmm 2.8 %, qkv_a 2.3 %, rope/KV write 2.3 %, add_rmsnorm 2.3 %,
router top-k 2.0 %.

### D. Context and batch scaling (shape runs, 2026-10-08)

| dimension | B=4, C=110,080 | B=4, C=240,064 | B=6, C=110,080 |
|---|---|---|---|
| verify / extend rows T | 24 | 24 | 36 |
| MoE rows G | 96 | 96 | 144 |
| indexer logits | f32[24, 110080] | f32[24, 240064] | not captured |
| indexer block table | i32[24, 1720] | i32[24, 3751] | not captured |
| everything else | - | identical | scales with T / G only |

| kernel (eager, us/iter) | C 110,080 | C 240,064 | ratio |
|---|---|---|---|
| indexer logits, verify (21 calls) | 1,275.5 | 2,284.9 | x1.79 for x2.18 context |
| indexer logits, draft extend | 61.6 | 108.7 | x1.76 |
| top-k coop_mb_scatter (two instances) | 409.7 / 383.3 | 187.0 / 184.6 | dropped (unexplained) |

Graph ON at 110K the indexer logits are 1,077.9 us (3.3 % of verify) and the four top-k kernels 786.7 us (2.4 %).

Eager absolute times are not usable across these runs: the whole eager verify phase was 137,143.7 us/iter at
C 240,064 vs 51,738.2 at C 110,080 (x2.65), far more than the indexer change accounts for; the two eager runs
ran concurrently on one node (cause of the excess not established).

Decode step vs context (DCP4 decode microbenchmark on a mixed, non-PD server, cached prompts, waves of N, custom AR
on, graph, median ms/step, 2026-10-21; not the live PD decode):

| running N | 34K context | 131K context | delta |
|---|---|---|---|
| 8 | 33.0 | 34.8 | +5 % |
| 16 | 43.6 | 47.8 | +10 % |
| 24 | 53.0 | 59.8 | +13 % |

This is a different decode layout (DCP4 decode context parallel, not DPA4) and a different stack; on AgentX PD the
decode rows averaged ~180K context (sum 3.7-3.8M over ~20.5-21.1 rows; at a profiled instant mean 216K, max 697K).

### E. Draft DECODE x4 composition (eager p1, 6,906.9 us/iter; composition only)

CK bf16 MoE stage1 791.0 (11.5 %) + stage2 503.2 (7.3 %) on x bf16[16, 6144]; lm-head mm [16,6144] x [6144 -> 38720]
497.4 (7.2 %); RCCL all-gather [4,6144] 440.3 (6.4 %), lm-head logits all-gather [16,38720] 376.2 (5.4 %),
reduce-scatter 277.0 (4.0 %), in-place all-reduce 276.7 (4.0 %); `aten::cat` 349.8 (5.1 %, 20 calls); o_proj 287.2;
eh_proj 236.2; sparse MLA decode split/reduce 93.1 / 94.5. Draft-extend graph ON (1,517.7 us): CK bf16 MoE 37.2 %,
collectives 8.8 %, vocab argmax/softmax 6.1 + 3.3 %, lm-head 5.9 %, sparse MLA 3.5 %, indexer logits 3.4 %.

### F. Small fill/copy tail (graph ON verify)

`memcpy_triton_kernel` 79 calls 361.8 us, bf16 FillFunctor 79 calls 350.9 us, `__amd_rocclr_fillBufferAligned` 21 calls
89.3 us, `fused_append_shared_experts` 75 calls 334.1 us: together 1,136.1 us = 3.4 % of 33,079.6 us (our arithmetic;
the append-shared kernel is also counted in the routed-MoE group of Table C, without it 802.0 us = 2.4 %). Eager draft glue 2,843.4 us vs
36.6 us under graphs.

Noise and replicates: every offline number is n = 1 (one profiled run, rank 0, profiler on: ranking, not latency).
The live anatomy is one 2 s trace (40 steps) of one replicate. No e2e score is attached to this node.

## Environment

- Hardware: one 8 x MI355X node (gfx950, ~288 GiB HBM each) for the offline bench (decode on GPU 4-7); the live
  anatomy on `<decode-node>` (GPU 4-7) fed by `<prefill-node>` (PP4 prefill) over Mooncake RDMA.
- Offline bench (2026-10-08): `${IMAGE}` (SGLang ROCm image + local patches), sglang `0.5.19.dev20260917+ga9fb1c3238`,
  AITER `4ad99832`, triton 3.7.0; decode-bench tool with three ports for this sglang (initialisers, startup weight-load
  overlap attribute, the `can_run_decode_cuda_graph` replay gate). Decode flags: TP4 / attention-DP4 / EP1
  (`moe_a2a=none`), EAGLE 5/6/1, sim acceptance 3.61, fp8_e4m3 KV page 64, DSA triton prefill + decode, top-k
  sgl-kernel, `index_share_for_mtp_iteration=true`, `--disable-custom-all-reduce`, aiter AR fusion, fused qk-norm-rope,
  mem 0.85, max running 64. Synthetic KV.
- Live anatomy (2026-10-24): `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches), sglang
  `0.5.22.dev20261018+g8dee3f6bdb`, Infera kit 06796e13 + the teammate's PP4 kit + the custom decode kernel overlay;
  decode TP4/DP4 DP-attention, EAGLE 5/1/6, custom AR on.
- DCP context-scaling table (2026-10-21): SGLang v0.5.22-based DCP overlay, mixed (non-PD) server, DCP4 decode.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): 78 decoder layers (0-2 dense MLP, 75 MoE with 257 experts incl. one fused
  shared expert, top-k 9 = 8 routed + 1 shared, MoE TP4 -> intermediate 512/rank), hidden 6144, MLA (kv_lora 512,
  rope 64, 64 heads/rank), DSA indexer on 21 layers (0, 1, 2, 6, 10, ..., 74; the rest reuse the last top-k),
  top-2048 selected tokens, routed experts MXFP4, attention linears / indexer / router / o_proj bf16, MLA absorb fp8,
  MTP draft layer with bf16 MoE (at the time of the profile). Placeholder details in `items/env/environment.md`.

## Watch out

- **Batch point.** The operator shares are at B = 4/rank. The live decode ran ~10-12/rank (verify rows mostly 49-128).
  Shares at bs 8/10/12/14 were planned and never measured; M grows 2.5-3.5x, so MoE tiles, GEMM solutions and the
  comm/compute balance change. Do not extrapolate.
- **The live verify graph interior is unknown.** The verify graph produced 0 kernel records in the torch trace; 42.3 ms
  is an upper bound that assumes in-order streams. See `kernel-profiling-graphs`.
- **Profiles are not scores.** llr7r scored 38,935 vs llr7 41,679; the profiling window explains ~82 % of the gap
  [inference, completion accounting]; never
  report a profiled run as a throughput.
- **Eager twins are for shapes only.** Eager verify was 1.56x the graph time and had a 2.8 ms glue phase; the eager
  runs also ran concurrently on one node. Take time from graph mode, shapes from eager.
- **"Graph ON" can silently run eager.** Check `graph_execution_counts` per graph; one run captured graphs and never
  replayed them because the tool set an old flag name (`can_run_dp_cuda_graph` instead of `can_run_decode_cuda_graph`).
- **Synthetic KV and simulated acceptance.** Shapes are exact; MoE routing balance and real acceptance are not the
  deployment's. Acceptance changes verify rows; simulated acceptance is not correctness.
- **Configuration drift.** The offline profile ran with custom all-reduce OFF and a bf16 draft MoE; later stacks ran
  custom AR on, a draft FP8 MoE, MTP K3 and the kernel overlay. (Custom AR was off in the 2026-09 deployment because
  that shape garbled output with it on, per the bench handoff.) Re-profile before reusing the shares.
- **Context dependence.** Only the indexer scales with context (shape evidence); the timing context-dependence was
  measured only eager (contaminated) and on a DCP4 decode; on DPA it was not re-measured graph ON.
- **Graph-kernel visibility differs by run.** Offline graph ON: verify and draft-extend kernels visible, draft-decode
  graph kernels invisible (its launch correlates to 0 kernels). Live server: verify graph invisible, draft visible.
  Why is not established; always check which graphs have kernel records before reading shares.
- **Unexplained:** the top-k kernel time dropping at 2x context; the `ncclDevKernel_Generic_1` collective type and the
  Cijk -> projection mapping in the live trace are unverified labels.

## Open directions

GLM-5.2 numbers here are priors for a ranking, not rules.
- **Not measured / not isolated**: graph-ON operator shares at the production batch (planned bs 8/10/12/14 per rank,
  never run); the interior of the live verify graph (0 kernel records); graph-ON context scaling on the DPA decode;
  why the top-k kernels got faster at 2x context; why graph-kernel visibility differs between offline and live runs;
  the anatomy after custom AR on, FP8 draft MoE, MTP K3 and the kernel overlay (all profiles predate them). No e2e
  score is attached to this node.
- **When the ranking could flip (inference)**: at 10-12 requests/rank (2.5-3.5x the rows) MoE tiles, GEMM choices and
  the comm/compute balance change; with custom AR on the 13.4 % collective share changes (`decode-collectives`); a
  different K changes T (`mtp-depth`); dense attention or a model without a sparse indexer makes context, not batch,
  the scaling axis; a different DP size changes G = dp_size x T; real acceptance and real routing change verify rows
  and MoE balance.
- **If kernel work inside verify stalls**: re-diagnose the binding stage (`decode-bound-diagnosis`) and consider
  structure: decode layout (`decode-dpa-vs-dcp`), MTP depth (`mtp-depth`), P:D ratio / instance count / DEP decode
  (`shape-pd-ratio-instances`, untested on our stack), decode prefix reuse (`context-resend-decode-radix`).
- **Cheap analysis before a GPU run** (open with LSP/serena on the engine source): `deepseek_v2.py`
  `dispatch_attn_forward_method` and the resolved `speculative_attention_mode` (which backend verify / draft-extend
  use); the decode-bench replay gate `can_run_decode_cuda_graph` (old name `can_run_dp_cuda_graph` caused a silent
  eager run). Upstream: the sources cite no issue/PR for this node; search `gh search issues/prs` in
  sgl-project/sglang for verify-graph profiling and EAGLE target-verify kernels before profiling. Read: the decode
  log's running-per-rank and verify-row histogram, server-info, and any existing trace's per-graph kernel records.
  Inference: if an existing graph-ON anatomy at the production batch and current config already ranks the candidate
  group, the profile is unnecessary; a candidate whose calls x per-call saving x verify share is below the ~3 % e2e
  noise is not worth a GPU A/B (`kernel-ab-protocol`); a profile is decisive when it separates named hypotheses.

## Mechanism (evidenced)

- Verify / draft-extend on the prefill attention backend: code read of `deepseek_v2.py:dispatch_attn_forward_method`
  (sglang `a9fb1c3238`) with the resolved `speculative_attention_mode=prefill`.
- MoE rows = 4 x attention rows: shape capture (attention on the local 24 rows, MLP on 96 after the DP all-gather).
- Only the indexer depends on context: shape capture at two context lengths (DSA attention reads a fixed 2048 selected
  tokens; the indexer scores all context tokens).
- Why the verify graph is unrecorded in the live trace: not established.

## Sub-items

### S1. Iteration structure and the decode-side "prefill"

Captured rank-0 iteration at B = 4/rank: draft DECODE x4 (4 tokens each), TARGET_VERIFY 24 tokens, DRAFT_EXTEND_V2 24
tokens (extend 6 each). Notation: T = 6B rows per rank for verify/extend; G = 4T at the MoE after the all-gather over 4
attention-DP ranks. Verify passes q as one fp8[T, 64, 576] tensor; draft extend passes q_nope [T, 64, 512] and q_rope
[T, 64, 64] separately (two call signatures of the same sparse-MLA kernel to cover). PD `PREBUILT` runs no model forward.
Lesson: write down the forward sequence and local-T vs gathered-G rows before optimising; under DP attention the MoE
M is dp_size times the attention M.

### S2. Live step anatomy

Table A. The verify forward over (running x draft tokens) rows fills the step; the draft and draft-extend graphs add
~6.3 ms; host-side syncs cost >= 0.86 ms/step (a `.item()` before verify; separately, late steps of 2.5-3.5 ms in 7 of
39 steps, 4 of which coincide with a 40-43 ms blocking `.item()` in the PD draft-input build on prefill arrival).

### S3. Verify operator cost model

Table C and `items/result/verify_cost_model.csv`. Use per-call costs to bound a kernel win: e.g. halving MoE gemm1
at this point would remove 75 x 45.5 = ~3.4 ms of 33.1 ms verify [arithmetic inference, not measured].

### S4. Eager vs graph phase shares

Table B. Graphs removed the draft glue (2.84 -> 0.04 ms) and cut verify 51.7 -> 33.1 ms and draft extend 3.35 ->
1.52 ms (eager contaminated by a concurrent run).

### S5. Context scaling (indexer only)

Table D. At ~110K the whole indexer is ~9.8 % of verify (logits 3.3 % + top-k 2.4 % + projections). Model step time as
fixed + per-row + indexer x context, and benchmark at the workload's real contexts (AgentX decode rows ~180K, up to
~700K). In a DCP4 decode microbenchmark (mixed server, not live PD) the step grew +5/+10/+13 % from 34K to 131K at N = 8/16/24.

### S6. The MTP draft step

Table E. Each draft step is a full decoder layer plus a vocab-sized lm-head with its own all-gather; at small batch
the collectives (~20 %) and lm-head (7.2 %) are as large as its MoE (18.8 %). The draft MoE was bf16 (CK 2-stage), not
MXFP4, at profile time; see `draft-quantization` for the later FP8 draft.

### S7. Small fill/copy tail

Table F. 2.4-3.4 % of verify at B = 4/rank; fusing them is worth less than any of the large groups [inference from
the shares].

## Sources

- Pack-up decode-side-prefill-shapes (2026-10-08): analysis "decode_side_prefill_shapes" §1-§7, kernel tables
  "kernels_p1g2_on" (graph ON), "kernels_p1_bs16_isl110k_off" and "kernels_p2_bs16_isl240k_off" (eager),
  "hot_ops_joined_p1"; working_process R0-R4; phase2-workset HANDOFF §2-§4.
- Pack-up llrepro-atomdyn-tune (2026-10-25): analysis llr7r REPORT §1, §2, §6, §7; environment.
- Pack-up dcp4-pd (2026-10-22): results RESULT §5 (decode microbenchmarks); working_process Phase 5.
