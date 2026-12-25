# Decode step anatomy and operator cost model

Completed diagnostic/reproduction procedure and selected observed outputs.

What it is: a measured decomposition of one decode step of an MTP (EAGLE / NextN) speculative-decoding decode leg into its forward passes and its operator groups, plus a per-call cost table that lets you predict what a kernel win is worth before running end to end. It is the "where does the decode time go" reference behind the kernel work (`kf-decode-overlay`) and the method node for profiling under graphs (`kernel-profiling-graphs`).

When it applies: any PD decode leg that runs speculative decoding with CUDA/HIP graphs, and especially a MoE model with DP attention (all-gather before the MLP, reduce-scatter after) and top-k sparse attention (DSA-style indexer + sparse MLA). Read it when the decode is the limiter (see [bottleneck localization](../bottleneck-localization/README.md)) and you must pick which kernels to work on.

Transferability: **[arch:MTP+MoE+DSA]**. The procedure (iteration sequence -> live step anatomy -> fixed-batch graph-mode profile with an eager shape twin -> op-group cost model -> context and batch scaling) is model-agnostic; the numbers are GLM-5.2-MXFP4 on MI355X at one small batch point.

Takeaway for a new model: 1. One EAGLE iteration on the decode leg is: draft DECODE x4 at 5 speculative steps (1 token/request each; the general "num_steps - 1" count is our inference from this one capture) -> TARGET_VERIFY (draft_tokens tokens/request) -> DRAFT_EXTEND (draft_tokens tokens/request). With `speculative_attention_mode=prefill`, verify and draft-extend run on the **prefill** attention backend (code read). So the decode leg's dominant forward is extend-shaped (T = draft_tokens x B rows per rank, and G = dp_size x T rows at the MoE under DP attention); kernels tuned only for 1-token decode miss it. 2. In a profiled replicate (llr7r) of the then-best live stack (llr7, see Result) the verify graph took at most 42.3 ms of a 50.93 ms step (83 %); draft 4.12 ms, draft-extend 2.21 ms, measurable idle ~0.86 ms (1.7 %). Kernel work must target verify-shaped batches. 3. Inside verify (graph ON, B = 4 requests/rank, context 110K): routed MoE 35.5 %, sparse-MLA path 18.4 %, DP-attention collectives (RCCL, custom all-reduce off) 13.4 %, o_proj 10.0 %, DSA indexer ~9.8 %. By tensor shapes, only the indexer (21 of 78 layers) depends on context length; everything else depends on batch rows only (timing vs context was measured only in contaminated eager runs). 4. Never cost-model a graph deployment from an eager profile: eager inflated verify 1.56x (51.7 vs 33.1 ms) and created a 2.8 ms "glue" phase that is 0.04 ms under graphs. 5. The shares above were measured at B = 4/rank (the p50 running/rank of the 2026-09 C40 deployment the bench matched), below the later live regime (~10-12 running/rank). Treat the shares as a ranking, not as the production profile.

## Source and conditions

Original recorded handoff: `decode-step-anatomy`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| llr7r live decode torch trace (40 steps x 4 ranks) | step p50 50.93 ms; verify <= 42.3; draft 4.12; draft_extend 2.21; non-graph 0.55; idle ~0.86 (1.7 %) | llr7 config (41,679 tok/s/chip stack) |
| p1g2 offline graph ON, B=16 global (4/rank), ISL 110,000 | verify 33,079.6 us/iter (94.9 % of iteration kernel time); draft_extend 1,517.7; glue 36.6 | eager twin p1 |
| p1 eager twin, same point | verify 51,738.2 us/iter (79.4 %); draft decode x4 6,906.9; draft_extend 3,345.8; glue 2,843.4 | p1g2 verify 33,079.6 |
| p2 eager, ISL 240,000 vs p1 ISL 110,000: indexer logits | 2284.9 | 1275.5 |
| DCP4 decodebench, 131K vs 34K context, custom AR on | 34.8 / 47.8 / 59.8 ms/step | 33.0 / 43.6 / 53.0 ms/step |

## Procedure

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

## Applicability

Measured on GLM-5.2 MXFP4 on MI355X (78 decoder layers, MLA with a DSA indexer on 21 layers, 257-expert MoE including one fused shared expert, one NextN MTP draft layer). The operator table comes from an offline in-process decode bench on SGLang 0.5.19.dev20260917+ga9fb1c3238 (AITER 4ad99832, triton 3.7.0) that replays the 2026-09 C40 decode leg: TP4/DP4 DP-attention with EP1, EAGLE 5/1/6, fp8_e4m3 KV, triton DSA backends, custom all-reduce off, synthetic KV and simulated acceptance 3.61, at B = 4 requests per rank and 110K context. The live anatomy is one 40-step torch trace of a v0.5.22-based PD decode leg (TP4/DP4 DP-attention, custom all-reduce on, AgentX C80), and the context table is a DCP4 microbenchmark on a mixed (non-PD) server. The procedure applies to any speculative-decoding decode leg with graphs; the shares are a ranking at one small batch point, not a production profile.

## Watch out

1. The operator shares (routed MoE 35.5 %, sparse MLA 18.4 %, collectives 13.4 %, o_proj 10.0 %, indexer about 9.8 % of verify) were measured at B = 4 requests per rank, while the live decode ran about 10-12 per rank; shares at bs 8-14 were never measured. Do not extrapolate them across batch.
2. The live verify graph had 0 kernel records in the torch trace, so 42.3 ms of the 50.93 ms step is an upper bound that assumes in-order streams. Visibility differs by run (the offline graph-ON profile hid the draft-decode graph instead), so check which graphs have kernel records before reading shares.
3. A profiled run is not a score: the profiled replicate of the live stack scored below the same configuration without profiling. Keep profiling windows out of throughput comparisons.
4. Eager profiles inflated verify 1.56x and added a 2.8 ms glue phase that is 0.04 ms under graphs. Take timings from graph mode and kernel-to-shape attribution from an eager twin at the same batch and context.
5. A graph-ON run can silently run eager: check that graph_execution_counts equals the step count. One run captured graphs and never replayed them because the bench set the old flag can_run_dp_cuda_graph instead of can_run_decode_cuda_graph.
6. Never run two profiles concurrently on one node: the eager pair here did, so its absolute times, including the eager growth at about 2x context, are contaminated.
7. The offline bench uses synthetic KV and simulated acceptance (3.61): shapes are exact, but MoE routing balance and verify rows are not the deployment's. The profile also predates custom all-reduce on, the FP8 draft MoE, MTP K3 and the kernel overlay, so re-profile after any of these changes.
8. Only the indexer's shapes depend on context; its timing growth was measured only in the contaminated eager pair and the step growth only on a DCP4 decode, not graph-ON on DP attention.
