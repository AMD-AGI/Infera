# Decode step anatomy and operator cost model

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `arch:moe` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What it is: a measured decomposition of one decode step of an MTP (EAGLE / NextN) speculative-decoding decode leg into its forward passes and its operator groups, plus a per-call cost table that lets you predict what a kernel win is worth before running end to end. It is the "where does the decode time go" reference behind the kernel work (`kf-decode-overlay`) and the method node for profiling under graphs (`kernel-profiling-graphs`).

When it applies: any PD decode leg that runs speculative decoding with CUDA/HIP graphs, and especially a MoE model with DP attention (all-gather before the MLP, reduce-scatter after) and top-k sparse attention (DSA-style indexer + sparse MLA). Read it when the decode is the limiter (see [bottleneck localization](../bottleneck-localization/README.md)) and you must pick which kernels to work on.

Transferability: **[arch:MTP+MoE+DSA]**. The procedure (iteration sequence -> live step anatomy -> fixed-batch graph-mode profile with an eager shape twin -> op-group cost model -> context and batch scaling) is model-agnostic; the numbers are GLM-5.2-MXFP4 on MI355X at one small batch point.

Takeaway for a new model: 1. One EAGLE iteration on the decode leg is: draft DECODE x4 at 5 speculative steps (1 token/request each; the general "num_steps - 1" count is our inference from this one capture) -> TARGET_VERIFY (draft_tokens tokens/request) -> DRAFT_EXTEND (draft_tokens tokens/request). With `speculative_attention_mode=prefill`, verify and draft-extend run on the **prefill** attention backend (code read). So the decode leg's dominant forward is extend-shaped (T = draft_tokens x B rows per rank, and G = dp_size x T rows at the MoE under DP attention); kernels tuned only for 1-token decode miss it. 2. In a profiled replicate (llr7r) of the then-best live stack (llr7, see Result) the verify graph took at most 42.3 ms of a 50.93 ms step (83 %); draft 4.12 ms, draft-extend 2.21 ms, measurable idle ~0.86 ms (1.7 %). Kernel work must target verify-shaped batches. 3. Inside verify (graph ON, B = 4 requests/rank, context 110K): routed MoE 35.5 %, sparse-MLA path 18.4 %, DP-attention collectives (RCCL, custom all-reduce off) 13.4 %, o_proj 10.0 %, DSA indexer ~9.8 %. By tensor shapes, only the indexer (21 of 78 layers) depends on context length; everything else depends on batch rows only (timing vs context was measured only in contaminated eager runs). 4. Never cost-model a graph deployment from an eager profile: eager inflated verify 1.56x (51.7 vs 33.1 ms) and created a 2.8 ms "glue" phase that is 0.04 ms under graphs. 5. The shares above were measured at B = 4/rank (the p50 running/rank of the 2026-09 C40 deployment the bench matched), below the later live regime (~10-12 running/rank). Treat the shares as a ranking, not as the production profile.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/env/environment.md)

## Results

- **llr7r live decode torch trace (40 steps x 4 ranks)** — step p50 50.93 ms; verify <= 42.3; draft 4.12; draft_extend 2.21; non-graph 0.55; idle ~0.86 (1.7 %) (reference: llr7 config (41,679 tok/s/chip stack)).
- **p1g2 offline graph ON, B=16 global (4/rank), ISL 110,000** — verify 33,079.6 us/iter (94.9 % of iteration kernel time); draft_extend 1,517.7; glue 36.6 (reference: eager twin p1).
- **p1 eager twin, same point** — verify 51,738.2 us/iter (79.4 %); draft decode x4 6,906.9; draft_extend 3,345.8; glue 2,843.4 (reference: p1g2 verify 33,079.6).
- **p2 eager, ISL 240,000 vs p1 ISL 110,000: indexer logits** — 2284.9 (reference: 1275.5).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/README.md)
