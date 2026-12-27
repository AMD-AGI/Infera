# DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `arch:mla` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:dsa-indexer` `main-kernel:all-reduce`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this is: the per-step levers measured on a **decode context parallel (DCP) decode** (decode TP4 = DCP4, one DP group, EP4 MoE, EAGLE 5/1/6, MLA latent KV + DSA sparse-attention indexer) of GLM-5.2 on MI355X with SGLang, and the method used to find and judge them: a per-category kernel breakdown of one verify step, a per-GPU work model (replicated vs split work), estimate-before-build arithmetic, and a fixed-batch decode microbenchmark ("decodebench") with swapped GPU halves at several context lengths.

Bottleneck it applies to: a **decode-bound** PD deployment whose decode runs attention tensor/context parallel (attn_tp > 1), so each layer carries extra collectives (Q all-gather, LSE all-to-all, o_proj and MoE all-reduces) and any work that is replicated across the attention group (a sparse-attention indexer that scores the whole context, the latent projections) is paid W times.

Transferability: **[layout:DCP]** (GLM-5.2 numbers are MLA/DSA). The method (trace -> work model -> estimate -> decodebench across context lengths) is model-agnostic; custom all-reduce on an attn_tp > 1 decode is [agnostic] for any TP-attention decode; the q-rep dtype gate, the split indexer and the a2a merge are specific to MLA + DSA-style indexers under DCP in SGLang ROCm.

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/env/environment.md)

## Results

- **T10** — At 34K and N16/24/32, keeping KV-B in BF16 saved 1.6–1.7 ms per step with 0.34 GB/GPU more weights.
- **T15/T16** — The separate T15 simulation-off radix merge gate passed 40/40. At 200K, T16 reduced 50.1/62.65/72.45 ms to 45.7/56.0/63.3 ms for N16/24/32. A native 40-concurrent PD graph gate remained open.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/dcp-step-levers/README.md)
