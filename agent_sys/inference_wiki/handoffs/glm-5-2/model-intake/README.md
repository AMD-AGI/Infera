# Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/model-intake/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this is: a **method / checklist** to run once, before the first PD benchmark of a new model. It produces a one-page "intake card" for the model: what precision every weight group really has, how many bytes one token of context costs in every KV pool, where the per-layer compute goes and with which tensor shapes, which architecture features (sparse-attention indexer, MLA, MTP/NextN draft, MoE with fused shared expert) run on which layers, and which model or server defaults silently switch features on or off. Every later step of the tuning flow reads from this card: decode KV capacity (requests that fit at the workload's ISL), memory accounting before choosing a parallel shape, the prefill and decode step anatomy (which kernels to tune), and the list of quantization / fusion candidates.

Transferability: **[agnostic]** as a checklist (every item applies to any model served PD-disaggregated); the example values are **[specific]** to GLM-5.2-MXFP4 (78 layers, MLA latent KV, DSA sparse-attention indexer, 1 NextN MTP layer, 256-expert MoE + 1 shared expert), and the DSA/MTP-specific items are **[arch:DSA]**, **[arch:MLA]**, **[arch:MTP]**, **[arch:MoE]**.

Takeaway for a new model: on GLM-5.2 four facts that were only written down weeks into the campaign would each have changed the plan on day one: (1) the checkpoint advertised as MXFP4 quantizes **only the target routed experts**; the draft (MTP) experts, all attention linears, the indexer, the router, the dense MLP and the embedding are bf16, and the bf16 GEMMs and the bf16 draft MoE later became tuning targets; (2) the per-token KV cell is **55,224 B** in the main pool (MLA 576 B + sparse-attention index-K 132 B, x 78 layers) plus a separate **708 B** draft pool on decode, which turns every pool size into "requests at ISL"; (3) the model's `config.json` had `index_share_for_mtp_iteration = true`, so an empty override `'{}'` meant ON while every earlier run had forced it OFF; (4) the NextN draft class silently lost shared-experts fusion (a class attribute was inherited, the gate returned a reason string, not an error). Do the intake first, write the card, and prove every switch from the **running engine**, not from the launcher.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/model-intake/items/env/environment.md)

## Results

- **KV cell computed vs log (decode)** — 55,228 B/token (reference: 55,224 B/token arithmetic).
- **header-only checkpoint accounting (282 shards)** — routed experts 358.5938 GiB; attention 24.3421; draft 18.5388; shared 1.4008; dense 1.2656; embed/norm/head 3.5467; router 0.2198.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/model-intake/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/model-intake/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/model-intake/README.md)
