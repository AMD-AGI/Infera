# Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:auxiliary`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/model-intake/README.md)

## Purpose

Transferability: **[agnostic]** as a checklist (every item applies to any model served PD-disaggregated); the example values are **[specific]** to GLM-5.2-MXFP4 (78 layers, MLA latent KV, DSA sparse-attention indexer, 1 NextN MTP layer, 256-expert MoE + 1 shared expert), and the DSA/MTP-specific items are **[arch:DSA]**, **[arch:MLA]**, **[arch:MTP]**, **[arch:MoE]**.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/model-intake/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/model-intake/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/model-intake/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/model-intake/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/model-intake/README.md)
