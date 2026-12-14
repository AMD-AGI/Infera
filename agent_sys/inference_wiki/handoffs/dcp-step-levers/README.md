# DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/dcp-step-levers/README.md)

## Purpose

Bottleneck it applies to: a **decode-bound** PD deployment whose decode runs attention tensor/context parallel (attn_tp > 1), so each layer carries extra collectives (Q all-gather, LSE all-to-all, o_proj and MoE all-reduces) and any work that is replicated across the attention group (a sparse-attention indexer that scores the whole context, the latent projections) is paid W times.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/dcp-step-levers/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/dcp-step-levers/README.md)
