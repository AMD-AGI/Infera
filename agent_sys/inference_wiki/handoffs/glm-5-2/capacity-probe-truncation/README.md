# Causal capacity probe: synthetic expert truncation on one leg + capped control

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:moe` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This node is a **method** for answering "which PD leg's memory capacity binds the score, and how much is it worth?" before spending engineering time on real memory savings (weight offload, quantization, KV compression).

The probe: load a deliberately **non-faithful** checkpoint on ONE leg only, with most routed MoE experts removed (keep 8 or 128 of 256). The freed weight HBM goes to that leg's KV pool. Attention and KV geometry are untouched, so prefill -> decode KV transfer stays layout-compatible with a real full-expert leg on the other side. Then add a **control arm**: the same truncated leg, but with its KV pool capped back to the real-model size (`--max-total-tokens`). If the uncapped arm gains and the capped arm does not, the gain is capacity, not the lighter MoE compute that truncation also brings.

On GLM-5.2 (v0.5.21, same-node P4D4, AgentX C48) this localized the limiter to **prefill device KV (prefix-cache) capacity**: prefill-only 8 experts 25,905 tok/s/chip (+16.1 % vs the real model's 22,306), prefill-only 128 experts 25,297 (+13.4 %), decode-only 8 experts 23,591 (+5.8 %), and the capped control 22,489 (+0.8 %, i.e. same as the real model). It also bounded the upside of freeing prefill HBM: the phase conclusions noted that prefill mem fraction alone adds only ~13 % prefill KV [inferred] while the synthetic arms needed +36-51 %, and named freeing prefill HBM (e.g. expert-weight offload) as the remaining lever; OffloaderV2 (move expert weights host <-> GPU to buy prefill KV) was the faithful lever pursued next.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/items/env/environment.md)

## Results

- **q1 (A3)** — 22306.
- **x8d2** — 23591 (reference: q1 22306).
- **x128p** — 25297 (reference: q1 22306).
- **x8p** — 25905 (reference: q1 22306).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/README.md)
