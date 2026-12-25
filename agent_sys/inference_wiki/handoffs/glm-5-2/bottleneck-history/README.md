# How the binding stage moved during the campaign

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/bottleneck-history/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

**What this is.** A case history. For each phase it gives the evidence that identified the stage and the change that moved the limit somewhere else. It is the worked example for the method in the parent handoff `bottleneck-localization` (queue states, Little's law, busy fractions). It is not a lever.

**Bottleneck / architecture it applies to.** Any prefill/decode-disaggregated deployment serving a closed-loop, multi-turn, long-context agentic workload. In such a workload every turn re-sends the whole context and the prefix cache does most of the prefill work. Transferability: **[agnostic]** for the pattern: the limit moves, it moves upstream when decode gets faster, and you re-diagnose after every structural win. **[specific]** for the stage order and every number below (GLM-5.2-MXFP4, MI355X, SGLang v0.5.19/0.5.21/0.5.22-based images, Mooncake, MTP with simulated acceptance).

**Takeaway for a new model.** Do not carry over "the bottleneck" from one shape or concurrency to the next. On GLM-5.2 the limiting stage was read at seven successive points (P1-P7), and it changed between consecutive points:

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/bottleneck-history/items/env/environment.md)

## Results

- **P0 teammate P8D8 C80** — P queue mean 5.576 s (reference: D allocation mean 0.034 s).
- **P1 same-node C40** — decode busy 0.93-0.96 per DP.
- **P2 same-node C40 -> C44** — KV send residence 5.25 s (reference: 2.95 s at C40).
- **P3 x8p (prefill 8 experts, prefill KV +50.8 %)** — 25905 (reference: q1 22,306).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/bottleneck-history/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/bottleneck-history/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/bottleneck-history/README.md)
