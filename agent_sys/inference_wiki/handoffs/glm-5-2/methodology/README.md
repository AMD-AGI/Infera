# Methodology: tuning flow, measurement discipline, bottleneck localization

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/methodology/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the **area overview** of the methodology branch of the PD-AgentX knowledge tree. It holds no lever of its own; it groups five handoffs that together say *how* to run a throughput campaign on a prefill/decode disaggregated (PD) deployment of a new model, independent of which levers end up paying:

| child handoff | one-line role |
|---|---|
| `model-intake` | characterize the model before the first run (dtype inventory, per-token KV cell, compute budget, feature switches, silent defaults) |
| `tuning-flow` | the ordered flow (steps 0-8) and the objective agreed per phase; seed of the [serving optimization workflow](../../../workflows/serving-optimization/README.md) |
| `measurement-discipline` | is a delta real: one variable per run, live-config proof, noise band and replicates, warm vs fresh protocol, multi-metric judgement, metric semantics |
| `bottleneck-localization` | name the binding PD stage: five queue states, Little's-law residence with closure, resource evidence, matched-load step time, "move it to confirm" |
| `campaign-process` | how the multi-week campaign is organised: ranked idea ledger, adversarial research, debug loop, agent teams, pack-up and upstream |

Where it applies: any closed-loop, multi-turn, long-context agentic workload (InferenceX AgentX here) served with a prefill leg, a KV-transfer stage and a decode leg; any model, any parallel shape, any engine that exports per-stage queue gauges and latency histograms. Transferability: **[agnostic]**. The GLM-5.2 numbers quoted below are examples and do not transfer (they are GLM-5.2-MXFP4 on MI355X, SGLang + Mooncake, simulated MTP acceptance).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/methodology/items/env/environment.md)

## Results

- **model-intake: KV cell measured vs arithmetic (decode main pool)** — 55,228 B/token (+708 B/token draft pool) (reference: 55,224 B/token).
- **warm-stack-protocol: e2g A2 vs A1, same-node C40** — 22,114 (reference: 19,640).
- **bottleneck-localization: Little's-law closure** — 0.05-0.28 s (9 windows) (reference: client e2e - TTFT).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/methodology/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/methodology/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/methodology/README.md)
