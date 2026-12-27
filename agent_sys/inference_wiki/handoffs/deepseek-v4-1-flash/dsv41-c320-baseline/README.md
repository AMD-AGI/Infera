# DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:csa2` `attention:swa` `engine:sglang` `hardware:mi355x` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d` `goal:reduce-tpot`

**Primary evidence** [Archived record](content/README.md)

**Producing task** [decode-kernel-optimization](../../../workflows/decode-kernel-optimization/README.md)

## Purpose

Anchor the medium-concurrency decode workflow on the unprofiled C320 timing baseline and preserve its load and repeat boundary.

## Run and environment

SGLang ran unprofiled AgentX C320 on a 2P1D deployment with eight MI355X GPUs and simulated acceptance 3.51. The repeat used a different node.

## Results

The first run measured 187,917.9 total tokens/s/GPU, TPOT p50 9.80 ms and p90 10.61 ms, with TTFT p50 1.076 s. The repeat measured 187,697.8 tokens/s/GPU and TPOT p50 9.85 ms.

## Reproduction

Read the [baseline extract](content/items/text.json), then collect the client timeline, launch flags and rank-local decode logs for both matched runs. Recompute the 1,200 s window before comparing interventions.

## Limitations

The two nodes only establish cross-node variation. Obtain a same-node repeat band and verify native acceptance separately.

## Evidence

- [Primary evidence record](content/README.md)
