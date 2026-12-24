# DeepSeek-V4.1 Flash C320 qualified workset parity

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:csa2` `attention:swa` `engine:sglang` `hardware:mi355x` `main-kernel:fp8-gemm` `main-kernel:mhc` `main-kernel:routed-moe` `main-kernel:sparse-mla` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d` `goal:reduce-tpot`

**Primary evidence** [Published evidence projection](content/README.md)

**Producing task** [decode-kernel-optimization](../../../workflows/decode-kernel-optimization/README.md)

## Purpose

Gate served versus in-process measurements at their exact graph bucket.

## Run and environment

At the SGLang PD C320 operating point, compare the served decode capture with the graph-padded in-process step and per-operator rollup. Use identical VERIFY and draft phase boundaries.

## Results

The paired B40 capture qualified that bucket under the recorded diagnostic comparison; Tool 3 total differed by +1.481%.

[Selected measured evidence](content/items/text.json).

## Reproduction

Use the producing Workflow and the recorded source configuration to reconstruct the measurement.

## Limitations

Other graph buckets require paired evidence and independent reference validation.

## Evidence

- [Source projection](content/README.md)
