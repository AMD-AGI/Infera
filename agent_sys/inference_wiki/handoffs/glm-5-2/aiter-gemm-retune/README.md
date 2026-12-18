# Retune untuned GEMM shapes harvested from the live log

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic` `main-kernel:bf16-gemm`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/aiter-gemm-retune/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 7 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/aiter-gemm-retune/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (total tok/s per GPU, 8 GPUs; simulated acceptance 2.99, K3): 47447. Recorded reference: llr29 47,014. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/aiter-gemm-retune/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/aiter-gemm-retune/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/aiter-gemm-retune/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/aiter-gemm-retune/README.md)
