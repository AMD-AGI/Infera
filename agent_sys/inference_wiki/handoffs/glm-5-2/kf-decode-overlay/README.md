# Custom decode kernel overlay (sparse MLA, indexer logits/top-k, MoE)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:routed-moe`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 14 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (8 GPUs): 40780. Recorded reference: ppda1 34,288. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/README.md)
