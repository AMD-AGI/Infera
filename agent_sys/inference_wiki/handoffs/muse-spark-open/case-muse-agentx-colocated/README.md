# Muse Spark AgentX, aggregated SGLang campaign on MI355X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:full` `attention:swa` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 21 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/items/env/environment.md)

## Results

The source headline reports InferenceX AgentX total_tput_tps per GPU (4 GPUs, colocated TP4/EP4, simulated DFlash acceptance 4.05, 3600 s, 10 warm-ups/lane): 50,634 (new base = reclaim0 + FOOWW, mean of 5 runs on 4 nodes); best 51,003.4 (+ EP4 placement, one run). Recorded reference: 47,866 (InferenceX PR #4881 published, 1106 image, TP4/EP4 C40); reproduced 47,441.5 / 48,011.1. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/README.md)
