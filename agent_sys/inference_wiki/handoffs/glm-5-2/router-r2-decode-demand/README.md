# R2: pick the decode DP rank by in-flight input/KV demand

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `stage:router` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 8 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s/chip (simulated MTP acceptance 3.61): 36543. Recorded reference: ppda1 34,288 (our PP4 prefill + DPA4 decode stack, count-based decode pick). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/README.md)
