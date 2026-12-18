# Workload and concurrency (closed-loop AgentX)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 9 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (total input incl. cache hits + output tok/s over all P+D GPUs), simulated MTP acceptance: C104 mean of 3 = 48,204 (48,713 / 48,103 / 47,795), from child concurrency-sweep. Recorded reference: C96 mean of 2 = 47,897 (llr35 / llr35r), same stack. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/README.md)
