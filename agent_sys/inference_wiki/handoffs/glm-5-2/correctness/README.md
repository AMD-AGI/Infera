# Correctness under performance tuning

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/correctness/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/correctness/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU, simulated acceptance 2.99 (price of the correctness-safe prefill setting): 41457. Recorded reference: 48,408 (llr37/llr37r mean, SGLANG_PP_COMM_OVERLAP=1, unsafe under real acceptance). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/correctness/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/correctness/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/correctness/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/correctness/README.md)
