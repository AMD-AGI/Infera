# Late decode allocation: --disaggregation-decode-allocation-policy prefill_complete (rejected)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/prefill-complete-policy/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 8 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/prefill-complete-policy/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (total tok/s per GPU over all P+D GPUs), simulated MTP acceptance 3.61: pc48b (prefill_complete, otherwise identical): A1 18,225 / A2 20,002. Recorded reference: same-node control pc48e (early, prefill HiCache 370 GB write_back, decode mem 0.96): A1 19,313 / A2 19,158. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/prefill-complete-policy/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/prefill-complete-policy/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/prefill-complete-policy/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/prefill-complete-policy/README.md)
