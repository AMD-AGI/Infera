# Decode admission / allocation policy (runshare cap, prefill_complete) — rejected

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/decode-admission-policy/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 11 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/decode-admission-policy/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip (total tok/s per GPU over all P+D GPUs), simulated MTP acceptance 3.61: runshare v2 tb56 A2 17,611 / A3 15,070; runshare v1 pc40c A2 21,271. Recorded reference: same-node no-patch control tb56n A2 18,016 (C56) / A3 15,108 (C64); e2g A2 22,114 (C40 warm) for v1. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/decode-admission-policy/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/decode-admission-policy/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/decode-admission-policy/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/decode-admission-policy/README.md)
