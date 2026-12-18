# Decode step anatomy and operator cost model

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `arch:moe` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 5 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/env/environment.md)

## Results

The source headline reports share of decode step / of TARGET_VERIFY kernel time: verify <= 42.3 ms of 50.93 ms step (83 %); in verify: routed MoE 35.5 %, sparse MLA 18.4 %, RCCL 13.4 %, o_proj 10.0 %, DSA indexer ~9.8 %. Recorded reference: llr7r live decode step p50 50.93 ms; p1g2 offline verify 33,079.6 us/iter. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/README.md)
