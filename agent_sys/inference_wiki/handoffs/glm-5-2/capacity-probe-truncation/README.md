# Causal capacity probe: synthetic expert truncation on one leg + capped control

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:moe` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 9 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/items/env/environment.md)

## Results

The source headline reports AgentX tok/s/chip, A2 warm (simulated acceptance 3.61; truncated leg non-faithful): 25905. Recorded reference: q1 22,306 (real 256 experts both legs, prefill KV 2,433,088/rank). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/README.md)
