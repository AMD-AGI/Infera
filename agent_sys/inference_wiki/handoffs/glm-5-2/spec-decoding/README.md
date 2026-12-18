# Speculative decoding (EAGLE / NextN MTP)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/spec-decoding/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 10 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/spec-decoding/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (8 GPUs); two sequential single runs (K3 then FP8 draft): 47014. Recorded reference: llr24 44,432 (K5 5/1/6, BF16 draft, sim acceptance 3.61). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/spec-decoding/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/spec-decoding/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/spec-decoding/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/spec-decoding/README.md)
