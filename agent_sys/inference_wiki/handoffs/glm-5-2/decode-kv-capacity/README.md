# Decode KV capacity: sizing and what binds it

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/decode-kv-capacity/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/decode-kv-capacity/items/env/environment.md)

## Results

The source headline reports AgentX total tok/s per GPU (8 GPUs, 3600 s, simulated acceptance 2.99, A1) - best capacity lever of this branch (child decode-mem-fraction): 47957. Recorded reference: llr32 (decode mem 0.93, K3 + FP8 draft) 47,447. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/decode-kv-capacity/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/decode-kv-capacity/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/decode-kv-capacity/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/decode-kv-capacity/README.md)
