# Decode leg

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/decode/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 16 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/decode/items/env/environment.md)

## Results

The source headline reports completed req/s when raising AgentX concurrency C80 -> C96 on the final 4+4 stack (decode-bound check): 2.941 req/s (C96); decode GPU 100 %, VRAM 286-288/288 GiB, KV usage mean 0.90-0.91, prealloc waits in 0.57-0.61 of samples; prefill GPU 61-81 %. Recorded reference: 2.875 req/s (C80). The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/decode/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/decode/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/decode/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/decode/README.md)
