# Locate the binding PD stage (queue states, Little's law)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/items/env/environment.md)

## Results

The source headline reports Little's-law closure: decode #running/lambda vs client (e2e - TTFT): differences 0.05-0.28 s over 9 windows (C40/C44); residences then localized the limiter upstream of decode (q1 C44->C52: prefill queue 2.01->5.15 s, KV send 4.54->8.23 s, decode running 12.79->12.69 s). Recorded reference: client latency from the benchmark result. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md)
