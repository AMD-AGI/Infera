# Static per-layer EP4 expert placement from expert-hit histograms (Muse Spark, TP4/EP4 C40): EP wait 1.39 -> 0.72 ms/step in-server, e2e 51,003.4 vs 50,485.2 (+1.0 %, one run)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:full` `attention:swa` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 6 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/items/env/environment.md)

## Results

The source headline reports InferenceX AgentX per-GPU total tok/s (official 3600 s, 10 warmups/lane); in-server EP wait ms per verify step: 51,003.4 (e1); in-server EP wait 1.39 -> 0.72 ms/step, per-layer rank spread 43.9 -> 23.2 us. Recorded reference: same-node new base m1 50,485.2. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/muse-ep4-expert-placement/README.md)
