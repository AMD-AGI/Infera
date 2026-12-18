# Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/model-intake/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 5 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/model-intake/items/env/environment.md)

## Results

The source headline reports per-token KV cell (main pool, per attention-DP rank): 55,228 B/token measured (114.51 GB / 2,226,368 tokens); + separate MTP draft pool 708 B/token. Recorded reference: arithmetic from config: MLA 576 B + DSA index-K 132 B, x 78 layers = 55,224 B/token. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/model-intake/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/model-intake/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/model-intake/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/model-intake/README.md)
