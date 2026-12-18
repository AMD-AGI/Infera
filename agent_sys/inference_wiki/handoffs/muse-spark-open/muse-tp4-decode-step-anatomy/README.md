# Muse Spark TP4/EP4 C40 verify-step anatomy (1106 image): VERIFY 42.6 ms at bs 26, MoE at the HBM ceiling

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:full` `attention:swa` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic` `main-kernel:routed-moe`

**Primary evidence** [Archived record](../../_pd-archive/assets/handbook/handoffs/muse-tp4-decode-step-anatomy/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The original source packup records 12 run records concerning this subject. The recorded comparisons, conditions, and verification scope are preserved in the primary evidence.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/muse-tp4-decode-step-anatomy/items/env/environment.md)

## Results

The source headline reports ms per VERIFY step and share, TP0 compute stream: VERIFY 42.62 ms: MoE MXFP4 12.66 (29.7 %, at the 6.3 TB/s read ceiling), full attention 9.72 (22.8 %, 81 % of attainable), dense GEMMs 8.51 (20.0 %, floor ~2.3), all-reduce 6.08 (14.3 %, incl. ~1.39 ms EP-imbalance wait), BF16 MoE layers 0/61 2.53, SWA 1.36, norms ~1.8; DRAFT 2.41. Recorded reference: profile infx1106-tp4-prof-f-v3006p1: 19 VERIFY + 19 DRAFT steps, bs 26 (208 rows), 5.92M context tokens. The linked result retains the individual runs, status and measurement conditions.

- [Recorded result](../../_pd-archive/assets/handbook/handoffs/muse-tp4-decode-step-anatomy/items/result/summary.json)

## Reproduction

- [Archived command](../../_pd-archive/assets/handbook/handoffs/muse-tp4-decode-step-anatomy/items/command)

## Limitations

- [Watch out](../../_pd-archive/assets/handbook/handoffs/muse-tp4-decode-step-anatomy/items/watchout)

## Evidence

- [Primary evidence record](../../_pd-archive/assets/handbook/handoffs/muse-tp4-decode-step-anatomy/README.md)
