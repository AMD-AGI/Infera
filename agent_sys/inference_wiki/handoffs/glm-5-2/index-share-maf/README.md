# Verified idle-rank index-share metadata repair

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/index-share-maf/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

A corrected idle-rank eager-draft path initializes the current attention metadata rather than reusing stale per-batch state. The original source records the successful repair and fault-localization method.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/index-share-maf/items/env/environment.md)

## Results

- **idxf1a, idxf1b and idxf1c** — Three independent nodes completed both C56 windows without a decode fault with index sharing enabled after reinitializing the active backend on IDLE ranks. The disabled-feature result below is a separate control.

- **v0519-off-total** — 0 faults in ~11.5 accumulated h (later 13 h 33 min clean in the P8D8 sweep) (reference: 5 faults ON (incl. parallel-session TP8 at 1 h 26 min)).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/index-share-maf/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/index-share-maf/items/command)

## Limitations

Successful memory-access-fault correction on the recorded gate.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/index-share-maf/README.md)
