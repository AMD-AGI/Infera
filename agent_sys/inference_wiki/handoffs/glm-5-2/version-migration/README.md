# Engine version migration: relax, then step back

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/version-migration/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This node is a **method** for moving a working PD-disaggregated serving recipe onto a new inference-engine version (here SGLang v0.5.19 -> v0.5.21, later v0.5.22) without losing weeks to a tangle of simultaneous failures. It applies to any model, any engine bump and any bottleneck: the problem it solves is "the new base does not even complete one benchmark run, and several unrelated faults are stacked on top of each other".

Transferability: **[agnostic method]** (the procedure, the gates and the lessons); the individual faults are **[specific]** to SGLang v0.5.21 / ROCm 7.2 / Mooncake on MI355X and are listed so you know what class of thing to expect, not because they will recur verbatim.

What happened on GLM-5.2. Phase 2 (2026-10-10) switched to the method below: define an **E1 relaxed** config (every suspect knob on its safe side) and an **E2 target** config, get E1 to pass, then restore the target **one hypothesis group at a time**; test each hypothesis in a **no-model micro-repro** with control / trigger / fix arms written down in advance; carry **always-on diagnostics** (census, eager-collective counter, PID census, live-config audit) in every run so each expensive run splits several hypotheses; **re-audit every runtime patch** inherited from the old harness; deliver modified engine code as **read-only mounts / overlays on a pinned base image**. 27 debug rounds (R001-R027) later the full target passed (e2c, 164,194 tok/s total = 20,524 tok/s/GPU at C44). The relaxed E1 run (e1c) matched the v0.5.19 reference at C40 (168,389 vs 168,260 tok/s, +0.1 %).

Successful version qualification procedure, within the recorded gate.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/version-migration/items/env/environment.md)

## Results

- **e1c (E1 relaxed, C40)** — 168,389 tok/s total (21,049/GPU) (reference: v0.5.19 reference 168,260 (21,032/GPU), index_share ON, other node).
- **e2b4 (target minus fused indexer, C44)** — 162,774 tok/s total (20,347/GPU) (reference: e1c 168,389).
- **e2c (E2 target, C44)** — 164,194 tok/s total (20,524/GPU) (reference: e2b4 162,774).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/version-migration/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/version-migration/items/command)

## Limitations

Successful version qualification procedure, within the recorded gate.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/version-migration/README.md)
