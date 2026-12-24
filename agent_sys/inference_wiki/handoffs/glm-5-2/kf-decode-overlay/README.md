# GLM-5.2 decode kernel overlay installation and engagement checks

**Tags** `agent_sys_type:handoff` `kind:handoff` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:routed-moe` `main_propose:analysis`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

A set of model-specific decode kernels (sparse MLA attention, DSA indexer logits + top-k, MXFP4 MoE) generated with a kernel-generation tool by a kernel team (KF = the kernel team's generated fused decode kernels), dropped into an unmodified SGLang decode server through a **runtime overlay**: a `sitecustomize.py` placed first on `PYTHONPATH` installs a post-import hook that monkey-patches four call sites when their modules are imported. Each kernel has its own env switch, is gated on the shapes and the forward mode it was validated for (everything else calls the original), runs a one-time numeric CHECK against the original, and disables itself (falls back to the original) if it ever raises. Mounted on the **decode leg only**.

It applies when the decode leg is the binding stage and the decode GPU is ~100 % busy inside the step (here: the EAGLE TARGET_VERIFY forward of a DSA + MoE + MTP model on MI355X / gfx950). It does not help when the decode is waiting on KV transfer, admission or the router.

Transferability: **[specific gfx950 / GLM-5.2 kernels, agnostic pattern]**. The kernels themselves do not transfer to a new model; the integration pattern, the engagement checks and the traps do (see [the integration overview](../kf-overlay-integration/README.md)).

Successful overlay engagement/dispatch and measured operator-gate procedure. Serving timing alone does not establish effective optimization.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/command)

## Limitations

Successful overlay engagement/dispatch and measured operator-gate procedure. Serving timing alone does not establish effective optimization.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/README.md)
