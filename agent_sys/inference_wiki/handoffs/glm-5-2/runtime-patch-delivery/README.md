# Delivering engine patches: runtime mounts, overlays, kit hooks

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/runtime-patch-delivery/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What it is: the method used on GLM-5.2 to get engine changes (bug fixes, workarounds, diagnostics, experiment switches, tuned config files) into the serving containers without rebuilding the image for every change. Four delivery forms were used, each with its own rules and traps:

1. **Single-file bind mounts** (`-v <patched file>:<image path>:ro`), listed in a TSV mount table, shared by both legs or role-scoped (prefill-only / decode-only). Used for the whole v0.5.21 phase. 2. **Whole-tree read-only overlay**: `git archive` of a modified SGLang branch's `python/` mounted over the image's `python/sglang` on a pinned image. Used for the DCP decode branch on v0.5.22. 3. **Thin image layer with an idempotent applier**: a script that edits one class attribute, anchored on a syntactic landmark, layered over an existing image in seconds instead of a 40-60 min rebuild. 4. **Kit hooks**: minimal, default-off variables in a borrowed deployment kit (`DECODE_CUSTOM_AR`, `DECODE_ENV_EXTRA`, `PREFILL_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`) so that the best stack's overlay and csv mounts could be added per role without forking the kit.

When it applies: any PD tuning campaign on a pinned engine image where fixes and experiments arrive faster than images can be rebuilt and re-verified, and where the two legs need different code (prefill-only patch, decode-only kernel overlay, one leg with a modified model config). It is the plumbing under every other lever in this tree.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/runtime-patch-delivery/items/env/environment.md)

## Results

- **v0.5.21 mount: Mooncake region diagnostic** — interior=0 in all runs (reference: image conn.py).
- **additive-diff audit of 3 mounts** — conn.py 3283 -> 3336 lines, hunks 82a83,133 / 382a434 / 507a560; forward_mla_rocm 158a159,162; kv_events_publisher change hunk 90c95,103 (reference: image file of image ID 9d755dd6).
- **base config re-assigns mount TSV** — base line 80 hard-assigns; image-ID overlay sets it after sourcing (lines 33-36) (reference: planned overlay).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/runtime-patch-delivery/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/runtime-patch-delivery/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/runtime-patch-delivery/README.md)
