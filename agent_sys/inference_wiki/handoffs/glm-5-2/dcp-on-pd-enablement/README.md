# Porting DCP to a new DSA/MLA model under PD (checklist)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:dsa` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:dcp` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this is: a method / checklist for turning on decode context parallelism (DCP: the latent KV of every request is striped by token slot over the W ranks of the decode TP group, each rank attends only its owned top-k slots, and partial outputs are merged with their log-sum-exp, LSE) on the **decode leg** of a PD-disaggregated deployment, for a model with MLA latent KV (and, as for GLM-5.2, DSA sparse attention + an MTP/NextN draft). It is distilled from the GLM-5.2 bring-up of a DCP1 prefill -> DCP4 decode on MI355X with SGLang + Mooncake (2026-10-21/22).

Transferability: **[layout:DCP]; port specifics [arch:DSA]** (the per-buffer layout reasoning and the test ladder are model-agnostic for any MLA-style latent KV; the specific guard, file names and the draft layout rule are SGLang/ROCm/DSA specific).

A public sweep on an older image died in graph capture with `UnboundLocalError ... 'lse'`. - SGLang PR #44322 (triton sparse-MLA DCP for ROCm; merged upstream 2026-10-28, after these runs) fixed the mixed (non-PD) path. The crash/garble rows above describe main before that merge. PD needed 4 more local commits (the relayout and guard changes; upstream drafts #46824 and #46826, open as of 2026-10-29); the final local branch was 31 commits on top of main fda84f80b7 + #44322.

Successful eager and graph enablement correctness gate.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/items/env/environment.md)

## Results

- **cpu-unit-tests** — 27 passed, 18 subtests (reference: T1/T2 fail-first on old code).
- **pdBe-r1** — math 29 x2, passkey 8K/34K/96K PASS; pack buffers 4 x 351.0 MB; decode KV 9,764,096 tokens (reference: expected 29, passkey 3/3; predicted 351.0 MB (mode N, chunk 8192)).
- **pdBe-r5g** — PASS, accept length 2.85 (reference: same gate).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/items/command)

## Limitations

Successful eager and graph enablement correctness gate.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/dcp-on-pd-enablement/README.md)
