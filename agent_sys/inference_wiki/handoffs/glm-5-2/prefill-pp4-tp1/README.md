# PP4 x TP1 prefill instead of TP4/DP4-attention prefill

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Enable PP4 × TP1 prefill with validated embedding-dimension compatibility. The recorded four-stage layout used 20/20/20/18 layers and 8192-token chunks. Check the exact layer partition, native prefill MTP seeding and per-stage capacity before measuring deployment effects.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/env/environment.md)

## Results

- **PP4 with prefill MTP** — A teammate measured GSM8K strict/flexible 0.9674/0.9682 with HiCache off and native median acceptance 4.55 on 1,319 prompts. This C64 gate predates asynchronous depth and communication overlap. The source did not isolate a PP4 throughput gain.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md)
