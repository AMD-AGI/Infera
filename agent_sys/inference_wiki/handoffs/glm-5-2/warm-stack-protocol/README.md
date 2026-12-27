# Fresh vs warm stack protocol (A1 fresh, flush, A2 scored)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What it is: a measurement-protocol finding and the protocol we adopted because of it. In PD-disaggregated AgentX serving of GLM-5.2, the score of a benchmark run depended on the history of the serving stack: the first full AgentX run on a freshly started stack ("A1") scored 19,335-20,371 tok/s/chip, while a second run on the same stack after `POST /flush_cache` on both legs ("A2", caches cold again) scored 21,681-22,114 (+7.6 % to +12.6 % per pair), with the same image, args and node. `/flush_cache` did not reset the effect; a restart did. Without a fixed protocol this state effect is as large as most config levers and silently masquerades as one: the "v0.5.21 beats v0.5.19" headline (22,114 vs 21,032, +5.1 %) was a warm A2 compared against a fresh run; fresh vs fresh, the same v0.5.21 target config scored 19,640 (-6.6 %) and a near-baseline config 21,049 (+0.1 %).

Where it applies: any closed-loop benchmark of a disaggregated (or colocated) server whose decode keeps process state across requests: KV pools, speculative-decoding draft pools, allocator / graph state, host caches. It matters most when the decode step is the binding stage (our C40 same-node runs: decode busy 93-96 %).

Transferability: **[agnostic]** for the protocol and the variance check. The cause of the GLM-5.2 cold penalty is NOT established for our runs; one candidate cause measured on a teammate's stack is **[arch:MTP under PD]** (decode draft layer reading uninitialized prompt KV when the prefill runs without the decode's EAGLE flags, see `prefill-mtp-seed`).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/items/env/environment.md)

## Results

- **e2i R2 vs R1 (decode debug agent on)** — 21921 (reference: e2i R1 20,371).
- **e2j R2 vs R1 (host-variant + graph bs 1..16)** — 21681 (reference: e2j R1 19,335).
- **warm mean of 4 (22,114 / 21,921 / 21,696 / 21,681)** — 21853 (reference: v0.5.19 fresh reference 21,032).
- **e2g A1 (fresh, v0.5.21 target config) vs v0.5.19 fresh reference** — 19640 (reference: 21,032).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/README.md)
