# Real vs simulated acceptance; measuring acceptance

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/acceptance-measurement/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the measurement method for speculative-decoding acceptance (EAGLE on a NextN / MTP draft layer) in a PD-disaggregated deployment, and the line between the two ways acceptance enters a throughput campaign:


Transferability: **[arch:MTP]** (any model served with a speculative draft; the gauge, harness and PD-wiring points are SGLang-specific, the method is not).

Takeaway for a new model: before choosing a simulated acceptance value or a draft depth K, measure real acceptance offline on one colocated server, per request (completion tokens / verify steps), on two request sets: what the benchmark client really sends, and real prompts. On GLM-5.2 these differed a lot (K5 2.67-2.81 on AgentX-like synthetic prompts vs 3.81-3.92 on real coding prompts; simulated 3.61), and acceptance moved 1.78x on one unchanged service with the prompt class alone. Treat simulated runs as timing runs (label them, never read their gauge), prove a run is real by the variable's absence from the launch line, read live gauges only on DP ranks whose value moved, never confuse accept length with accept rate (the two real AgentX PD readings, 2.57-2.59, were taken with the prefill lacking the EAGLE args, see prefill-mtp-seed, so they are not a clean measure of the model's acceptance), and use real acceptance as a cheap PD wiring check (draft KV must reach decode: give the prefill leg the same speculative args).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/acceptance-measurement/items/env/environment.md)

## Results

- **realacc C40 (AgentX C40, P4D4, real acceptance, K5)** — spec_accept_length min 2.1500 / mean 2.5868 over 4/4 active ranks (2.1500/2.3305/3.0750/2.7917); rate 0.23/0.27/0.42/0.36 (reference: simulated 3.61).
- **R03 / R07 (custom AR on, real acceptance)** — length 1.00/1.00/2.81/1.00 and 2.51/3.65/1.00/1.00; 0/16 coherent (reference: R05 custom AR off: 2.89/3.05/2.87/2.86, 8/8 coherent).
- **P8D8 probe by prompt class (real, same service, max_tokens 512, 8-way)** — memorized 4.456 / codeedit 3.569 / adversarial 3.263 / boilerplate 3.188 / freeform 2.506 (reference: freeform 2.506).
- **real AgentX C72 P8D8 (earlier session)** — mean 2.57 (2.05-3.26) (reference: P4D4 C40 mean 2.5868 (config-diff source rounds it to ~2.57)).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/acceptance-measurement/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/acceptance-measurement/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/acceptance-measurement/README.md)
