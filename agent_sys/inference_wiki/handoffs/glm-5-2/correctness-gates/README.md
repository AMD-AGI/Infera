# Correctness gates with real acceptance

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the set of functional checks that must pass, with REAL speculative (MTP) acceptance, before a PD deployment is switched to simulated acceptance for throughput runs, and again whenever a change touches the KV path (transfer, cache tiers, eviction), the speculative path, collectives, or decode kernels. It is a method node, not a throughput lever: it decides whether a throughput number may be kept at all.

Why it exists. Each of those was found by a gate of the kind described here, never by a throughput run.

Transferability: **[agnostic]**. The gate design (known answers, cross-rank coverage, prompts longer than the prefill chunk and longer than the sparse-attention threshold, concurrency under continuous arrival, forced cache eviction, finish_reason-first triage, a sensitivity check of the probe itself) applies to any PD deployment with speculative decoding. Thresholds, prompt lengths (2048-token DSA top-k threshold, 8192/32768 chunk) and the specific failure signatures are GLM-5.2 values.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/correctness-gates/items/env/environment.md)

## Results

- **R03 rank test (custom AR on, MTP on, real acceptance)** — 0/16 coherent; accept len 1.00/1.00/2.81/1.00.
- **R05 (decode --disable-custom-all-reduce)** — 8/8 coherent; accept 2.89/3.05/2.87/2.86; nonce exact (reference: R03).
- **KV checksum cost (--disaggregation-enable-kv-checksum)** — first call 13.2 s JIT; 2-5 ms/request idle; up to ~200 ms under long kernels.
- **runshare v1 burst smoke 64 x ~231k tokens** — 64/64 ok, max 616 s; pre-allocated usage max 0.50 (= cap); 0 faults.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/correctness-gates/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/correctness-gates/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)
