# Simulated acceptance waives correctness

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:mtp` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the pitfall that comes with the standard benchmark knob for speculative decoding (MTP / EAGLE) in SGLang, `SGLANG_SIMULATE_ACC_LEN`. Historical performance measurements used the following controlled acceptance settings on the decode leg: 3.61 at MTP depth K5 (EAGLE 5/1/6, the InferenceX GLM-5.2 value) and 2.99 at K3 (EAGLE 3/1/4, the ATOM-derived recipe value, Infera PR #209). The knob FORCES how many draft tokens each verify step accepts. It does not choose WHICH tokens are right, so the deployment emits wrong (garbled) text by construction, the acceptance gauge reports the forced value, and no throughput number made this way says anything about output correctness.

Applies to: any model served with speculative decoding where benchmark runs fix the acceptance length so that throughput is comparable across runs and engines (AgentX / InferenceX style). Not relevant for models or legs that run without a draft.

Transferability: [arch:MTP] (any draft-verify speculative scheme with a forced-acceptance knob); the env names and code paths are SGLang-specific; the lessons are model-agnostic.

Takeaway for a new model: use forced acceptance for throughput work, because it removes acceptance noise from the comparison, but treat it as a timing-only mode with three hard rules. (2) Run correctness with simulation OFF on the same engine config, before the perf phase and again on the final stack (and on any lever that touches numerics or communication); enforce "sim OFF" inside the eval script. (3) Do not reason that a forced value below the real mean is "conservative" - forcing picks a count, not correct tokens - and do not present the forced gauge, or any OSL/token-count figure from a simulated run, as model behaviour. Also record the real acceptance on your workload, because the throughput you report rests on the forced value.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/items/env/environment.md)

## Results

- **same-node C40 smoke** — 3.59 (reference: forced 3.61).
- **same-node C40 triton idxshare per-rank gauge** — 3.5625 (reference: forced 3.61).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/README.md)
