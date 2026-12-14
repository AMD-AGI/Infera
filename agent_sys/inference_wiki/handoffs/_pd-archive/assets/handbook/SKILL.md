---
name: pd-agentx-tuning
description: Tune closed-loop LLM serving throughput and interactivity, including aggregated or mixed prefill/decode serving and PD-disaggregated serving under AgentX or similar long multi-turn replay. Covers reference reproduction, topology, concurrency, cache and KV transfer, speculative decoding, kernel profiling, serving A/B, and correctness. 中文触发词：AgentX、智能体负载、聚合部署、PD 分离、吞吐、并发扫描、前缀复用、KV、算子 profiling。
---

# AgentX serving optimization handbook

Use the same experimental loop for aggregated and PD-disaggregated serving. Select the branch for the effective execution layout, then re-evaluate the binding stage whenever capacity, scheduling, runtime or kernels change. [Evidence and case index](references/knowledge-map.md)

Use the [staged serving validation policy](../serving-validation/README.md)
for today's optimization loop. Routine changes get one curl completion
and one known-answer needle. Strict native-acceptance and workload quality
checks apply at designated milestones and at final handoff. The historical
setup, runtime and correctness schedules are preserved with their results.

## Choose the starting procedure

| Situation | First action |
|---|---|
| New model, image or engine | Pin the reference environment and measure the exact recipe before importing levers. [Intake](references/model-intake.md) |
| Aggregated or mix serving | Trace the single scheduler, shared accelerator pool, prefill/decode overlap, and device/host prefix reuse. [Diagnosis](references/bottleneck-diagnosis.md) |
| PD disaggregation | Diagnose admission, prefill, KV movement and decode per leg and per rank. Use the task package here for the fixed 1P1D PD procedure. [Tuning flow](references/tuning-flow.md) |
| Historic packup or completed experiment | Use `agentx_experiment_review` to publish a compact, checked artifact from selected source rows. [Evidence contract](references/evidence-contract.md) |
| Measured GPU compute bottleneck | Capture real shapes, bound end-to-end impact, then use `agent-sys-kernel-forge` for the campaign and validate serving integration. [Kernel method](references/kernel-profiling-and-optimization.md) · [Forge routing](../forge-migration.md) |

## Work the loop

1. **Intake and qualify.** Record the effective versions, architecture, topology and resource limits. Fix the performance objective, latency/quality constraints and acceptance mode.
2. **Reproduce and bracket.** Run the strongest comparable recipe unchanged. Get a noise band from repeats, and sweep around the best concurrency under one scoring contract.
3. **Localize.** Use stage boundaries, request joins and GPU timelines to distinguish additional work from slower execution. Account for recorded trace delays and chunk/capture modes.
4. **Propose and discriminate.** State the mechanism and at least one competing explanation. Pick the lowest-cost comparison that distinguishes them. Confirm the change engaged and plan a same-node repeated control before keeping a small effect.
5. **Re-sweep and re-qualify.** The bottleneck and throughput/latency frontier can move even for a small change in cache residency or stage time. Replicate the chosen stack and verify correctness under the contract you will publish.
6. **Close the work.** Write a searchable handoff with the reason, evidence, outcome, caveats and next decision. Record important rejected or void experiments, and link the result that invalidated or enabled another branch.

## Measurement rules that prevent repeated work

- Score, requests/s, completed-request ISL and output tokens per request must describe the same scored population. Report throughput per GPU with all occupied GPUs in the denominator, plus TTFT and the chosen interactivity measure.
- Pin the scoring window, warmup policy, history/seed, acceptance and node. Compare live configuration, including hidden environment defaults. Separate an operating-point change, cross-image port or runtime recovery from an isolated lever.
- A cache hit gauge is a residency hint. Measure admitted matches and actual recompute in the scored window. Repeated scheduler lookups can multiply a count without changing the work performed.
- A faster operator can change the amount of work in another stage. Remeasure prefill, decode, cache and queue effects together. Check whether a short GPU window excludes long host or collective stalls.
- Simulated acceptance and approximate paths get their own correctness scope. Preserve the performance evidence and the exactness/quality evidence as independent results.

[Detailed measurement protocol](references/measurement.md) · [Correctness gates](references/correctness.md) · [Operating pitfalls](references/pitfalls-ops.md)

## Find and reuse earlier evidence

Use the [knowledge map](references/knowledge-map.md) to find a mechanism by phase, architecture and layout. In a task, the bundled handbook is at `$AGENT_SYS_TASK_PACKAGE/assets/handbook`. A local `handoff:<id>` resolves to `handoffs/<id>/`. For inline sub-items, use the parent README from the index. The index also links standalone experiment, kernel and profiler packages. The public guide has a [handoff catalog](../../../../README.md). Each catalog entry states where its evidence and commands can be found. Search by engine, image and layout before spending GPU time.

Read the handoff's status and scope, then `Propose reason`, `Feed back` and `Watch out`. Treat the exact values as qualified evidence. For a new stack, keep the decision procedure and retest the lever. [Evidence contract](references/evidence-contract.md)

## Working references

| Question | Reference |
|---|---|
| What do I measure and when do I stop? | [Ordered tuning flow](references/tuning-flow.md) |
| Which capability or layout could affect the result? | [Model intake](references/model-intake.md) |
| Which stage or mechanism binds? | [Bottleneck diagnosis](references/bottleneck-diagnosis.md) |
| Which levers are plausible now? | [Lever catalog](references/levers-catalog.md) |
| How do I capture and price actual GPU work? | [Profiling and kernel optimization](references/kernel-profiling-and-optimization.md) · [GEMM retune](references/gemm-retune.md) |
| Which parsers, probes and wrappers fit? | [Tools](references/tools.md) |
