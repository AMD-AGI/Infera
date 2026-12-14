# Closed-loop serving tuning flow

Use these steps for aggregated and PD serving. The deployment task package supplies a fixed PD execution procedure where applicable. Gate experiments on the assigned traffic, host and GPU resources.

| Step | Work | Exit evidence |
|---|---|---|
| 0. Model intake | Inventory architecture, KV groups, dtype, draft, effective engine and resource placement | Pinned intake card and fit check |
| 1. Objective and correctness gate | Define throughput, latency, concurrency, power or quality envelope. Freeze assertions and acceptance mode | Working reply, correct-path probe, scope of permission to simulate or approximate |
| 2. Measurement protocol | Freeze traces, seed, warmup, scoring window and client. Pin per-run effective config and noise check | Named contract and repeats by node |
| 3. Reproduce strongest reference | Bring up the published or best known full recipe first. Align metric units and GPU denominator | Reproduced point or conclusive difference with a matched request diagnosis |
| 4. Concurrency sweep | Bracket the knee with affordable screens, then repeat contenders under the final contract | Lower and higher points, latency and same-stack repeats |
| 5. Locate the binding stage | Replay and queue analysis, cache work counts, workload joins and a bounded profile | Stage verdict and falsifiable alternative |
| 6. Attack the stage | Test one causal variable with confirmed engagement and an explicit decision criterion | Kept, neutral, rejected, void or open with traceable controls |
| 7. Re-sweep | Restart steps 4 and 5 after meaningful cache, topology or runtime changes | New frontier and binding-stage evidence |
| 8. Re-qualify | Replicate the best stack and verify end-to-end quality on the required path | Replicates, latency and measured correctness |
| 9. Close out | Publish the experiment handoff, graph links and ranked open hypotheses | Reproducible evidence and next action |

## Analysis gate before each experiment

Write the current binding-stage hypothesis, measurable consequences, credible alternatives and decision for each outcome. Combine effective code-path reads, prior-work search, and traces/logs collected on the control. Compare a warm cache for the same process only when the desired protocol uses that state. Verify releases and flags against the running revision.

Keep one reference and a few decision-grade repeats. Screens can falsify large hypotheses early. Treat paired measurements from different GPU halves, images or leases according to their confounders. If a test fails, repeat the control before blaming the candidate. Capture the earliest distinguishing counters, especially stage durations, retired requests, device/host hits and actual uncached tokens.

## When progress stalls

Re-diagnose after any structural win and after repeated neutral small changes. Compare expected effect to within-node repeat spread and to whole-stage headroom. Rank by affected work fraction, plausible reduction and verification cost. Reserve capacity for structural exploration and for repeating surprising controls.

- Aggregated serving can change memory split, cache lifecycle, stage cadence, chunking, overlap, TP/EP/PP, or replica count. Verify resource budget, effective cache and per-replica load.
- PD can change accelerator split between legs, node placement, router and affinity, parallelism and KV transfer path. Estimate the capacity of each leg, then verify the cross-leg queues and total GPU denominator.
- Distinguish pipeline or host stalls from a lower-credit request mix with per-request and long-window evidence. Reproduce the result that would choose between them before changing the architecture.
- When crossing to another engine, start by matching the workload and checkpoint. Reimplement a mechanism only after establishing its equivalent behavior. Ported policy names alone provide little evidence.

[Measurement](measurement.md) · [Bottleneck diagnosis](bottleneck-diagnosis.md) · [Evidence contract](evidence-contract.md)

Detailed GLM-5.2 version with commands, values and incidents: [tuning-flow.md](../handoffs/glm52-case-study/items/references/tuning-flow.md).
