# Diagnose the binding stage

Start with the request lifecycle and the stage where time accumulates. Check the next stage and the effective config before attributing a symptom. Repeat after any change that alters the work mix.

| Symptom | Candidate mechanism | Discriminator |
|---|---|---|
| Nominal concurrency high, server mostly empty | Replay delay, dependency, frontend or admission | Join lane sends and request completion, compare actual in-flight to frontend and GPU queue |
| Warm run gets more uncached work above the knee | Cache pressure, boundary invalidation, load/eviction or request mix | Count admission-time matched lengths, device/host residency and recompute by request and group |
| High cache hit yet low score | Smaller scored ISL or expensive host management | Match turns and compare latency, computed tokens and exposed GPU idle |
| Large slow prefill chunks | EXTEND compute, host submission, collective timing or early-turn starvation | Profile live shape, scan step gaps across the hour and correlate with queue age |
| High decode step time | Context/batch skew, memory or peer latency | Bin duration by batch shape and context, separate draft, VERIFY, data transfer and rank wait |
| PD prefill backlog | Admission, prefill capacity or downstream transfer | Inspect prefill queue, bootstrap/inflight/TX states and decode transferred queue |
| PD decode backlog or transfer stalls | Rank imbalance, allocator, packing, link/transport | Trace per-rank queue, send boundary and bytes before assuming link bandwidth |
| Low GPU occupancy with high CPU work | Overlapped or exposed CPU scheduler cost | Relate host spans to GPU idle, subtract overlaps and identify long gaps |
| Switch shows gain but numerical regression | Incorrect path, approximation, draft or fused numerical effect | Gate exactness or quality separately, use real acceptance and matched outputs |
| Short profile looks normal in a low run | Burst, long stalls or sample window | Align per-minute throughput and computed work, inspect the gap before the next step |

In aggregated deployments, trace the shared scheduler and GPU window across EXTEND, VERIFY and draft. Use a GPU or host-cache counter per group and join its changes to admissions and evictions. In PD, time both legs and the handoff separately, including router/session affinity and cross-rank state. Per-leg throughput is a diagnostic, and full-service throughput uses the total GPU count.

Treat delay, queue buildup and modeled service time as hypotheses until the causal discriminator moves. A longer wait can alter which turns finish during the score window, changing both qps and average ISL.

[Profiling method](kernel-profiling-and-optimization.md) · [Lever catalog](levers-catalog.md)

Detailed GLM-5.2 version with commands, values and incidents: [bottleneck-diagnosis.md](../handoffs/glm52-case-study/items/references/bottleneck-diagnosis.md).
