# From a live profile to a serving-validated kernel

[Primary Forge skill and external AKLR KB](../../forge-migration.md)

## Select the instrument

| Goal | Method |
|---|---|
| Full-stack attribution and real scheduling | Live-server trace with aligned scheduler/request logs |
| Real service and synthetic inputs | Fake-input or fake-transfer bench, first verified against live dispatch |
| Isolate a complete phase or step | In-process step bench with actual weights, graph state and matched live load |
| Isolate operator internals | Per-op microbench with real or faithful shape/stride/layout distributions |
| Graph replay identity and causal timing | Calibrated capture/window profiler and per-rank metadata; an eager twin when necessary |

Warm up with the intended cache and graph state before sampling. Record forward modes, capture regime, active batch, in-flight work, context length distribution, page tables, device rank, and time outside covered phases. Prefer multiple representative windows. A short steady-state profile cannot explain a rare long stall by itself.

## Create an operator workset

1. Select a costly site on the actual path. Track repeated invocations in prefill, VERIFY and draft separately.
2. Convert per-site spend, occupancy, skew and bandwidth/compute measurements into a realistic ceiling. Report assumptions and expected e2e impact.
3. Capture distribution and representative cases including ragged context, continuation boundaries, large tails, empty or idle ranks and production strides; version shapes.
4. Pin the reference operator, precision and tolerance. Establish correctness and timing for a production baseline in the same environment. Compare actual regions timed by each implementation.
5. Choose a candidate via the current Forge skill, retain campaign evidence, and reproduce candidate output and performance on the selected distribution.

## Serving integration and decision

Apply the narrowest effective integration. Preserve a clean fallback and ensure dispatch on intended shapes and ranks. Leave untouched paths on the original kernel. Verify live correctness, JIT and graph capture. Run matched full-load A/B, checking cache work, collective wait, latency and scored request mix. A faster stage can increase work served by another stage. Replicate useful candidates and re-sweep if the binding stage changes.

Use the [knowledge map](knowledge-map.md) to find the profiler, workset, operator campaign and GEMM task packages. Historical campaign records identify their own tools and revisions.

Detailed GLM-5.2 version with commands, values and incidents: [kernel-profiling-and-optimization.md](../handoffs/glm52-case-study/items/references/kernel-profiling-and-optimization.md).
