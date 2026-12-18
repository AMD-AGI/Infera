# Optimization paths by observed bottleneck

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:all` `method:bottleneck-localization`

Read a card from its observed signal through the test and decision criteria.
Open its source handoff and check whether the same mechanism is present
on your stack. Rank evidence by applicability, comparison conditions,
validator coverage and measured operating range.

| Measured signal or task | Expert path and distinguishing test |
| --- | --- |
| Score falls at higher concurrency even though reported TPOT improves | [Find the true throughput cliff](workload-and-sweeps.md#bracket-the-throughput-cliff). Include failed long requests, turns/s and cache-aware input accounting. |
| One PD leg is saturated, or the reference fails to start | [Deployment and parallelism](deployment-layout.md). Restore effective launch, then compare PP, DPA/DCP, EP/TP and P:D at matched budget. |
| Prefill hit ratio falls, D prealloc waits, or one rank is overloaded | [KV capacity, reuse and routing](cache-and-routing.md). Check distinct pools, admission and per-rank demand before adjusting capacity. |
| D transfer wait increases, wire is quiet, or GPU dispatch has gaps | [Transfer, communication and CPU limits](system-bottlenecks.md). Join queue boundaries and per-rank timelines before making transport or CPU changes. |
| Decode critical path spends time in GEMMs or attention kernels | [Profiling, GEMM retune and Forge](decode-and-kernels.md). Measure graph-on, associate real shapes and verify integration. |
| Improvement relies on forced acceptance, overlap, or custom all-reduce | [Speculation and correctness](correctness.md). Compare real acceptance, multi-chunk output and gated regression cases. |
| A different engine/layout reports a gain | [Aggregated comparison case](../../../../handoffs/by-model/muse-spark-open/README.md). Test for the same mechanism under the target layout. |

The [decision graph](../../../README.md) adds competing hypotheses, a
first discriminating experiment, keep/reopen gates and source evidence.
The [GLM-5.2 case-study handoff](../../../../handoffs/glm-5-2/glm52-case-study/README.md) and its
[original lever table](../../../../handoffs/_pd-archive/assets/handbook/handoffs/glm52-case-study/items/references/levers-catalog.md)
preserves detailed observations by area, including rejected and unmeasured
arms. Record findings according to the [evidence contract](../../../../workflows/reference/evidence.md).

## Search the recorded optimization attempts

The [full path catalog](attempts.md) enumerates 172 GLM-5.2 lever and variant
rows in 17 topics. Select a role, bottleneck, flag or verdict. A result may
be kept, rejected, neutral, fixed, void, open, informational or mixed.
Each route lets the reader inspect the original measured result and context,
including what to test before applying it to another stack.
Use `utils/paths.py list --tag scope:aggregated` from the guide directory to
find the GLM-5.2 aggregated variants included in that catalog. The generated
path IDs identify row positions in a source snapshot. For a lookup that
survives row insertions, search by the cited graph node or handoff ID.
Engine tags describe the recorded stack or an explicitly external result.
An ATOM-only result uses `engine:atom`, while an ATOM-inspired experiment
run on this SGLang stack uses `engine:sglang`. Compound architectural
requirements are individual tags. For example, query
`--tag arch:dsa --tag arch:mtp`.

The [cross-layout attempt catalog](other-attempts.md) covers 86 reviewed
comparisons from the Muse, DeepSeek-V4.1 and router packages. It preserves
their own controls and separates changed arms from repeated summaries.
`find.py` retrieves its tagged sections and `route.py` resolves the related
evidence and decisions. `paths.py` queries the structured GLM-5.2 catalog.

The [decision graph](../../../README.md) also routes source-backed
Muse SWA reuse, host-tier stalls, vLLM exact and approximate comparisons,
DeepSeek-V4.1 GEMM/workset/profile variants and GLM GEM-KV registration.

| Card field | Meaning |
| --- | --- |
| Indication | Observed signal and boundary. |
| Differential | Possible causes and the evidence that separates them. |
| Intervention | Mechanism, applicable scope, and smallest useful experiment. |
| Historical evidence | Result with source, operating point, controls, caveats and correctness status. |
| Coupling and stop | Interaction, regression test, when to keep, and when to reroute. |
| Reproduction | Saved result or task package, what it can verify, and external setup required. |

## Source terminology and unmeasured combinations

The source uses **FOOWW** for the observed SWA reuse work. A literal
`swwoo` label could not be verified in the counted source snapshot.
The on-disk [Muse evidence](../../../../handoffs/by-model/muse-spark-open/README.md) identifies
the measured mechanism and correct source name. Prefill write-back and
decode reuse or synchronization have separate compatibility and failure
modes in the [cache path](cache-and-routing.md). The guide treats their
combination as a hypothesis with separate arms and a milestone validation
requirement, following the available source evidence.
