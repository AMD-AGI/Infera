# Profiling, GEMM retuning and kernels

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `bottleneck:kernel` `method:profiling` `method:gemm` `method:kernel-forge`

Start by confirming that the role's critical step is compute-limited at the
current operating point. Read the [original tool/task catalog](../../../../tasks/TOOLS.md)
for the usable benchmark, profiler, workset, tuner and campaign for that
decision. Preserve the live distribution and active engine path as part of
the evidence.

## Match the measurement tool to the hypothesis

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `bottleneck:kernel` `method:fake-input` `method:in-process` `method:profiling`

| Hypothesis | Cheapest useful boundary | Premise to check |
| --- | --- | --- |
| Admission, scheduling or batching slows decode | Actual server with fake input or fake KV and the effective decode engine enabled | Record which P/D queues and connector events the harness omits. Fake-mode missing fields require deliberate fixes. |
| One full forward iteration takes too long | In-process model worker spans draft, verify and extend with fixed KV, ISL, running count and accept protocol | Calibrate against live or fake server at several loads. Check graph versus eager dispatch. |
| One operator limits that forward step | Per-op or workset replay with live-shaped inputs and frozen correctness reference | Input distributions, dtype/strides, dispatch, and timing boundary match the serving operator. |
| Need absolute serving gain | Live profiler-off PD A/B at the agreed workload and qualified frontier | Same request cohorts, effective engagement, acceptable E2E quality and repeat margin. |

The GLM comparison found fake and in-process TPOT within ~1% at C16–C24
and +22–24% apart at C4/C8. A shaped in-process control can therefore be a
fast discriminator whose calibration depends on batch. Preserve graph-on
time and use eager or hooks for shapes, joined by phase and case. Count
graph children before attributing empty spans. In one GLM verify study
the eager verify representation was 1.56× slower and a draft graph was
invisible. The proposed DeepSeek-V4.1 calibrated pack can reproduce
its family tables on CPU with the original event rollups, with raw traces
and actual measurement environment subject to their recorded limits.
[Decode tool comparison](../../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/README.md) ·
[Shape-join example](../../../../tasks/kernel_profiling/assets/examples/profile-decode-side-prefill-shapes/README.md) ·
[Calibrated profile results](../../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)

## Retune GEMMs and verify table selection

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `bottleneck:kernel` `method:gemm` `method:quantization`

Harvest actual fallback shapes, classify channels, layout and dtype, and
weight the shapes by workload. Separate linear from fused MoE and verify
the active lookup path. Tune exact M for stable decode graph/verify
regimes. Prefill can have thousands of exact-M variants. Check the
backend's padded-M lookup with a spot sample before tuning buckets.
Measure and preserve the effective merged table. Duplicate keys and
the wrong mount path can leave an unchanged benchmark or fail startup.

The GLM decode CSV with 75 active shapes gained +0.9% in a single serving
run within the roughly 1% reference spread. The 49-shape follow-up after
FP8 draft was neutral. The prefill plan compressed 3,523 exact-M fallbacks
to a smaller bucket set and remained an unrun proposal.
The DeepSeek-V4.1 two-pass case retained mounted configs and rejected
arms after reported improvements did not survive controlled scoring.
Repeat the serving comparison and capture why a table is kept. Re-harvest
when precision, batch or dispatch changes.
[GLM decode config evidence](../../../../tasks/gemm_retune/assets/examples/gemm-retune-decode/README.md) ·
[Prefill bucket plan](../../../../tasks/gemm_retune/assets/examples/gemm-retune-prefill-bucketed/README.md) ·
[DeepSeek-V4.1 GEMM handoff](../../../../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/README.md)

## Retain a kernel only when it moves serving

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:d` `stage:p` `bottleneck:kernel` `bottleneck:correctness` `method:kernel-forge` `method:workset`

Use the measured time share as a plausibility bound. If the operator share
is (s) and its attainable speedup is (r), the maximum step-time fraction
saved is (s(1-1/r)) when no part overlaps a slower event. Apply an
additional discount for the operation's actual dispatch coverage.
Compare that cap with the noise band before running a campaign.

Derive a search and a separate validation workset from the real
rank-local shape histogram and source entrypoint, including long contexts,
edge cases, dtype, alignment, sparsity/routing and the exact semantic
output contract. Independently verify that each correctness reference
agrees with the production incumbent. Record the tightest evidence-backed
tolerance, graph versus eager timing, profiler coverage, and in-model
baseline timing. Use [timed-region and anchor checks](../../../../workflows/reference/reviewed-evidence.md)
before Forge. An apparent output-packing win or a slow startup baseline
can overstate the candidate's effect.

| Historical result | Decision |
| --- | --- |
| GLM fused indexer 1.33–1.40× op, initial module-path no-op, then -1.5% E2E. Share about 1.4% of the step. | Capture effective import/range and cap expected gain. Keep the neutral or negative record for future dispatch regimes. [Fused indexer](../../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-fused-indexer/README.md) |
| GLM DCP indexer 2.39× on synthetic inputs, slower and inexact in-model. Real capture exposed a selector-domain cap. | Add independent live-shaped cases and reject on correctness regardless of synthetic score. [DCP indexer failure](../../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-indexer/README.md) |
| GLM three-kernel integration recorded A1/A2 results with different error counts. | Preserve all comparison arms and the simulated-acceptance scope. Run the original offline checker before treating the package as evidence. [Released archive](../../../../handoffs/glm-5-2/glm52-dpa-kernel-e2e/README.md) |
| DeepSeek-V4.1 campaign retained dispatch hits and leave-one-out evidence. | Separate launch, independently recomputed workset scores, active variants and final E2E outcomes. [Proposed release archive](../../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md) |

Integrate a candidate behind controlled dispatch or the supported
overlay, add one variable, record the kernel identity observed inside
the running engine, and keep a stock arm. Validate actual output and
coverage, then run a profiler-off matched A/B and re-sweep. Use the
[original Forge task](../../../../tasks/kf_kernel_optimization/README.md)
and the [current skill and AKLR workflow](../../../../utils/kernel-forge.md) for
campaign execution and contributing back under the target project's
workset contract.
