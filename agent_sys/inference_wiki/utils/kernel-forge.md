# Select, optimize and integrate a kernel

Implementation reference for the [KernelForge Task](../tasks/kf_kernel_optimization/README.md) and [operator workset Task](../tasks/operator_workset_extraction/README.md).

Begin with an operator on the binding stage's critical span. Recheck the GEMM configuration and backend dispatch first. A small isolated gain has limited value when the operator seldom runs on the chosen topology, overlaps a slower operation, or serves shapes outside the winning range. [Infera workset and optimization formats](../../examples/llm_e2e_performance_optimization/e2e-flow/assets/schemas/README.md)

Use the [Forge reproduction checklist](forge-readiness.md) to select the
tool and see which artifacts are runnable. Follow the
[DeepSeek-V4.1 Flash walkthrough](../handoffs/by-model/deepseek-v4-1-flash/README.md)
for the measured path from C320 serving to worksets, Forge and AKLR.

## Extract two worksets

1. Join the [profile](profiling.md) with a live distribution of rank-local batch, context length, graph padding, expert routes and forward mode at the same operating point. Map each modal and tail bucket to the real dispatch site. For speculative decode, derive rows separately for draft, target verify and extend. Split the workset by dispatch boundary when shape, dtype, packing or topology changes the kernel.
2. Write a tuning workset and reserve a disjoint validation workset, with different seeds and held-out representative or boundary cases. Keep the production incumbent, an independent correctness reference and the measured deployment baseline identifiable. Include strides, alignment, layouts, quantization scales, partial blocks, representative routing, input ranges, output types, tolerances and timing protocol. Confirm that each reference agrees with the production implementation in its declared domain. Unmatched production behavior needs investigation before optimizing.
3. Preserve case weights and both per-case and weighted timings. Use the charted live distribution only for the deployment window it describes. Include launch count, warmup, graph/eager mode, synchronization and units. Recheck baseline stability and reference tolerances at the assigned GPU, driver and image before launching the campaign.

## Run the maintained campaign

Give a teammate the exact input contract, assigned GPU and budget. Use the [agent-sys-kernel-forge skill](../../tools/skill/agent-sys-kernel-forge/SKILL.md) with the Infera workset or native AKLR schema. At the selected AKLR revision, resolve the installed knowledge skill's path and read the entries for the selected hardware and implementation language. Record the selected AKLR and Hyperloom revisions, the entries used and the optimization they inform. Inspect the generated launcher's dry run and delivered knowledge paths before campaign launch. Keep the input and measurement harness fixed. [Infera workset adapter](../../tools/skill/agent-sys-kernel-forge/references/workset.md) · [AKLR adapter](../../tools/skill/agent-sys-kernel-forge/references/aklr.md) · [AKLR kernel optimization book at a verified revision](https://github.com/AMD-AGI/AKLR/blob/b5ee350e8fa2c0adb4321eea5dc7987d1a95e97f/harness/skills/kernel-optimization-book/SKILL.md)

## Decide adoption independently

1. Re-evaluate numerical correctness on both worksets, against the reference and the incumbent. Check declared absolute and relative tolerances per shape and dtype, and inspect outliers and nondeterminism. Re-measure the incumbent and candidate in the same runtime and timing protocol with repeats and an explicit decision threshold. Record rejected cases in private working evidence and keep the campaign's search score distinct from independent measurements.
2. Integrate the candidate in an isolated owned container or overlay, preserve the stock arm and record exact patch bytes, dispatch range and rollback. Confirm the active source and backend in the running workers, including which shapes fall back. Test operator correctness, real model outputs, graph replay, shared resources and an end-to-end A/B with the same workload and goodput constraints.
3. Record version, parent, workspace, public provenance and results in the [Infera kernel registry](../../kernel_registry/README.md) when the result will be reused. If contributing to [AKLR](https://github.com/AMD-AGI/AKLR), use its native harness contract and contribution workflow, include tests and provenance, and report that separately from integration and serving effects. The [public one-operator demonstration](../../examples/03_kernelforge_one_kernel/README.md) illustrates the handoff flow using its declared demonstration incumbent.

## Follow the original tool chain

Start with the [operator workset extraction task](../tasks/operator_workset_extraction/README.md)
and its [GLM-5.2 measured workset](../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/README.md).
The archive exposes the gaps between assumed and live batch distributions
and the incorrect reference precision discovered during later validation.
Preserve that chain of evidence when adapting it.

Use the [source Forge task](../tasks/kf_kernel_optimization/README.md)
to retain the original campaign contract and independent validation. The
[DeepSeek-V4.1 worksets](../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md)
and [campaign evidence](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)
show how candidate timing, live dispatch and end-to-end leave-one-out results
affect adoption. Check the [timing and baseline traps](../workflows/reference/reviewed-evidence.md)
before trusting a search score. For AKLR submission, re-run the accepted native
Point contract on the frozen case and backend, retain the source digest and
publish the independently reviewed performance and numerical verdicts.
