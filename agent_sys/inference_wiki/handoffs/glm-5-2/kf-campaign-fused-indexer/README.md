# GLM-5.2 fused indexer validated operator benchmark

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:dsa-indexer`

**Primary evidence** [Published evidence projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-fused-indexer/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

A complete KernelForge (KF) campaign result for the operator that serves every small decode indexer call of GLM-5.2-MXFP4 on MI355X (gfx950): SGLang's `Gfx950FusedIndexer.run`, four JIT-built HIP kernels (dual bf16 GEMV -> k-norm/rope/Hadamard/fp8-quant + index-K cache write -> paged fp8 MQA logits + 12-bit histogram -> top-2048 + page-table transform). `Indexer.forward_cuda` sends every DECODE / TARGET_VERIFY call with 1 <= rows <= 48 here and returns before the standard indexer (`_get_topk_paged`) (code read). It is the counter-example of the KF series: the kernel work succeeded (exact, 1.36x in the serving image, KF best 1.40x), and the deployment did not get faster.

Transferability: [agnostic] for the method lessons (time-share ceiling before a campaign, engagement proof per served shape, module-path trap, integrated != best); [arch:DSA] [arch:MTP] for the kernel content (the MTP verify rows of one request share their page table, so a K page can be loaded once per request).

Takeaway for a new model: before launching a KF campaign, multiply the plausible per-call saving by calls per decode iteration and compare it with the e2e noise band (here ~0.57 ms of ~40 ms = ~1.4 % vs a ~3 % spread). Build the task cases from the deployment's actual rows-per-request (draft-token count) and per-rank batch histogram, and re-check them when the target stack changes its MTP depth: this kernel was specialised for 6 rows per request and was finally tried on a stack with 4. Every number in this handoff is GLM-5.2-MXFP4 on MI355X with these stacks and simulated acceptance; none of them (speedups, 21 calls, ~40 ms, ~3 % spread) carries to another model - recompute each one there.

Integrated iter4 serving-image operator benchmark, all eight cases exact.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-fused-indexer/items/env/environment.md)

## Results

- **KF iter4 vs pristine, serving image, P-weighted** — 0.076192 (reference: 0.103551).

- [Selected measured evidence and source scope](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-fused-indexer/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-fused-indexer/items/command)

## Limitations

Integrated iter4 serving-image operator benchmark, all eight cases exact.

## Evidence

- [Source projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-fused-indexer/README.md)
