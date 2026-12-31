# GLM-5.2 fused indexer validated operator benchmark

## Purpose

Integrated iter4 serving-image operator benchmark, all eight cases exact.

A complete KernelForge (KF) campaign result for the operator that serves every small decode indexer call of GLM-5.2-MXFP4 on MI355X (gfx950): SGLang's `Gfx950FusedIndexer.run`, four JIT-built HIP kernels (dual bf16 GEMV -> k-norm/rope/Hadamard/fp8-quant + index-K cache write -> paged fp8 MQA logits + 12-bit histogram -> top-2048 + page-table transform). `Indexer.forward_cuda` sends every DECODE / TARGET_VERIFY call with 1 <= rows <= 48 here and returns before the standard indexer (`_get_topk_paged`) (code read). It is the counter-example of the KF series: the kernel work succeeded (exact, 1.36x in the serving image, KF best 1.40x), and the deployment did not get faster.

Transferability: [agnostic] for the method lessons (time-share ceiling before a campaign, engagement proof per served shape, module-path trap, integrated != best); [arch:DSA] [arch:MTP] for the kernel content (the MTP verify rows of one request share their page table, so a K page can be loaded once per request).

Takeaway for a new model: before launching a KF campaign, multiply the plausible per-call saving by calls per decode iteration and compare it with the e2e noise band (here ~0.57 ms of ~40 ms = ~1.4 % vs a ~3 % spread). Build the task cases from the deployment's actual rows-per-request (draft-token count) and per-rank batch histogram, and re-check them when the target stack changes its MTP depth: this kernel was specialised for 6 rows per request and was finally tried on a stack with 4. Every number in this handoff is GLM-5.2-MXFP4 on MI355X with these stacks and simulated acceptance; none of them (speedups, 21 calls, ~40 ms, ~3 % spread) carries to another model - recompute each one there.

## Environment

Original recorded handoff: `kf-campaign-fused-indexer`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| KF iter4 vs pristine, serving image, P-weighted | 0.076192 | 0.103551 |

## How to run

Use the [recorded command](items/command) with the retained environment and input artifacts. Confirm the current engine and kernel revisions, then rerun the measurement and applicable numerical gate within the recorded operating scope.

`items/code/task/build_fused_indexer_pristine.py` rebuilds the pristine kernel byte for byte from public SGLang v0.5.22 (command step 1). `items/code/fused_indexer.kf-iter4-1748c11c.forge.patch` turns it into the integrated iteration 4 of the kernel A/B and every e2e round, also byte for byte. Iterations 8 and 10 are not shipped ([identities](items/code/POINTER.md)).

## Watch out

1. Check forward mode at the call site. The overlay itself does not enforce DECODE or TARGET_VERIFY.
2. Confirm six rows per request before using the sibling-group path. Its divisibility and 36–48 row checks cannot prove this.
3. The live CHECK compared slot sets on the first eligible eager call only. Verify K-cache bytes and each target row count independently before graph replay.
