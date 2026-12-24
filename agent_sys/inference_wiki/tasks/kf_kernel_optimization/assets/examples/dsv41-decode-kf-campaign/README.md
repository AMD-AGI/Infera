# DeepSeek-V4.1 decode validated KernelForge operator improvements

## Purpose

Independent positive workset benchmark results with exact sealed reference gates; retain observed operator improvement at measured graph buckets and numerical-reference scope.

## Result

Round 3 source measured mHC 2.0432x/2.0309x and indexer 1.3409x/1.4068x for S/M bins. Retained round-2 records satisfy correctness and above-noise gates.

[Selected measured result](items/result/summary.json).

The qualified in-process bundles preserve matched B32 reference/candidate steps of 33.284→32.221 ms (round 1), 33.315→31.797 ms (round 2 three-op), and 33.373→31.475 ms (round 2 six-op). In B32 leave-one-out measurements retaining the round-2 GEMM and MoE contributed 0.561 and 0.189 ms respectively; the source's four-run incumbent variation was 0.122 ms. These are tested bundle contributions, within their exact graph bucket and sealed reference gates. Independent serving qualification and the actual image are separate. The later round-3 MX_QK sparse-MLA head passed small-pool checks but failed on production-sized (>2 GiB) KV pools and could alter MoE routing. The later whole-step and omission timings lack a corrected paired comparison; the independent round-3 mHC and indexer worksets remain qualified.

## How to run

Use `bash items/command print` to inspect the historical procedure. This includes the local source wrappers for the round-2 Tool 3 overlay. Run `t3_r5 stage`, `build-topk`, `smoke-topk`, `stage-overlay`, `smoke-overlay`, and `measure` as separate invocations. Review the completion logs, numerical smoke results and current candidate scope at each phase before starting the next.

The historical AgentX reintegration procedure requires the actual external PD launch chain and launchers in the documented NFS layout. The original overlay5q source is external; assemble the current independently correctness-qualified kernels first. Supply fresh control/candidate tags and the qualification evidence, run `e2e <job> control` and `e2e <job> candidate` separately, and confirm completion and device release before the next run. Only `e2e <job> verify` with both completed runs checks engagement and summarizes the timing evidence. Independently verify native output correctness before accepting a serving improvement.

## Environment

See the [recorded environment](items/env/environment.md) for pinned software, image and hardware conditions.

Set `SOURCE_PACKUP_DIR` to the extracted packup root at Infera `626535bab`.
Use `WORK` and `NODE_SCRATCH` for owned local scratch and `NFS_ROOT` for shared staging.
`OWNER_TAG` identifies the scratch paths and containers. `IMAGE` pins the serving
image and `MODEL_DIR` supplies local weights. Read `items/command` for the
phase-specific inputs and the required image digest.

| Operator | Round 1 head | Round 2 head |
| --- | --- | --- |
| mHC boundary | bd6b9b8 | 9c51a1a |
| Sparse MLA | 711a545 | 7c59eef |
| Indexer | 894edf9 | 607d64c |
| MXFP8 GEMM | 264bf67 | 950c607 |
| Routed MoE | 9b32018 | 97b6aa9 |

The historical `forge_results.tgz` archives are external. Verify the sealed bases before applying patches.

| Round | Bytes | SHA-256 |
| --- | ---: | --- |
| 1 | 36958124 | `57d786bd0865eedc0fda263386aead60169c4374985e401b6d4208282aed1c57` |
| 2 | 27380019 | `f47a198036891f43a543f497153c1acdc4ea1491470f2325832ff5c3a1056926` |

## Watch out

- `r2_apply` prints instructions. The unsealed workset can reproduce editable sources only. Exact commits require the sealed bases in the external archives.
- `t3_r5` requires staged `round2/ab_overlay5_stage`, `round2/ab_overlay5_topk`, Forge stage engines, the Tool 3 kit archive and AITER references.
- `e2e` depends on the client environment, dataset, allocator build, separate overlay and external PD launch chain. Check these inputs before reserving a node.

Qualify each exact kernel, shape, engagement gate and target image. The measurements support operator scope; serving effectiveness has a separate qualification.
