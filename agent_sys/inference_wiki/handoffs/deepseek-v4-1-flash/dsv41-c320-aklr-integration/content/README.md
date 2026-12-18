# DeepSeek-V4.1-Flash C320 AKLR contribution and dispatch

**Tags** `agent_sys_type:handoff` `main_propose:auxiliary` `main_propose:e2e` `main_propose:kernel-forge` `scope:di` `kind:handoff` `stage:d` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `attention:csa2` `attention:swa` `moe:routed` `main-kernel:mhc` `main-kernel:fp8-gemm` `main-kernel:sparse-mla` `main-kernel:routed-moe` `main-kernel:dsa-indexer`

## Purpose

Connect the five operator contributions to their native workload
qualification, actual SGLang operating point and historical PR status.

## Schema

[Contribution and serving evidence](items/text.json) retains each
operator, public PR, recorded head, merge record and kernel/route claims,
plus the same-node 0.5.23 C320 arm summaries from December 5 and 10.
The extracts pin the original summary and metric CSV digests.

## Result

| AKLR contribution | Status on 2026-12-14 | Workloads at or above 1.05× |
| --- | --- | ---: |
| [mHC boundary and norm #510](https://github.com/AMD-AGI/AKLR/pull/510) | Open | 21/21 |
| [MXFP8 linear #511](https://github.com/AMD-AGI/AKLR/pull/511) | Merged | 112/118 |
| [Sparse MLA #512](https://github.com/AMD-AGI/AKLR/pull/512) | Merged | 83/84 |
| [EP4 routed MoE #513](https://github.com/AMD-AGI/AKLR/pull/513) | Merged | 2/21 |
| [Low-ratio indexer #514](https://github.com/AMD-AGI/AKLR/pull/514) | Open | 63/63 |

The December 10 same-node test recorded local AKLR 8.39 ms versus the
corrected Forge overlay 8.54 ms TPOT p50, with one scored observation
per arm and simulated acceptance 3.51. A distinct same-node December 5
test observed 9.00 → 8.71 ms for the combined AKLR PRs off/on.
Individual route off/on measurements remain open.

## Boundary

Native AKLR kernel measurement and the runtime dispatch decision are
separate. Compare deployed AKLR and SGLang revisions, measure each
eligible route with the current AKLR harness, and verify native
workloads and actual `AKLR_TRACE` hits. A reported faster workload can
still fall back on the target image's dtype, page size or weight
preshuffle. See the [workflow](../../../../workflows/dsv41-c320-decode-kernels/README.md).
