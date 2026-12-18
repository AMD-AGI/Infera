# Recorded environment

Evidence window in UTC: 2026-10-29 through 2026-11-11.

- Model: Muse Spark Open 816B-A42B MXFP4.
- Shape: SGLang, one aggregated TP8/EP8 instance on 8 MI355X GPUs.
- Image: `lmsysorg/sglang-rocm:muse-spark-open-1020@sha256:7343002d0dc2c1e525c0563f0c5c0377b471f966b3d604343b93a6366c2f7935`.
- Trace: `semianalysisai/cc-traces-weka-062126`.
- 1020 packup, main checkpoint c7bc74fd and DFlash draft 46c90f41. Check the original run contract before comparing to 1106.
- Source kit: `historical-archive/source-path` in the supplied experiment worktree.
