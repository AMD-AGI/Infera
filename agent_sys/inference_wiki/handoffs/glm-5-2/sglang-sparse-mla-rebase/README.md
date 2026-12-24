# Sparse MLA upstream rebase operator validation

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:sparse-mla` `main_propose:kernel-forge` `method:kernel-forge` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:di` `stage:d`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Sparse MLA upstream rebase operator validation.

## Run and environment

GLM-5.2 sparse MLA operator on MI355X, SGLang #47278 during Nov 10 rebase with main scaled-FP8 KV path and split cap. Pinned updated head f5fc9afe5e. Test image PyTorch 2.11 ROCm 10 and Triton 3.8.

## Results

33 functional tests passed. Merged implementation bitwise equals old head/main where expected. H64 FP8 96 rows: 174.6→49.6 us; 104 rows 175.0→52.0 us. On old serving image 96-row incumbent 120.3→46.6 us with SNR 36.5→37.0. Scaled-FP8 paths pass bitwise against main.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Apply the recorded #47278 rebase diff onto its matching upstream base; run the original sparse MLA test matrix and compare merged, old and main at recorded row/head/KV formats. Check exact equality in the native dispatch paths and FP32 SNR as applicable; measure graph operator timing on the same device.

## Limitations

Operator correctness and timing only. Historical pack goal of 48k cross-node was explicitly not reached. No general server speedup or cross-node qualification. Separate top-k hybrid composition regressed and is not recommended. Before the 16-split cap the rebase was 1.05–2.5x slower than main at 1–14 rows, so use the pinned head; the pre-cap comparison is retained only as evidence of that regression.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/qualified-rebase-summary.txt)
- [Source artifact 2](content/items/result/source/a2_tests.20261110T141059Z.log)
- [Source artifact 3](content/items/result/source/a3_compare.20261110T141059Z.log)
- [Source artifact 4](content/items/result/source/l37_kernel_ab.20261110T140326Z.log)
- [Source artifact 5](content/items/code/pr47278.diff)
- [Source artifact 6](content/items/result/source/split-cap-notes.txt)
- [Source artifact 7, pre-cap comparison](content/items/result/source/a3_compare.20261110T135603Z.log)
