# Environment (placeholder form)

## Hardware
- 8 x AMD MI355X per node (288 GB HBM each).
- Our gates: same-node 1P1D P4D4 on one node (prefill GPU0-3, decode GPU4-7, KV over Mooncake HIP/XGMI), and
  cross-node <prefill-node> -> <decode-node> (KV over Mooncake RDMA, 400 Gb/s RoCE rails).
- Teammate gates: 2-4 nodes (3P1D, 2P1D, 4+4 PP4 + DPA4, P8D8-class layouts, a 4-GPU aggregated deployment), same GPU type.

## Software
- 2026-09-18 rows: ${IMAGE} (SGLang 0.5.19.dev20260917-based ROCm 7.2 image + local DSA patches).
- 2026-10-10 .. 2026-10-15 rows: ${IMAGE} (SGLang 0.5.21.dev20261008+g11b1fb21de-based ROCm image + local patches;
  Mooncake with PR #4340).
- 2026-10-22 rows: ${IMAGE} (SGLang v0.5.22-based ROCm image + the DCP overlay at sglang commit 93034eba91).
- 2026-10-27/28 teammate rows: ${IMAGE} (SGLang v0.5.22-based ROCm image + local patches) + the teammate's prefill patches.
- Teammate aggregated study: also stock upstream `lmsysorg/sglang-rocm` v0.5.19 / v0.5.20 / v0.5.22 (rocm720-mi35x) images.
- Router: SGLang-compatible PD router with OpenAI API on the control node.

## Model and serving config under test
- GLM-5.2 MXFP4 (${MODEL_DIR}), DSA sparse attention (top-k 2048), MLA, fp8_e4m3 KV cache, EAGLE MTP
  (5/1/6 until 2026-10-26, then 3/1/4).
- pf90 config (cx90 / OffloaderV2 gates): TP4 / DP4 DP-attention both legs, prefill mem 0.90, HiCache 450 GB
  write_through, chunk 8192, decode mem 0.95, max_running 96.
- Perf runs: `SGLANG_SIMULATE_ACC_LEN=3.61` (K5) or 2.99 (K3), `SGLANG_SIMULATE_ACC_METHOD=match-expected`,
  `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`. Gates: all three unset.

## Workspace placeholders
- ${WORK}: run / output directory; ${KIT_DIR}: the launch kit (site env files, up/down scripts, probes);
  ${RUN_DIR}: per-run server logs.
