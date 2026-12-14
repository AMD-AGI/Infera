# Environment (placeholder form)

## Hardware
- <prefill-node>, <decode-node>: 8x AMD MI355X (gfx950, 288 GB HBM) each, 8 RDMA NICs (one per GPU rail).
- Same-node rounds (q1, e2j; 2026-10-12): one node, prefill GPU0-3 / decode GPU4-7, KV over Mooncake HIP/XGMI.
- Cross-node rounds (dcpx, ppdc, llr; 2026-10-22..27): <prefill-node> -> <decode-node>, KV over Mooncake RDMA.
- P8D8 probe (2026-09-18): two nodes, all 8 GPUs per leg.

## Shapes
| rounds | prefill | decode | concurrency |
|---|---|---|---|
| P8D8 probe | TP8/DP8 attention-DP | TP8/DP8 attention-DP, EAGLE 5/1/6 | C80-256 plan |
| q1, e2j | TP4/DP4 attention-DP | TP4/DP4 attention-DP, EAGLE 5/1/6, mem 0.95 | C40-C52 |
| dcpx10/11, ppdc1 | TP4/DP4 DPA (dcpx) or PP4xTP1 (ppdc) | TP4, EP4, DP1, `--dcp-size 4`, mem 0.85-0.88 | C56 |
| llr7/9c, llr24/25, llr27/31 | PP4xTP1, chunk 8192 | TP4/DP4 attention-DP, EAGLE K5 (5/1/6, sim 3.61) or K3 (3/1/4, sim 2.99), mem 0.93 | C80 / C96 |

## Software
- ${IMAGE}: SGLang v0.5.21-based ROCm image + local patches (sglang 0.5.21.dev20261008+g11b1fb21de) for q1/e2j.
- SGLang v0.5.22-based ROCm images + local overlay for the cross-node rounds (DCP rounds: sglang commit 93034eba91 overlay).
- P8D8 probe: sglang 0.5.19.dev20260917+ga9fb1c3238.
- Mooncake transfer engine (RDMA / HIP) and the ROCm stack shipped in the images (version not recorded here).
- Workload: AgentX agentic traces (InferenceX 918524ff, closed loop at concurrency C, 3600 s), simulated MTP acceptance
  (`SGLANG_SIMULATE_ACC_LEN`). Score = total tok/s per GPU over all prefill + decode GPUs.

## Paths (placeholders)
${MODEL_DIR} model weights, ${WORK} work dir, ${RUN_DIR} per-run logs, ${KIT_DIR} launch harness.
