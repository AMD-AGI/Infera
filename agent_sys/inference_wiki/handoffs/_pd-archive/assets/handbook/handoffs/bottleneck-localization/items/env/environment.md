# Environment (placeholder form)

The method was applied across several deployments of the GLM-5.2 campaign. Each evidence row in the README names its
deployment; they map onto the sets below.

## Common
| item | value |
|---|---|
| GPU | 8 x AMD Instinct MI355X (gfx950, 288 GiB HBM) per node |
| model | GLM-5.2-MXFP4 at ${MODEL_DIR}; KV fp8_e4m3, page 64; DSA sparse attention with indexer; MoE 256 routed experts; EAGLE MTP |
| engine | SGLang PD disaggregation (`--disaggregation-mode prefill|decode`), KV transfer backend Mooncake; router = kv-aware PD router |
| bench | InferenceX AgentX (closed loop, multi-turn agentic traces), 3600 s scored, warm-up 10 requests per lane; score = total tok/s per GPU over all P+D GPUs |
| acceptance | simulated: SGLANG_SIMULATE_ACC_LEN=3.61 (EAGLE 5/1/6) or 2.99 (EAGLE 3/1/4); throughput only, no correctness claim |
| telemetry | /metrics sampled every 5 s on both legs (`items/code/metrics_sampler.py`); scheduler batch lines in the container logs; client result JSON + per-request profile export |
| work dirs | ${WORK}, runs in ${RUN_DIR} |

## Same-node 1P1D P4D4 (2026-10-10 .. 10-19)
| item | value |
|---|---|
| shape | one node (<tuning-node>): prefill GPU0-3, decode GPU4-7, TP4/DP4 DP-attention on both legs; KV over HIP IPC / XGMI via Mooncake |
| image | ${IMAGE} (SGLang 0.5.21.dev20261008+g11b1fb21de-based ROCm image + local patches, incl. a port of Mooncake PR #4340) |
| recipe (q1) | prefill mem 0.88, HiCache 450 GB/rank write_through; decode mem 0.95, max_running 96; EAGLE 5/1/6 |

## Cross-node 1P1D P4D4 (2026-10-21 .. 10-23)
| item | value |
|---|---|
| shape | <prefill-node> GPU0-3 -> <decode-node> GPU0-3, TP4/DP4 DP-attention both legs, KV over Mooncake RDMA rail i <-> rail i |
| image | ${IMAGE} (same v0.5.21-based image); DCP4 layouts on an SGLang v0.5.22-based overlay |

## Cross-node 4+4 (2026-10-23 .. 10-28)
| item | value |
|---|---|
| shape | <prefill-node> GPU4-7: one PP4 x TP1 prefill instance, chunk 8192 -> <decode-node> GPU4-7: TP4/DP4 DP-attention decode; Mooncake RDMA |
| image | ${IMAGE} (SGLang 0.5.22.dev20261018+g8dee3f6bdb-based ROCm image + local patches) |
| kit | a teammate's 4+4 PD kit, one site file per run; best stack llr37 = kit + kernel-team decode kernels + decode custom all-reduce + MTP K3 + FP8 draft + aiter BF16 GEMM retune + decode mem 0.95 at C104 |

## Teammate evidence (second-hand)
| item | value |
|---|---|
| P8D8 tracing | one prefill + one decode instance on 8 GPUs each (TP8 / attention-DP8 / EP1), SGLang 0.5.19.dev20260916+ge7f7447333-based image with request-tracing patches, another cluster |
| 3P1D / 2P1D | SGLang v0.5.21-based images, three (or two) prefill instances + one decode instance |
| skill worked example | DSv4-Pro, 8k/1k fixed-length, 1P1D and 2P1D on MI355X (not GLM) |
