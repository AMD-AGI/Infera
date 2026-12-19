# Environment (placeholder form)

The history spans several deployments. Each phase is listed with its own set.

## Common
| item | value |
|---|---|
| GPU | 8 x AMD Instinct MI355X (gfx950, 288 GiB) per node |
| model | GLM-5.2-MXFP4 at ${MODEL_DIR}; KV fp8_e4m3, page 64; DSA sparse attention + indexer; MoE 256 routed experts; EAGLE MTP |
| bench | InferenceX AgentX (closed loop, multi-turn agentic traces), 3600 s scored; score = total tok/s per GPU over all GPUs of the PD pair |
| acceptance | simulated: SGLANG_SIMULATE_ACC_LEN=3.61 (EAGLE 5/1/6), 2.99 (EAGLE 3/1/4). No correctness claim. |
| work dir | ${WORK}; runs in ${RUN_DIR} |

## P0 (teammate, 2026-09-22/23)
| item | value |
|---|---|
| shape | one prefill instance on 8 GPUs + one decode instance on 8 GPUs (P8D8), TP8 / attention-DP8 / EP1 both legs |
| image | ${IMAGE} (SGLang 0.5.19.dev20260916+ge7f7447333-based ROCm image + request-tracing patches) |
| prefill | chunked prefill 32,768 on the command line, adjusted to 4,096 per rank; FCFS; HiCache write_through; mem 0.85 |
| decode | mem 0.85, radix cache off |

## P1-P4 (same-node, 2026-10-11 .. 10-19)
| item | value |
|---|---|
| shape | one node: prefill GPU0-3 (TP4/DP4 DP-attention), decode GPU4-7 (TP4/DP4 DP-attention); KV over HIP IPC (XGMI) via Mooncake |
| image | ${IMAGE} (SGLang 0.5.21.dev20261008+g11b1fb21de-based ROCm image + local patches incl. a port of Mooncake PR #4340) |
| decode | mem 0.95, EAGLE 5/1/6; max_running 96 in the q1 recipe |
| prefill | q1 recipe: mem 0.88, HiCache 450 GB/rank write_through (P3); OffloaderV2 configurations G2/G3/G4 (P4) |

## P5 (cross-node, 2026-10-21 .. 10-23)
| item | value |
|---|---|
| shape | <prefill-node> GPU0-3 -> <decode-node> GPU0-3, KV over Mooncake RDMA (one rail per GPU) |
| g3x1 | v0.5.21-based image; prefill TP4/DPA4 + OffloaderV2 + GTT HiCache; decode TP4/DPA4 EAGLE 5/1/6, mem 0.95 |
| dpax1 / dcpx11 / ppdc | SGLang v0.5.22-based overlay image; ppdc prefill = one PP4 x TP1 instance + SPF + write_back + no OffloaderV2; decode DCP4 (TP4 EP4 DP1, --dcp-size 4) or DPA4 |

## P6-P7 (cross-node 4+4, 2026-10-23 .. 10-28)
| item | value |
|---|---|
| shape | <prefill-node> GPU4-7 (prefill, one PP4 x TP1 instance, chunk 8192) -> <decode-node> GPU4-7 (decode TP4/DP4 DP-attention); Mooncake RDMA |
| image | ${IMAGE} (SGLang 0.5.22.dev20261018+g8dee3f6bdb-based ROCm image + local patches) |
| kit | a teammate's 4+4 PD kit, one site file per run |
| P7 | the teammate re-ran the llr37 stack on <node-C> -> <node-D> with their PP chunk-wait patch v3 mounted; HiCache write_back 250 GB per PP rank (kit default) |
