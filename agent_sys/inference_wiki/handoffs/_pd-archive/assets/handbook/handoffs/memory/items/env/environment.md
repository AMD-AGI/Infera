# Environment (placeholder form)

## Hardware
| item | value |
|---|---|
| GPU | 8 x AMD Instinct MI355X (gfx950) per node, 287.98 GiB HBM per GPU by rocm-smi |
| 4+4 set | `<prefill-node>` GPU4-7 (prefill) -> `<decode-node>` GPU4-7 (decode), cross-node, Mooncake over RDMA rails |
| same-node sets | one 8-GPU node: prefill GPU0-3, decode GPU4-7, KV over HIP IPC |
| decode-only probes | 4 GPUs on one node, two probe slots per node (stagger the starts) |
| other node class | amdgpu 6.16 driver; needed `HSA_ENABLE_SDMA=0` on both legs (DCP4 S2f / S2o runs) |
| host | ~2.7 TB RAM per node on the prefill side; stage artifacts on local scratch, not on a full shared FS |

## Software
| set | image | sglang | used for |
|---|---|---|---|
| v0.5.19 line (2026-09..10-08) | `${IMAGE}` (SGLang v0.5.19-based ROCm image + local patches) | `0.5.19.dev20260917+ga9fb1c3238` | decode pool sizes, capacity probes |
| v0.5.21 same-node (2026-10-10..15) | `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches) | `11b1fb21de` | prefill accounting (pf88/90/92), e2g, offload sizing |
| DCP4 decode (2026-10-22..23) | `${IMAGE}` (SGLang v0.5.22-dev-based ROCm image + Mooncake PR #4340 backport + local DSA DCP/PD branch) | `ab7a898b77` (same-node S2*), overlay `93034eba91` (cross-node dcpx*) | memory map, allocator memlog, empty_cache patch |
| 4+4 stack (2026-10-23..28) | `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches) + a teammate's PD kit | `0.5.22.dev20261018+g8dee3f6bdb`; patch port target `e9b22a0818` | llr* fraction steps and aborts |
| PyTorch | 2.9.1+rocm7.2.0 (DCP4 image) | | |

## Model and serving
| item | value |
|---|---|
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}`: 78 layers (3 dense, 75 MoE), 256 routed experts MXFP4 top-8 + 1 shared, MLA + DSA sparse attention, NextN MTP draft (bf16 experts), 282 safetensors shards |
| KV | fp8_e4m3, page 64 |
| decode (4+4) | TP4 / DP4 DP-attention, EAGLE 5/1/6 then 3/1/4, custom AR on, mem 0.92 -> 0.93 -> 0.95 (0.96 open) |
| decode (DCP4) | TP4 EP4 DP1 `--dcp-size 4`, EAGLE 5/1/6, mem 0.85 (0.88 with the empty_cache patch), context length 1M |
| prefill | TP4/DP4 DPA (same-node line, mem 0.88-0.92) or PP4 x TP1 (4+4 and DCP4 sets) |
| acceptance | `SGLANG_SIMULATE_ACC_LEN` 3.61 (K5) / 2.99 (K3): simulated, no correctness |
| bench | InferenceX AgentX, closed loop, 1800-3600 s, C40-C112 |
| work dir | `${WORK}`; run outputs `${RUN_DIR}` |
