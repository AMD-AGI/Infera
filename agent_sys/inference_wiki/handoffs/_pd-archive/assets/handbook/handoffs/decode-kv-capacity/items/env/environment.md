# Environment (placeholder form)

## Hardware (all sets)
| item | value |
|---|---|
| GPU | 8 x AMD Instinct MI355X (gfx950, 287.98 GiB HBM) per node |
| 4+4 set | `<prefill-node>` GPU4-7 (prefill) -> `<decode-node>` GPU4-7 (decode), cross-node, Mooncake over RDMA rails |
| earlier sets | one 8-GPU node, same-node 1P1D P4D4 (prefill GPU0-3, decode GPU4-7), KV over HIP IPC/XGMI; decode-solo probes on 4 GPUs |

## Software
| set | image | sglang | used for |
|---|---|---|---|
| capacity line (2026-10-08/09) | `${IMAGE}` (SGLang v0.5.19-based ROCm image + local patches) | `0.5.19.dev20260917+ga9fb1c3238` | cell, decode-solo probe, closed-door experiments |
| v0.5.21 same-node (2026-10-10..12) | `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches) | `11b1fb21de` | X1 C44 held-by-transfer split |
| T2 sweep (2026-09-20) | `${IMAGE}` (earlier SGLang-based ROCm image) | — | KV-holding-set table |
| 4+4 stack (2026-10-23..28) | `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches) + a teammate's PD kit | `0.5.22.dev20261018+g8dee3f6bdb` | pool sizes, llr7 binding test, C96-C112 saturation |
| DCP overlay (code read only) | sglang overlay on v0.5.22 | `93034eba91` | index-K elision gate in PD |
| teammate runs (second-hand) | SGLang v0.5.21-based and earlier images | — | 3P1D capacity model, P8D8 residence ledger, TP4 estimate |

## Model and serving
| item | value |
|---|---|
| model | GLM-5.2-MXFP4 at `${MODEL_DIR}`; 78 layers; MLA (kv_lora_rank 512, qk_rope_head_dim 64) + DSA sparse attention (21 full / 57 shared indexer layers, index_head_dim 128); NextN MTP draft |
| KV | fp8_e4m3, page 64; draft KV pool separate on decode |
| decode (4+4) | TP4 / DP4 DP-attention, max_running_requests 64 per rank, mem fraction 0.92 -> 0.93 -> 0.95 (kept) |
| prefill (4+4) | PP4 x TP1, chunk 8192, HiCache host pool |
| MTP | EAGLE 5/1/6 (K5) then 3/1/4 (K3); SGLANG_SIMULATE_ACC_LEN 3.61 / 2.99 (simulated acceptance) |
| decode prefix reuse | off (decode radix disabled), so decode allocates the full input per request |
| bench | InferenceX AgentX (`918524ff94` in the 4+4 series), 3600 s, closed loop, concurrency 40-176 depending on the set |
| work dir | `${WORK}` |

Correctness: waived in every throughput run by simulated acceptance.
