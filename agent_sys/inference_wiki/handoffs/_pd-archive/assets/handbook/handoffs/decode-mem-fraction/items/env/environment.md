# Environment (placeholder form)

## 4+4 stack set (llr1 .. llr51, 2026-10-23 .. 10-28) - table A
| item | value |
|---|---|
| nodes | <prefill-node> GPU4-7 (prefill) -> <decode-node> GPU4-7 (decode), cross-node |
| GPU | 8 x AMD Instinct MI355X (gfx950, 287.98 GiB) per node |
| network | Mooncake over 8 RDMA rails (all rails registered), MC_GID_INDEX=1 |
| image | ${IMAGE} (SGLang v0.5.22-based ROCm image + local patches; sglang 0.5.22.dev20261018+g8dee3f6bdb; built from the Infera deploy/docker/Dockerfile.sglang recipe) |
| kit | `${KIT_DIR}` (a reference PD example kit + PP4 config), one site file per run; harness `run_llr <site.env> <run-id>` (wait idle -> up -> AgentX -> save logs -> stop) |
| model | GLM-5.2-MXFP4 at ${MODEL_DIR}, KV fp8_e4m3, page 64 |
| prefill | PP4 x TP1, chunk 8192, `--pp-async-batch-depth 1` (from llr11), SGLANG_PP_COMM_OVERLAP=1 (from llr21) |
| decode | TP4 / DP4 DP-attention, max_running_requests 64 per rank, CUDA graph per-rank cap 64, `--stream-interval 30` (from llr13), index_share_for_mtp_iteration true (from llr3), fused sparse-MLA / indexer / MoE overlay from a kernel team (from llr5), custom AR (from llr7), SGLANG_OPT_USE_TOPK_V2=false (llr7), SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8 (llr14), draft experts online FP8 SGLANG_GLM_NEXTN_MOE_PTPC=1 (from llr29), two aiter BF16 GEMM tuned csvs (llr32, llr35) |
| MTP | EAGLE 5/1/6 (K5) up to llr26, 3/1/4 (K3) from llr27; SGLANG_SIMULATE_ACC_LEN 3.61 (K5) / 2.99 (K3) |
| decode mem | kit default 0.92; 0.93 llr10..llr32; 0.95 from llr33; 0.96 in llr36/llr51 |
| bench | InferenceX AgentX 918524ff94, 3600 s, warm-up 10 per lane, C80 / C96 / C104 / C112, A1 only |
| work dir | ${WORK} (node-local from 10-25; shared FS quota) |

## Capacity-line set (2026-10-08/09) - table B
| item | value |
|---|---|
| node | one 8-GPU MI355X node, decode-solo on 4 GPUs (validation 1P1D on the same node, prefill GPU0-3 / decode GPU4-7) |
| image | ${IMAGE} (SGLang v0.5.19-based ROCm image + local patches; 0.5.19.dev20260917+ga9fb1c3238) |
| decode | real 256 experts, EP1, TP4/DP4, MTP 5/1/6, CUDA graph bs 64, shared-experts fusion on; weights 119.24 GB + draft 6.92 GB per rank |
| KV cell | main 55,224 B/token (MLA 576 x 78 + DSA index-K 132 x 78), draft 708 B/token |

## v0.5.21 set (2026-10-10/11) - table C
| item | value |
|---|---|
| node | one 8-GPU node, same-node 1P1D P4D4 (KV over HIP IPC) |
| image | ${IMAGE} (SGLang v0.5.21-based ROCm image + local patches; sglang 11b1fb21de) |
| decode | TP4/DP4, mem 0.95, EAGLE 5/1/6, max_running 64; prefill mem 0.85, HiCache 450 GB |
| bench | AgentX C40/C44, 3600 s |

## DCP4 set (2026-10-22/23) - table D
| item | value |
|---|---|
| same-node runs (another session) | one 8-GPU node per run, P4D4; ${IMAGE} (SGLang v0.5.22-based) + sglang overlay ab7a898b77; decode TP4 EP4 DCP4, EAGLE 5/1/6, custom AR on, index_share true, sim acceptance 3.61; AgentX C80, 1800 s |
| cross-node dcpx12 | <prefill-node> GPU0-3 (TP4/DP4 DPA) -> <decode-node> GPU0-3 (TP4 EP4 DP1 + DCP4); overlay 93034eba91; AgentX C56, 3600 s, A1 |

## Teammate's 3P1D (2026-10-15, second-hand) - table E
3 prefill instances + 1 decode instance (decode TP8), v0.5.21-based image, tokenizer workers 4, AgentX C176/C192.

Correctness: waived in every throughput run by simulated acceptance; no accuracy run tied to a fraction change.
