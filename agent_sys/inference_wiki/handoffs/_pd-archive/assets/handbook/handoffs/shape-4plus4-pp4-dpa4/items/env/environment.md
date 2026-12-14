# Environment (placeholder form) for the 4+4 PP4 prefill + DPA4 decode shape

| item | value |
|---|---|
| nodes | 2 nodes, `<prefill-node>` -> `<decode-node>`, cross-node; one 4-GPU single-NUMA quad per node (GPU4-7 on both in the campaign) |
| GPU | 8 x AMD MI355X (gfx950, 288 GiB HBM) per node; 4 used per leg; score denominator = 8 GPUs |
| fabric | 8 RDMA NIC rails per node, 400 Gb/s each, rail-isolated (rail i reaches only rail i on the peer); RoCEv2 GID index 1; dma-buf registration enabled (`MOONCAKE_DISABLE_HIP_DMABUF=0`); only the rails of the used GPUs carried traffic |
| host RAM | ~1 TB pinned host memory for prefill HiCache (250 GB per PP rank x 4) plus model and runtime |
| image | `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches: Infera commit fdbafb60 `deploy/docker/Dockerfile.sglang` on base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` |
| SGLang | reported version 0.5.22.dev20261018+g8dee3f6bdb (further patched by the Dockerfile: DSA DP padding / page-table rows, non-final chunk wait event, ROCm HiCache staged write-back, KV-metrics no-block) |
| ROCm / aiter | ROCm 7.2 base image, its aiter build; two mounted aiter BF16 tuned-GEMM csvs (75 + 49 rows) for the decode |
| Mooncake | faae8dd4 + RDMA diffs: destination-local rail, configurable RC ACK timeout (`MC_IB_TIMEOUT=18`) |
| router | infera Rust router (kv-aware, prefill session affinity, R1 guard release at completion, R2 decode input demand); etcd v3.5.14 for discovery |
| model | GLM-5.2-MXFP4 (`${MODEL_DIR}`; public HF `amd/GLM-5.2-MXFP4`): MoE, DSA (sparse MLA + indexer), NextN MTP draft layer |
| KV | FP8 E4M3; Triton DSA prefill and decode backends |
| runtime patches | prefill: `deepseek_v2.py` with `config.hidden_size` in place of `embed_tokens.embedding_dim` (PP non-first stages); decode: kernel overlay (sparse MLA, indexer logits/top-k, MoE) mounted read-only and loaded via `sitecustomize` import hooks |
| benchmark | InferenceX 918524ff AgentX agentic-coding replay, trace `semianalysisai/cc-traces-weka-062126` (train, 393 entries), 3600 s, 10 warm-up requests per lane, HTTP `x-session-id` from correlation ids; one fresh deployment per point |
| acceptance | simulated: `SGLANG_SIMULATE_ACC_LEN` 3.61 (K5) / 2.99 (K3), `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` |
| work dirs | `${WORK}` (node-local run dir; a shared filesystem hit quota mid-campaign), `${KIT_DIR}` (the 2P1D/4+4 kit), `${RUN_DIR}` (per-run results) |

Cold start: 10-15 minutes (weights, 4 x 250 GB pinned host pools, aiter JIT, decode graph capture). VRAM release after a
stop lags 10-65 minutes on the prefill node: gate the next start on GPU memory being free on both nodes.
