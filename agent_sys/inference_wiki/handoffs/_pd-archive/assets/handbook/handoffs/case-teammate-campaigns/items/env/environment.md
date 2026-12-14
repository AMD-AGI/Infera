# Environment (placeholder form) for the teammate campaigns

The campaigns ran over five weeks on two clusters with three engine generations. The table gives the envelope;
each row of the README names its own shape. Node pairs changed between many rows (flagged in the README).

| item | value |
|---|---|
| clusters | `<cluster-A>` (ours: our runs and the teammate's 3P1D / v0.5.22 / prefill-opt work) and `<cluster-B>` (the teammate's second cluster: P8D8 router campaign, 2P1D on v0.5.21, 1P1D decode-balance A/B) |
| nodes | `<prefill-node>` -> `<decode-node>` pairs, 8 GPUs per node; up to 3 nodes for 3P1D (20 GPUs); the 4+4 shape used one 4-GPU quad per node |
| GPU | AMD MI355X (gfx950, 288 GiB HBM) |
| fabric | 8 RDMA NIC rails per node (ionic, 400 Gb/s each), rail-isolated; RoCEv2 GID index 1; `MOONCAKE_DISABLE_HIP_DMABUF` 0 on `<cluster-A>`, 1 on `<cluster-B>` |
| host RAM | prefill HiCache 200-500 GB per rank depending on the row (P8D8 rows: ratio 1.5 of the GPU pool) (250 GB per PP rank in the 4+4 kit); `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` |
| engine | `${IMAGE}` = SGLang ROCm image + local patches. T1-T4: SGLang 0.5.19.dev20260916+ge7f7447333 / 0.5.19.dev20260917+ga9fb1c3238; T5-T7: v0.5.21-based; T7-T9: v0.5.22-based (Infera commit fdbafb60 Dockerfile) |
| ROCm / torch / aiter (T1 frozen facts) | Torch 2.9.1+rocm7.2.0; AITER 0.1.21.dev48+g4ad998328 |
| Mooncake | upstream faae8dd4 + 3 local patches (dest-local rail, `MC_IB_TIMEOUT`, dest-pinned HCA), upstreamed as Infera PR #187; v0.5.21 images also carry the Mooncake PR #4340 port |
| router | Infera Rust router (`python3 -m infera.server --router-backend rust`), kv-aware policy; R1 Infera PR #185, session affinity PR #186 / #188, R2 PR #188, decode request weight on a branch (later PR #213); etcd discovery |
| model | GLM-5.2-MXFP4 (`${MODEL_DIR}`): MoE, DSA sparse attention (MLA + indexer), one NextN MTP draft layer; non-expert weights BF16 |
| KV | FP8 E4M3, page 64 |
| speculative | EAGLE 5/1/6 (K5) with `SGLANG_SIMULATE_ACC_LEN=3.61`; K3 (3/1/4, 2.99) on our llr37 stack in T9 |
| benchmark | InferenceX 918524ff AgentX agentic-coding replay, 3600 s scored window, 10 warm-up requests per lane (some early runs 1200 s / 1 warm-up, flagged), client session header from correlation ids for session affinity |
| work dirs | `${WORK}` (run root), `${KIT_DIR}` (the teammate's 2P1D / 4+4 kit), `${RUN_DIR}` (per-run results), `${HICACHE_DIR}` n/a (host memory tier) |
