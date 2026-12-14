# Environment (placeholder form) for the deployment-shape branch

| item | value |
|---|---|
| GPU nodes | 8 x AMD MI355X (gfx950, 288 GiB HBM) per node; 2 x AMD EPYC 9575F |
| NUMA / PCI | GPUs 0-3 + NICs 0-3 on PCI domain 0002 / NUMA0; GPUs 4-7 + NICs 4-7 on 0003 / NUMA1 |
| fabric | 8 RDMA NIC rails per node (`ionic_0..7`, 400 Gb/s each), rail-isolated: NIC_i reaches only NIC_i on the peer; RoCEv2, GID index 1; rail id per NIC index identical across nodes |
| PD placements | cross-node `<prefill-node>` -> `<decode-node>` (one 4-GPU quad per node, or 8 GPUs per node for P8D8); same-node `<tuning-node>` (prefill GPU0-3, decode GPU4-7); the teammate's ratio studies used 12 / 16 / 20-GPU deployments over 2-3 nodes |
| aggregated placement | one 4-GPU (TP4+DPA4) or 8-GPU (TP8+DPA8) mixed instance on one node (`<node-A>`, `<node-B>`) |
| image | `${IMAGE}` = SGLang-based ROCm image + local patches, by phase: SGLang 0.5.19.dev20260917+ga9fb1c3238 (2026-09-18..09-23); v0.5.21-based (2026-10-09..10-21); 0.5.22.dev20261018+g8dee3f6bdb on base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` (2026-10-22..10-28) |
| ROCm | 7.2 (base image) with its aiter build |
| KV transfer | Mooncake transfer engine: RDMA for a cross-host peer, HIP (IPC over XGMI) for a same-host peer |
| router | infera Rust router (kv-aware, session affinity, R1 guard release at completion, R2 decode input demand), etcd discovery |
| model | GLM-5.2-MXFP4 (`${MODEL_DIR}`): MoE, DSA (sparse MLA + indexer), NextN MTP draft layer; KV fp8_e4m3, page 64 |
| benchmark | InferenceX 918524ff AgentX agentic-coding replay, 3600 s scored window, 10 warm-up requests per lane, one deployment per point (aggregated study: engine reused per point with flush + router restart) |
| acceptance | simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 for EAGLE 5/1/6, 2.99 for 3/1/4): throughput only, correctness waived |
| external references | B300 Dynamo + SGLang aggregated (InferenceX PR #3953) and GB300 PP4 prefill + DEP decode recipes (InferenceX), not reproduced |
| work dirs | `${WORK}` (run dir), `${KIT_DIR}` (bench kit), `${RUN_DIR}` (per-run results) |
