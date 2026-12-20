# Environment (placeholder form)

## Hardware / fabric
- Nodes: AMD MI355X (gfx950), 8 GPUs per node, 2 NUMA nodes per host (GPUs 0-3 + NIC_0..3 on NUMA 0, GPUs 4-7 +
  NIC_4..7 on NUMA 1). GPU_n <-> NIC_n.
- NICs: 8 RoCEv2 NICs per node, AMD ionic driver (`ionic_0..ionic_7`), about 400 Gb/s each, GID index 1
  (IPv6-only rails). Plus one `mlx5_0` NIC per node that the KV path does not use.
- Fabric: rail-isolated. NIC_k on one node reaches only NIC_k on the peer node.
- Measured: NUMA-local single-pair GPU-memory RDMA ~38.5-41 GB/s, cross-NUMA ~27.5-31 GB/s; fan-in into one GPU
  capped at ~51-55 GB/s (PCIe) (see children `rail-pinning`, `cross-rank-fix`).
- Placements used: cross-node `<prefill-node> -> <decode-node>` (most of the campaign) and same-node
  (prefill GPUs 0-3, decode GPUs 4-7 on `<tuning-node>`, KV over HIP IPC / XGMI).

## Software
- `${IMAGE}` over the campaign:
  - SGLang v0.5.19-based ROCm image + local patches (`0.5.19.dev20260917+ga9fb1c3238`).
  - SGLang v0.5.21-based ROCm image + local patches (`0.5.21.dev20261008+g11b1fb21de`), Mooncake `faae8dd4` +
    Mooncake PR #4340 port.
  - SGLang v0.5.22-based ROCm image (teammate kit, sglang `fdbafb60`) + local overlays; Mooncake rebuilt from
    `faae8dd4` + PR #4340 port + dest-local-rail / IB-timeout / dest-pinned-HCA patches (Infera PR #187; Mooncake
    PRs #4540 / #4541).
  - DCP decode leg: v0.5.22-based image + SGLang overlay `93034eba91`.
- Upstream reference points: stock v0.5.22 release image ships Mooncake `01d1eb2a` (lacks HIP dma-buf RDMA, MR
  auto-split #2644, `MC_DISABLE_HIP`); upstream nightly 20261018+ ships Mooncake `78566d45` (same as ATOM PD).
- Router: Infera PD router (DP-rank affinity switch; R2 decode-demand policy on the later stacks).
- Workload: AgentX (InferenceX `918524ff`, multi-turn coding traces), 3600 s, ISL ~120-145k tokens, simulated MTP
  acceptance (`SGLANG_SIMULATE_ACC_LEN`) for all throughput numbers.

## Paths (placeholders)
- `${MODEL_DIR}` model weights, `${WORK}` run directory, `${KIT_DIR}` launcher kit, `${RUN_DIR}` per-run logs.
