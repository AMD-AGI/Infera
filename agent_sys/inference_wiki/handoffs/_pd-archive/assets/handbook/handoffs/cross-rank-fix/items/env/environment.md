# Environment (placeholder form)

## Hardware / fabric
- Nodes: AMD MI355X, 8 GPUs per node, 2 sockets / NUMA nodes.
  - GPUs 0-3 and NICs `ionic_0..3` are on NUMA 0.
  - GPUs 4-7 and NICs `ionic_4..7` are on NUMA 1.
  - The hardware map is GPU_n <-> ionic_n.
- NICs: 8 RoCEv2 NICs per node (AMD ionic driver, about 400 Gb/s each; host-memory `ib_write_bw` measured 385.8-389.7
  Gb/s per rail). GID index 1.
- Fabric: rail-isolated. `ionic_k` on one node reaches only `ionic_k` on the peer. RoCE lossless class is priority 3 with
  PFC; the switch did not ECN-mark (`rx_rdma_ecn_pkts` stayed 0 even with ECT0).
- Nodes are VMs with a flat PCI topology: GPUs and NICs sit directly under the per-socket root complex, with no visible
  PCIe switch. As a result Mooncake's PCI-distance HCA choice ties across the 4 NICs of a NUMA node.
- Measured link limits: fan-in into one GPU capped at 51-55 GB/s (PCIe). One NIC into one GPU gave about 41 GB/s when the
  sender reads same-socket and about 33 GB/s cross-socket. The 8-rail cross-socket aggregate was about 134-190 GB/s.
- Node roles in the RCA: `<prefill-node-1>`, `<prefill-node-2>`, `<decode-node>`, all with identical topology.

## Software
- RCA images: `${IMAGE}` = SGLang v0.5.19-based ROCm image + local patches.
  - SGLang `0.5.19.dev20260917+ga9fb1c3238`, Torch `2.9.1+rocm7.2.0`, AITER `0.1.21.dev48`.
  - Mooncake `faae8dd4`, with `ibv_reg_dmabuf_mr` / `hsa_amd_portable_export_dmabuf` and upstream cross-host locality
    routing.
  - The fix image rebuilds only Mooncake `engine.so` with the three patches. Its image ENV defaults are
    `MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18`.
- Our later stack: `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches.
  - Mooncake `faae8dd4` + Mooncake PR #4340 port (same-node HIP IPC) + the rail / timeout patches, rebuilt because the
    v0.5.22 `engine.so` lacked the two env vars.
  - Infera router with KV-aware policy.
- Infera main (PR #187) builds the same patches into its SGLang images via `build_mooncake_sglang.sh`.

## Contract of the RCA runs
- Shape: P8D8 (DP attention on both legs, DP 8), C80, warmup 1 request per lane, 1200 s AgentX profiling.
- HiCache off on both legs.
- Shared 8-HCA list on both legs (`--disaggregation-ib-device` and `MC_TE_FILTERS` = `ionic_0,...,ionic_7`).
- `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, `MC_GID_INDEX=1`, `MC_DISABLE_HIP_TRANSPORT=1`.
- Failed-session probe on, 30 s interval.
- Router `PD_DP_RANK_AFFINITY=0`.
- Simulated MTP acceptance (throughput study; not a correctness check).
