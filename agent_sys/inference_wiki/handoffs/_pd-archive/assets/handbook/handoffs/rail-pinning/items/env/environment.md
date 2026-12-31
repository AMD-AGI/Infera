# Environment (placeholder form)

## Hardware
- 2 nodes (<prefill-node>, <decode-node>), each 8 x AMD MI355X.
- RDMA: 8 RoCE NICs per node, `ionic_0..ionic_7` (AMD Pensando `ionic` driver), 400 Gb/s each, port state
  ACTIVE / LinkUp, MTU 9000, RoCE active_mtu 4096. One extra management NIC (`mlx5_0`) is not a rail.
- Fabric: 8 physically isolated rails; `ionic_i` on one node reaches only `ionic_i` on the other node.
  Off-diagonal NIC pairs fail with `IBV_WC_RETRY_EXC_ERR`.
- Addressing: RDMA NICs are IPv6-only (ULA prefix), no IPv4. GID index 0 = link-local, GID index 1 = routable.
- Topology (identical on both nodes): GPUs 0-3 + ionic_0-3 on NUMA 0 (one PCI domain); GPUs 4-7 + ionic_4-7 on NUMA 1.
- Rail id per NIC index (2nd hextet of GID index 1), identical across nodes:

| NIC | rail id | NUMA |
|---|---|---|
| ionic_0 | 0800 | 0 |
| ionic_1 | 0700 | 0 |
| ionic_2 | 0500 | 0 |
| ionic_3 | 0600 | 0 |
| ionic_4 | 0400 | 1 |
| ionic_5 | 0300 | 1 |
| ionic_6 | 0100 | 1 |
| ionic_7 | 0200 | 1 |

- Measured per-GPU Mooncake GPU-memory WRITE with both ends pinned to one NIC: NUMA-local GPU ~38-41 GB/s,
  cross-NUMA GPU ~27.5-31.3 GB/s (2026-09-18 and 2026-10-21 probes); CPU-DRAM RDMA 7.2-11.8 GB/s; TCP 0.08-0.09 GB/s.
- One node had a dead NIC (no netdev, all-zero GID index 1); excluded from every map.

## Software
- Rows dated 2026-09-18 .. 2026-09-22: ${IMAGE} (SGLang v0.5.19.dev20260917-based ROCm 7.2 image + local patches).
- Rows dated 2026-10-21 .. 2026-10-28: ${IMAGE} (SGLang v0.5.21 / v0.5.22-based ROCm image + local patches; Mooncake
  with PR #4340).
- Teammate rows: Mooncake `faae8dd4` + the teammate's destination-local-rail / pinned-HCA / IB-timeout patches.
- Host RDMA provider `libionic.so` bind-mounted into every engine container (without it: `Found 0 HCAs`).
- Router: Infera router with the PD DP-rank affinity change ([the router Handoff's patch](../../../router/items/code/pd-dp-rank-affinity.patch) on
  release v0.2.11, derived from Infera `99fa0406`) and the bench wiring that passes `INFERA_PD_DP_RANK_AFFINITY` into the
  router container.
- Model under test: GLM-5.2 MXFP4 (${MODEL_DIR}), fp8_e4m3 KV cache; irrelevant to the lever itself.
