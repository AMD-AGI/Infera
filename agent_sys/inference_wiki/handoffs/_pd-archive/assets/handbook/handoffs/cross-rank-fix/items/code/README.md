# Mooncake patches for lossless cross-rank KV transfer

These are the three user-space Mooncake patches from the teammate's cross-rank RCA. They are written against upstream
Mooncake `faae8dd4` and must be applied in numeric order: each later diff's index line assumes the earlier ones are in
place.

| file | what | why | how to enable |
|---|---|---|---|
| `01-mooncake-dest-local-rail.patch` | Adds `GlobalConfig::enable_dest_local_rail` and `destinationLocalHca()`. For a WRITE, the HCA that the peer chose for the target buffer becomes the local-HCA hint passed to `selectDevice`. | Removes condition A, where the receiving NIC writes GPU memory on the other socket. The cross-socket hop moves to the sender's DMA read, which does not drop. | `MC_ENABLE_DEST_LOCAL_RAIL=1` together with `MC_ENABLE_DEST_DEVICE_AFFINITY=1`. Without the affinity flag it logs a warning and is ignored. |
| `02-mooncake-ib-timeout.patch` | Adds `GlobalConfig::ib_timeout` (default 14) and `MC_IB_TIMEOUT` (range 1-31), used as `attr.timeout` at RTR->RTS in place of the constant `kTimeout = 14`. | With the default 67 ms, stalls in the sender's cross-socket reads caused false ACK timeouts. 18 (about 1.07 s) is the value that was kept. | `MC_IB_TIMEOUT=18`. Unset keeps the upstream value. |
| `03-mooncake-dest-pinned-hca.patch` | Adds `Topology::pinnedDevice()` and `pinned_hca_`. When several GPUs tie on the same preferred-HCA set (a flat VM PCI topology hides the PCIe switches), `resolve()` gives each GPU one HCA in GPU order, and a GPU destination always uses its pinned HCA. | Removes condition B, where several NICs write into one GPU and their sum exceeds its PCIe link (about 51 GB/s), causing drops inside the NIC. | Active whenever patch 1 is enabled. |

Upstream status:
- Infera main carries patches 1+3 folded into `deploy/docker/patches/mooncake_cpp/rdma_dest_local_rail.diff`, and patch 2
  as `rdma_ack_timeout.diff`. Both are applied by `deploy/docker/scripts/build_mooncake_sglang.sh` (Infera PR #187).
- The Mooncake PRs are #4540 and #4541. Infera's patch status page lists both as DRAFT.

Desensitization: these are unmodified upstream-source diffs (no hosts, paths or names).
