# Mooncake #4541 QP timeout readback and #4540 destination-local rail validation

Recorded historical evidence; no additional experiments were run during publication.

## Result

PR #4541: both data and notification QP timeout values 14→18 after the fix; recorded pair transfer bandwidth 36.73/37.24 GB/s, and 38.21/37.75 GB/s on a second pair. PR #4540: HIP build pre-fix 4/7 tests fail, post-fix 7/7 pass; three regression tests added for the Copilot review fail on the pre-fix tree and pass after the fix (CPU-only build). With `MC_ENABLE_DEST_LOCAL_RAIL=1` both ends moved to the NIC local to the destination GPU, as designed, and the single flow fell from 38.59 to 28.25 GB/s (about -27%). Functional timeout propagation, rail selection and test evidence.

[Structured result](items/result/summary.json)

## Environment

MI355X RDMA/Mooncake PR 4540/4541 review on historical-cluster-a, where each GPU has its own NIC; tested actual QP timeout readback on two pairs, HIP transfer test matrix, #4540 destination-local rail selection for one cross-node GPU 0 → GPU 3 flow with `MC_ENABLE_DEST_DEVICE_AFFINITY=1` on both ends, and CPU-only tests of the #4540 review fixes.

## Reproduce

Use the relevant Mooncake PR revisions from the source review, compare ibv_query_qp for data and notification QPs, validate both directions and run the registered host/device transfer tests. For #4540, write from one GPU to a GPU on the peer node with `MC_ENABLE_DEST_DEVICE_AFFINITY=1` on both ends, switch `MC_ENABLE_DEST_LOCAL_RAIL` off and on, map GPUs to NICs from their sysfs PCI paths, and compare per-NIC RDMA byte counters and throughput on both ends. Do not infer that a larger timeout is a performance lever; validate actual link behavior and production constraints.

## Limitations

Functional option propagation, rail selection and transfer test evidence only; no throughput claim from the QP timeout value. Pitfall: on historical-cluster-a, where each GPU has its own NIC, `MC_ENABLE_DEST_LOCAL_RAIL=1` cut single-flow throughput from 38.59 to 28.25 GB/s (about -27%), which the source attributes to the sender's cross-root read; enable it only for the shared-NIC receiver fan-in drops it targets (historical-cluster-b). `MC_ENABLE_DEST_DEVICE_AFFINITY=1` was on in both arms and is a separate setting. Supports destination-affinity transport troubleshooting.

## Evidence

- [qp-readback.txt](items/result/source/qp-readback.txt)

[Source manifest](../SOURCE.json)
