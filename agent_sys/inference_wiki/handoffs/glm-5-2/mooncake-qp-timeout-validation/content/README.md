# Mooncake data and notification QP timeout readback validation

Recorded historical evidence; no additional experiments were run during publication.

## Result

Both data and notification QP timeout values 14→18 after the fix; recorded pair transfer bandwidth36.73/37.24 GB/s. HIP build pre-fix4/7 tests fail, post-fix7/7 pass; three added review regression tests fail before and pass after. Functional timeout propagation and test evidence.

[Structured result](items/result/summary.json)

## Environment

MI355X RDMA/Mooncake PR4540/4541 review; tested actual QP timeout readback on two pairs, HIP transfer test matrix.

## Reproduce

Use the relevant Mooncake PR revisions from the source review, compare ibv_query_qp for data and notification QPs, validate both directions and run the registered host/device transfer tests. Do not infer that a larger timeout is a performance lever; validate actual link behavior and production constraints.

## Limitations

Functional option propagation and transfer test evidence only; no throughput claim from the QP timeout value. Supports destination-affinity transport troubleshooting.

## Evidence

- [qp-readback.txt](items/result/source/qp-readback.txt)

[Source manifest](../SOURCE.json)
