# Mooncake data and notification QP timeout readback validation

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kv-transfer` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:auxiliary` `method:rdma` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Mooncake data and notification QP timeout readback validation.

## Run and environment

MI355X RDMA/Mooncake PR4540/4541 review; tested actual QP timeout readback on two pairs, HIP transfer test matrix.

## Results

Both data and notification QP timeout values 14→18 after the fix; recorded pair transfer bandwidth36.73/37.24 GB/s. HIP build pre-fix4/7 tests fail, post-fix7/7 pass; three added review regression tests fail before and pass after. Functional timeout propagation and test evidence.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Use the relevant Mooncake PR revisions from the source review, compare ibv_query_qp for data and notification QPs, validate both directions and run the registered host/device transfer tests. Do not infer that a larger timeout is a performance lever; validate actual link behavior and production constraints.

## Limitations

Functional option propagation and transfer test evidence only; no throughput claim from the QP timeout value. Supports destination-affinity transport troubleshooting.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/qp-readback.txt)
