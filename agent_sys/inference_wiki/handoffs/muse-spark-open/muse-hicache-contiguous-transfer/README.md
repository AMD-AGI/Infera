# Muse contiguous HiCache host/device transfers

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

MI355X one-GPU production HiCache transfer_hicache_all_layer_staged_lf_pf call, Muse contiguous page allocations.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

16-layer pool contiguous backup changed from 810 to 14 copies, and 10.35→0.74 ms. The 46-layer pool measured 11.68→1.66 ms.

The source matched destination data for incumbent and grouped-copy path.

[Measured rows](content/items/result/summary.json).

## Reproduction

Reproduce the production transfer entry with the provided overlay and same contiguous page placement; compare copied contents before timing.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Requires contiguous host allocation runs. Scoped data-transfer benchmark, not a serving throughput measurement.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
