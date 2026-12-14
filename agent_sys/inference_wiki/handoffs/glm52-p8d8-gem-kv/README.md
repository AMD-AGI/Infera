# GLM-5.2 P8D8 GEM-backed KV and RDMA accounting

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e` `scope:di` `goal:max-tput` `model:glm-5-2` `hardware:mi355x` `engine:sglang` `engine:mooncake` `stage:p` `stage:d` `stage:kv` `bottleneck:capacity` `bottleneck:kv-transfer` `method:rdma` `method:dma-buf` `method:allocator` `method:gem`

**Primary evidence** [Archived record](record.md)

## Purpose

This November 16, 2026 record includes a one-GPU allocator comparison and a completed two-node serving run. On the affected driver, DMA-BUF registration caused ordinary KFD allocations to be charged twice. The GEM allocation path preserved headroom and enabled the P8D8 configuration to run at C208 across eight RDMA rails.

## Run and environment

- [Recorded environment](content/items/env/environment.md)

## Results

- [Recorded result](content/items/result/summary.json)

## Reproduction

- [Replay instructions](content/REPRODUCE.md)
- [Archived command](content/items/command)

## Limitations

- [Provenance and limits](content/items/result/PROVENANCE.md)

## Evidence

- [Primary evidence record](record.md)
- [Related archive copy 1](content/README.md)
