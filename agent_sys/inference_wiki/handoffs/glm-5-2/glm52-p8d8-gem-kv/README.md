# GLM-5.2 P8D8 GEM-backed KV and RDMA accounting

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:kv-transfer` `engine:mooncake` `engine:sglang` `goal:max-tput` `hardware:mi355x` `method:allocator` `method:dma-buf` `method:gem` `method:mooncake` `method:rdma` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p`

**Primary evidence** [Archived record](record.md)

**Producing task** Historical informal task recorded in the primary evidence.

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
