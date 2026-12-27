# GLM-5.2 P8D8 GEM-backed KV and RDMA accounting

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `model:glm-5-2` `hardware:mi355x` `engine:sglang` `engine:mooncake` `stage:p` `stage:d` `stage:kv` `bottleneck:capacity` `bottleneck:kv-transfer` `method:rdma` `method:dma-buf` `method:allocator` `method:gem`

This November 16, 2026 record includes a one-GPU allocator comparison
and a completed two-node serving run. On the affected driver, DMA-BUF
registration caused ordinary KFD allocations to be charged twice.
The GEM allocation path preserved headroom and enabled the P8D8
configuration to run at C208 across eight RDMA rails.

The source is a draft-tier `pd_lever_finding` handoff that passed its
original structural validator. This public edition retains the checked
measurements, probe, allocator and adapter. Its historical GPU results
and archived scorer denominator are recorded separately. Run the CPU
verifier from `content/` to check the excerpts against their summary.

```bash
./items/command verify
```

The [full report](content/README.md) explains the diagnosis, the producer
configuration, the one-GPU discriminator and the two-node replay limits.
The [GLM-5.2 KV chapter](../../../graph/routes/gem-kv-registration.json) connects
the finding to earlier capacity and transfer experiments.
