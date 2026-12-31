# Router and request placement

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:p` `stage:router` `bottleneck:kv-transfer` `method:rdma` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/router/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Establish working KV transfer on the historical symmetric P/D deployment
with rail-isolated NICs. The admitted router action aligned prefill rank
i with decode rank i in the qualified same-rail pinning configuration.

## Run and environment

The original GLM-5.2 SGLang deployment ran on MI355X with the rail-isolated
fabric before the Mooncake cross-rank fix. The selected comparison is
scoped to C32/C40 and the symmetric P/D rank layout.

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/router/items/env/environment.md)
- [Qualified same-rail NIC pinning](../rail-pinning/README.md)

## Results

The qualified rank-affinity and rail pinning configuration eliminated the
observed 503 and cross-rail failures at C32/C40. This is a verified
transport and request-stability result within the recorded scope.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/router/items/result/summary.json)
- [Qualified Graph experience](../../../graph/routes/router-dp-rank-affinity.json)

## Reproduction

Inspect the [retained procedure](../../_pd-archive/assets/handbook/handoffs/router/items/command).
Use its rank-affinity and configuration verification branches with the
compatible rail-pinning setup. The historical wrapper translates
`PD_DP_RANK_AFFINITY=1` to `INFERA_PD_DP_RANK_AFFINITY=true`. The flag is
not in Infera main or a release; build the router from a release v0.2.11
tree with the [shipped patch](../../_pd-archive/assets/handbook/handoffs/router/items/code/pd-dp-rank-affinity.patch). Confirm the
active startup Config, matching rank pairs and effective NIC mapping
before comparing transfer failures.

## Limitations

Use the actual topology and measurement boundary. The qualified outcome
combined rank affinity and rail pinning. Distinct P/D rank counts require
a compatible mapping; forcing affinity can select a missing rank. Some
router builds ignored the flag, so inspect the effective startup
configuration. A throughput or latency improvement requires a separate
matched serving comparison with applicable quality validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/router/README.md)
