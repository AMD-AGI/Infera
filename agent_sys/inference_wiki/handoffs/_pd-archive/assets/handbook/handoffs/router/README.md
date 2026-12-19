# Router and request placement

This publication projection retains the qualified rank-affinity and rail
pinning comparison from the original bundled router evidence. It concerns
working KV transfer and request stability on a rail-isolated symmetric
P/D deployment before the Mooncake cross-rank fix.

## Source and conditions

Original recorded Handoff: `router`. The selected record and prior
projection locator and digest are in [summary.json](items/result/summary.json).
The [recorded environment](items/env/environment.md) and
[recorded procedure](items/command) retain the original execution context.

## Selected measured result

The qualified rank-affinity and rail pinning configuration eliminated the
observed 503 and cross-rail failures at C32/C40. Scope: the symmetric
transfer setup on the historical rail-isolated fabric.

- [Qualified source experience router-dp-rank-affinity-router-02](../../../../../../graph/routes/router-dp-rank-affinity.json).
  Source locator: line:143 (router-02).

## Procedure

Use the original procedure's `affinity` branch with
`PD_DP_RANK_AFFINITY=1`, which translates to
`INFERA_PD_DP_RANK_AFFINITY=true`, and the documented same-rail NIC
pinning. Verify the effective router startup configuration, matching DP
ranks and NIC registration. Recollect the request and KV-transfer errors
at a matched operating point.

## Applicability

The rank affinity flag must be used with a compatible P/D rank mapping.
For different DP widths, the corresponding rank may not exist. A router
build may silently ignore the flag; its startup Config is the engagement
check. The retained procedure contains historical context for other
router policies. This projection supports the scoped transfer-stability
comparison; independently qualify a new topology, workload or serving
performance claim.
