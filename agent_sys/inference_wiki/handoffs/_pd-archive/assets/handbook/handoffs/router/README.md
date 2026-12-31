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
pinning. The flag is not in Infera main or a release: build the Infera
Rust router from a release v0.2.11 tree with [the shipped patch](items/code/pd-dp-rank-affinity.patch)
(derived from Infera 99fa0406). Verify the effective router startup configuration, matching DP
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

## Watch out

1. Verify every router knob from the router startup `Config` line, `docker inspect` and the binary strings, not from the env file. A knob was dead when the router binary lacked the feature (picks crossed ranks) and when the launcher passed no `-e` flags into the router container, and a renamed env (`INFERA_R2_DECODE_DEMAND` vs `INFERA_DECODE_INPUT_DEMAND`) would be ignored by the newer binary.
2. `INFERA_PD_DP_RANK_AFFINITY` accepts only `true` or `false` (clap `ArgAction::Set`). Translate the harness value `PD_DP_RANK_AFFINITY=1` or `0`.
3. Enable DP-rank affinity only when both legs have the same DP width. With a PP prefill (one DP rank) every request would land on decode rank 0, and a DCP, DP1 or DP2 decode behind a DP4 prefill returns 503 for the missing ranks.
4. Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`) is not correctness, and no router item was checked for output correctness. The router measurements behind this package are mostly second-hand single runs, several with a node changed between arms, so replicate any router effect on a new model.
5. Check what each leg's pick can see before a policy A/B. Without decode KV events the kv-aware decode pick is request-count round robin and `--kv-decode-overlap-weight` is inert, and with one prefill worker neither prefill session affinity nor the R1 guard release (`--pd-prefill-guard-release completion`) can change the prefill pick.
6. Do not pin decode sessions (session affinity `both`): growing agentic contexts keep one decode rank saturated, and it did not help in these runs. A request parked on a full decode rank is not re-routed, so measure per-rank admission waits, not dispatch counts.
7. Judge router effects at equal decode load. Free-KV gauges stay low with a prefix cache on, a prefill score that raised miss tokens showed fuller prefill batches and lower ITL only through recompute and a starved decode, and R1 and prefill affinity raise ITL by feeding the decode a larger batch (checked at equal decode load for affinity).
8. Shadow mode must not change I/O ordering, and a high "would differ" rate is not a gain estimate.
