# Localize queue delay with Little's law

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:analysis` `stage:p` `stage:d` `stage:kv` `stage:router` `method:queue-analysis` `method:littles-law` `bottleneck:load-balance`

## Purpose

Use role-level queue occupancy and the matching crossing rate to localize wait near the admissible throughput knee. Distinguish a scheduler, KV, CPU or rank imbalance before selecting a lever.

## Inputs and prerequisites

A warm steady scored window, effective launch identity, per-role Prometheus endpoints, rank-to-population mapping and a measured crossing rate. Read scheduler update sites before inferring queue semantics.

## Procedure

Follow the [queue recipe](../../tools/diagnosis.md). Use `metrics_sampler.py` during the run, then pass the matched UTC interval and crossing rate to `residence.py`. Declare expected ranks, distinguish aggregate from subdivision gauges, and check the estimate against an independent trace.

## Outputs and validation

Report validated role/population coverage, missing scrapes and mean residence bounds. Incomplete measurements remain explicit. Use a different boundary-specific rate for revisiting or differently filtered request populations.

## Examples and handoffs

- [GLM-5.2 bottleneck localization](../../handoffs/bottleneck-localization/README.md). Replay the C40 and C44 arithmetic and compare the queue estimates to timestamps.
- [Bottleneck history](../../handoffs/bottleneck-history/README.md). Inspect how the binding stage changed through earlier optimizations.

## Similar tasks

[RDMA and GEM diagnosis](../rdma-mooncake/README.md) measures the transport when the KV wait owns the residual.

## Related tasks

[Calibrated live profiler](../calibprof_server_profile/README.md) adds time-resolved rank and dispatch evidence for a selected operating point.

## References

[Sampler](../../tools/metrics_sampler.py) · [Residence estimator](../../tools/residence.py) · [Decision graph](../../graph/README.md).
