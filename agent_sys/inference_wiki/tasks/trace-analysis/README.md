# Analyze AgentX workloads, traces and serving logs

**Tags** `scope:di` `scope:aggregated` `kind:tool` `agent_sys_type:task` `main_propose:analysis` `stage:p` `stage:d` `stage:kv` `stage:router` `engine:sglang` `engine:vllm` `method:trace-analysis` `method:workload-analysis` `bottleneck:capacity` `bottleneck:cpu` `bottleneck:scheduling` `bottleneck:communication` `bottleneck:load-balance` `workload:agentic` `role:diagnostic`

## Purpose

Describe the measured request mix, effective concurrency and timing at the
scored operating point. Relate the client observations to engine scheduler,
rank, resource, transport or profiler observations when those are available.
Produce signals that can discriminate among candidate causes in the shared
Graph.

## Inputs and prerequisites

A pinned benchmark and its actual request export, protocol trace or client
timeline, plus the exact measurement interval and available server
observations. An input workload replay trace supplies the offered requests
and histories but cannot measure the executed request latency, queue or
device behavior. Identify which kind of trace is present before analysis.

Record model, engine revision, P/D or aggregated placement, workload and
profiling or scored phase, and the clock/timezone conversion for each log.
AIPerf profiling-phase `profile_export.jsonl` or `.jsonl.gz` is the supported
request-export format of the portable tool below. Read the actual trace
schema and metrics units first. For another format, inspect its timing and
error fields and perform the equivalent measurement on verified columns.

## Procedure

1. **Read the client evidence first.** Recover request starts, ends, TTFT,
   input and output lengths, successful requests, errors, cancellations
   and actual score/replay window. Join by request ID when available.
   Distinguish nominal lane count, actual in-flight requests and delivered
   workload. Count client idle/tool waits and subagent requests when the
   trace exposes them. Use the benchmark's own success classification and
   token accounting for throughput and goodput. Deliberately forced
   acceptance remains timing evidence.
2. **Preserve the workload distribution by window.** Use the portable JSONL
   analyzer from the Infera checkout. Confirm the latency unit from the
   export's schema or the historical tool, and supply the measured scored
   interval where available. The default covers the selected phase's
   earliest start to last end. Arrival and end cohorts use separate
   window membership. Client first-token-to-end spans supply an approximate
   decode occupancy. Context is estimated with linear output-token arrival,
   and reports the coverage of available lengths.

   ```bash
   wiki=agent_sys/inference_wiki
   python3 -I "$wiki/utils/trace_analysis.py" "$PROFILE_EXPORT" \
       --phase profiling --latency-unit ms --start "$UTC_START_EPOCH_S" \
       --end "$UTC_END_EPOCH_S" --bin-seconds 300 \
       --json "$RUN_DIR/trace-observations.json"
   ```

   Report actual offered and ended requests, context/ISL/OSL distributions,
   TTFT, E2E duration, missing records, and time-weighted in-flight and
   decode occupancy. Compare the export to the official score and request
   accounting. Obtain TPOT and goodput from the matching benchmark results.
3. **Join the engine observations.** Align client window and server clocks
   or match requests across processes. Use [per-rank queue and residence
   analysis](../queue-residence/README.md) if timestamped queue scrapes or
   scheduler logs exist. Confirm effective DP, TP, EP, DCP and PP groups
   before aggregating per-rank values. Read ranks independently, match
   context/batch and acceptance to step-time evidence, and distinguish
   step wall time from output-token latency.
4. **Analyze logs and traces in their own units.** The retained SGLang
   [analysis toolkit](../../handoffs/_pd-archive/assets/handbook/handoffs/analysis-toolkit/README.md)
   supplies `llsum.py`, `argdiff.py`, `isl_series.py`, `step_quantiles.py`,
   and `agentx_context_load.py`. For a current log revision, verify its
   parser assumptions and map roles/ranks correctly. The source `bneck.py`
   expects `logs/decode.log` and `logs/prefill0.log`, with warmup and tail
   trimming; it uses running ≥8 to bound its historical window. For the
   new experiment use the actual scored interval and document any legacy
   filters or mismatch. `extract_pd_stats.py` selects one rank and filters
   batch lines and omits empty P rows; resulting distributions describe
   sampled selected batch lines, with different coverage from periodic
   scrape estimates.
5. **Check resource attribution.** Use device and CPU timeline spans,
   request-level events, and counters when they are present. Compare
   exposed device-idle intervals with overlapping CPU operations rather than
   summing concurrent spans. For workload-shape-driven profiling find
   the graph buckets, rank-local batch, attention context length and
   accepted/draft/VERIFY rows. Use [calibrated profiling](../calibprof_server_profile/README.md)
   or [kernel profiling](../kernel_profiling/README.md) for operator claims.
   Collect further diagnostic measurements when trace data cannot
   distinguish the candidate explanations.

## Outputs and validation

Produce a [diagnostic observation report](../diagnostic-observations.md),
the underlying artifact references, and a concise, scoped interpretation.
The portable analyzer returns phase and measurement window, invalid or
malformed record counts, request distributions, observed starts and ends,
cancellation coverage, request-time-weighted in-flight occupancy and
estimated decode context. End events do not establish successful requests
or goodput. Context estimates with missing lengths retain their denominator.

For load-shape work additionally return per-rank running bins and support,
graph policy, measured or derived operator rows, context/ISL/OSL
distributions and shape coverage. Keep client request counts, log-line
samples, time integrals, and GPU kernel observations as separate populations.
The C320 workflow uses its native `decode_load_shapes` output contract for
these results. Source, graph policy and unsupported requests must remain
explicit.

For trace and host-stall attribution record each relevant evidence interval,
its boundary, cause hypotheses, contradictions, and measurement needed to
resolve uncertainty. Static input traces and unavailable GPU or server-side
evidence constrain what can be concluded.

## Examples and handoffs

- [DeepSeek V4.1 C320 baseline](../../handoffs/deepseek-v4-1-flash/dsv41-c320-baseline/README.md)
  and [load shapes](../../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md).
  The retained shape summary distinguishes request length caps and
  evolving context, log sample bins and graph bucket rows.
- [GLM-5.2 analysis toolkit](../../handoffs/glm-5-2/analysis-toolkit/README.md).
  Historical request and scheduler log parsing and score checks.
- [Bottleneck localization](../../handoffs/glm-5-2/bottleneck-localization/README.md)
  and [gap analysis](../../handoffs/glm-5-2/gap-analysis-vs-reference/README.md).
  Compare measurements at a similar operating point and preserve
  inconclusive cause evidence.
- [Muse prefill pipeline](../../handoffs/muse-spark-open/pdx-muse-tp4-prefill-pipeline/README.md)
  and [C58 operating point](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-operating-point/README.md).
  Distinguish long phase stalls from changes in the actual request mix.
- [Muse host-tier stalls](../../handoffs/muse-spark-open/pdx-muse-vllm-host-tier-stalls/README.md).
  Retained CPU evidence and exposed idle spans separate host stalls from
  overlapped CPU cost and recomputation.

Check the C320 retained shape records on CPU from the Infera checkout:

```bash
wiki=agent_sys/inference_wiki
python3 -I "$wiki/utils/replay_diagnostics.py" load-shapes \
    "$wiki/handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/content/items/text.json"
```

This replays graph-row derivation and verifies published occupancy shares.
The retained projection contains no raw client trace or rank log. The Muse
comparisons can be recomputed with the
[experiment-review Task](../agentx_experiment_review/README.md) and each
Handoff's retained command. Their raw timelines remain external.

Additional historical reference Handoffs demonstrate related executed
operations and recorded comparisons. Their original Task identity and
measurement limits remain in the source evidence.

- [Workload and concurrency (closed-loop AgentX)](../../handoffs/glm-5-2/workload-concurrency/README.md)
- [Muse Spark TP4/EP4 C40 verify-step anatomy (1106 image): VERIFY 42.6 ms at bs 26, MoE at the HBM ceiling](../../handoffs/muse-spark-open/muse-tp4-decode-step-anatomy/README.md)

## Similar tasks

[Experiment review](../agentx_experiment_review/README.md) consumes
completed runs with pinned comparison contexts.

## Related tasks

[Queue residence](../queue-residence/README.md),
[RDMA/GEM](../rdma-mooncake/README.md),
[calibrated server profiling](../calibprof_server_profile/README.md),
[kernel profiling](../kernel_profiling/README.md) and
[serving experiment](../serving-experiment/README.md).

## References

[Observation contract](../diagnostic-observations.md),
[portable trace analyzer](../../utils/trace_analysis.py),
[retained-summary replay](../../utils/replay_diagnostics.py),
[analysis-toolkit provenance](../../handoffs/glm-5-2/analysis-toolkit/README.md),
and [C320 workflow](../../workflows/dsv41-c320-decode-kernels/README.md).
