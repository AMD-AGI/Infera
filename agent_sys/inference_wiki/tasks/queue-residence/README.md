# Analyze PD queues, rank load and Little's-law residence

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:analysis` `stage:p` `stage:d` `stage:kv` `stage:router` `engine:sglang` `method:queue-analysis` `method:littles-law` `method:trace-analysis` `bottleneck:capacity` `bottleneck:cpu` `bottleneck:load-balance` `bottleneck:communication` `role:diagnostic`

## Purpose

Map the request lifecycle onto role- and rank-specific queue populations.
Measure their occupancy, crossing rates, residence and workload context.
Produce discriminating observations for shared bottleneck reasoning,
including prefill capacity and computation, decode admission and
computation, KV transfer, frontend cost and unequal rank load.

## Inputs and prerequisites

- Exact model, engine revision, topology, effective flags and resource
  allocation. The counter mapping below is for SGLang PD. Verify the
  actual scheduler update sites before interpreting a counter.
- Scored interval, client request export or summary and matching completed
  requests, boundary-specific visit rates, warm/cache/acceptance state,
  and relevant quality and goodput constraints.
- Sampling TSV or per-role endpoints, known independent request populations
  and their rank identifiers. Existing batch lines, request timestamps,
  resource logs, and matched comparisons can supplement missing metrics.
  Use explicit clock references and per-process intervals.
- For aggregated or another engine layout, identify the actual scheduler
  states and shared resources, and use the
  [trace analysis Task](../trace-analysis/README.md) for client observations.
  Interpret the engine-specific metrics on their own populations.

## Procedure

### 1. Determine the measured queues and boundaries

Read the exact engine state transitions and label scope. In the historical
SGLang PD path, these are the useful request populations:

| Role | State | SGLang sample gauge |
| --- | --- | --- |
| P | Waiting for prefill computation | `num_queue_reqs` |
| P | Bootstrap handshake | `num_prefill_bootstrap_queue_reqs` |
| P | Prefill forward / chunking | `num_running_reqs` |
| P | KV prepared / outbound inflight | `num_prefill_inflight_queue_reqs` |
| D | Waiting for KV admission | `num_decode_prealloc_queue_reqs` |
| D | Reservation waiting for transfer | `num_decode_transfer_queue_reqs` |
| D | Ready and queued for forward | `num_queue_reqs` |
| D | Running | `num_running_reqs` |

Confirm whether bootstrap waits the same request as D preallocation.
Similarly cross-reference the sender inflight and receiver transfer
populations. Record which sets overlap, which actually own KV and how
updates and stale last-batch snapshots are handled. Deduplicate TP copies of
the same population. Keep PP duplicate batch lines and independent worker
groups distinguishable.

### 2. Sample role state and rank distributions

Run the portable sampler for the complete scored window. Verify the
endpoint rank labels and effective DP mapping. Specify expected ranks in
the analysis to detect unavailable observations.

```bash
wiki=agent_sys/inference_wiki
python3 -I "$wiki/utils/metrics_sampler.py" "$RUN_DIR/metrics.tsv" \
    "$SAMPLE_SECONDS" 5 "prefill=$PREFILL_METRICS" "decode=$DECODE_METRICS"
```

Set `--rank-by ROLE=single` for a verified replicated aggregate,
`ROLE=attn_dp_rank` for explicitly labelled attention-DP populations, or
`ROLE=tp_rank` only with verified one-to-one independent populations.
The sampler rejects ambiguous series and preserves nonfinite identities.
Sample multiple independent worker endpoints separately when rank IDs repeat.

### 3. Compute and check residence

For a steady population with matched request visits, use
`W = mean occupancy / crossing rate`.
Rate comes from the matching request population during the interval,
accounting for revisits, retries, cancellations or other cohort differences.
When gauges describe different crossings, use the boundary-specific rates.

```bash
python3 -I "$wiki/utils/residence.py" "$RUN_DIR/metrics.tsv" \
    "$UTC_DATE" "$UTC_START" "$UTC_END" "$VISITS_PER_SECOND" \
    --expect-ranks "prefill=$P_RANK_IDS" --expect-ranks "decode=$D_RANK_IDS" \
    --json "$RUN_DIR/queue-observations.json"
```

Pass `--rate ROLE.METRIC=VISITS_PER_SECOND` for an independently
established crossing rate of a particular queue. Review completeness
and scrape cadence. Uniform time sampling must adequately represent the
window. If drift or irregularity materially changes it, use explicit
duration-weighted observations or matched per-request entry/exit events.
When a crossing rate is unknown, report only the observed occupancy for
that state until the rate is available.

Compare the D running residence to client E2E minus TTFT for a compatible
cohort and measurement window. Quantify residuals rather than imposing a
model-independent tolerance. Compare the remaining waits with matched
request events using stage-local durations. For closed loops account for
client think time, turn progression and subagent requests. Do not combine
simultaneously occupied states into a disjoint latency total.

### 4. Correlate with rank and resource observations

Use `queue-observations.json` for complete-scrape rank means and fractions
of nonempty samples. Compare occupancy with verified KV capacity and
admission caps, and per-rank step distributions with actual context and
accepted output. Inspect trend by separate warm/steady windows.
The historical [analysis-toolkit Handoff](../../handoffs/glm-5-2/analysis-toolkit/README.md)
ships runnable SGLang parsers. In its source payload:

- `extract_pd_stats.py` takes `--prefill`, `--decode`, `--rank`,
  `--run-min` and `--json`; select each independent rank and verify its
  filters. This reference excludes empty prefill batches and decode
  batches below the running threshold. Use the selected-line denominators,
  not wall-time occupancy, when reporting its statistics.
- `bneck.py`, `qseries.py` and `step_quantiles.py` analyze batch lines
  and drift. Check log format, duplicate PP rows, the scored interval
  and sampling. Distinguish their historical heuristics from a new
  run's explicit window.
- `busiest_rank_binning.py` in the
  [bottleneck localization Handoff](../../handoffs/glm-5-2/bottleneck-localization/README.md)
  compares per-token cost in bins of busiest-rank occupancy using a
  matching decode scrape. Check the ref/candidate rank count, skipped
  initial/final activity, supported bins and distributions. The
  reference helper assumes numeric ranks and fixed bin ranges and
  does not generalize to arbitrary load ranges without review.

When relevant, attach source-confirmed stage histogram deltas, per-thread
CPU and GPU utilization, actual transport bytes/rail and matching request
timestamps. Verify histogram bucket and interval semantics. High queue
residence supplies a sign for diagnosis. A cause may remain uncertain if
the independent resource or causal control is missing.

## Outputs and validation

Produce the [diagnostic observation report](../diagnostic-observations.md)
with the sample window, source references, queue/rank observations and
independent evidence. The portable tool reports per-gauge complete and
total scrapes, expected rank set, mean/max occupancy, fraction of
nonempty observations, residence using the declared crossing rate, and
per-rank occupancy. Missing and inconsistent populations stay visible.
Retain token usage and cache-hit indicators, sampling cadence and
resource coverage. If the requested role has no usable estimates, the
analyzer returns a failure status while preserving the JSON observations
when requested.

Report which observations support and weaken each candidate cause, which
measurements are missing and which further diagnostic would discriminate
among them. Distinguish a possible cause from one corroborated by a
matched experiment. Use the same output schema for repeated observations
at a changed operating point.

## Examples and handoffs

- [GLM-5.2 bottleneck localization](../../handoffs/glm-5-2/bottleneck-localization/README.md).
  Six retained closure rows from C40/C44, paired queue evolution and
  busiest-rank matched-load comparisons.
- [Bottleneck history](../../handoffs/glm-5-2/bottleneck-history/README.md).
  Evidence at different operating points, including withdrawn readings.
- [Analysis toolkit](../../handoffs/glm-5-2/analysis-toolkit/README.md).
  SGLang and AgentX parser procedures.
- [Capacity probe](../../handoffs/glm-5-2/capacity-probe-truncation/README.md)
  and [KV transfer](../../handoffs/glm-5-2/kv-transfer/README.md).
  Controls and observed transfer timing.
- [DCP pack fix](../../handoffs/glm-5-2/dcp-pack-fix/README.md) and
  [sender queue sharding](../../handoffs/glm-5-2/sender-queue-shard/README.md).
  Sender packing and queue evidence.
- [Router decode demand](../../handoffs/glm-5-2/router-r2-decode-demand/README.md).
  Rank load imbalance and decode preallocation.

Recompute the client-decode versus queue-residence closure using the
archived table:

```bash
wiki=agent_sys/inference_wiki
python3 -I "$wiki/utils/replay_diagnostics.py" closure \
    "$wiki/handoffs/_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md"
```

The tool reads the retained table, derives E2E minus TTFT and implied
occupancy for each reported rate, and reports the residual. This verifies
rounded table arithmetic. The original request and periodic sampler
inputs are external. Its observed agreement is scoped to that experiment.

## Similar tasks

[Trace analysis](../trace-analysis/README.md) measures the client cohort
and supports analysis when queue data is absent.

## Related tasks

[RDMA/GEM](../rdma-mooncake/README.md),
[calibrated server profiler](../calibprof_server_profile/README.md),
[kernel profiling](../kernel_profiling/README.md),
[serving experiment](../serving-experiment/README.md), and
[experiment review](../agentx_experiment_review/README.md).

## References

[Detailed queue implementation guide](../../utils/diagnosis.md) ·
[Sampler](../../utils/metrics_sampler.py) ·
[Residence estimator](../../utils/residence.py) ·
[Graph](../../graph/README.md).
