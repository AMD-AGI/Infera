# Analyze PD queues, rank load and Little's-law residence

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:analysis` `stage:p` `stage:d` `stage:kv` `stage:router` `engine:sglang` `engine:vllm` `method:queue-analysis` `method:littles-law` `method:trace-analysis` `bottleneck:capacity` `bottleneck:cpu` `bottleneck:load-balance` `bottleneck:communication` `role:diagnostic`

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
- For vLLM, accept the original AIPerf server metric CSV export or timestamped
  worker scrapes. Identify direct worker endpoints, DP `engine` labels, PP
  scheduler groups and any router-proxied mirror series before aggregation.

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

For vLLM, confirm the corresponding scheduler states in the pinned engine.

| Observed population | vLLM metric |
| --- | --- |
| Worker waiting or running | `num_requests_waiting`, `num_requests_running` |
| Waiting subpopulations | `num_requests_waiting_by_reason` with `capacity` or `deferred` |
| Decode remote KV arrival | `num_requests_kv_fetch_by_stage` with `waiting_to_start`, `in_progress`, `completed_waiting` |
| Worker latency boundaries | `request_queue_time_seconds`, `request_prefill_time_seconds`, `request_decode_time_seconds`, `mooncake_xfer_time_seconds` histograms |
| GPU/CPU tier usage and token sources | `kv_cache_usage_perc`, `kv_offload_cpu_cache_usage_perc`, `prompt_tokens_by_source` or applicable local/external prefix-cache counters |

Record parent and nested gauges separately. A PP group's scheduler can
represent one independent P population even when several GPUs execute it.
Exclude mirrored worker metrics from the router endpoint.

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

For live vLLM scrapes, use `--engine vllm` and the verified `engine` rank
label. The same sampler preserves reason and KV-fetch-stage labels.

```bash
python3 -I "$wiki/utils/metrics_sampler.py" "$RUN_DIR/vllm-metrics.tsv" \
    "$SAMPLE_SECONDS" 10 "prefill=$PREFILL_METRICS" "decode=$DECODE_METRICS" \
    --engine vllm --rank-by prefill=engine --rank-by decode=engine
```

Use `--rank-by prefill=single` only when the P endpoint is known to expose
one shared scheduler population. Run `residence.py` with `--engine vllm`
and explicit expected ranks. The tool replays complete first/last rank
counter deltas and detects observed resets. vLLM v1 (checked at v0.34.0)
records a role's `request_queue_time_seconds`,
`request_prefill_time_seconds` and `request_decode_time_seconds`
histograms when a request finishes on that role, so each of their counts
gives the role's finished-request rate. Each main queue divides by its
own role's rate, preferring the matching histogram count (waiting: queue,
P running: prefill, D running: decode), and `crossing_rate_source` names
the counter used. The positional `VISITS_PER_SECOND` applies only to the
main queues of a role without such a counter. Declare a separate `--rate`
for nested states whose visit rate is known; otherwise retain occupancy.

For an existing AIPerf aggregate export, prepare a JSON mapping with
`boundary` (the actual run and measurement window) and `endpoints` (each
exact endpoint string maps to `{ "role": "p"|"d"|"router", "ranks": [...] }`).
Worker rank IDs are strings. Give the router one logical aggregate rank.

```bash
python3 -I "$wiki/utils/vllm_metrics.py" "$SERVER_METRICS_CSV" \
    --mapping "$RUN_DIR/endpoint-map.json" --json "$RUN_DIR/vllm-observations.json"
```

The export has separate CSV headers for gauges, counters and histograms.
Read count, sum and count rate from the histogram section. Pool means by
counts and compatible quantiles by cumulative buckets. Rows of one metric
that differ in a label other than the rank form separate series, which the
tool never pools. Each series is its own signal with `series_labels`, for
example `router.infera_request_duration_seconds{outcome=ok}`. Read the
router-observed request duration from the `outcome=ok` series and report
the counts of other outcomes, such as `stream_failed`, beside it. AIPerf
exports an empty sum and rate for a rank whose count is zero; the tool
reads them as a measured zero, so an idle rank keeps complete coverage
and adds no crossings. A duplicate rank row repeats
the endpoint, rank and labels of one series. Report missing or
duplicate rank rows and the implied metric window. Only aligned stage
means support additive latency accounting. Preserve GPU hit, external hit
and recomputation by role and source label, including the distinction
between the P host cache and D external transfer.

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

For a normalized rank-occupancy CSV with `run`, `elapsed_seconds` and
`rank0`, `rank1`, ... independent rank columns, use
`python3 -I "$wiki/utils/replay_diagnostics.py" rank-skew "$RANK_CSV" --hot 0.90 --spare 0.50`.
Record the actual chosen thresholds, complete and incomplete snapshots,
mean occupancy, per-snapshot rank coefficient of variation and simultaneous
hot/spare counts. A repeated `run` and `elapsed_seconds` row counts once as
a duplicate; a repeat with different rank values is rejected. Use the [original decode-demand routing Handoff](../../handoffs/glm-5-2/glm52-router-decode-token-demand/README.md)
to replay the measured eight-rank series. Compare rank-local KV capacity,
context and allocation waiting using the same workload interval.

To replay retained joined-cohort summaries, use
`python3 -I "$wiki/utils/replay_diagnostics.py" joined-residence "$JOINED_JSON"`.
The input JSON holds `points`. Each point gives `concurrency`, `coverage`,
a positive `measured_window_seconds`, `expected_ranks`, `stages`, `gauges`
and `closure`. `expected_ranks` maps each role to its deployed integer rank
IDs, such as DP ranks 0 to 7. Each stage name maps to `n`, the joined
request count, and `mean_s`, the stage mean in seconds. Each gauge name
maps to its `role`, `metric` and `rank_means`, one `rank`, `samples` and
`mean` entry per independent rank. A gauge must cover exactly its role's
expected ranks: a missing rank is rejected, never added as zero.
`closure` lists the `stage` and `gauge` name pairs to compare. Optional
`cohort_demand` on a stage or pair, `sum_rank_means` on a gauge and
`sampled_mean`, `absolute_delta` and `relative_delta` on a pair must match
the recomputed values. Each pair reports its residual and
`relative_residual`, the residual divided by the sampled occupancy. Add
`--tolerance FRACTION` to judge each pair against a declared relative
tolerance; the replay then exits with status 1 if a pair exceeds it. The
[C80/C112 joined diagnostic](../../handoffs/glm-5-2/glm52-pd-residence-c80-c112-closure/README.md)
retains an example input.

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

- [Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats)](../../handoffs/glm-5-2/analysis-toolkit/README.md)
- [How the binding stage moved during the campaign](../../handoffs/glm-5-2/bottleneck-history/README.md)
- [Locate the binding PD stage (queue states, Little's law)](../../handoffs/glm-5-2/bottleneck-localization/README.md)
- [Causal capacity probe: synthetic expert truncation on one leg + capped control](../../handoffs/glm-5-2/capacity-probe-truncation/README.md)
- [DCP pack timing with cached metadata and a no-wait gather stream](../../handoffs/glm-5-2/dcp-pack-fix/README.md)
- [KV transfer (Mooncake over RDMA / HIP IPC)](../../handoffs/glm-5-2/kv-transfer/README.md)
- [DeepSeek-V4.1 early-allocation DI queue residence measurements](../../handoffs/deepseek-v4-1-flash/dsv41-sglang-early-allocation-queue-residence/README.md)

### Original expert experiment examples

- [DeepSeek-V4.1 Flash vLLM K39 score, queue and step replay](../../handoffs/deepseek-v4-1-flash/dsv41-k39-trace-step-replay/README.md)
- [DeepSeek-V4.1 Flash vLLM PD concurrency sweep with queue and cache accounting](../../handoffs/deepseek-v4-1-flash/dsv41-original-pd-queue-sweep/README.md)
- [GLM-5.2 vLLM per-role queue and residence closure with Little's law](../../handoffs/glm-5-2/glm-vllm-rank-queue-little-law/README.md)
- [GLM-5.2 SGLang PD stage residence closure at C80 and C112](../../handoffs/glm-5-2/glm52-pd-residence-c80-c112-closure/README.md)
- [GLM-5.2 SGLang prefill router guard release timing](../../handoffs/glm-5-2/glm52-prefill-router-guard-release/README.md)
- [GLM-5.2 SGLang prefill session affinity and cache locality](../../handoffs/glm-5-2/glm52-prefill-session-cache-affinity/README.md)
- [GLM-5.2 SGLang router decode token-demand balancing](../../handoffs/glm-5-2/glm52-router-decode-token-demand/README.md)

### Qwen3.8-Flash-Next on MI455X

- [Qwen3.8-Flash-Next SGLang admission-cap binding diagnosis at client concurrency 192 on MI455X (FAST, admission 128)](../../handoffs/qwen-3-8-flash-next/qwen38-baseline-sweep/README.md)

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
[Graph](../../README.md#find-candidate-solutions).
