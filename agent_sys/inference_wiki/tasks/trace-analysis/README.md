# Analyze AgentX workloads, traces and serving logs

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `goal:reduce-tpot` `kind:tool` `agent_sys_type:task` `main_propose:analysis` `stage:p` `stage:d` `stage:kv` `stage:router` `engine:sglang` `engine:vllm` `method:trace-analysis` `method:workload-analysis` `bottleneck:capacity` `bottleneck:cpu` `bottleneck:scheduling` `bottleneck:communication` `bottleneck:load-balance` `workload:agentic` `role:diagnostic`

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
   Set `--gpus` to compute observed end-cohort token rates by actual GPU
   count. Use separate scoring and server-metric durations when the benchmark
   includes grace/drain time. Replay the original success classification,
   recorded token totals and official score denominator before claiming an
   exact AgentX score. Compare short screens and formal runs using a common
   steady window and matched ISL/OSL mix, with the boundaries fixed before
   examining a candidate.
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

### Router and tokenizer resource measurements

Identify the actual router, API or tokenizer worker processes and their
role-specific arguments. Collect per-process CPU time deltas over a common
measurement interval, the worker count and distribution, completed requests,
TTFT and the relevant P/D stage timing. Where approved, capture a short
stack sample in the process namespace of the deployed service and record
the dominant call stacks and sample counts. Measure the router and engine
metrics endpoint response times during the same workload interval. For
worker or policy comparisons, retain the effective routing policy, engine
restart state, cache behavior and actual API/worker counts. Preserve the
raw sample and request-window evidence, including unresponsive endpoints.

### Per-step cadence and load matching

On the applicable vLLM v1 GPU Model Runner V2 source, the historical
[`vpd_steplog.py` recorder](../../handoffs/deepseek-v4-1-flash/dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
is a non-invasive import hook. Review its pinned module and method names
against the installed engine. In the experiment container, place the
reviewed Python module and its `.pth` import hook in the worker Python
environment. Set `VPD_STEPLOG_DIR` to a separate allocated output directory
for each engine instance and role, for example `steplog-p` and `steplog-d`
for one instance of each role, or `steplog-p0` and `steplog-p1` for two
prefill instances. The recorder writes plain CSV files named
`steps-r<dp>-<pid>.csv`, so instances that share a directory write the
same DP rank numbers and differ only by process ID. Verify an actual `#S`
header and rank records from each worker. Use the source recorder's step
begin/finish and memory records when diagnosing a stall. Profile the
overhead of the instrumentation against the control.

Analyze the recorded scored window with explicit UTC epoch bounds, once
per instance directory and with a separate output file for each. The file
pattern matches the recorder's `.csv` files and archived `.csv.gz` copies.

```bash
python3 -I "$wiki/utils/step_log_analysis.py" "$RUN_DIR"/steplog-d/steps-r*-*.csv* \
    --role d --start "$START_EPOCH" --end "$END_EPOCH" --rank 0 --rank 1 \
    --bin-width 25 --json "$RUN_DIR/decode-step-observations.json"
python3 -I "$wiki/utils/step_log_analysis.py" "$RUN_DIR"/steplog-p/steps-r*-*.csv* \
    --role p --start "$START_EPOCH" --end "$END_EPOCH" --rank 0 --rank 1 \
    --min-prefill-tokens "$FULL_PREFILL_TOKENS" --json "$RUN_DIR/prefill-step-observations.json"
```

The analyzer reports the selected rows of each rank per process ID. It
rejects a rank whose rows from several processes overlap in time, as when
two instances share a directory, and keeps sequential processes such as a
restart.

The recorded `dt_ms` measures the interval between host calls and `cpu_ms`
measures time inside `execute_model`. Retain both, the real/dummy and
new-request classes, actual graph mode, descriptor rows, rank-local
scheduled tokens and pre-step computed context. Fit pure decode cadence
against running requests and context, and full P steps against context.
Keep the sample counts, fit residuals, R² and rank distributions. A fit
with no more samples than its intercept and predictors is unavailable,
because it reproduces any data exactly. Compare
equal request/context bins between arms and examine graph-bucket jumps.
For SGLang, recover the same quantities from the actual scheduler logs,
joining P/D or busiest-rank records on their verified time grid. A
rank-local fit and a synchronized busiest-rank fit have different scopes.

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
The decode kernel optimization workflow uses its native `decode_load_shapes` output contract for
these results. Source, graph policy and unsupported requests must remain
explicit.

For trace and host-stall attribution record each relevant evidence interval,
its boundary, cause hypotheses, contradictions, and measurement needed to
resolve uncertainty. Static input traces and unavailable GPU or server-side
evidence constrain what can be concluded.

## Examples and handoffs

- [DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline](../../handoffs/deepseek-v4-1-flash/dsv41-c320-baseline/README.md)
- [DeepSeek-V4.1-Flash C320 load and workset shapes](../../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md)
- [Per-run analysis toolkit (llsum, bneck, qseries, isl_series, jsonl_score, argdiff, extract_pd_stats)](../../handoffs/glm-5-2/analysis-toolkit/README.md)
- [Locate the binding PD stage (queue states, Little's law)](../../handoffs/glm-5-2/bottleneck-localization/README.md)
- [Reproduce the stronger reference, then gap-analyze stage by stage](../../handoffs/glm-5-2/gap-analysis-vs-reference/README.md)
- [Workload and concurrency (closed-loop AgentX)](../../handoffs/glm-5-2/workload-concurrency/README.md)
- [Muse TP4/EP4 C40 decode step diagnostic](../../handoffs/muse-spark-open/muse-tp4-decode-step-anatomy/README.md)
- [Muse TP4 C56 static EP4 matched comparison](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-operating-point/README.md)
- [Muse exact host cache LRU index removes compaction cost](../../handoffs/muse-spark-open/pdx-muse-vllm-host-tier-stalls/README.md)

- [Worker-only cache hit metric discrepancy](../../handoffs/kimi-k3/kimi-k3-cache-metric-accounting/README.md)

### Original expert experiment examples

- [DeepSeek-V4.1 Flash vLLM Engram HIP VMM placement and worker stalls](../../handoffs/deepseek-v4-1-flash/dsv41-engram-vmm-stall-repro/README.md)
- [DeepSeek-V4.1 Flash vLLM K39 score, queue and step replay](../../handoffs/deepseek-v4-1-flash/dsv41-k39-trace-step-replay/README.md)
- [DeepSeek-V4.1 Flash vLLM PD concurrency sweep with queue and cache accounting](../../handoffs/deepseek-v4-1-flash/dsv41-original-pd-queue-sweep/README.md)
- [GLM-5.2 vLLM prefill stall diagnosis from KFD queue eviction events](../../handoffs/glm-5-2/glm-vllm-kfd-eviction-event-diagnosis/README.md)
- [GLM-5.2 vLLM per-role queue and residence closure with Little's law](../../handoffs/glm-5-2/glm-vllm-rank-queue-little-law/README.md)
- [GLM-5.2 vLLM Python router tokenization CPU root-cause analysis](../../handoffs/glm-5-2/glm-vllm-router-tokenization-rca/README.md)
- [GLM-5.2 vLLM decode step-cost fit for request and context rank skew](../../handoffs/glm-5-2/glm-vllm-step-fit-and-rank-balance/README.md)
- [GLM-5.2 SGLang decode step-cost fit to rank request and context load](../../handoffs/glm-5-2/glm52-decode-rank-step-fit/README.md)
- [GLM-5.2 SGLang HCA rail conservation root-cause analysis of KV transfer loss](../../handoffs/glm-5-2/glm52-hca-rail-conservation-rca/README.md)
- [GLM-5.2 SGLang PD stage residence closure at C80 and C112](../../handoffs/glm-5-2/glm52-pd-residence-c80-c112-closure/README.md)
- [GLM-5.2 SGLang router decode token-demand balancing](../../handoffs/glm-5-2/glm52-router-decode-token-demand/README.md)
- [GLM-5.2 SGLang tokenizer process CPU saturation diagnosis](../../handoffs/glm-5-2/glm52-tokenizer-process-saturation-diagnosis/README.md)

### Qwen3.8-Flash-Next on MI455X

- [Qwen3.8-Flash-Next SGLang admission-cap binding diagnosis at client concurrency 192 on MI455X (FAST, admission 128)](../../handoffs/qwen-3-8-flash-next/qwen38-baseline-sweep/README.md)
- [Qwen3.8-Flash-Next SGLang serving binding stage per client-concurrency regime on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-concurrency-c384/README.md)
- [Qwen3.8-Flash-Next SGLang HiCache sizing on MI455X: per-GPU host-memory budget and the host pool that binds](../../handoffs/qwen-3-8-flash-next/qwen38-host-pool-memory-budget/README.md)
- [Qwen3.8-Flash-Next SGLang hybrid cache checkpoint level 3 against stranded prefix KV on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-checkpoint-level3/README.md)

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
and [decode kernel optimization workflow](../../workflows/decode-kernel-optimization/README.md).
