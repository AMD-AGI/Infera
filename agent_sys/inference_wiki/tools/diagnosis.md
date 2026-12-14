# Diagnose a DI throughput limit

**Tags** `scope:di` `goal:max-tput` `kind:tool` `stage:p` `stage:d` `stage:kv` `stage:router` `bottleneck:capacity` `bottleneck:kv-transfer` `bottleneck:cpu` `bottleneck:load-balance` `method:queue-analysis` `method:littles-law` `method:trace-analysis`

Use this recipe near the knee of a [optimization sweep](../workflows/serving-optimization/procedure.md). Keep two profiler-off windows with the same stack, request mix, cache treatment, routing and GPU allocation, one below the knee and one near it. Inspect the accepted request rate, length distributions, goodput, error and cancellation counts, and the TTFT and TPOT constraints before comparing stage observations. Preserve offered load, achieved client concurrency and the clocks used by each source.

## Read code before interpreting counters

1. Activate Serena for the exact engine checkout used by the container and start its supported LSP. Record the source commit, overlay diff and resolved worker configuration. Use symbol definitions and references to follow router assignment, request admission, scheduler state transitions, engine batch formation, transfer completion and metrics export. Start from the metric update site when a gauge or event name is ambiguous.
2. Build a boundary table. For each observation record the role, worker, rank, units, population, update cadence, when the timer starts and stops, and whether it is a counter, gauge or histogram. Verify whether TP peers emit duplicate values and whether data-parallel replicas own distinct requests. Preserve matching post-overlay file references.
3. Check upstream docs, blogs, PRs and issues for the connector and platform. Search by the symbol, backend and affected release, then compare its merged revision with the running image. Record any relevant fix or configuration condition in the hypothesis. [SGLang prefill path](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/prefill.py) · [SGLang decode path](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/disaggregation/decode.py) · [SGLang PD roadmap](https://github.com/sgl-project/sglang/issues/43699) · [vLLM scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) · [vLLM metrics design](https://docs.vllm.ai/en/latest/design/metrics/) · [vLLM and Mooncake](https://vllm.ai/blog/2026-05-06-mooncake-store) · [ROCm profiling case study](https://rocm.blogs.amd.com/software-tools-optimization/kernel-analysis-deep/README.html)

## Map queues to the work they represent

The following SGLang names describe common DI states. Confirm their availability, names and semantics in the deployed revision. In vLLM, start with the scheduler's waiting and running populations and the selected KV connector's telemetry. Map its admission, asynchronous KV receive and scheduling transitions in code before comparing either engine to the table. [SGLang production metrics](https://docs.sglang.io/docs/references/production_metrics) · [vLLM production metrics](https://docs.vllm.ai/en/stable/usage/metrics/) · [vLLM disaggregated prefill](https://docs.vllm.ai/en/stable/features/disagg_prefill/)

| State | What to check |
| --- | --- |
| P bootstrap and D preallocation | The same request can appear on both sides. Check D request slots, KV allocation, metadata slots and admission retries. Separate already reserved KV from KV used by active decode. |
| P waiting and prefill forward | Compare waiting requests, pending prompt tokens, hit rate with a stable token denominator, actual computed tokens and P device activity. A small number of long prefixes can dominate the time. |
| P outbound and D waiting for KV | Align request IDs and locate enqueue, copy/post, completion and poll timestamps. Under early D allocation, D's transfer queue can include upstream P wait and compute. Treat send-side wait, device or NIC bytes, and connector completion as different observations. |
| D ready and D running | Check local batch size and per-step time at a matched load. Include batch padding, context, cache pressure, graph replay and speculative acceptance. Compare the busiest replica with the median and examine retractions, failures and admission stalls. |
| Router and frontend | Compare client-side and server-side durations using matched request IDs. Check routing skew, CPU thread utilization, tokenizer and detokenizer queues, HTTP/stream handling and GPU idle gaps. |

## Calculate mean residence with Little's law

Use `W = L / λ`, where `L` is time-weighted mean occupancy in requests and `λ` is the crossing rate in requests per second for that same population and boundary. Count visits if requests can revisit a queue. Use a stable interval with enough completed observations, exclude warm-up and drain, and report loss, retry and censoring behavior. A window with growing backlog or an unknown crossing-rate denominator needs direct timing before reporting residence. Average samples with their duration weights and aggregate distinct replicas only. A histogram quantile answers a different question from mean residence. [Little's original proof](https://pubsonline.informs.org/doi/10.1287/opre.9.3.383)

With early decode preallocation, D waiting for KV can overlap P waiting
and compute. Sum residence only across disjoint states for the same
cohort. Include client think time when checking the lane count of a
closed-loop workload. If occupancy is still rising or the results do not
close against the client timeline, account for boundary-crossing visits,
missed scrapes and retries, then switch to matched request timing.

### Run the SGLang sampling and analysis tools

From the Infera checkout, use the portable tools against the deployed
SGLang metrics endpoint. Set `RUN_DIR` to a fresh directory in the task
workspace and `PREFILL_METRICS` and `DECODE_METRICS` to the two worker URL
bases. Start the sampler before measurement and include the entire scored
window in `SAMPLE_SECONDS`. The sampler appends each scrape to its TSV.
Automatic mode uses `dp_rank` when every series for a gauge includes it.
A single unlabeled series is treated as that endpoint's only exported
series for the gauge. Multiple series without DP identities require a
rank policy confirmed from the engine code and layout. For priority
scheduling, the sampler uses the aggregate series (`priority=""`) and
omits priority breakdowns. Nonfinite readings retain their rank identity
and count as missing occupancy values.

```bash
tools=agent_sys/inference_wiki/tools
python3 -I "$tools/metrics_sampler.py" \
  "$RUN_DIR/metrics.tsv" "$SAMPLE_SECONDS" 5 \
  "prefill=$PREFILL_METRICS" "decode=$DECODE_METRICS"
```

For a role with one request population replicated across its TP workers,
set `--rank-by ROLE=single` to count equal replicas once. For distinct
populations, use `--rank-by ROLE=attn_dp_rank` if the exporter includes this
label, or `ROLE=tp_rank` only when each exposed TP label maps one-to-one to
an independent request population. SGLang can omit `dp_rank` when the
replica-level DP size is one, including some attention-DP configurations.
If multiple TP ranks belong to each attention-DP group, compute the true
group identity from the effective layout or collect one representative
series per group before analyzing residence. The sampler rejects ambiguous
series and conflicting values for a shared identity. [SGLang scheduler labels](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/production_metrics.mdx) · [Missing attention-DP metrics label](https://github.com/sgl-project/sglang/issues/47409)

After the run, use the UTC date/start/end of a single-day scored interval.
The historical GLM-5.2 workflow used completed, successful requests
divided by scored seconds as its common rate after checking that the
included stages describe that population. Use `VISITS_PER_SECOND` from
that matched population. This tool assumes nearly regular, complete
per-rank observations and one rate shared by its reported gauges. It
checks each scrape against the role's stable population, using the union
of ranks seen in the role's queue gauges in the scored window by default.
Supply `--expect-ranks ROLE=0,1,...` from the launch to detect ranks that
never appear. A missing gauge or incomplete scrape is recorded explicitly.
A recorded or declared role with no usable queue estimates in the window
makes the command fail, even when the other role has data. Check regularity,
missing scrapes and gauge update sites.
If a queue serves a different cohort or permits revisits, use the
boundary-specific crossing rate and time-weighted occupancy instead.

```bash
python3 -I "$tools/residence.py" "$RUN_DIR/metrics.tsv" \
  "$UTC_DATE" "$UTC_START" "$UTC_END" "$VISITS_PER_SECOND"
```

For example, append `--expect-ranks prefill=0 --expect-ranks decode=0,1`
when the reviewed mapping identifies one prefill and two decode populations.

Keep the sample window, valid-completion count, actual series and rejected
samples with the decision record. Use endpoint-scoped captures if multiple
replicas expose independent populations. Compare client E2E minus TTFT
against the D running estimate where both spans cover the same work, and
classify significant residuals using request traces and resource evidence.
[Portable sampler](metrics_sampler.py) · [Portable residence tool](residence.py) · [Historical source and analysis context](../handoffs/_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md)

### Check the archived GLM-5.2 result

In the same-node P4D4 SGLang v0.5.21 record, warm C40 reached 1.181
requests/s. D running residence was 12.14 s, within 0.16 s of client
`E2E - TTFT`, or `17.60 - 5.30 = 12.30 s`. That rate and residence imply
about 14.34 requests in D running. C44 warm reached 1.207 requests/s.
D running residence was 11.78 s, within 0.14 s of `20.66 - 9.02 = 11.64 s`,
while D waiting-for-KV grew from 4.47 s to 8.35 s. Recompute the closure
and implied occupancy on the published table with Python 3.

```bash
python3 - <<'PY'
rows = [
    ("warm C40", 1.181, 5.30, 17.60, 12.14),
    ("warm C44", 1.207, 9.02, 20.66, 11.78),
]
for label, rate, ttft, e2e, residence in rows:
    closure = residence - (e2e - ttft)
    print(f"{label}: implied D running={rate * residence:.2f} requests, closure={closure:+.2f} s")
PY
```

The archive includes the stage estimates and client timings. Raw scrapes
and individual requests for these rows stay with the historical record.
The separate C44/C48/C52 comparison in the archive shows P waiting rising
from 2.01 to 3.55 to 5.15 s and P outbound residence from 4.54 to 6.52 to
8.23 s, with D running near 12–13 s and D preallocation 0–0.02 s. That
points upstream of decode at those operating points. Isolate P compute,
packing and transfer with both request timings and actual rail bytes.
[Archived closure table](../handoffs/_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md#littles-law-residence-and-closure-tool-agnostic) · [Mooncake and rail diagnostic](rdma.md)

## Translate signals into one test

| Observation near the knee | Discriminating test |
| --- | --- |
| P queue grows while D has room | Compare matched P forward steps and prefix-hit/miss cohorts. Try one prefill budget, cache or parallelism change after locating compute or capacity pressure. |
| P outbound and D transfer rise together | Measure transport bytes, completion, retries and link utilization. Test a connector or transport change against the same P/D workload. |
| D preallocation and P bootstrap rise | Perturb just D's safe KV or admission budget. Check allocation, running batch, retractions and output quality before increasing concurrency. |
| D is continuously busy with slow matched steps | Take a bounded decode profile, and load the [kernel workflow](kernel-forge.md) if a stable operator dominates. |
| Idle GPU gaps coincide with host spans | Correlate scheduler, tokenizer, driver, graph and device timestamps. Test one host-path lever with the same rank and request mix. |
| Aggregate activity looks healthy and a few ranks queue | Compare each rank's batch, length and cache distributions. Test one routing, batching or parallelism lever, with a readout of the slowest rank and client tails. |

Read timeline lanes by request, phase, rank and stream. Report per-step critical span or time unions alongside summed kernel time, which can include overlap. Cross-host correlation requires a verified clock reference or matched request sequence. Keep unsupported hypotheses in the ledger and choose the next test from [optimization paths](../graph/paths/README.md).

## Confirm the limiter before optimizing it

1. Record the earliest sustained queue and its downstream population at
   both operating points, per replica. Write a candidate and a rival
   explanation with a prediction for each.
2. Corroborate the diagnosis with an independent resource observation.
   Examples include D KV occupancy and per-rank admission, the busiest
   rank's matched-load step time, a runnable frontend thread plus device
   idle spans, or measured NIC bytes and transfer completion. A backlog
   alone gives a candidate.
3. Change one variable that should move the suspected limit. Test a
   controlled prefill or decode capacity arm, adjust the P:D ratio, or
   take one load step while holding the workload contract fixed. Compare
   the expected queue shift and the admissible throughput and latency
   movement. Use the [decision graph](../graph/README.md) for the rival
   hypotheses, intervention and source controls.
4. Re-bracket and localize again after any effective layout, budget or
   step-time change. Archive the observations, measured controls,
   counterexamples and next hypothesis in the [experiment loop](../workflows/serving-optimization/procedure.md#5-repeat-the-experiment-and-optimization-loop).

## Analyze an original optimization record

Use the same [four-step queue analysis](../handoffs/_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md)
that drove the historical decisions. The [bundled toolkit](../handoffs/_pd-archive/assets/handbook/tools/README.md)
accepts SGLang log windows and AgentX result records. Use `argdiff.py`
to check that the comparison arms differ only as intended. Use
`llsum.py` for a common score row, `bneckw.py` to match measurement
windows, and `qseries.py` to see which rank and state begins to accumulate.
Use explicit role/rank filters and validate expected row counts. Changing
the engine revision or log schema can change interpretation.

The source history moved through different limiting stages after successful
investigations. A mean queue table gives a starting diagnosis. For the
DCP branch, time spent inside the sender pack function was the decisive
evidence. For demand routing, rank-local running load and prealloc showed
which pool was saturated. Compare with the
[original transitions](../handoffs/_pd-archive/assets/handbook/handoffs/bottleneck-history/README.md)
and carry opposing diagnoses into the
[next experiment](../workflows/serving-optimization/procedure.md#5-repeat-the-experiment-and-optimization-loop).
