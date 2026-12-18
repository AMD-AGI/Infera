# Muse Spark Open on SGLang and vLLM

**Tags** `scope:aggregated` `goal:max-tput` `kind:index` `stage:p` `stage:d` `engine:sglang` `engine:vllm` `hardware:mi355x` `model:muse-spark-open` `arch:moe` `arch:swa` `workload:agentic` `bottleneck:capacity` `bottleneck:cpu` `bottleneck:scheduling` `bottleneck:correctness` `method:concurrency-sweep` `method:experiment-review` `method:ab-testing` `method:prefix-reuse` `attention:swa` `attention:full` `moe:routed` `main-kernel:mxfp4-moe` `main-kernel:dense-gemm` `main-kernel:full-attention`

These source handoffs follow one closed-loop Muse workload across two
colocated TP4/EP4 stacks on four MI355X GPUs. They are a worked example
of selecting the next experiment when cache, prefill execution and host
scheduling produce similar throughput symptoms. Rerun the corresponding
checks in your PD topology when using the methods in disaggregated serving.

Enter the [decision graph](../../../../README.md) at SWA reuse or a
host-side stall. From the Infera checkout:

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag model:muse-spark-open
python3 agent_sys/inference_wiki/utils/route.py causes --tag model:muse-spark-open
python3 agent_sys/inference_wiki/utils/route.py candidates --tag model:muse-spark-open
```

Use the [comparison inventory](../../paths/other-attempts.md#muse-sglang-tp4)
for the remaining controls and the [Web report](web-report.md) to replay
the two public operating points and render their comparison.
The source's C40 decode and prefill breakdown also records full attention,
MXFP4 MoE and dense GEMM. Recheck their share on the candidate stack before
selecting a kernel experiment.
[Muse phase breakdown](../../../../../handoffs/_pd-archive/assets/handbook/handoffs/case-muse-agentx-colocated/README.md)

## 1. Set independent anchors

Start with the [public InferenceX C40 and C58 sweep](../../../../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md).
Its source rows give 48,417.84 and 57,685.76 total tok/s/GPU, a 19.14% change.
Output rate moved 335.99 → 426.25 tok/s/GPU, p90 TTFT moved 2.41 → 5.28 s,
and p90 normalized interactivity moved 37.04 → 23.44. Both reported one
dropped error. The workflows used the same public image and matched model,
trace and TP4/EP4 serving class. Concurrency, FOOWW and scratch-reclaim
overrides varied. There is one row per point, and workload-quality evidence
is absent. Record this as operating-point evidence, with the latency cost.

Keep the local SGLang static-EP4 C58 result, **57,571.80 tok/s/GPU** across
two runs, as a separate historical anchor. The vLLM records used a preview
stack, DSpark and synthetic acceptance 4.05. Use the engines' effective
images, acceptance mode, hardware assignment and scored output work when
relating them. The observed difference between two engine stacks
identifies an investigation target. [vLLM case and recorded boundaries](../../../../../handoffs/muse-spark-open/pdx-case-muse-agentx-vllm/README.md)

## 2. Experiment, diagnose, and change the operating point

| Question and test | Source result | Decision |
| --- | --- | --- |
| Is added concurrency useful with cache behavior fixed? Compare cache-off C40 and C56. | 47,995.10 → 45,528.00 tok/s/GPU (−5.14%). Both points had FOOWW off. | Inspect scored-window prefix hits, reusable context and per-stage throughput before assuming a generic scheduler scaling loss. |
| Will recovering SWA reuse move the knee? Toggle FOOWW at a fixed C56 with match statistics. | 34,316.60 → 51,685.60 (+50.61%) in a same-node 900 s screen with two warmups per lane. Following official FOOWW C56 baselines averaged ~56.09k. | Retest over the official measurement window, then re-sweep. The short screen has its own control. |
| At what load does the new stack fail? Re-sweep C56/C58 and inspect C60 SPF. | Static EP4 C56 56,669.80 → C58 57,571.80 (+1.59%, two C58 runs). With FOOWW, a separate C60 SPF point dropped 56,200.10 → 42,541.80 with lower mean context and long early turns waiting. | Preserve the C58 throughput point and compare policy at fixed load for a latency-sensitive objective. Consider early-turn starvation a hypothesis. |
| Is the high-chunk drop caused by the Ulysses pipeline? At C58 and chunk 18,432, toggle only the pipeline on the same node. | 31,457.88 → 57,346.01 (+82.29%, one run per arm). The 188 scored gaps of at least 5 s became zero. Instrumentation also saw a lower-score run and can add overhead. | Keep the pipeline-stall explanation for that pair. Verify a replicated baseline-chunk arm before adopting the launch policy. |
| Does removing pipeline stalls rule out other collapse? Inspect a pipeline-off base-chunk repeat. | 57,807.79 → 47,793.43 in different runs (−17.32%). The latter had low input sequence length and no gap at least 5 s. | Recheck admission age, long first turns, cache-hit distribution and input/output token mix. Preserve this as a separate failure mode. |

The original controls, regime notes and result bounds are in the
[cache/concurrency handoff](../../../../../handoffs/muse-spark-open/pdx-muse-tp4-c58-operating-point/README.md)
and [prefill pipeline handoff](../../../../../handoffs/muse-spark-open/pdx-muse-tp4-prefill-pipeline/README.md).
The source also records FCFS, HRRN, LPM and dfs-weight as unsuccessful
attempts to improve the useful envelope.

## 3. Separate capacity, exact work, and approximate work on the port

The vLLM team's no-host C58 arm scored 7,901.0 versus 45,529.0 with a
1 TiB host tier (+476.24%). Both arms used the same node and C58 contract
on opposite GPU halves. Treat this as a strong directional capacity signal
on that serving shape. Inspect prompt recomputation and cache allocations
before spending the next round on kernels. [vLLM port timeline and constraints](../../../../../handoffs/muse-spark-open/pdx-case-muse-agentx-vllm/README.md)

| Decision | Evidence and control | When to move on |
| --- | --- | --- |
| Choose an effective prefill cap before editing the kernel path. | A 32k cap regressed. The 8,192-cap r24 controls averaged 47,469.35 at C58. The +4.01% step against the r7 family spans nodes and diagnostic variants. | Confirm effective scheduler arguments, compare the cap against a clean same-node reference, and collect the prefill cost per token. |
| Is the host metadata copy exposing scheduler delay? Isolate exthost with the 8,192 cap. | r28 51,516.70 versus two r24 controls averaging 47,469.35, +8.53%. Same node and GPU half, one candidate. Patch tests established exactness for the exercised all-SWA builder path. | Keep this as a scoped-exact comparison reference. Verify the active builder before carrying the change into a new image and rerun the full quality gate with real acceptance. |
| Can a missing SWA window be recovered by replay? Run AB/BA against the matched r28 controls on one half, C58 and 1 TiB host KV. | 49,707.91 → 54,003.67 (+8.64%, two runs per arm). Controlled short probes saw KL up to 0.025, with top-1 unchanged for six cases. An exact host-only test had a recompute storm and was inconclusive. | Keep approximate performance in a separate lane. Revisit eviction and lookup for each SWA group when exactness is a hard constraint. |
| Can the LRU fix explain general throughput changes? Measure exposed GPU idle and instrument the compaction candidate. | One scored hour had 318.8 s exposed idle. Exact-order splitting removed 54 compactions taking 110.6 s in the paired baseline, with a small +2.77% instrumented rate change. A GC bundle lost 2.30%. A repeat of the same configuration moved 40.16k → 51.39k after a cache recompute storm disappeared. | Keep the demonstrated stall removal, treat the throughput movement as within observed variability, and recover the recompute-storm mechanism separately. |

Sources are the [exact prefill handoff](../../../../../handoffs/muse-spark-open/pdx-muse-vllm-exact-prefill/README.md),
[approximate SWA replay handoff](../../../../../handoffs/muse-spark-open/pdx-muse-vllm-swa-replay/README.md)
and [host-tier stalls handoff](../../../../../handoffs/muse-spark-open/pdx-muse-vllm-host-tier-stalls/README.md).
The archived comparisons distinguish the uninstrumented r28 from the AB/BA
r28 controls. The separate historical 51,516.70 → 54,003.67 milestone line
uses different nodes and correctness scopes. The matched replay estimate
uses 49,707.91 as its baseline.

## 4. Transfer the diagnosis to PD

- Reuse the fixed-load cache-on/off comparison, followed by a re-sweep on
  the accepted setting. In PD, measure the rank-local prefix and host
  residency on P, the router's affinity memory and the actual reuse
  following transfer on D. These are distinct points where a high reported
  hit rate can fail to reduce work. [Router affinity handoff](../../../../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/README.md)
- Reuse the pause isolation and wrong-cause check. Compare long host gaps,
  queue age, step time and scored request mix in aligned windows, then ask
  whether the service stage actually moved. Ulysses, the all-SWA builder,
  FOOWW and vLLM host replay are stack-specific interventions whose activation
  must be proved at the pinned version. [Diagnosis procedure](../../../../../utils/diagnosis.md)
- Keep comparator classes and acceptance modes explicit in the scorecard.
  Use matched A/B for a causal estimate, operating-point comparisons for a
  measured envelope, and synthetic acceptance for timing. Re-measure the
  original goodput/latency gates before accepting a new best.
  [Serving optimization loop](../../../../../workflows/serving-optimization/procedure.md)

Replay each source record locally with `./items/command` from its
`content/` directory. The [experiment-review task](../../../../../tasks/agentx_experiment_review/README.md)
runs the same original validators and publishes a new evidence handoff for
your own runs. The included public C40/C58 benchmark aggregates can also
be read directly. Other source run tables retain their original reported
values and hashes alongside the site's archival dependency boundaries.
