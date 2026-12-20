# DeepSeek-V4.1 Flash vLLM K39 score, queue and step replay

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `scope:di` `goal:max-tput` `model:deepseek-v4-1-flash` `attention:swa` `attention:csa2` `moe:routed` `engine:vllm` `hardware:mi355x` `stage:p` `stage:d` `workload:agentic` `evidence:historical` `method:queue-residence` `method:step-analysis`

**Primary evidence** [Exact score replay](content/score-replay.json)

**Producing task** [Trace analysis](../../../tasks/trace-analysis/README.md) and [queue residence](../../../tasks/queue-residence/README.md).

## Purpose

Replay the actual completed K39/C1152 serving run's request accounting, PD aggregate residence and per-rank step-cadence observations. Demonstrate the output of the reusable diagnosis procedure on historical source data.

## Run and environment

The original Dec 5, 2026 vLLM 1P1D deployment uses P DP2 TP1 and D DP2 TP1 on four MI355X GPUs. The actual server export window is 12:16:58.019–13:17:38.019 UTC (3640 s). The official client score duration is 3629.945160192 s. See the [serving Handoff](../llying-dsv41-k39-f05-serving/README.md) for its configuration, original declared gates and output artifacts. This AUS repetition measured 820,846 tok/s/GPU and is distinct from the earlier Crusoe K39 result.

## Results

- The retained 95,475 successful profiling records reproduce 11,829,343,212 input and 89,164,446 output tokens exactly. Dividing by the official client duration and four GPUs yields 820,846.261584403 tok/s/GPU. The server-window end-cohort rate is 818,578.82 tok/s/GPU.
- The direct P queue mean occupancy and crossing count rate yield 4.814 s residence versus the pooled worker histogram mean 4.615 s. D running residence is 28.917 s versus 28.851 s. The source exporter/server and client populations retain their distinct boundaries.
- The pure D per-rank fit has 42,770 and 42,867 matched steps. Intercepts are 22.91/22.86 ms, request coefficients 0.1313/0.1351 ms per request, and R² 0.857/0.909. The context coefficient is conditional on the other predictor; read the actual fit residuals and sampled load range. Full P-step subsets retain 6,825/6,863 samples and their own context fits. Each host cadence/execute duration and graph-mode population is recorded separately.

## Reproduction

From this Handoff directory run `sh content/replay.sh`. It uses the retained request projection, source score boundary and the serving Handoff's original server metrics and step logs. The original [step recorder](content/items/instrumentation/vpd_steplog.py) and [.pth import hook](content/items/instrumentation/vpd_steplog.pth) document the actual capture format. The replay itself is CPU-only.

## Limitations

The request projection contains all successful original profiling CSV rows and excludes payloads and conversation identities. The original source CSV already selected successful records; cancelled server-tail work remains visible only through the relevant server/benchmark counters. One invalid TTFT interval is excluded from latency estimates. Device execution time, host cadence and output TPOT have distinct meanings. These observations describe the K39 configuration and do not establish an independent new GPU result.

## Evidence

- [Source file digests and projection method](SOURCE.json)
- [Original score boundary](content/score-boundary.json)
- [Projected request records](content/profiled-requests.jsonl.gz)
- [CPU replay](content/replay.sh)
- [Exact score arithmetic](content/score-replay.json)
- [Request observations](content/trace-observations.json)
- [Queue observations](content/queue-observations.json)
- [P step observations](content/p-step-observations.json)
- [D step observations](content/d-step-observations.json)
