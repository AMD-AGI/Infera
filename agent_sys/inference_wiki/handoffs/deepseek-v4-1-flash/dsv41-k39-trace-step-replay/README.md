# DeepSeek-V4.1 Flash vLLM K39 score, queue and step replay

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:littles-law` `method:queue-analysis` `method:trace-analysis` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Exact score replay](content/score-replay.json)

**Producing task** [Trace analysis](../../../tasks/trace-analysis/README.md) and [queue residence](../../../tasks/queue-residence/README.md).

## Purpose

Replay the actual completed K39/C1152 serving run's request accounting, PD aggregate residence and per-rank step-cadence observations. Demonstrate the output of the reusable diagnosis procedure on historical source data.

## Run and environment

The original Dec 5, 2026 vLLM 1P1D deployment uses P DP2 TP1 and D DP2 TP1 on four MI355X GPUs. AgentX used simulated acceptance 2.43. Native output checks were separate. The actual server export window is 12:16:58.019–13:17:38.019 UTC (3640 s). The official client score duration is 3629.945160192 s. See the [serving Handoff](../dsv41-k39-f05-serving/README.md) for its configuration, original declared gates and output artifacts. This cluster B repetition measured 820,846 tok/s/GPU and is distinct from the earlier cluster A K39 result.

## Results

- The retained 95,475 successful profiling records reproduce 11,829,343,212 input and 89,164,446 output tokens exactly. Dividing by the official client duration and four GPUs yields 820,846.261584403 tok/s/GPU. The server-window end-cohort rate is 818,578.82 tok/s/GPU.
- The direct P queue mean occupancy and crossing count rate yield 4.814 s residence versus the pooled worker histogram mean 4.615 s. D running residence is 28.917 s versus 28.851 s. The source exporter/server and client populations retain their distinct boundaries.
- The pure D per-rank fit has 42,770 and 42,867 matched steps. Intercepts are 22.91/22.86 ms, request coefficients 0.1313/0.1351 ms per request, and R² 0.857/0.909. The context coefficient is conditional on the other predictor; read the actual fit residuals and sampled load range. Full P-step subsets retain 6,825/6,863 samples and their own context fits. Each host cadence/execute duration and graph-mode population is recorded separately.

## Reproduction

Before running `sh content/replay.sh`, set `TMPDIR` to an existing writable task scratch directory. The replay joins the request and step members there under their original logical names and releases these temporary inputs on exit. It writes the regenerated reports to a new directory under `TMPDIR`, compares each byte for byte with the retained report of the same name in `content/`, and exits non-zero on any difference. The retained reports are not modified.

Each numbered set represents one logical stream. Concatenate the gzip members in numeric order before parsing. For example, from this directory run `gzip -dc content/profiled-requests.jsonl.part*.gz` to stream the first set to stdout. [SOURCE.json](SOURCE.json) records the ordered paths, compressed member digests and SHA-256 of the unpacked projection.

From this Handoff directory run `sh content/replay.sh`. It uses the retained request projection, source score boundary and the serving Handoff's original server metrics and step logs. The original [step recorder](content/items/instrumentation/vpd_steplog.py) and [.pth import hook](content/items/instrumentation/vpd_steplog.pth) document the actual capture format. The replay itself is CPU-only.

## Limitations

The request projection contains all successful original profiling CSV rows and excludes payloads and conversation identities. The original source CSV already selected successful records; cancelled server-tail work remains visible only through the relevant server/benchmark counters. One invalid TTFT interval is excluded from latency estimates. Device execution time, host cadence and output TPOT have distinct meanings. These observations describe the K39 configuration and do not establish an independent new GPU result.

## Evidence

- [Source file digests and projection method](SOURCE.json)
- [Original score boundary](content/score-boundary.json)
- Projected request records (gzip parts) [01](content/profiled-requests.jsonl.part001-of-007.gz) [02](content/profiled-requests.jsonl.part002-of-007.gz) [03](content/profiled-requests.jsonl.part003-of-007.gz) [04](content/profiled-requests.jsonl.part004-of-007.gz) [05](content/profiled-requests.jsonl.part005-of-007.gz) [06](content/profiled-requests.jsonl.part006-of-007.gz) [07](content/profiled-requests.jsonl.part007-of-007.gz)
- [CPU replay](content/replay.sh)
- [Exact score arithmetic](content/score-replay.json)
- [Request observations](content/trace-observations.json)
- [Queue observations](content/queue-observations.json)
- [P step observations](content/p-step-observations.json)
- [D step observations](content/d-step-observations.json)
