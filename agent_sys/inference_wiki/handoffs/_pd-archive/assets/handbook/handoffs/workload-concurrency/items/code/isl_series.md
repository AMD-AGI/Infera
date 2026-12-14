# isl_series.py - time-bucketed ISL / OSL of the scored (profiling) requests

What: reads AIPerf's per-request export (`profile_export.jsonl` of an AgentX run), keeps records with
`metadata.benchmark_phase == "profiling"`, buckets them by request start (default 10 min) and prints count, mean ISL,
p90 ISL, mean output tokens and the sum of ISL started per bucket.

Why: on multi-turn agentic traces the context grows through the hour (GLM-5.2 llr24 C96: ISL mean 104,941 in the first
10 min, 166,027 in the last 10 min), so whole-run averages hide the late-run capacity limit and the mix drift between
runs. Read it next to the time-bucketed decode running / KV usage / prefill batch-rate series from the server logs
(child `concurrency-sweep`, `items/code/bneck_prealloc.py`).

How: `python3 -I isl_series.py ${RUN_DIR}/aiperf_artifacts/profile_export.jsonl 10`

Copied unchanged from the GLM-5.2 c96-bottleneck pack-up (only the docstring was edited).
