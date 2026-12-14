# Muse public C40 and C58 sweep evidence

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e` `scope:aggregated` `goal:max-tput` `stage:all` `engine:sglang` `hardware:mi355x` `model:muse-spark-open` `arch:moe` `workload:agentic` `method:sweep` `method:experiment-review` `method:reporting`

**Primary evidence** [Archived record](record.md)

## Purpose

Use the handoff when a campaign needs to report both a throughput movement and the cost in TTFT or interactivity. C40 to C58 improved total throughput by 19.14% across two sweep runs. Those workloads had different concurrency and some different serving overrides, so the record supports an operating-point comparison. Model quality was unmeasured. The experiment itself used colocated serving. The assessment method transfers to both colocated and PD runs.

## Run and environment

- [Recorded environment](content/items/env/environment.md)

## Results

- [Recorded result](content/items/result/summary.json)

## Reproduction

- [Archived command](content/items/command)

## Limitations

## Evidence

- [Primary evidence record](record.md)
- [Related archive copy 1](content/README.md)
