# Muse public C40 and C58 sweep evidence

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:moe` `attention:full` `attention:swa` `engine:sglang` `goal:max-tput` `hardware:mi355x` `layout:aggregated` `method:experiment-review` `method:reporting` `method:sweep` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Archived record](record.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

The recorded sweep reports throughput movement and the associated TTFT and interactivity measurements. C40 to C58 improved total throughput by 19.14% across two sweep runs. Those workloads had different concurrency and some different serving overrides, so the record supports an operating-point comparison. Model quality was unmeasured. The experiment itself used colocated serving. The assessment method transfers to both colocated and PD runs.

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
