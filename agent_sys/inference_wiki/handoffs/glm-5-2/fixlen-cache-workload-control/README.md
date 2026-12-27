# Verified fixed-length workload with controlled actual cache hits

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cache` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:auxiliary` `method:workload` `model:glm-5-2` `moe:routed` `scope:aggregated` `stage:all` `workload:fixed-length`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Verified fixed-length workload with controlled actual cache hits.

## Run and environment

Optimus-AgenticBench fixed-length cache exercise, GLM-5.2-MXFP4 TP8 colocated, actual cache-hit target 0.89, two fixed-length arms ISL 74000/OSL 320 and ISL 155000/OSL 3300, concurrency 1,8,16,24.

## Results

All four p50 arms measured cache-hit 0.8898 and all four p90 arms 0.8897. Every point retained fixed input/output length behavior; seven arms completed without error and last 239/240. Actual observed cache-hit measured from server usage rather than assumed by prompt design.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Use the recorded agent-bench fixlen method with one warmed shared prefix, seeded fresh suffix per request and fixed completion length; explicit --cache-hit-rate 0.89, --arms p50,p90, --concurrency 1,8,16,24. Compare actual cached_tokens/prompt_tokens from each result against requested hit rate. Exact contributor wrapper source is identified by manifest; source code release terms not established, use original project copy where available.

## Limitations

Verified workload-generation tool and diagnostic outputs, not a throughput optimization. Do not compare different ISL/OSL arms as causal speedups.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/fixed-cache-sweep.txt)
- [Source artifact 2](content/items/result/source/r5_sweep_summary.json)
- [Source artifact 3](content/items/code/fixlen_bench.py.source.md)
