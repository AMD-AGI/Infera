# Exact split-buffer sparse MLA operator measurement

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:sparse-mla` `main_propose:inprocess` `method:cache` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:di` `stage:d`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/operator_workset_extraction/README.md).

## Purpose

Exact split-buffer sparse MLA operator measurement.

## Run and environment

GLM-5.2 gfx950 sparse MLA production-shaped large KV pool. Compare incumbent global-load path and complementary masked buffer-loads over two sub-2GiB views, merged with bitwise OR.

## Results

Original microbench 60.6–61.0→56.8–57.3 us (−6–7%) bitwise equal. Later 4.09M pool all cases bitwise equal, 60/72/88/96-row times 38.6→36.7,47.2→43.5,60.9→57.3,61.6→57.7 us. The source called this a partial operator gain only; most of the gap to compact-pool performance remained.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Measure the production large-pool shape and dispatch. Compare the split-view masked buffer-load implementation recorded in the source with an unchanged reference and require bitwise output equality. Preserve physical row/addressing, pool size and mask semantics; reproduce the recorded cases before timing any alternative.

## Limitations

Operator-only timing, never deployed end-to-end. The approach did not close the full production gap. Do not infer a serving gain or general reduction of required KV capacity.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/split-buffer-comparison.txt)
