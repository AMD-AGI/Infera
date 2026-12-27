# Historical PP host-eviction headroom comparison

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cache` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:cache` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Historical PP host-eviction headroom comparison.

## Run and environment

GLM-5.2 SGLang v0522-fdbafb60, corrected PP4 prefill + DPA4 cross-node C104 setup on MI355X; 3600 s synthetic K3 AL 2.99 score. Native capped-device-pool gate designed to trigger actual eviction.

## Results

E1 evict headroom 512K: c104-1027T2133 49,807 and c104-1028T0204 49,631, mean 49,719 versus v3 48,360 (+2.8%). Evictions/step 1.16→0.11, prefill cadence p50 380→328 ms. Capped native output gate: smoke 6/6, needles 63/64, long math 62/63, clean long content, probe .975 with 4 garbles; original strict zero-garble gate failed. Same capped control without E1 had 4 garbles and .965, identical clean long-context regime, so source concludes no added error.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Start from corrected v3 historical prefill. Use the original evict-headroom.patch and tested 512K setting. Capture actual eviction count, sync waits, PP stage cadence, queue occupancy and scored windows. Use the deliberately constrained pool native gate to exercise the path and compare the same capped control; normal accuracy suite can avoid eviction entirely.

## Limitations

Positive historical comparison under the exact v0.5.22 write-back-fence bottleneck, with baseline-shared native gate limitation. Later SGLang main after #46930 had busy GPU and no serving gain; #50469 made the older workaround moot. Do not treat this as generic main-branch tuning or claim strict native stack qualification.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/E1-gate-scope.txt)
- [Source artifact 2](content/items/result/source/run-llr37-v3-evict512k-c104.txt)
- [Source artifact 3](content/items/result/source/run-llr37-v3-evict512k-r2-c104.txt)
- [Source artifact 4](content/items/code/evict-headroom.patch)
