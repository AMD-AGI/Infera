# GLM-5.2 historical dense fp8 capacity

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `metric:kv-capacity` `metric:ttft` `model:glm-5-2` `moe:routed` `precision:fp8` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 SGLang v0.5.22 ROCm, same-node 4+4 C104, repaired #45800 production arm and explicit no-HIP RDMA transport. Both-phase target nonexpert dense online FP8. Add a distinct measured SGLang historical capacity experience under the existing route.

Original run identities: `arm-C-prod-ptpcfix-nohip C104`, `arm-C-prod-ptpcfix-densefp8 native gate`, `arm-C-prod-ptpcfix-densefp8-nohip C104`.

## Results

Target weight residency −10.9 GB/GPU, D KV capacity +7.7%, TTFT p90 9.64→7.36s (p50 4.25→3.67), throughput 53,209→53,176 flat. P full chunk 331→311ms. Interactivity p90 61.0→55.4 (~−9%); matched D step 2–5ms slower. Capacity-positive conditional experience.

Comparison: No-HIP same-node C104 baseline vs both-side dense FP8; not the earlier HIP-bottlenecked +5.3% result. A correct deployment can gain memory headroom while failing to improve the chosen max-throughput/interactivity objective.

Validation: Both-side dense online FP8 arm passed native full gate .969, lm-eval .9704 strict/.9727 flexible and AL3.63; two long-context probe artifacts and exact native answer probes retained. Independent no-HIP production gate .970, lm-eval .9682/.9689, AL3.62 establishes the transport flag compatibility.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- Exact raw per-kernel trace not needed for stated measured capacity/TTFT aggregate scope; source retains summarized trace timings and native quality gate.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-arm-C-prod-ptpcfix-densefp8-nohip.env](content/items/artifacts/001-arm-C-prod-ptpcfix-densefp8-nohip.env)
- [002-arm-C-prod-ptpcfix-densefp8.env](content/items/artifacts/002-arm-C-prod-ptpcfix-densefp8.env)
- [003-arm-C-prod-ptpcfix-nohip.env](content/items/artifacts/003-arm-C-prod-ptpcfix-nohip.env)
- [004-quark-excluded-online-fp8.diff](content/items/artifacts/004-quark-excluded-online-fp8.diff)
- [005-arm-C-prod-ptpcfix-densefp8-1104T2336.probe.jsonl.gz](content/items/artifacts/005-arm-C-prod-ptpcfix-densefp8-1104T2336.probe.jsonl.gz)
- [006-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-1-16000.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-1-16000.jsonl.gz)
- [007-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-2-100000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-2-100000.jsonl.gz)
- [008-score-densefp8-nohip-1node.txt](content/items/artifacts/008-score-densefp8-nohip-1node.txt)
- [009-score-nohip-1node-full.txt](content/items/artifacts/009-score-nohip-1node-full.txt)
