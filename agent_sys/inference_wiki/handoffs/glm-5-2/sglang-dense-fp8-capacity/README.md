# SGLang target-layer online FP8 capacity comparison

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:quantization` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

SGLang target-layer online FP8 capacity comparison.

## Run and environment

GLM-5.2 MXFP4 SGLang, same-node C104 no-HIP. Target nonexpert BF16 linear layers quantized online per-channel FP8; draft model retains its original format. Separate native output gate and simulated throughput comparison.

### Additional run details

`arm-C-prod-ptpcfix-nohip C104`, `arm-C-prod-ptpcfix-densefp8 native gate`, `arm-C-prod-ptpcfix-densefp8-nohip C104`.

## Results

Decode weights reduced 10.9 GB/GPU and KV capacity increased 7.7%. Native correctness .969, full lm-eval .9704/.9727, real acceptance 3.63. Serving score 53,176 versus 53,209 on no-HIP baseline (flat).

[Structured evidence](content/items/result/summary.json).

### Additional checks

At C104 the same-node no-HIP TTFT p90 fell from 9.64 to 7.36 s and p50 from 4.25 to 3.67 s. P full chunks fell from 331 to 311 ms. The matched decode step increased by 2–5 ms and interactivity p90 fell from 61.0 to 55.4.

## Reproduction

Use the recorded target-layer allowlist, quark change and online-scale dtype handling. Confirm intended dense FP8 dispatch and exclude draft layers. Compare pre/post weight and KV sizes, native GSM8K and real acceptance; separately measure target serving throughput.

### Additional replay inputs

Compare the two no-HIP C104 arms with the same draft path. Verify weight residency, KV capacity, matched D step and the independent native output gates.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `no run dir in ${WIKI_PATH_001}` | [008-score-densefp8-nohip-1node.txt](content/items/artifacts/008-score-densefp8-nohip-1node.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-05 08:30:35 .. 2026-11-05 09:30:35` | [009-score-nohip-1node-full.txt](content/items/artifacts/009-score-nohip-1node-full.txt) (line 1) |

## Limitations

Validated memory/capacity improvement. On this SGLang workload no measured throughput uplift: at the same C104 load interactivity p90 fell 61.0→55.4 while TTFT p90 fell 9.64→7.36 s, and the source found no benefit in the current form; activation quantization and small-M bandwidth limit the benefit. Do not inherit vLLM paired performance or early HIP-bottleneck comparison.

### Additional scope limits

The score stayed flat and D interactivity fell. The earlier HIP-bottlenecked case is not the matched comparison.

Exact raw per-kernel trace not needed for stated measured capacity/TTFT aggregate scope; source retains summarized trace timings and native quality gate.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/capacity-native-gate.txt)
- [Source artifact 2](content/items/result/source/score-densefp8-nohip-1node.txt): the candidate arm's score file. At the source it holds only a 'no run dir' message and no score. The candidate values (53,176 tok/s/GPU, interactivity p90 55.4, TTFT p90 7.36 s) are in Source artifact 1, from RESULT.zh-CN.md line 430.
- [Source artifact 3](content/items/code/quark-excluded-online-fp8.diff)

### Additional measurements and inputs

- [Recorded result and validation scope](content/result.json)
- [001-arm-C-prod-ptpcfix-densefp8-nohip.env](content/items/artifacts/001-arm-C-prod-ptpcfix-densefp8-nohip.env)
- [002-arm-C-prod-ptpcfix-densefp8.env](content/items/artifacts/002-arm-C-prod-ptpcfix-densefp8.env)
- [glm52-mooncake-same-node-rdma-loopback/005-arm-C-prod-ptpcfix-nohip.env](../glm52-mooncake-same-node-rdma-loopback/content/items/artifacts/005-arm-C-prod-ptpcfix-nohip.env)
- [quark-excluded-online-fp8.diff](content/items/code/quark-excluded-online-fp8.diff)
- [005-arm-C-prod-ptpcfix-densefp8-1104T2336.probe.jsonl.gz](content/items/artifacts/005-arm-C-prod-ptpcfix-densefp8-1104T2336.probe.jsonl.gz)
- [006-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-1-16000.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-1-16000.jsonl.gz)
- [007-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-2-100000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-densefp8-1104T2336.longctx-2-100000.jsonl.gz)
- [008-score-densefp8-nohip-1node.txt](content/items/artifacts/008-score-densefp8-nohip-1node.txt): the same empty candidate score file with its path parameterized; it records no score.
- [009-score-nohip-1node-full.txt](content/items/artifacts/009-score-nohip-1node-full.txt)
