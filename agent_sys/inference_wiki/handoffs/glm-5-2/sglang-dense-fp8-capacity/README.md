# SGLang target-layer online FP8 capacity comparison

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:quantization` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

SGLang target-layer online FP8 capacity comparison.

## Run and environment

GLM-5.2 MXFP4 SGLang, same-node C104 no-HIP. Target nonexpert BF16 linear layers quantized online per-channel FP8; draft model retains its original format. Separate native output gate and simulated throughput comparison.

## Results

Decode weights reduced 10.9 GB/GPU and KV capacity increased 7.7%. Native correctness .969, full lm-eval .9704/.9727, real acceptance 3.63. Serving score 53,176 versus 53,209 on no-HIP baseline (flat).

[Structured evidence](content/items/result/summary.json).

## Reproduction

Use the recorded target-layer allowlist, quark change and online-scale dtype handling. Confirm intended dense FP8 dispatch and exclude draft layers. Compare pre/post weight and KV sizes, native GSM8K and real acceptance; separately measure target serving throughput.

## Limitations

Validated memory/capacity improvement. On this SGLang workload no measured throughput uplift: at the same C104 load interactivity p90 fell 61.0→55.4 while TTFT p90 fell 9.64→7.36 s, and the source found no benefit in the current form; activation quantization and small-M bandwidth limit the benefit. Do not inherit vLLM paired performance or early HIP-bottleneck comparison.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/capacity-native-gate.txt)
- [Source artifact 2](content/items/result/source/score-densefp8-nohip-1node.txt)
- [Source artifact 3](content/items/code/quark-excluded-online-fp8.diff)
