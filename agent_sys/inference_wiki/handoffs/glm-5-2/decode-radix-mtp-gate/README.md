# Decode radix reuse with EAGLE and native accuracy checks

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cache` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:cache` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:kv` `stage:router` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Decode radix reuse with EAGLE and native accuracy checks.

## Run and environment

GLM-5.2, two MI355X nodes with TP4/DP4 DPA on each leg, EAGLE 5/1/6, CAR disabled, prefill HiCache, chunk 8192/rank, fp8 KV page 64, SGLang v0.5.19-derived image nextnfix-hicache-decrad. Actual output gates use native acceptance.

## Results

Stock decode radix+MTP rejected; patched startup enabled radix and KV events, and the router subscribed to all four decode DP ranks. Two real-output GSM8K (1319 prompts, concurrency 64) strict 0.9682 random few-shot and 0.9757 fixed few-shot; 95.1% of fixed few-shot requests reused a decode prefix. Router cache probe hit 169/170 blocks on second request and zero after decode-only flush; all semantic probe answers correct.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Apply the original SGLang EAGLE topk=1 decode-radix permission and Infera wrapper/harness flags. Set SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1 on decode and enable KV events; verify actual engine dispatch and router subscriptions. Run original gate_probe and InferenceX full native GSM8K both random/fixed few-shot.

## Limitations

Raw initial probe pass=false on token-exact prefix equality only; even two no-reuse controls differed across DP ranks, semantic answers were correct, and full GSM8K passed threshold. No bitwise identity claim. Compatibility and accuracy gates only; single-run serving comparisons established no throughput gain and are not retained.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/native-gates.txt)
- [Source artifact 2](content/items/result/source/b-gate.json)
- [Source artifact 3](content/items/result/source/gsm8k-random.json)
- [Source artifact 4](content/items/result/source/gsm8k-fixed.json)
- [Source artifact 5](content/items/code/01-sglang-decode-radix-allow-eagle.patch)
- [Source artifact 6](content/items/code/02-infera-decode-radix-spec-opt-in.patch)
- [Source artifact 7](content/items/code/gate_probe.py.txt)
