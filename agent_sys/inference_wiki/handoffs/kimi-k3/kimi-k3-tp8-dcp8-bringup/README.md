# Kimi-K3 native TP8/DCP8/DSpark deployment

**Tags** `agent_sys_type:handoff` `attention:kda` `attention:mla` `bottleneck:capacity` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:e2e` `method:dcp` `model:kimi-k3` `moe:routed` `scope:aggregated` `stage:all` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Kimi-K3 native TP8/DCP8/DSpark deployment.

## Run and environment

Kimi-K3 on one 8-GPU MI355X node, SGLang v0.5.23-rocm10-mi35x-20261102 (SGLang 1ced9a9eb0224e5c12c9ed236b188868a635cd5c), AITER 0.1.26.dev144+g285579b62, Infera 44a294f80. TP8/DCP8 a2a, native DSpark block 7, FP8 KV, MLA/KDA model, mem fraction 0.85 honored.

## Results

r1 native full 1319 GSM8K strict .9666, flexible .9659. Real coding acceptance AL 3.11 at T0 and 3.02 at T1; 90k needle and 132k long prompt successful, structured tool_calls verified. Effective MRR 46 instead of cookbook MRR 1, KV 2,307,568 logical tokens. Native smoke/long-context outputs establish deployed configuration capability.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Use the original Kimi K3 DSpark model revision and launch_k3.sh recipe under the pinned SGLang image. Honor explicit static memory fraction with SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1. Start with 0.85, TP8/DCP8 a2a, native DSpark block 7, state pool ratio 5, MRR 64 requested. Run the original native GSM8K, long-context and acceptance probes. Use source script excerpts to construct the portable node adapter.

## Limitations

Aggregated deployment example, not DI throughput optimization. MRR is capped by KDA state pool, not logical KV. Fraction 0.90 at low headroom aborted a 132k prompt; do not assume maximum fraction is safe. Native gates documented by original source summary; no raw full GSM8K file in pack.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/native-deployment-gate.txt)
- [Source artifact 2](content/items/result/source/bringup-capacity.txt)
- [Source artifact 3](content/items/code/launch_k3.sh.txt)
- [Source artifact 4](content/items/code/accept_probe.py.txt)
- [Source artifact 5](content/items/code/longctx_probe.py.txt)
