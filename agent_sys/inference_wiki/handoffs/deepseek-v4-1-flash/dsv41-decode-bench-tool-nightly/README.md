# DSv4.1-Flash decode bench tools (tool3 whole-step, tool2 per-op) ported to SGLang 1.0 nightly 5d521f0d2a, MI355X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:decode-bench` `method:in-process` `method:per-operator` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Archived record](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

Two in-process decode bench tools, ported from the SGLang 0.5.23 11-11 image (sglang `6be0d75ae`) to the SGLang 1.0 nightly image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (sglang `5d521f0d2a`, aiter `581579ab`), and run on DeepSeek-V4.1-Flash at the D-engine topology of the SGLang PD AgentX baseline (D TP4, attention-DP4, EP4, DSPARK speculative decoding block 5, simulated accept length 3.51, 8x MI355X node, D on 4 GPUs).

## Run and environment

- [Recorded environment](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md)
