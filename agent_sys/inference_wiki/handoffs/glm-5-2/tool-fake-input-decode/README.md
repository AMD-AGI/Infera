# Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `arch:mtp` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `method:fake-input` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

A decode-only benchmark that runs the **production SGLang HTTP decode server** (scheduler, tokenizer, CUDA graphs, EAGLE/MTP, attention, MoE, all-reduce, PD decode admission path) with no prefill server at all:

## Run and environment

- [Recorded environment](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/items/result/summary.json)

## Reproduction

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/tool-fake-input-decode/README.md)
