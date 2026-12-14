# Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:inprocess` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:decode-bench` `method:fake-input` `arch:mtp` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md)

## Purpose

A decode-only benchmark that runs the **production SGLang HTTP decode server** (scheduler, tokenizer, CUDA graphs, EAGLE/MTP, attention, MoE, all-reduce, PD decode admission path) with no prefill server at all:

## Run and environment

- [Recorded environment](../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/items/env/environment.md)

## Results

- [Recorded result](../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/items/result/summary.json)

## Reproduction

## Limitations

## Evidence

- [Primary evidence record](../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/tool-fake-input-decode/README.md)
