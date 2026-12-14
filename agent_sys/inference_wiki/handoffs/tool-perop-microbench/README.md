# Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:inprocess` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:decode-bench` `method:per-operator` `arch:mtp` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md)

## Purpose

It answers **"where inside a layer does the decode step go, per operator, with weights read cold, and which operator shapes should a kernel author or KernelForge get"**. It does not answer "what does the serving stack deliver" (use handoff:tool-fake-input-decode) or "what does a whole decode step with real MTP cost under server-identical graphs" (use handoff:tool-inprocess-step-bench). Selection matrix: handoff:decode-bench-tools-overview.

## Run and environment

- [Recorded environment](../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/env/environment.md)

## Results

- [Recorded result](../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/result/summary.json)

## Reproduction

- [Archived command](../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/tool-perop-microbench/README.md)
