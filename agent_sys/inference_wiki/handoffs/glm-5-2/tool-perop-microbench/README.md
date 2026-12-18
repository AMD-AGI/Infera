# Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `arch:mtp` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `method:per-operator` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

It answers **"where inside a layer does the decode step go, per operator, with weights read cold, and which operator shapes should a kernel author or KernelForge get"**. It does not answer "what does the serving stack deliver" (use handoff:tool-fake-input-decode) or "what does a whole decode step with real MTP cost under server-identical graphs" (use handoff:tool-inprocess-step-bench). Selection matrix: handoff:decode-bench-tools-overview.

## Run and environment

- [Recorded environment](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/tool-perop-microbench/README.md)
