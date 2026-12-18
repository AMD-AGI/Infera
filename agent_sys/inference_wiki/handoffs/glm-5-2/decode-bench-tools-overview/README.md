# Decode bench / profiling tools: which of the three tool families answers which question (overview)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

Three families of decode tools were built or studied for GLM-5.2 (MoE + DSA sparse attention + MLA latent KV + EAGLE/MTP, MI355X). They sit at three depths of the same SGLang stack and answer three different questions:

## Run and environment

- [Recorded environment](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/decode-bench-tools-overview/README.md)
