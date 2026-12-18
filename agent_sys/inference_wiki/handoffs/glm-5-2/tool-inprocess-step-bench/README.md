# Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `arch:mtp` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `method:in-process` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Archived record](../../../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

It answers: **"what does one full speculative decode iteration (draft -> target verify -> draft extend) cost at batch C and context L on this topology, and which kernels make it up?"** It does not answer serving throughput, TTFT, scheduling, KV transfer, or output correctness.

## Run and environment

## Results

## Reproduction

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/tool-inprocess-step-bench/README.md)
