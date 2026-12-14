# Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:inprocess` `scope:di` `goal:max-tput` `stage:d` `bottleneck:kernel` `method:decode-bench` `method:in-process` `arch:mtp` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Primary evidence** [Archived record](../../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)

## Purpose

It answers: **"what does one full speculative decode iteration (draft -> target verify -> draft extend) cost at batch C and context L on this topology, and which kernels make it up?"** It does not answer serving throughput, TTFT, scheduling, KV transfer, or output correctness.

## Run and environment

## Results

## Reproduction

## Limitations

## Evidence

- [Primary evidence record](../../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)
- [Related archive copy 1](../_pd-archive/assets/handbook/handoffs/tool-inprocess-step-bench/README.md)
