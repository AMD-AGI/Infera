# Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `arch:mtp` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `method:in-process` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

A scheduler-free benchmark and profiler for **steady-state speculative decode** of one model. A plain Python driver (`bench/profile_decode.py`) builds the engine's own target `TpModelWorker` and MTP `EAGLEWorkerV2` on every TP rank (it spawns its own ranks with `torch.multiprocessing.spawn`), fills the KV pools with physically valid random data, and calls `worker.forward_batch_generation(batch)` in a loop on one fixed `ScheduleBatch`. No Scheduler, no HTTP server, no PD transfer path. The tool's README states ~6 min per data point instead of a full server bring-up; the measured fixed cost depends on the JIT cache (TP4 C4 `load_pool_capture` 823.9 s cold vs 62.2 s warm, decode 62.46 s).

It answers: **"what does one full speculative decode iteration (draft -> target verify -> draft extend) cost at batch C and context L on this topology, and which kernels make it up?"** It does not answer serving throughput, TTFT, scheduling, KV transfer, or output correctness.

Transferability: [arch:MTP] [arch:MLA] [arch:DSA] for the code as written (GLM-5.2-MXFP4, SGLang 402df1e1); the method (drive the engine's worker objects, make every synthetic part explicit, gate on a deterministic quantity, count the fast path) is [agnostic].

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

Use the context recorded with the source-qualified result.

## Results

- [Selected measured evidence and source scope](../../../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/items/result/summary.json)

## Reproduction

Follow the producing Task and the source run locator recorded with the selected evidence.

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)
