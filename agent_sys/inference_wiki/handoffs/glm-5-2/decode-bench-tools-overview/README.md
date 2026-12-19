# Decode bench / profiling tools: which of the three tool families answers which question (overview)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

Three families of decode tools were built or studied for GLM-5.2 (MoE + DSA sparse attention + MLA latent KV + EAGLE/MTP, MI355X). They sit at three depths of the same SGLang stack and answer three different questions:

| depth | tool | question it answers | handoff | |---|---|---|---| | outermost: whole serving stack, no prefill | **tool 1, fake-input decode server** (`--disaggregation-transfer-backend fake` + client `--fake-prefill`) | "what decode throughput / TPOT does the real decode server deliver at an exactly controlled ISL / OSL / concurrency, and does the batch fit?" | handoff:tool-fake-input-decode | | innermost: one module at a time | **tool 2, per-operator micro-bench** (a teammate's, AKLR (formerly SIKL) repo; second-hand, code-read only) | "where inside a layer does the decode step go, per operator, with weights read cold, and which operator shapes should a kernel author get?" | handoff:tool-perop-microbench | | middle: whole engine step, no scheduler | **tool 3, in-process whole-step bench** (ours; `TpModelWorker` + `EAGLEWorkerV2`, synthetic KV, simulated acceptance) | "what does one full speculative decode iteration (draft -> target verify -> draft extend) cost at batch C and context L on this topology, and which kernels make it up?" | handoff:tool-inprocess-step-bench |

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/items/env/environment.md)

## Results

- **tool3 vs tool1 C16** — 10.2861 ms (reference: 10.3368 ms).
- **tool3 vs tool1 C20** — 11.6671 ms (reference: 11.5842 ms).
- **tool3 vs tool1 C24** — 12.6322 ms (reference: 12.5123 ms).
- **tool2 vs server median ITL, ISL 100k** — 16.435 ms (reference: 17.29 ms).

- [Selected measured evidence and source scope](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/decode_bench_tool_build/assets/examples/decode-bench-tools-overview/README.md)
