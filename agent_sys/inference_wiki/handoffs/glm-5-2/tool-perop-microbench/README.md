# Tool 2: per-operator decode/prefill micro-bench inside SGLang (a teammate's, AKLR repo) — second-hand, code-read only

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `arch:mtp` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `method:per-operator` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

What it is. A **model-level micro-bench** that loads a model through SGLang's own `ModelRunner` (no server, no scheduler, no HTTP), builds a synthetic decode (or prefill-chunk) batch, records every `nn.Module`'s *real* inputs during one real forward via `register_forward_pre_hook(with_kwargs=True)`, then **replays each module standalone inside its own CUDA graph**, times it, multiplies one representative layer per *layer kind* by the layer count, and reconciles the sum ("roll-up") against a full-forward measurement: `ratio = roll-up / full forward`. Output is a markdown report (Summary, Config, Versions, Memory, Hotspots, Per-layer-kind, Roll-up, Coverage, Not replayable, and on DeepSeek-V4 / Kimi-K3 a Kineto "Top kernels" ranking with top-5 `target` marks).

It answers **"where inside a layer does the decode step go, per operator, with weights read cold, and which operator shapes should a kernel author or KernelForge get"**. It does not answer "what does the serving stack deliver" (use handoff:tool-fake-input-decode) or "what does a whole decode step with real MTP cost under server-identical graphs" (use handoff:tool-inprocess-step-bench). Selection matrix: handoff:decode-bench-tools-overview.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/env/environment.md)

## Results

- **decode ISL4096 CONC8 TP4 DP4** — step 17.321 ms, roll-up 16.259 ms (reference: full forward).
- **decode ISL4096 CONC8 TP4** — step 15.852 ms, roll-up 15.349 ms (reference: full forward).
- **decode ISL4096 CONC8 TP8 DP8** — step 14.776 ms, roll-up 13.877 ms (reference: full forward).
- **decode ISL4096 CONC8 TP8** — step 13.404 ms, roll-up 12.570 ms (reference: full forward).

- [Selected measured evidence and source scope](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md)
