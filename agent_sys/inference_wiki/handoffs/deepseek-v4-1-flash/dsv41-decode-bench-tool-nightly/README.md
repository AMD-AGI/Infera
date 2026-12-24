# DeepSeek-V4.1 Flash full speculative decode benchmark tools

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:decode-bench` `method:in-process` `method:per-operator` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d`

**Primary evidence** [Published evidence projection](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

Actual in-process target and draft forwards with real model weights, TP4 attention-DP4 EP4 and DSPARK MTP shape. Tool 3 target/draft graph counters equal measured verify counts; Tool 2 measures per-op graph forwards.

## Run and environment

The SGLang nightly kit runs TP4, attention DP4 and EP4 on MI355X with DSPARK block size five. The B32/L128K graph replay uses simulated acceptance 3.51 and a synthetic KV prefix.

## Results

25 successful tool and server-control records retained. Tool 3 B32/L128k measured 33.33 ms step p50 with all graph gates passing. Tool 2 records per-op rollup ratio and actual graph-forward time.

[Selected measured evidence](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/items/result/summary.json).

## Reproduction

Use [the recorded procedure](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/items/command) in the recorded environment.

## Limitations

The synthetic-prefix boundary and simulated acceptance are explicit. The retained evidence establishes a measurement harness output, with separate native output and deployed candidate qualification.

## Evidence

- [Source projection](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md)
