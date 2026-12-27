# DeepSeek-V4.1 Flash vLLM speculative in-process benchmark

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `attention:csa2` `attention:swa` `engine:vllm` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:decode-bench` `method:in-process` `method:per-operator` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Native package evidence](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-inproc-tools-vllm/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

Actual target/draft graph-based Tool 3 and per-operator Tool 2 measurement harness.

## Run and environment

MI355X, vLLM 9c1d45c21, real weights, DP2/TP1 and DSpark K=5 with synthetic acceptance 3.51.

## Results

One same-fill serving comparison at 224 per DP rank and ISL 173000: 108.14 ms versus 104.27 ms (+3.71%). Five unprofiled Tool 3 points pass the graph and acceptance gates.

## Reproduction

Follow the [native package instructions](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-inproc-tools-vllm/README.md) and [recorded command](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-inproc-tools-vllm/items/command).

## Limitations

Synthetic contexts and acceptance; one matched serving shape. The source omits the original per-iteration server log and Tool 2 raw point directories.

## Evidence

- [Measured results](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-inproc-tools-vllm/items/result/summary.json)
- [Full native package](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-inproc-tools-vllm/README.md)
