# DeepSeek-V4.1 Flash fake-input native decode

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `attention:csa2` `attention:swa` `engine:vllm` `engine:sglang` `evidence:bundled-packup` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:decode-bench` `method:fake-input` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Native package evidence](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-fake-input-decode/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

Real decode-server testing through synthetic native KV admission.

## Run and environment

MI355X vLLM DP2/TP1 DSpark and SGLang native fake transfer with speculation disabled.

## Results

Completed vLLM C16/C32 request-length and cache-count gates and SGLang default no-speculation runs.

## Reproduction

Follow the [native package instructions](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-fake-input-decode/README.md) and [recorded command](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-fake-input-decode/items/command).

## Limitations

Synthetic context and simulated vLLM acceptance. SGLang DSpark request-level validation was pending.

## Evidence

- [Measured results](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-fake-input-decode/items/result/summary.json)
- [Full native package](../../../tasks/decode_bench_tool_build/assets/examples/dsv41-fake-input-decode/README.md)
