# Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `arch:mtp` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:decode-bench` `method:fake-input` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md)

**Producing task** [decode_bench_tool_build](../../../tasks/decode_bench_tool_build/README.md)

## Purpose

A decode-only benchmark that runs the **production SGLang HTTP decode server** (scheduler, tokenizer, CUDA graphs, EAGLE/MTP, attention, MoE, all-reduce, PD decode admission path) with no prefill server at all:

`python3 -m sglang.launch_server ... --disaggregation-mode decode --disaggregation-transfer-backend fake python3 -m sglang.benchmark.serving ... --fake-prefill      # client injects the fake bootstrap fields`

A request carrying the sentinel `bootstrap_host = FAKE_BOOTSTRAP_HOST` (constant in `srt/disaggregation/utils.py`; never connected to) plus a `bootstrap_room` is admitted by the decode scheduler as if prefill had finished. The fake receiver (`srt/disaggregation/fake/conn.py:95-134`) only advances handshake states; prompt KV pages are allocated in full but never written (zero-initialised buffers, not re-zeroed when a page is reused); the handoff's output token, speculative hidden state, draft probabilities and index metadata are zeros or `None` (`disaggregation/utils.py:350-403`). Code read at SGLang `402df1e1`, recorded in the 02 kit.

With `SGLANG_SIMULATE_ACC_LEN=3.61` (simulated MTP acceptance) this gives decode throughput and TPOT of the full serving stack at an **exactly controlled ISL / OSL / concurrency**, without paying for prefill or KV transfer. It is the outermost of the three decode tools (contrast: the per-operator micro-bench and the in-process whole-step bench drive `TpModelWorker` / `EAGLEWorkerV2` directly with no HTTP server, no scheduler, no PD path).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/items/result/summary.json)

## Reproduction

Follow the producing Task and the source run locator recorded with the selected evidence.

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md)
