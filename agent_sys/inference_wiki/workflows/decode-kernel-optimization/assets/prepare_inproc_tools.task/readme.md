# Prepare the SGLang in-process tools

Open the wiki task `tasks/decode_bench_tool_build` and its DeepSeek nightly port. Pick the same SGLang revision, image digest, weights, physical TP4, attention DP4, EP4, DSPARK block size and graph policy as the intended live D worker. Use Tool 2 to export per-op input shapes, layout, call counts and a graph-replay latency anchor. Use Tool 3 to run the engine's real-weight draft, verification, extend and commit paths. Record actual dispatch, prefix construction and whether acceptance is simulated at every point. Tool 1 is an optional quick D scheduler check with fake KV.

Pin the runner, source, compiled image and tool capabilities. Exercise at least three rank-local batches across both target bins and validate measured iterations, graph and output counters. Preserve proof of prefill origin. Synthetic prefix KV, a real prefilled tail and a complete production prefill are separate cases. Reserve live parity for the cross-check after the serving data exists.

Publish `AGENT_SYS_OUTPUT_INPROC_TOOL_KIT` with `items/text.json` fields `image_digest`, `engine_revision`, `tool2`, `tool3` and `limitations`. Attach the exact runners or reviewed source and build references, launch records and point summaries. Leave an unavailable tool or untested mode explicit.
