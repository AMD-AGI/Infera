# DeepSeek-V4.1 Flash fake-input native decode tools

## Purpose

Exercise the live inference server decode path with real target weights and synthetic KV at a requested context length. The vLLM adapter fills grouped hybrid KV at admission through CanonicalDecodeBenchConnector, and uses DSpark K=5 simulated acceptance. The SGLang runner uses native fake transfer.

## Result

The recorded MI355X vLLM DP2/TP1 run completed the C16/C32 sweep with exact 10000 input tokens, 500 output tokens and 9999 cached tokens per measured request. The SGLang default run completed with speculation disabled. See the [machine-readable run summaries](items/result/summary.json) and per-request results in the same directory.

## How to run

Set MODEL_DIR, IMAGE and RUN_ROOT to appropriate local resources. Run `bash items/command plan decode-check` to render the vLLM command without touching Docker, or `ENGINE=sglang bash items/command plan decode-check` for SGLang. Switch plan to run to use the server and client on idle GPUs. See [the native kit](items/codes/fast.script/README.md) and each engine's README for topology and client knobs.

## Interface

The scripts support real server launch, warmup and concurrency sweep, token-length checking and per-GPU throughput/latency output. The client gates request completion, exact cache counts where applicable and available retraction/preemption counters. Run directories retain the actual launch commands and results.

## Boundary

The synthetic KV context and vLLM simulated DSpark acceptance measure native decode serving capacity. They do not establish generated-text quality or equivalent full prefill performance. Native SGLang DSpark request-level validation was pending in the original record; the default no-speculation SGLang result is retained.

Source: original DeepSeek-V4.1 fake-input implementation and GPU validation, with machine-readable result extracts. Each original run log digest is recorded in the result summary.
