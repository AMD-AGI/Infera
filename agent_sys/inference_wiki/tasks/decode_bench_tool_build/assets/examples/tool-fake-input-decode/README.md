# Tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client)

## Purpose

Completed diagnostic/reproduction procedure and selected observed outputs.

A decode-only benchmark that runs the **production SGLang HTTP decode server** (scheduler, tokenizer, CUDA graphs, EAGLE/MTP, attention, MoE, all-reduce, PD decode admission path) with no prefill server at all:

``` python3 -m sglang.launch_server ... --disaggregation-mode decode --disaggregation-transfer-backend fake python3 -m sglang.benchmark.serving ... --fake-prefill      # client injects the fake bootstrap fields ```

A request carrying the sentinel `bootstrap_host = FAKE_BOOTSTRAP_HOST` (constant in `srt/disaggregation/utils.py`; never connected to) plus a `bootstrap_room` is admitted by the decode scheduler as if prefill had finished. The fake receiver (`srt/disaggregation/fake/conn.py:95-134`) only advances handshake states; prompt KV pages are allocated in full but never written (zero-initialised buffers, not re-zeroed when a page is reused); the handoff's output token, speculative hidden state, draft probabilities and index metadata are zeros or `None` (`disaggregation/utils.py:350-403`). Code read at SGLang `402df1e1`, recorded in the 02 kit.

With `SGLANG_SIMULATE_ACC_LEN=3.61` (simulated MTP acceptance) this gives decode throughput and TPOT of the full serving stack at an **exactly controlled ISL / OSL / concurrency**, without paying for prefill or KV transfer. It is the outermost of the three decode tools (contrast: the per-operator micro-bench and the in-process whole-step bench drive `TpModelWorker` / `EAGLEWorkerV2` directly with no HTTP server, no scheduler, no PD path).

## Environment

Original recorded handoff: `tool-fake-input-decode`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| 02 r09 |  |  |
| 03 c16 |  |  |
| 03 c32 |  |  |
| DPA-off control |  |  |
| r21 |  |  |
| r23 |  |  |
| r26 |  |  |
| AgentX trace r04 |  |  |

## Interface

The [code pointer](items/codes/POINTER.md) describes the launcher, fake-prefill client, fake-decode preflight and engine patches. Run the preflight with the intended input length, concurrency and output length before using the benchmark client. Review the retained patches before applying them to the pinned engine.

## Boundary

1. Allocate full prompt KV and spread bootstrap rooms across DP ranks. A constant room can route all requests to one rank.
2. Check the dataset has at least the requested number of prompts. Inspect the error list and active server batch separately from client concurrency. Fake KV cannot demonstrate text quality or prefill latency.
