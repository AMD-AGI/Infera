# Decode bench / profiling tools: which of the three tool families answers which question (overview)

## Purpose

Completed diagnostic/reproduction procedure and selected observed outputs.

Three families of decode tools were built or studied for GLM-5.2 (MoE + DSA sparse attention + MLA latent KV + EAGLE/MTP, MI355X). They sit at three depths of the same SGLang stack and answer three different questions:

| depth | tool | question it answers | handoff |
|---|---|---|---|
| outermost: whole serving stack, no prefill | **tool 1, fake-input decode server** (`--disaggregation-transfer-backend fake` + client `--fake-prefill`) | "what decode throughput / TPOT does the real decode server deliver at an exactly controlled ISL / OSL / concurrency, and does the batch fit?" | handoff:tool-fake-input-decode |
| innermost: one module at a time | **tool 2, per-operator micro-bench** (a teammate's, AKLR (formerly SIKL) repo; second-hand, code-read only) | "where inside a layer does the decode step go, per operator, with weights read cold, and which operator shapes should a kernel author get?" | handoff:tool-perop-microbench |
| middle: whole engine step, no scheduler | **tool 3, in-process whole-step bench** (ours; `TpModelWorker` + `EAGLEWorkerV2`, synthetic KV, simulated acceptance) | "what does one full speculative decode iteration (draft -> target verify -> draft extend) cost at batch C and context L on this topology, and which kernels make it up?" | handoff:tool-inprocess-step-bench |

## Environment

Original recorded handoff: `decode-bench-tools-overview`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| tool3 vs tool1 C16 | 10.2861 ms | 10.3368 ms |
| tool3 vs tool1 C20 | 11.6671 ms | 11.5842 ms |
| tool3 vs tool1 C24 | 12.6322 ms | 12.5123 ms |
| tool2 vs server median ITL, ISL 100k | 16.435 ms | 17.29 ms |
| tool2 vs server median ITL, ISL 1M | 18.046 ms | 19.24 ms |

## Interface

Use [the tool pointers](items/codes/POINTER.md) and [comparison procedure](items/command) to select the fake-input server, per-operator microbenchmark or whole-step benchmark. The procedure describes a common operating point and the cross-tool measurements; the tool implementations are in the separate examples.

## Boundary

1. Keep client TPOT, the graph step divided by realized acceptance, and the sum of per-op times separate. Record both the effective backend and the replay counters.
2. Match the rank-local live batch and context mix before comparing layers. Simulated acceptance controls work volume only.
