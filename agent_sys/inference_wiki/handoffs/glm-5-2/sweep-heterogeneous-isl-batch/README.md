# Heterogeneous-ISL batches in the in-process decode bench: feature, F1-F4 findings, verification runs (GLM-5.2)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

Question: can a scheduler-free decode bench run a batch whose requests have **different input lengths (ISLs)** without giving up the determinism gates that make its numbers trustworthy, and what in SGLang has to change for it? Real serving batches are ragged (a 70K-token agentic context next to a 300K one); a bench that only accepts one scalar ISL cannot answer "what does a long-request tail cost the batch".

Tool: the in-process whole-step decode bench (handoff:tool-inprocess-step-bench). It drives SGLang's `TpModelWorker` + `EAGLEWorkerV2` directly (no HTTP server, no Scheduler) with real weights, real MoE routing, a synthetic physically initialised FP8 KV prefix and simulated acceptance (one scalar per iteration broadcast to the batch).

This handoff is the feature plus its verification runs. It is the enabler of the long-ISL share sweeps (handoff:sweep-isl-300k-fraction-c64, handoff:sweep-isl-500k-fraction-c48).

Transferability: [agnostic] for F2, F4 and the verification design (any speculative-decode bench with simulated acceptance and a cross-rank progress check); [arch:DSA/MLA] for the F1 code read and the dense/sparse dispatch note; [specific] for the gate values (3.6134393063583814 / 2768).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/items/env/environment.md)

## Results

- **regression_uniform70k_c256** — 25.774790025595575 (reference: 25.6862).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/sweep-heterogeneous-isl-batch/README.md)
