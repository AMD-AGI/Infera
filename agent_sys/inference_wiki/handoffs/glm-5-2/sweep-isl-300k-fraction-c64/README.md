# 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

Question: in a decode batch of fixed size C=64, what does raising the share of very long requests (ISL 300,000) against a 70,000-token background do to the decode-loop TPOT? This is the "mixed long-context batch" question every long-context model meets when its serving mix contains a tail of very long prompts: is a long request a per-request cost (scales with how many there are), or does the batch pay for its longest member regardless?

Tool: the in-process whole-step decode bench (handoff:tool-inprocess-step-bench; it drives SGLang's `TpModelWorker` + `EAGLEWorkerV2` directly, no HTTP server, no Scheduler) with its heterogeneous-ISL option `--input-len-spec` (handoff:sweep-heterogeneous-isl-batch). It measures the decode loop under simulated acceptance: real weights, real MoE routing, a synthetic physically initialised FP8 KV prefix, one acceptance scalar per iteration broadcast to the batch. Not a serving benchmark, not a correctness statement.

Transferability: [arch:DSA/MLA, long-context] for the numbers; [agnostic] for the sweep design (shuffled order, deterministic validity gate, arg read-back, per-point tenancy capture, an internal control for the structural confound).

Takeaway for a new model: on GLM-5.2 the decode TPOT rose monotonically with the 300K share, +6.61 % from 0 % to 100 % (11.9839 -> 12.7757 ms), and the five points that share an identical KV reservation were still monotone (+5.36 %): TPOT kept rising with the NUMBER of 300K requests after the first one had already set the reservation, i.e. the observation is not only a "batch contains a long request" step. Only the ORDERING is established (shuffled run order, 1/720 by chance); per-point magnitudes are single-shot and a byte-identical earlier control differed by 4.75 %, so do not quote a slope. Which kernel carries the cost was not profiled, so no mechanism is claimed. These are GLM-5.2 numbers on one host; a new model must re-measure, only the design transfers.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/items/env/environment.md)

## Results

- **s2_pct0** — 11.9839 (reference: 11.9839).
- **s6_pct12** — 12.1261 (reference: 11.9839).
- **s4_pct25** — 12.1853 (reference: 11.9839).
- **s1_pct50** — 12.345 (reference: 11.9839).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/sweep-isl-300k-fraction-c64/README.md)
