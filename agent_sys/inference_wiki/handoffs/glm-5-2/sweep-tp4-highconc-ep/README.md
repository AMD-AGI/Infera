# TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

An example `decode_bench_sweep`: extend a TP4 / DP-attention decode sweep from C=48 to high global concurrency and measure **both** MoE layouts — expert parallelism off (`--ep-size 1`, plain TP MoE) and on (`--ep-size 4`) — with the in-process, scheduler-free decode bench (tool 3, `bench/profile_decode.py`, drives SGLang `TpModelWorker` + `EAGLEWorkerV2`; no HTTP server, no Scheduler, no PD fake-input path). Model GLM-5.2-MXFP4 (MoE + DSA sparse attention + MLA + EAGLE MTP), 4x MI355X on one node, ISL 70000, OSL 10000, simulated acceptance 3.61.

Transferability: [arch:MoE] [arch:MTP] for the EP question; [agnostic] for the method (same-node single-variable pairs, deterministic validity gate, pool-size model, measured infeasibility).

Takeaways for a new model (priors, not rules):

1. **A hidden 48-request cap, not memory, ends a speculative-decoding sweep at C=48.** The pinned SGLang resets `max_running_requests` to 48 when speculative decoding is on; the per-rank request pool is `max_running_requests // attn_dp_size` (12 slots at dp4). Pass `--max-running-requests <C>` (global) for every point above 48. A CPU-only probe of `ServerArgs` shows the resolved value in seconds. 2. **EP off was faster in every same-node pair, but the gap decays with concurrency**: -2.2/-2.5 % at C=64, -1.0/-1.7 % at C=96, -1.0/-0.5 % at C=128 (two nodes), after -13.3 % at C=4 and -6.1 % at C=48 in the prior sweep. Higher concurrency needs a different parallelism (e.g. TP8, see handoff:sweep-tp8-ep8-vs-ep1), which is a different curve.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-highconc-ep/README.md)
