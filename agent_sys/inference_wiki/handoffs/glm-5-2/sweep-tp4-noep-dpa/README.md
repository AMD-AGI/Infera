# TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

A concurrency sweep of the decode loop of GLM-5.2-MXFP4 on 4 MI355X GPUs with **expert parallelism off** (`--ep-size 1`, i.e. TP-sharded MoE, `--moe-a2a-backend none`) and **DP attention on** (`--enable-dp-attention`, `dp_size = tp_size = 4`), global concurrency C = 4, 8, 16, 20, 24, 32, 40, 48, ISL 70000 / OSL 10000, EAGLE 5/6/1 with simulated acceptance 3.61. It was measured with the in-process, scheduler-free decode bench (`bench/profile_decode.py`, see handoff:tool-inprocess-step-bench). A second arm, **EP4 on the same node, same container, same allocation**, was run at C = 4/16/24/32/40/48 so the EP1-vs-EP4 comparison is single-variable.

Questions it answers: 1. What is the decode operating curve (TPOT and tok/s vs C) at TP4 + DPA with EP off? 2. Is EP off faster than EP4 at small per-rank batches, and how does the gap move with C? 3. Does EP1 + DPA need any code change in the bench? (No: it ran on the first attempt.)

Transferability: [arch:MoE] for the EP question (any MoE model whose expert weights fit TP-sharded on the node); [agnostic] for the sweep design (per-point provenance, deterministic validity gate, same-node control arm, prediction-before-run memory arithmetic); [specific] for the numbers.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/env/environment.md)

## Results

- **ep1_c4** — 6.245638818759471 (reference: 7.205778215173632).
- **ep1_c8** — 7.814737337362021.
- **ep1_c16** — 9.821627188567073 (reference: 10.968558615352958).
- **ep1_c20** — 10.714399154949934.

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/sweep-tp4-noep-dpa/README.md)
