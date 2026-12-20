# 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

Question: in a decode batch of fixed size, what does raising the share of very long (500K-token) requests do to TPOT? Seven points sweep the 500K share of a C=48 batch from 0 % to 100 % (rest at 70K), GLM-5.2-MXFP4, TP8 / EP1 / DP-attention, 8 GPUs, OSL 10000, EAGLE 5/6/1 with simulated acceptance 3.61, FP8 KV, CUDA graph on. Tool: the internal (scheduler-free) decode bench, `--input-len-spec list:` heterogeneous batches (handoff:tool-inprocess-step-bench, handoff:sweep-heterogeneous-isl-batch).

Transferability: [agnostic] for the design (shuffled order, deterministic gate, exact-grid batch, capacity arithmetic, tenancy/JIT-lock guards, discarded worst-case warm-up); [arch:DSA/MLA+MTP] for the numbers.

Takeaway for a new model: - TPOT rose monotonically with the 500K share, +11.04 % from 0 % to 100 % (10.4832 -> 11.6401 ms), and the run order was shuffled (50, 0, 83.3, 33.3, 100, 16.7, 66.7), so the ordering is the strong claim (1/5040 by chance). - Magnitudes rest on one unplanned repeat (+0.124 %); no slope may be quoted; the cost is not attributed to a kernel (no profile was taken). - This is a different node, batch size and long ISL from the C=64 / 300K table (handoff:sweep-isl-300k-fraction-c64); do not difference the two tables. - Pick C so that every share is an exact whole number of requests per attention-DP rank (here 6 per rank, 1/6 grid).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/items/env/environment.md)

## Results

- **0 % (order 2)** — 10.4832 (reference: 10.4832).
- **16.7 % (order 6)** — 10.7262 (reference: 10.4832).
- **33.3 % (order 4)** — 10.8161 (reference: 10.4832).
- **50 % (order 1)** — 11.0756 (reference: 10.4832).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/sweep-isl-500k-fraction-c48/README.md)
