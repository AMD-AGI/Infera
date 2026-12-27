# Muse TP4/EP4 C40 decode step diagnostic

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `method:profiling` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kernel_profiling/README.md).

## Purpose

Muse 1106 SGLang TP4/EP4 C40 VERIFY profiling, actual server batch 26 and prefill-inclusive capture; read wall-time split, device counters and collective microbench results.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

VERIFY 42.62 ms, DRAFT 2.41 ms at observed bs26. The recorded per-kernel device breakdown and successful diagnostic rows are included.

The successful profiles recorded scoped timing, phase and shape evidence; no optimization verdict is asserted.

[Measured rows](content/items/result/summary.json).

## Reproduction

Reproduce through the calibrated profiling and kernel profiling Tasks with the matching server shape and phase window. Replay checks source-selected artifacts on CPU.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Timing evidence is phase and shape bounded; the complete original trace is external.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
