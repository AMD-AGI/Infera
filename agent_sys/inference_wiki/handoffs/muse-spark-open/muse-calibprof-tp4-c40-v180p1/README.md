# Muse TP4 C40 calibrated live VERIFY profiling window

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `arch:moe` `attention:full` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `layout:aggregated` `method:calibrated-profiling` `model:muse-spark-open` `moe:routed` `scope:aggregated` `stage:d` `workload:agentic` `goal:max-tput`

**Primary evidence** [Archived source projection](content/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Establish whether the calibrated profiler can attribute graph-replayed serving kernels to the actual VERIFY and DRAFT phases and establish a scoped kernel timing table.

## Run and environment

[Recorded environment](content/items/env/environment.md) identifies the pinned serving image, fork, checkpoint and capture mode. The four-rank C40 server window contained 20 VERIFY steps per process.

## Results

The source recorded four complete windows, 26,672 dispatches per rank, zero unattributed dispatches and zero causality violations. The worst aggregate unassigned duration was about 1.7% of VERIFY kernel time. One recorded rank had a 36.17 ms mean VERIFY GPU-span step.

- [Per-rank result](content/items/result/summary.json)
- [Kernel timing table](content/items/result/table.md)
- [Window smoke validation](content/items/result/smoke/validate-window.json)

## Reproduction

Run `sh content/items/command` from this handoff to regenerate the source profile gates using the retained aggregate table and original summary routine.

For new live captures follow [calibrated server profiling](../../../tasks/calibprof_server_profile/README.md), match model/runtime/graph mode and ensure all expected worker processes close a window.

## Limitations

The source was unsealed. The raw traces, private launch and job-grant inputs and site-specific build logs are absent from this projection. The CPU replay compares the saved aggregate summary without claiming new GPU capture validation. The manual window trigger, different-node comparison and strict timing caveats remain in the historical record.

## Evidence

- [Source projection](content/README.md)
- [Original source file digests and publication disposition](SOURCE.json)
- [Retained source analysis](content/items/kit/analysis/calib_summary.py)
