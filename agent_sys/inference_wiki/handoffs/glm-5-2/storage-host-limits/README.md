# Disks, quotas and login-host limits

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/storage-host-limits/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the storage and control-host failures that cost runs in the GLM-5.2 PD AgentX campaign, and the rules that stopped them. None of them is a model or engine property; all of them destroyed or corrupted measurements:

- a node-local disk filled up and the decode node was unreachable for about four days (10-15..10-19); - the cluster-wide shared filesystem (and, earlier, a shared home volume) hit 100 % / EDQUOT at least six times (09-19, 10-17, 10-18, 10-19, 10-25; a teammate's shared home on 10-15 and once earlier in 10-13..10-14, second-hand).

Bottleneck / architecture it applies to: none. It is an operations gate in front of every measurement.

Transferability: [agnostic] for the rules (node-local scratch + compact copy-back, disk pre-flight + watcher, treat shared-FS writes as fallible, validate output files before scoring, detach drivers on the machine that runs the work, stream instead of buffering, resolve symlinks before bind mounts); [cluster specific] for the exact limits (4 GB login-host cgroup, 420 TB shared FS, read-only mounts on some nodes, the 92 % / 95 % thresholds we chose).

Takeaway for a new model: budget disk per run before the campaign starts (here ~3.2 GB per AgentX run on the shared FS, mostly one raw metrics file; a 6.22 GB dataset mmap copy per client cache; ~12 GB per per-node cache dir), put hot benchmark output and caches on node-local disk and copy compact results to shared storage, gate every launch on free space on every disk it writes, and run the long driver detached on the compute node. When a shared FS fills, do not trust the round: validate the output files (NUL lines, missing JSON) and re-score only as "unofficial".

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/storage-host-limits/items/env/environment.md)

## Results

- **sync_back-cgroup-stall** — ~50 min D state, twice.
- **teammate-home-edquot** — orchestration exited; node-local client finished.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/storage-host-limits/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/storage-host-limits/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/storage-host-limits/README.md)
