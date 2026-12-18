# Cluster allocation and preemption

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:auxiliary` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the pitfalls of getting and keeping GPU nodes on a shared Slurm cluster long enough to finish a PD benchmark round, and the tools that came out of them. In the GLM-5.2 AgentX campaign (MI355X, SGLang + Mooncake, docker-run engines on Slurm hold jobs) allocation and preemption decided more of the schedule than any lever: in one 4-day stretch 26 of 34 rounds were lost to preempted or cancelled nodes, and no round on one preemptible partition ever reached a benchmark, because that partition cancels jobs at 20 min and a PD bring-up takes 25-35 min (prep + stack up to ~55 min in another log).

Bottleneck / architecture it applies to: none. It is the operational frame of every measurement, independent of model, PD shape and accelerator. It matters most when one round is long (here: cold bring-up 25-55 min + a fresh 3600 s A1 bench + a scored 3600 s A2 bench on the warm stack = ~3.5 h of node time per round; one 3600 s bench ~86-90 min of wall time).

Transferability: [cluster specific] for the QoS names, the 20-min exempt window, the 24 h MaxWall and the controller errors; [agnostic] for the rules: read the preemption config before planning; size the experiment unit to the expected allocation lifetime; a hold job lives exactly as long as its batch script; bind container lifetime to the allocation; after any preemption trust only per-engine health, never container state; run long drivers on the compute node.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/env/environment.md)

## Results

- **burst-no-gres** — 0 GPUs (ReqTRES=cpu=1, ROCR_VISIBLE_DEVICES=-1) (reference: resubmit with --gres=gpu:<gpu-type>:8 -c 160 -> 8 GPUs).
- **burst-cancel-20min** — 2/2 jobs ended at exactly 00:20:00 elapsed in prefill bring-up.
- **c44e (R006)** — round lost: hold 'sleep 86400' ended job at 24 h after TimeLimit raise to 1-03:00:00 was accepted.
- **pf92 A2** — lost: NODE_FAIL at RunTime 1-00:00:24 after TimeLimit=36:00:00.

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/cluster-preemption/README.md)
