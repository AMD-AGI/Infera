# Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

What this is: the parent node of the `kernel_profiling` task package. It does not report one new profile; it gives the **method** for profiling a new model's decode (and prefill) at kernel/operator level on ROCm, a **decision guide** (which tool and profiler answers which question), a **comparison table** of the instruments and of what each can and cannot see under HIP graphs, and an **index** of the GLM-5.2 profiling instances and decode-bench sweeps written as child handoffs. Read a child for the full commands and numbers; this page only carries what is needed to choose between them and to read their results correctly.

Audience: an engineer or an AI agent who must produce, for a NEW model, the ranked kernel/operator table that feeds operator extraction (handoff:workset-glm52-decode), KernelForge campaigns (handoff:kf-campaign-moe-mxfp4 and siblings) and GEMM retune (handoff:gemm-retune-decode).

Transferability: [agnostic] for the decision guide, the attribution method (time from graph ON, identity/shapes from an eager twin, per-launch kernel counting) and the traps; [arch:MTP] for the draft / target-verify / draft-extend phase split; [arch:DSA|MLA|MoE] for the GLM-5.2 op categories; [specific] for every GLM-5.2 number (priors, not rules).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/items/env/environment.md)

## Results

- **eager vs graph-ON verify** — 51,738.2 us/iter (reference: 33,079.6 us/iter).
- **graph OFF vs ON wall, C256 EP8** — 135.306 ms (reference: 95.070 ms).
- **profiling beside another job: DP all-gather** — 62,159.6 us/iter (reference: 4,386.1 us/iter alone).
- **packet capture off, live verify kernels per step (teammate)** — 1,937 (40/40 steps) (reference: 0 with defaults).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/kernel-profiling-overview/README.md)
