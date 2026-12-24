# E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

What this is: the toolbox used to profile GLM-5.2 (MXFP4 MoE + DSA sparse MLA + MTP/EAGLE, MI355X, SGLang v0.5.19-v0.5.22 ROCm images, Mooncake KV transfer, InferenceX AgentX client) **on the running PD-disaggregated server under real load**, as opposed to the offline decode bench (handoff:profile-ep8-c256-decode, handoff:tool-inprocess-step-bench). It is one `kernel_profile` instance: tools and profilers used, operating points, op/kernel shares per phase (draft / verify / draft_extend, prefill PP stages), communication share, **what could not be seen** (the target-verify HIP graph had 0 kernel records for the whole campaign), and the targets it suggested.

Transferability: [agnostic] for the layer order, the probes and the traps; [arch:MTP] for the draft/verify/draft_extend graph split; [specific] for the GLM-5.2 numbers (they are priors, not rules).

Takeaway for a new model, in one paragraph: localize with free counters first (scheduler logs, `/metrics`, node probes, py-spy), instrument the suspect boundary second (log-only timers, LD_PRELOAD shims), and pay for a torch/kineto trace third, in a **separate collection-only run** (a profiled run scored -6.6 %). A teammate later made it visible with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (1,937 kernels per step, 40/40 steps; second-hand), which conflicts with the decode-bench README rule "Do not set `DEBUG_CLR_GRAPH_PACKET_CAPTURE`" — the two were measured on different graphs, see "Graph visibility" below. Establish a working graph-interior profiling path at bring-up of a new model, before kernel targets are chosen.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/env/environment.md)

## Results

- **teammate E10 packet capture off** — 1,937 verify kernels/step, 40/40 (reference: 0 before).
- **DCP4 verify trace** — 70.6 ms verify step.
- **dcpx6 py-spy transfer probe** — One active transfer worker per prefill DP in each of 10 dumps, NIC TX ~2.5 GB/s per rail.
- **send-boundary timers (DCP pack)** — 77.6 ms per pack, 91% of send time.

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/profile-e2e-live-server/README.md)
