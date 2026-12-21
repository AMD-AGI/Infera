# Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

What it is: a worked instance of kernel-level decode profiling with the **in-process (scheduler-free) decode bench** (a script that drives SGLang `TpModelWorker` + `EAGLEWorkerV2` directly: no HTTP server, no Scheduler, no PD path; real weights, real MoE routing, real EAGLE draft, synthetic prefix KV, simulated acceptance 3.61). It shows the full loop for one operating point:

1. build an opt-in profiler into a driver that has no Scheduler (why SGLang's own `/start_profile` path cannot be reused), 2. run a model-free **graph-visibility probe** to settle "can torch.profiler see kernels inside a replayed hipGraph?" before paying a 6-minute model start, 3. profile the deployment mode (CUDA graph ON) over a 10-iteration mid-run window, plus a graph-OFF twin for identity/shapes, 4. rank device kernels correctly (annotation rows excluded), decompose generic kernel names by launch signature, identify a dispatcher-bypassing kernel with a Python call stack, 5. layer the time budget (wall > event-bracketed GPU > kernel self time) and per-phase shares (verify / draft / draft-extend).

When it applies: any decode leg (or decode-only bench) that runs speculative decoding with CUDA/HIP graphs, where you need "which kernels does one decode iteration spend its time in" before choosing kernel work (KF, GEMM retune, backend swaps) or a layout change (EP on/off, TP size).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/items/env/environment.md)

## Results

- **p1b graph ON profiled TPOT** — 26.3154 ms (reference: non-profiled 26.2519 ms).
- **p0b graph OFF profiled TPOT** — 37.4528 ms (reference: p1b 26.3154 ms).
- **graph-visibility probe** — graph mode 7 per-kernel entries, 15/15 identical (reference: eager 9 entries).
- **window position short vs mid** — kernel sum 88.47 -> 88.78 ms/iter (reference: short window ctx ~70072).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/README.md)
