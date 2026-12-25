# Kernel profile: TP8 / EP1 / DP-attention / C=256 decode with three candidate kernel PRs (#51, #50, #54) — backend gate, ceiling, deltas

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

An example `kernel_profile`: one day (2026-09-15) of decode-only profiling of GLM-5.2-MXFP4 with the in-process (scheduler-free) decode bench, used to judge three candidate kernel PRs on the team's GLM-5.2 SGLang fork at one operating point (TP8, EP1, DP-attention dp8, C=256, ISL 70000, OSL 10000, simulated acceptance 3.61, EAGLE 5 steps / 6 draft tokens / topk 1, fp8 KV, CUDA graphs ON).

| PR (team SGLang fork) | what it changes | verdict here | number |
|---|---|---|---|
| #51 | NextN (MTP draft) fused MoE -> per-channel FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) | works | -0.96 % TPOT, 95 % CI [0.49 %, 1.43 %], n=3 per arm, ABBA |
| #50 | gfx950 Triton sparse-MLA backend (`--dsa-decode-backend triton`) | cannot reach the work | ceiling 0.31 % of device-kernel time; measured 0.39-0.46 % = noise |
| #54 | AITER ASM MLA decode (`--dsa-decode-backend aiter`) | cannot start | aborts on all 8 ranks at 172 s during decode CUDA-graph capture |

What a new-model engineer takes from it (transferability [agnostic] for the method, [arch:DSA/MLA+DPA] for the shape facts):

1. **Prove which backend actually ran** before reading any number. A flag accepted is not a kernel executed. Here one shape (64 q heads per rank under DP attention) produced three failure modes: silent fallback, logged fallback, hard abort. The published "FlyDSL" baseline had in fact run TileLang all along (0 engagements, 16 declines). 2. **Compute the reachable ceiling from a profile** before interpreting a small end-to-end delta: an effect larger than the share of device time the change can touch is not an effect. 3. **Interleave arms (ABBA) and use repeats** when the effect is the size of within-run drift. 4. A profiled run is not a performance measurement; a graph-ON torch trace cannot see the draft-decode graph.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/items/env/environment.md)

## Results

- **PR #51 PTPC=1 vs 0 (ABBA n=3/arm)** — 25.5004 (reference: 25.7468).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/profile-pr51-50-54-c256/README.md)
