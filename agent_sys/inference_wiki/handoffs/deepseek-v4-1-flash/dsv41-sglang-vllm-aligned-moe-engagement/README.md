# DeepSeek-V4.1 SGLang vLLM-aligned MoE engagement check

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:p` `bottleneck:kernel` `method:profiling` `main-kernel:moe` `main-kernel:sparse-mla`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/kernel_profiling/README.md)

## Purpose

Verify the actual A4W4 MoE path after bringing up the vLLM-aligned SGLang configuration.

## Run and environment

2026-11-30, MI355X, SGLang 6be0d75ae, P2D2 C640, source r24-B eight-step TP0 trace. Two concurrent slots on the node; source quality check measured the effective candidate.

[Recorded environment](content/items/env/environment.md).

## Results

The source r24-B engine profile on actual serving requests confirmed `gemm1_a4w4_port` at 1275 μs/call (vLLM reference 1240 μs); matched trace RCCL 1.57 ms/call in the B arm versus 1.74 ms in A. Source GSM8K-200 was 0.895 for B and 0.885 for A, measured through the router on the source serving stack under simulated acceptance 3.51 (match-expected, real-draft-token); it is not a native-acceptance gate. The source identified a major remaining sparse-MLA gap (2.52 vs 1.06 ms/call). The successful B deployment demonstrates that this A4W4 path engages in the measured image. Concurrent-node slot interference confounded throughput, so no independent throughput improvement is established.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Reuse the recorded engine A4W4 dispatch and compare source-style per-call profiling at matched actual shapes. Inspect active GEMM1 and RCCL calls and model quality, and ensure the control and candidate are isolated on their task-owned GPUs before using a performance comparison.

## Limitations

Source same-node runs were concurrent and the later same B configuration under less slot contention differed substantially. Scope is successful active-dispatch and output-gate evidence; no isolated throughput rating.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-engagement.md](content/items/result/source-engagement.md)
