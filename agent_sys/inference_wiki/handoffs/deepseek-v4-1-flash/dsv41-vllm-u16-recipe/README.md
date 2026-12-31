# DeepSeek-V4.1 vLLM 1P1D u16 repeated deployment recipe

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:all` `method:deployment` `workload:agentic`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Reproduce the known qualified high-concurrency recipe and keep exact deployment source/measurement boundaries.

## Run and environment

2026-12-14–17 source, MI355X P2/D2 GPUs DP2 TP1, AgentX C1152 ~105 minutes; image `infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`, vLLM main 899943466 plus PR stack, fused Q RoPE, corrected FP8 combine and decode MoE overlap. [Image recipe and resolved arm configuration](content/items/code/README.md), derived from Infera 3e836a927; exact registry image digest not recorded in selected source. Scored workload uses connector-injected synthetic DSpark golden acceptance (K2, 2.43); separate real-input smoke and accuracy gates.

[Recorded environment](content/items/env/environment.md).

## Results

Six qualifying non-first formal u16 runs on three nodes measured 842,331–853,339 tok/s/GPU, mean 847,824. Separate source gates passed across recorded runs (GSM8K 0.960–0.985 and needles); a later same-node u16/k50old pair measured 842,331 versus 835,496, +0.8% within historical old-stack range. A source same-node A/B/A sequence discarded the first job round before recording the qualified later pair; later u16 GSM8K 0.985 and all needles passed, with no INVALID. No speedup attribution to migration is established.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Build the engine image and apply the resolved u16 arm as the [shipped recipe](content/items/code/README.md) describes; replay compatible 1P1D with DP2 per leg, UMBP and Mooncake, P split AG/RS, D-only FP8 combine overlap, agreed workload and golden acceptance. Reproduce with a task-owned environment and exact upstream versions, check both roles and native gates, discard first allocation warm-up, then repeat official scored runs.

## Limitations

The measured repeated recipe is a baseline with reproducible source context, no isolated migration benefit. The source later scheduler implementation and newer image are separate experiments. The selected source does not establish the image digest or a fully reconstructed run artifact for each scored point.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pd-repeat.md](content/items/result/source-pd-repeat.md)
- u16 overlay fp8_combine.py (before its step 3) and pynccl.py: not shipped, unchanged upstream files. vllm-project/vllm `6e4f92e5717dd71a2fa8cdbf17f361145023d7c6` (PR #72385), [vllm/distributed/device_communicators/fp8_combine.py](https://github.com/vllm-project/vllm/blob/6e4f92e5717dd71a2fa8cdbf17f361145023d7c6/vllm/distributed/device_communicators/fp8_combine.py), [vllm/distributed/device_communicators/pynccl.py](https://github.com/vllm-project/vllm/blob/6e4f92e5717dd71a2fa8cdbf17f361145023d7c6/vllm/distributed/device_communicators/pynccl.py)
- u16 overlay sparse_mla_fp8.py: not shipped, unchanged upstream file. ROCm/aiter `b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7` (PR #7997 head), [aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py](https://github.com/ROCm/aiter/blob/b7c8a1ccde9d161fe38e4da68a28e88defdc9ee7/aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py)
