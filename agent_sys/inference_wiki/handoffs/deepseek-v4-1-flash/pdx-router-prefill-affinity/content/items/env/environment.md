# Environment (placeholder form)

## Hardware
- 8x AMD Instinct MI355X (gfx950) per node, one RDMA NIC per GPU (ionic), KV transfer over Mooncake RDMA (`ionic_2`).
- One node per run: P0 = GPUs 0,1 (TP2, attention DP2), P1 = GPUs 2,3 (TP2, DPA2), D = GPUs 4-7 (TP4, DPA4, EP4).
- r57 and v187n3 on cluster A (`<cluster-a-node>`), E1 and E1b on cluster B (`<cluster-b-node>`); same GPU type.
  Cross-cluster check: SGLang 1.0 nightly native scored 321,959.9 on cluster B vs 324,644.0 on cluster A (0.8%).

## Software
| run | image | SGLang | router |
|---|---|---|---|
| r57, E1, E1b | `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` | 0.5.23.dev20261111, commit 6be0d75ae | `sglang_router.launch_router` (sgl-model-gateway 0.3.2) |
| v187n3 | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` | 1.0.0.dev20261201, commit 5d521f0d2a, aiter 581579ab, Triton 3.8.0 | Rust `sgl-router` |
Image digests were not captured at run time (tags as listed).

## Engine flags (identical for r57 / E1 / E1b; only the router line differs)
- Model DeepSeek-V4.1-Flash (`<model_dir>`), P `--mem-fraction-static 0.85 --enable-hierarchical-cache --hicache-ratio 1.5
  --schedule-policy shortest-prefill-first --chunked-prefill-size 16384 (resolved) --max-running-requests 512`,
  D `--mem-fraction-static 0.84 --max-running-requests 1024 --cuda-graph-max-bs-decode 256`, Mooncake `ionic_2`,
  a GEM KV allocator and an Engram-host-table-in-GTT overlay (local patches, unchanged across the three runs).
- Env on P and D: `HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 HSA_USERPTR_FOR_PAGED_MEM=0` plus the
  overlay's switches.

## Client / workload
- InferenceX AgentX via AIPerf `agentx profile`, dataset `semianalysis_cc_traces_weka_062126`, `--concurrency 768
  --benchmark-duration 1200 --warmup-requests-per-lane 1`, agentic_replay timing (idle gaps capped at 10 s); 768 lanes
  sampled from 393 traces; identical lane sample in all runs. The client sends `X-SMG-Routing-Key` per conversation.
- Mean ISL ~109-124k tokens (p99 ~650k), mean OSL ~930.
