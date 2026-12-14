# Environment (placeholder form) - prefill branch overview

The branch spans several phases; each child handoff has its exact environment. Summary:

## Hardware
- AMD Instinct MI355X nodes, 8 GPUs x 288 GB HBM per node, one RDMA NIC per GPU (GPU_n <-> NIC_n NUMA-local).
- Same-node phase (v0.5.21, 2026-10-09..10-21): 1P1D P4D4 on one `<tuning-node>` (prefill GPU0-3, decode GPU4-7),
  KV over Mooncake (HIP IPC path same-node).
- Cross-node phase (v0.5.22, 2026-10-22..10-28): one 4-GPU prefill instance on `<prefill-node>` and one 4-GPU decode
  instance on `<decode-node>` ("4+4"), Mooncake RDMA rail i <-> rail i (8 rails in the llr series).
- Teammate shapes (second-hand results): P8D8 (8 prefill + 8 decode GPUs, DP attention), 2P1D (16 GPUs), 4+8
  (PP4 prefill + TP8 decode, 12 GPUs).

## Software
- `${IMAGE}`: SGLang v0.5.21-based ROCm image + local patches (same-node phase); SGLang v0.5.22-based ROCm image
  (0.5.22.dev20261018+g8dee3f6bdb) + the teammate 4+4 kit patches (cross-node llr series); teammate P8D8 analyses on
  SGLang 0.5.19. Mooncake transfer engine, aiter kernels (gfx950), RCCL, Triton DSA backend.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): 78 layers (3 dense + 75 MoE, 256 routed experts top-8 + shared), MLA latent
  KV fp8_e4m3, DSA sparse attention with an indexer (computed in 21 layers), EAGLE MTP NextN draft layer.

## Prefill configurations referenced
- TP4 / DP4 DP-attention prefill (same-node phase): `--chunked-prefill-size 32768` (8192 per rank), HiCache host
  tier, OffloaderV2 in some rounds, `--mem-fraction-static` 0.85-0.92.
- PP4 x TP1 prefill (cross-node phase): `--tp-size 1 --pp-size 4`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`,
  `--chunked-prefill-size 8192 --max-prefill-tokens 8192`, `--mem-fraction-static 0.88`,
  `--max-running-requests 256`, `--schedule-policy shortest-prefill-first`, HiCache 250 GB per stage write_back,
  `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1` + chunk-wait patch (best stack), EAGLE flags as the decode.

## Workload and measurement
- AgentX closed-loop agentic mix, 3600 s scored window after warm-up, mean ISL ~110-130k tokens.
- Score = total (input incl. cache hits + output) tok/s per GPU over all GPUs of both legs.
- Perf runs used simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61` at EAGLE 5/1/6, 2.99 at 3/1/4): no
  correctness claim.
- Diagnostics: prefill server log (`Prefill batch` lines), Prometheus `/metrics` per rank, torch profiler traces of
  all PP ranks in the same window, the bench JSON.
