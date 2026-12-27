# Environment (placeholder form) — DCP-on-PD enablement, GLM-5.2, 2026-10-21/22

## Hardware
- `<node-A>`: 8 x AMD Instinct MI355X (gfx950). Prefill GPUs 0-3, decode GPUs 4-7 (same-node 1P1D P4D4).
- Gate runs (pdBe-r1, pdBeperf-r1..r4) on an amdgpu 6.14.14 node; later rounds (pdBe-r5g, r5b, the DP2 x DCP2 E2 rounds)
  on amdgpu 6.16.13 nodes, which needed `HSA_ENABLE_SDMA=0` on every engine container (weight load hung otherwise).
- KV data plane: Mooncake over XGMI via HIP IPC (RDMA NICs filtered out with a non-matching `MC_TE_FILTERS`).
  Later cross-node use of the same decode recipe: `<prefill-node>` -> `<decode-node>` over RDMA (see `dcp-pack-fix`).

## Software
| Component | Version |
|---|---|
| `${IMAGE}` | SGLang v0.5.22-based ROCm image + local patches: upstream SGLang ROCm v0.5.22 image (rocm720, mi35x, 2026-10-20 build) + the earlier local image recipe + Mooncake rebuilt with Mooncake PR #4340 (build needed an extra `cmake --install` of yalantinglibs, absent in the base) |
| sglang in image | 0.5.22.dev20261020 (contains #43735, DSA DCP for CUDA/trtllm) |
| sglang source used (mounted read-only over the image's `python/sglang` on BOTH legs) | main `fda84f80b7` + PR #44322 (merge `4792dc0e52`) + 31 local commits; gate pdBe-r1 at `ae529c96bf`, graph gate and later rounds at `93034eba91` |
| aiter | 0.1.25.dev178 |
| triton | 3.7.0 (amd, ROCm 7.2.0) |
| torch | 2.9.1+rocm7.2.0 |
| ROCm | 7.2.0 |
| Model | `${MODEL_DIR}` = GLM-5.2-MXFP4 (64 heads, 78 layers, kv_lora_rank 512, index_topk 2048, 21 full + 57 shared indexer layers, 1 NextN draft layer) |
| Benchmark | InferenceX AgentX replay (aiperf 0.12.0), C40, 3600 s window; perf with `SGLANG_SIMULATE_ACC_LEN=3.61` |

## Env (both legs; same-node runbook)
```
SGLANG_USE_AITER=1  SGLANG_TIMEOUT_KEEP_ALIVE=900
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1800  SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1800
MC_GID_INDEX=1  MC_TE_FILTERS=<nonexistent-device-name>  MC_DISABLE_HIP_TRANSPORT=1
MC_ENABLE_DEST_DEVICE_AFFINITY=1  MOONCAKE_DISABLE_HIP_DMABUF=0
MC_LOG_LEVEL=INFO
```
- The runbook also listed `HSA_ENABLE_IPC_MODE_LEGACY=1`; the audited pdBe-r1 / pdBeperf-r4 containers had it unset.
- `SGLANG_OPT_USE_TOPK_V2`: the runbook planned prefill false / decode true; the audited pdBe-r1 and pdBeperf-r4
  containers had `false` on both legs. It is not read on the decode when the split-indexer knobs are on (later code read).
- One aiter JIT cache directory per container / GPU slot / image ID.
- Perf runs only, decode only: `SGLANG_SIMULATE_ACC_LEN=3.61 SGLANG_SIMULATE_ACC_METHOD=match-expected
  SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`. Correctness runs: no `SGLANG_SIMULATE_*`.
- ROCm debug agent: ON in pdBe-r1 .. pdBeperf-r4 (amdgpu 6.14 node, no abort); OFF for perf from r5b (it aborted a
  prefill scheduler in 2/2 perf runs on amdgpu 6.16 nodes; cause not established).
- Prefill as ran: TP4 + DPA4, EP1, mem 0.85, chunk 8192, HiCache on, `index_share_for_mtp_iteration` false, no EAGLE.
