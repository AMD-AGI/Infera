# Environment (placeholder form)

| item | value |
|---|---|
| hardware | one node, 8x AMD Instinct MI355X (gfx950); bench used GPUs 4-7 (the deployment's decode GPUs, NUMA 1); a second container on GPUs 0-3 ran shape-only runs in parallel |
| image | `${IMAGE}` = SGLang v0.5.19-based ROCm image + local patches (the image the live decode leg ran; loaded from a tar: the image ID read differently after `docker load`, all 72 RootFS layer DiffIDs were verified identical to the deployment's) |
| sglang | `0.5.19.dev20260917+ga9fb1c3238` |
| aiter | `4ad99832823dde2315b361cbd3b54b1c5c12acd5` |
| triton | 3.7.0 (TRITON commit `42270451990532c67e69d753fbd026f28fcc4840`) |
| torch | `2.9.1+rocm7.2.0` |
| ROCm | 7.2 |
| model | `${MODEL_DIR}` = GLM-5.2-MXFP4 (78 decoder layers + 1 MTP layer) |
| bench | in-process decode bench (tool 3) `sglang_decode_internal_bench_and_profiling`, fork at commit bce29162 + items/code patches (port, replay gate, shape recorder) |
| workset tooling (phase 2) | flashinfer-bench HEAD 15618a67 (schema read from source; dataset repo da915083) |
| container env | `HIP_VISIBLE_DEVICES=4,5,6,7 AITER_JIT_DIR=${WORK}/aiter-jit NCCL_IGNORE_CPU_AFFINITY=1 HSA_NO_SCRATCH_RECLAIM=1 SGLANG_USE_AITER=1 SGLANG_OPT_USE_TOPK_V2=false SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 AITER_USE_FLYDSL_MOE_SORTING=1 SAFETENSORS_FAST_GPU=1 HIP_FORCE_DEV_KERNARG=1 PYTHONHASHSEED=0 SGLANG_DP_USE_GATHERV=1 HF_HUB_OFFLINE=1` |
| analysis host | any host with Python 3 stdlib (analysis scripts need no torch/numpy; a login host with a 4 GB RSS kill limit was used) |

## Deployment matched (decode leg, from the live server's server-info JSON)

TP4 / attention-DP4 / EP1, `moe_a2a=none`; EAGLE steps 5 / draft tokens 6 / topk 1 with simulated acceptance 3.61;
KV fp8_e4m3 page 64; `attention_backend=dsa`, `dsa_prefill_backend=triton`, `dsa_decode_backend=triton`,
`dsa_topk_backend=sgl-kernel`; `index_share_for_mtp_iteration=true`; resolved `speculative_attention_mode=prefill`;
`--disable-custom-all-reduce` + aiter all-reduce fusion; fused qk-norm-rope; mem fraction 0.85;
`max_running_requests 64`; decode CUDA graph bs 1..8,10,12,...,64; `max_total_num_tokens` 2,226,368 per rank.
Deployment ITL p50 13.3 ms, observed accept length ~3.56.

## Live workload used to pick the point (AgentX run at C40, decode log, profiling window ~1 h)

| item | value |
|---|---|
| ISL | p50 110,498 / mean 145,279 / p90 275,315 / p95 337,078 |
| OSL (actual) | p50 390 / mean 987 / p90 2,345 |
| running requests per DP rank | mode 3, p50 4, p90 6, max 15 (7,356 log lines) |
| context per running request | p50 ~237K (time-weighted) |

The decode log these were read from no longer exists; keep raw inputs of every distribution you derive.
