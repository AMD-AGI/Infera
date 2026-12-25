# Environment (placeholder form) — TP4 high-concurrency EP sweep, 2026-09-14

Captured first-hand inside the running containers on both nodes; the two probes were identical except
for transient values.

## Hardware
| Item | Value |
|---|---|
| Nodes | <node-A>, <node-B> (one node per run, no cross-node traffic) |
| OS / kernel | Ubuntu 24.04.4 LTS, 6.8.0-107-generic |
| RAM | 2751 GiB |
| GPUs | 8x AMD Instinct MI355X (gfx950), 309220868096 B = 287.98 GiB each; 4 used (`HIP_VISIBLE_DEVICES=0,1,2,3`) |
| CPU | 2x AMD EPYC 9575F (236 logical CPUs; carried from the prior pack-up for the same node class) |

## Software (from inside the container)
| Item | Value |
|---|---|
| Image | `${IMAGE}` — a ROCm SGLang benchmark image, pinned and re-asserted **by digest** before every point (the mutable tag was not the selection criterion) |
| SGLang | `0.0.0.dev16896+g402df1e1e`, commit `402df1e1e453e1e85ec0f5ac4052d36598cc691a` (matches the bench's pinned SGLang) |
| AITER | checkout `2c71811b32c8ce2e1266aedaec199df7d90f597d` (from `git -C /aiter rev-parse HEAD`; the image `AITER_COMMIT` env var says `d9e5ef7c...` and is wrong) |
| torch | `2.9.1+rocm7.2.0`, HIP `7.2.26015` |
| triton | `3.7.0+amd.rocm7.2.0` |
| transformers | 5.12.1 |
| flydsl | 0.3.2 |
| numpy | 2.2.6 |
| Model | `${MODEL_DIR}` = GLM-5.2-MXFP4 (read-only mount) |
| Bench | in-process decode bench repo (`bench/profile_decode.py`, `bench/topology.py`, `bench/batch_state.py`), unmodified; one code hash across all 41 attempts |

## Runtime env set at container creation
`HIP_VISIBLE_DEVICES=0,1,2,3`, `AITER_JIT_DIR=${WORK}/aiter-jit-<image-digest-prefix>` (persists across
points; keyed to the image), `AITER_USE_FLYDSL_MOE_SORTING=1`, `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1`,
`SGLANG_OPT_USE_TOPK_V2=false`, `SGLANG_TIMEOUT_KEEP_ALIVE=900`, `HF_HUB_OFFLINE=1`,
`HF_HOME=${WORK}/hf-cache`, `PYTHONNOUSERSITE=1`, `PYTHONUNBUFFERED=1`.
Container flags: `--network host --ipc=host --shm-size 32g --ulimit memlock=-1:-1
--security-opt seccomp=unconfined`, `/dev/kfd` + `/dev/dri`.

Baked into the image: `BUILD_AITER_ALL=1`, `AITER_USE_SYSTEM_TRITON=1`, `SGLANG_USE_AITER=1`,
`SGLANG_USE_ROCM700A=1`, `SGLANG_ROCM_FUSED_DECODE_MLA=1`, `SGLANG_MOE_PADDING=1`,
`SGLANG_SET_CPU_AFFINITY=1`, `SGLANG_DISABLE_CUDNN_CHECK=1`,
`SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`, `SGLANG_INT4_WEIGHT=0`, `SGLANG_ROCM_DISABLE_LINEARQUANT=0`.

Two control points (`_xs`) additionally ran with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Fixed bench configuration (harness server CLI, as mirrored by the CPU-only `probe_reqpool` CLI)
EAGLE steps 5 / draft tokens 6 / topk 1; `--kv-cache-dtype fp8_e4m3`; `--dsa-decode-backend flydsl
--dsa-prefill-backend flydsl --dsa-topk-backend aiter`; `--moe-a2a-backend none`;
`--disable-radix-cache --skip-tokenizer-init --disable-overlap-schedule --random-seed 1234`.
Simulated acceptance (`--accept-length 3.61`), synthetic physically-initialized FP8 KV prefix,
real weights and real MoE routing, no scheduler.
