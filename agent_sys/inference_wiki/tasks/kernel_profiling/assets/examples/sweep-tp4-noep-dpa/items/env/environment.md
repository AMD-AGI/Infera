# Environment (placeholder form)

## Hardware (probed on the node after the runs, 2026-09-11)
| Item | Value |
|---|---|
| Node | `<tuning-node>`, one node, single-node experiment (no cross-node traffic) |
| GPUs | 8 x AMD Instinct MI355X (gfx950, read from runtime.log); 4 used, `HIP_VISIBLE_DEVICES=0,1,2,3` |
| CPU | 2 x AMD EPYC 9575F 64-core, 236 logical CPUs |
| RAM | 2.7 TiB |
| OS / kernel | Ubuntu 24.04.4 LTS / 6.8.0-107-generic |
| GPU driver | ROCm driver 6.14.14 |
| Allocation | an exclusive Slurm allocation on `<cluster>`; the scripts refuse to run unless the allocation is RUNNING on the expected node |

Gap: per-GPU VRAM/util and the container package inventory were not re-probed after the runs (the
docker daemon on the node had failed by then); the image-content versions below are carried over from
the 09-10 pack-up of the same image digest (second-hand for this sweep, same by construction).

## Software
| Item | Value |
|---|---|
| Image | `${IMAGE}` = SGLang ROCm image pinned by digest (base `lmsysorg/sglang:v0.5.18-rocm720-mi35x`) + bench repo mounted; loaded from a local archive, never pulled |
| SGLang | `402df1e1e453e1e85ec0f5ac4052d36598cc691a` (`pinned_sglang` in every result) |
| AITER | `2c71811b32c8ce2e1266aedaec199df7d90f597d` (carried over) |
| torch / Python / Triton | `2.9.1+rocm7.2.0.git7e1940d4` / 3.10 / `3.7.0+amd.rocm7.2.0.git89002410` (carried over) |
| FlyDSL / transformers | 0.3.2 / 5.12.1 (carried over) |
| Model | `${MODEL_DIR}` = GLM-5.2-MXFP4 (quark MXFP4), mounted read-only |
| Bench | in-process decode bench `sglang_decode_internal_bench_and_profiling/bench/profile_decode.py` (`${BENCH_ROOT}`), repo HEAD `4b2b3bc39cc019a9c651c1bfdfd35eb6e63dcbae`; sha256 of `bench/*.py` identical across all 14 points |

## Container environment that affects the result (both arms)
`HIP_VISIBLE_DEVICES=0,1,2,3`, `AITER_JIT_DIR=${WORK}/aiter-jit-<image-digest-prefix>` (persists between
points; cold only on the first point), `AITER_USE_FLYDSL_MOE_SORTING=1`,
`SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1`, `SGLANG_OPT_USE_TOPK_V2=false`,
`SGLANG_TIMEOUT_KEEP_ALIVE=900`, `HF_HUB_OFFLINE=1`, `PYTHONNOUSERSITE=1`, `PYTHONUNBUFFERED=1`.
Docker: `--network host --ipc=host --shm-size 32g --ulimit memlock=-1:-1 --security-opt seccomp=unconfined
--device=/dev/kfd --device=/dev/dri --group-add video --group-add render`.

## Resolved bench configuration (server_cli, identical except bs / ep)
`--tp-size 4 --ep-size <1|4> --dp-size 4 --moe-a2a-backend none --enable-aiter-allreduce-fusion
--enable-fused-qk-norm-rope --mem-fraction-static 0.85 --enable-dp-attention --speculative-algorithm EAGLE
--speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-eagle-topk 1
--kv-cache-dtype fp8_e4m3 --dsa-decode-backend flydsl --dsa-prefill-backend flydsl --dsa-topk-backend aiter
--cuda-graph-bs-decode <C/4> --cuda-graph-max-bs-decode <C/4> --random-seed 1234 --disable-radix-cache
--skip-tokenizer-init --disable-overlap-schedule --trust-remote-code`.
Bench side: input_len 70000, output_len 10000, accept_length 3.61 (`match-expected`,
`real-draft-token`), warmup_steps 10, seed 1234, CUDA graph on, max_steps 0.
Per-rank memory, constant across C: KV pool 2,436,864 tokens, target 108.26 GB, draft 1.61 GB, page size 64,
reserved tokens per request 80,064, max_memory_allocated 237.17 GiB.

## Access needed (names only, no values)
Cluster account with exec rights into your own allocation; docker on the compute node; read access to the
model and the image archive. No registry login, HF token or API key.
