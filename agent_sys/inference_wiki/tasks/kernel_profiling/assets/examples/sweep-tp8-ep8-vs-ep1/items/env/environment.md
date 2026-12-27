# Environment (placeholder form)

## Hardware
| item | value |
|---|---|
| node | `<node-A>`: one bare-metal host, no scheduler, verified idle before the first point (`docker ps` empty, `rocm-smi` 0 % on all GPUs) |
| GPU | 8x AMD Instinct MI355X, gfx950, 288 GB each; all 8 used (`HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`) |
| GPU driver | ROCm driver 6.16.13 |
| CPU / RAM | 2x AMD EPYC 9575F (64 cores/socket, 256 logical CPUs), 3.0 TiB |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-107-generic |
| network | 8x 400 Gb/s RDMA rails present but unused (single-node run) |

The C=256 EP1 profile ran on a different node (`<node-B>`, same GPU type) with a different image.

## Software (the sweep image `${IMAGE}`, pinned by digest)
| component | version |
|---|---|
| SGLang | `402df1e1e453e1e85ec0f5ac4052d36598cc691a` (`0.0.0.dev16896+g402df1e1e`) |
| AITER | `2c71811b32c8ce2e1266aedaec199df7d90f597d` (from `git -C /aiter rev-parse HEAD`; the image env var `AITER_COMMIT` carries a different commit; why was not investigated, the checked-out tree is what ran) |
| torch | `2.9.1+rocm7.2.0` |
| triton | `3.7.0+amd.rocm7.2.0` |
| transformers | `5.12.1` |
| FlyDSL | `0.3.2` |
| Python | 3.10.12 |

## Model
`${MODEL_DIR}` = GLM-5.2-MXFP4 (78 layers + 1 NextN predict layer, ~408 GB, 282 shards), mounted read-only.

## Bench
In-process decode bench `sglang_decode_internal_bench_and_profiling/bench/profile_decode.py` from the
team's internal SGLang bench-script repo; used unmodified for the sweep (working-tree diff 0 bytes, code
hashes identical across all 20 points). The C=256 profiles need the opt-in profiling module
(`bench/profiling_<suffix>.py` in that repo; commit `23f472d2`).

## Container
`--network host --ipc=host --shm-size 32g --ulimit memlock=-1:-1 --security-opt seccomp=unconfined
--device=/dev/kfd --device=/dev/dri --group-add video --group-add render --user <uid>:<gid>`,
model `:ro`, workspace rw.
Because the workspace was on a root_squash share and the uid was directory-only (not in the image NSS),
three bind-mounts were added: a writable copy of the image's `/tmp/aiter_configs` (tuned GEMM CSVs,
copied byte-for-byte), a synthesized `/etc/passwd` + `/etc/group`, and an explicit `PATH` without
`/root/.cargo/bin`.

## Environment variables that affect the result
Set by the container script: `AITER_USE_FLYDSL_MOE_SORTING=1`, `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1`,
`SGLANG_OPT_USE_TOPK_V2=false`, `SGLANG_TIMEOUT_KEEP_ALIVE=900`, `HF_HUB_OFFLINE=1`,
`AITER_JIT_DIR=${WORK}/aiter-jit-<digest>` (persists across points; cold first point is slow),
`PYTHONNOUSERSITE=1`, `PYTHONUNBUFFERED=1`.
Image defaults kept: `SGLANG_USE_AITER=1`, `SGLANG_MOE_PADDING=1`, `SGLANG_ROCM_FUSED_DECODE_MLA=1`,
`SGLANG_SET_CPU_AFFINITY=1`, `SGLANG_USE_ROCM700A=1`, `HIP_FORCE_DEV_KERNARG=1`,
`HSA_NO_SCRATCH_RECLAIM=1`, `NCCL_MIN_NCHANNELS=112`, `ROCM_QUICK_REDUCE_QUANTIZATION=INT8`,
`TORCHINDUCTOR_MAX_AUTOTUNE=1`, `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`.

## Resolved SGLang server_cli (from each point's config)
```
--model-path ${MODEL_DIR} --tp-size 8 --ep-size <8|1> --dp-size 8 --moe-a2a-backend none
--max-running-requests <C> --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope
--mem-fraction-static 0.85 --enable-dp-attention --speculative-algorithm EAGLE
--speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-eagle-topk 1
--kv-cache-dtype fp8_e4m3 --dsa-decode-backend flydsl --dsa-prefill-backend flydsl
--dsa-topk-backend aiter --cuda-graph-bs-decode <C/8> --cuda-graph-max-bs-decode <C/8>
--random-seed 1234 --disable-radix-cache --skip-tokenizer-init --disable-overlap-schedule
--trust-remote-code
```
Bench side: input_len 70000, output_len 10000, accept_length 3.61 (match-expected, real-draft-token),
warmup_steps 10, seed 1234, CUDA graph on, max_steps 0 (full OSL). Attention backend resolved to
`DeepseekSparseAttnBackend` for target and draft; sparse MLA decode actually ran on TileLang (FlyDSL
declines 64 local Q heads).

## Memory per rank
KV pool 3,448,128 tokens (EP8) / 3,471,936 (EP1), page 64, reserved 80,064 tokens per request,
speculative reserve 12; `target_initialized_bytes` 164.48 GB (EP8) / 165.61 GB (EP1).
