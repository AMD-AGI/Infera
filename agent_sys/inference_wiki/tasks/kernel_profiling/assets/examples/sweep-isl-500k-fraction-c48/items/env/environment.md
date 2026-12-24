# Environment (placeholder form)

| item | value |
|---|---|
| node | <node-B>: 8x AMD Instinct MI355X, 2x EPYC 9575F (64 cores each), 3023 GB RAM, kernel 6.8.0-107-generic, ROCm driver 6.14.14 |
| sibling series node | <node-A> (the C=64 / 300K series); image transferred from <node-A> with `docker save | ssh | docker load`, digest verified equal on both |
| scheduler | Slurm hold on the node; other users' containers on the host ignore it |
| image | ${IMAGE}: base `lmsysorg/sglang:v0.5.18-rocm720-mi35x`; team SGLang fork branch `dev_glm52_0907` at `56fae0a51` + fork PRs #51 and #50 (installed `0.0.0.dev16902+g51f33fafb`); aiter `2c71811b` unpatched; torch 2.9.1+rocm7.2.0; python 3.10.12 |
| bench | internal decode bench (`sglang_decode_internal_bench_and_profiling/bench/profile_decode.py`), bind-mounted from the bench repo working tree at `4676ec90` (`--input-len-spec` added in `bce29162`); per-point `git_head.txt` + `code_hashes.sha256` record what ran |
| harness pin | result files report `pinned_sglang 402df1e1` (bench expected-commit field; not the installed fork head) |
| model | ${MODEL_DIR} = GLM-5.2-MXFP4, 408 GB, 282 safetensors shards on NFSv3 (read 4.9 GB/s, ~83 s whole model); `max_position_embeddings` 1048576, `index_topk` 2048, 64 attention heads |
| layout | TP8, EP1 (`moe_a2a_backend none`), DP-attention dp 8, attn_tp 1, local batch 6 |
| spec decode | EAGLE steps 5 / draft tokens 6 / topk 1, `--accept-length 3.61` simulated |
| KV | `fp8_e4m3`, page 64, pool 3,471,936 tokens per rank at `--mem-fraction-static 0.85` |
| attention | requested FlyDSL (prefill + decode); FlyDSL declines 64 local heads; executed fallback not logged (TileLang inferred from the dispatch code) |
| CUDA graph | on (target graph iterations 2768) |
| AITER JIT cache | warm after warm-up: 1228 files (fresh container: 0) |
| access | ssh to the node, groups docker / video / render; no registry login, no secrets |
| timing | warm-up 10:24-10:34 UTC, series 10:35:38 - 11:05:41 UTC (driver console; the pack-up's environment.md says ~11:32), one contiguous window |
