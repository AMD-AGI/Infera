# DeepSeek-V4.1 SGLang in-place uniform E4M3 decode KV

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:reduce-tpot` `stage:d` `bottleneck:capacity` `method:precision` `main-kernel:sparse-mla`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Use the tested uniform FP8 layout for real decode, target verify and DSpark draft graphs while measuring capacity and actual forward cost.

## Run and environment

2026-11-30, MI355X, SGLang 6be0d75ae, TP2 DPA2 EP2, memory fraction 0.85, DSpark block 5 and simulated acceptance 3.51 for timing. V4 incumbent has 584-byte rows; P7 uniform rows have 512 bytes.

[Recorded environment](content/items/env/environment.md).

## Results

At the same memory fraction, the uniform 512-byte E4M3 KV layout increased usable D token capacity by 16.8% (non-speculative) and 17.6% (DSpark target). Graph Tool2 DSpark fixed batches measured 62.67→58.47 ms at ISL 6900 C256 (two runs/arm) and 32.35→30.03 ms at ISL 27000 C64 (one run/arm). Replay after in-place metadata rewrite matched the eager output bitwise; zero-length rows produced exact zeros. Independent sampled FP32-reference checks showed an additional relative Frobenius error of 0.007–0.009 over the V4 path and no NaNs; real generate/needle answers matched in four prompts, real acceptance 3.90 vs 3.98. Input saturation was not exercised.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Rebuild the measured P7 overlay on SGLang 6be0d75ae, the tree in `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`; upstream commit `6be0d75ae060699396a6cab5f356ef499b90de5a` has the same base files. Paths are relative to `python/sglang/`. Check each md5 before the next step. The retained files and diffs replace contributor, maintainer and site names in comments and docstrings, so the md5 values of steps 2 and 3 are those of the published files; the measured build's files differ from them only in those comments and docstrings, and SOURCE.json records the SHA-256 of the original files.

| Step | File | Input | Expected md5 |
| --- | --- | --- | --- |
| 1. Base | `srt/layers/attention/deepseek_v4_backend_hip_radix.py` | SGLang 6be0d75ae | `d30738bde89aee14ab97ec80770d9e86` |
| 1. Base | `srt/models/deepseek_v4.py` | SGLang 6be0d75ae | `4d9c421918b738c4b6273983f192f12d` |
| 1. Base | `srt/mem_cache/deepseek_v4_memory_pool.py` | SGLang 6be0d75ae | `a31f97c69a0f1995e60503d6e2984297` |
| 1. Base | `srt/model_executor/pool_configurator.py` | SGLang 6be0d75ae | `89b10153c3476553f4b4a91db95ed9f6` |
| 1. Base | `kernels/ops/attention/fused_qk_norm_rope_store.py` | SGLang 6be0d75ae | `ebde440758237f1e47168f70025aa283` |
| 1. Base | `srt/mem_cache/memory_pool_host.py` | SGLang 6be0d75ae | `7a8632cf59b84b0c9a17f275547eb339` |
| 2. Copy | `srt/layers/attention/deepseek_v4_backend_hip_radix.py` | [Retained P7 backend](content/items/code/overlay/deepseek_v4_backend_hip_radix.py) | `bea3bdb18a5916ded83b5053c5e8ab27` |
| 2. Copy | `srt/models/deepseek_v4.py` | [Retained P7 model](content/items/code/overlay/deepseek_v4.py) | `0400f39c5283b913d37dd5129f89c558` |
| 2. Copy | `srt/layers/attention/p4_vsmla/driver.py` | [Retained P7 driver](content/items/code/overlay/p4_vsmla/driver.py) | `6ff6d71867c8af31b032a98c9e38819c` |
| 2. Copy | `srt/layers/attention/p4_vsmla/__init__.py` | [P4 Handoff](../dsv41-sglang-p4-vllm-sparse-prefill/README.md) file, unchanged | `0f6e2c5877386d4fa1ec11be2c78462c` |
| 2. Copy | `srt/layers/attention/p4_vsmla/sparse_mla_fp8_gluon.py` | P4 Handoff file, unchanged | `f18dcb07cdcf5c12131ef0cf4fea9806` |
| 2. Copy | `srt/layers/attention/p4_vsmla/sparse_mla_gluon.py` | P4 Handoff file, unchanged | `15109e3099a59cccabecacc1ecfff6e4` |
| 3. Patch | `srt/mem_cache/deepseek_v4_memory_pool.py` | [p6_vs_6be_deepseek_v4_memory_pool.diff](content/items/code/patches/p6_vs_6be_deepseek_v4_memory_pool.diff) | `868b6b63b9ffc4709d4952a75ef0b75d` |
| 3. Patch | `srt/model_executor/pool_configurator.py` | [p6_vs_6be_pool_configurator.diff](content/items/code/patches/p6_vs_6be_pool_configurator.diff) | `1768e4e363c2ae8f1b206c412ce66d36` |
| 3. Patch | `kernels/ops/attention/fused_qk_norm_rope_store.py` | [p6_vs_6be_fused_qk_norm_rope_store.diff](content/items/code/patches/p6_vs_6be_fused_qk_norm_rope_store.diff) | `13be77399234ce33579601b2190a59c4` |
| 3. Patch | `srt/mem_cache/memory_pool_host.py` | [p7_vs_6be_memory_pool_host.diff](content/items/code/patches/p7_vs_6be_memory_pool_host.diff) | `b6f452ca60991a0599bfbd2b596bd609` |

Apply each 6be-based diff to the file in its row, for example `patch srt/mem_cache/deepseek_v4_memory_pool.py < p6_vs_6be_deepseek_v4_memory_pool.diff`. The P4 Handoff's own `driver.py` (`2c410c625b80f31b9bd891962a2cf13a`) is replaced. The `memory_pool_host.py` change only adds logging under `SGLANG_P7_HICACHE_LOG=1`: the in-process container mounted it, and the serving stack did not.

The `p6_vs_p5_*` diffs record the P6 step against the private P5 overlay, and the `p7_vs_p6_*` diffs record the P7 step. Neither is an apply step: applied forward to the P4 Handoff files or the 6be0d75ae model, they do not rebuild the measured files, because the P5 step is missing. Reverse-applied to the retained files, `p7_vs_p6_*` and then `p6_vs_p5_*` give the source's P6 backend `16acf10d56e23863e9e1c50a75a1ae2f` and driver `7ce6ae8b73a2986e9628de69b199369b`, and its P5 backend `b841698c7622cd75aa7a471c46046094`, driver `59b9d273bf50051b4d74e6cbb68e4ac1` and model `7d3a864f40dc82c71af03a95b4eecabb`, with the same name replacements; before them, the source recorded `b74190102b36bd144c25550199a272f8`, `2adcafd4edf5f5e63d221c1813554470`, `73e6a7cc273ad910ba3aa08730908785`, `8536d455db7f6216eb5ba3e8c75d9cee` and `8e6ddcd7808fdf7f808d59a4fff7204e`. The model is unchanged from P6 to P7. The diffs separate the uniform-KV changes from the earlier P3, P4 and P5 code in the retained files.

The retained backend, model and driver contain the P5 fused inverse-RoPE and MXFP8 prefill epilogue. Every in-process Tool2 and sanity arm, V4 and P7 alike, set the prefill-only gates `SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 SGLANG_DSV4_P5_FUSED=1 SGLANG_USE_AITER_MOE_GU_ITLV=0` on its engine, in a container with `SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true`. P7 adds `SGLANG_DSV4_VLLM_KV_LAYOUT=1`, and the DSpark timing points add `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`. In serving, these four prefill-only settings are set on P only, and `SGLANG_DSV4_VLLM_KV_LAYOUT=1` on both P and D.

Apply matching uniform layout to both serving legs when testing transport, and enable `SGLANG_DSV4_VLLM_KV_LAYOUT=1` on the proper paired candidate. Run the recorded `op_test_p7.py` reference and graph-rewrite checks and a matched full-step run with the original D preset. Inspect effective token capacity and layout signature before serving.

## Limitations

No saturation stress, broad long-context quality or actual Mooncake transfer was established by the scoped graph tests. Low-occupancy and non-speculative steps can regress from CSR construction; the 27k timing is one arm each. The source explicitly did not establish a valid isolated E2E gain.

The retained P7 files include the P5 fused prefill epilogue. Every in-process Tool2 and sanity arm set its gate together with the P3 and P4 prefill gates, so no retained P7 measurement isolates its effect on the capacity, step-time and sanity results. The Wiki does not admit P5 as an optimization. Its code ships here only so that the measured build can be rebuilt, and this is not an optimization claim for P5.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-p7.md](content/items/result/source-p7.md)
- [Retained source artifact: op-check.json](content/items/result/op-check.json)
- [Retained source artifact: op-test-p7.py](content/items/code/op-test-p7.py)
- [Retained source artifact: deepseek_v4_backend_hip_radix.py](content/items/code/overlay/deepseek_v4_backend_hip_radix.py)
- [Retained source artifact: deepseek_v4.py](content/items/code/overlay/deepseek_v4.py)
- [Retained source artifact: driver.py](content/items/code/overlay/p4_vsmla/driver.py)
- [Attribution and license notice](content/items/code/NOTICE.md)
- [Retained source artifact: p6_vs_6be_deepseek_v4_memory_pool.diff](content/items/code/patches/p6_vs_6be_deepseek_v4_memory_pool.diff)
- [Retained source artifact: p6_vs_6be_fused_qk_norm_rope_store.diff](content/items/code/patches/p6_vs_6be_fused_qk_norm_rope_store.diff)
- [Retained source artifact: p6_vs_6be_pool_configurator.diff](content/items/code/patches/p6_vs_6be_pool_configurator.diff)
- [Retained source artifact: p6_vs_p5_backend.diff](content/items/code/patches/p6_vs_p5_backend.diff), a change record against the private P5 overlay
- [Retained source artifact: p6_vs_p5_driver.diff](content/items/code/patches/p6_vs_p5_driver.diff), a change record against the private P5 overlay
- [Retained source artifact: p6_vs_p5_model.diff](content/items/code/patches/p6_vs_p5_model.diff), a change record against the private P5 overlay
- [Retained source artifact: p7_vs_6be_memory_pool_host.diff](content/items/code/patches/p7_vs_6be_memory_pool_host.diff)
- [Retained source artifact: p7_vs_p6_deepseek_v4_backend_hip_radix.diff](content/items/code/patches/p7_vs_p6_deepseek_v4_backend_hip_radix.diff), a change record of the P7 step
- [Retained source artifact: p7_vs_p6_driver.diff](content/items/code/patches/p7_vs_p6_driver.diff), a change record of the P7 step
