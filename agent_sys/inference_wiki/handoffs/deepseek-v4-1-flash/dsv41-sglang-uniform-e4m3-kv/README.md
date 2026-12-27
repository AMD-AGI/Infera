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

Rebuild the measured P7 overlay on SGLang 6be0d75ae, the tree in `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`; upstream commit `6be0d75ae060699396a6cab5f356ef499b90de5a` has the same base files. Paths are relative to `python/sglang/`. Check each md5 before the next step.

| Step | File | Input | Expected md5 |
| --- | --- | --- | --- |
| 1. Base | `srt/layers/attention/deepseek_v4_backend_hip_radix.py` | SGLang 6be0d75ae | `d30738bde89aee14ab97ec80770d9e86` |
| 1. Base | `srt/models/deepseek_v4.py` | SGLang 6be0d75ae | `4d9c421918b738c4b6273983f192f12d` |
| 1. Base | `srt/mem_cache/deepseek_v4_memory_pool.py` | SGLang 6be0d75ae | `a31f97c69a0f1995e60503d6e2984297` |
| 1. Base | `srt/model_executor/pool_configurator.py` | SGLang 6be0d75ae | `89b10153c3476553f4b4a91db95ed9f6` |
| 1. Base | `kernels/ops/attention/fused_qk_norm_rope_store.py` | SGLang 6be0d75ae | `ebde440758237f1e47168f70025aa283` |
| 1. Base | `srt/mem_cache/memory_pool_host.py` | SGLang 6be0d75ae | `7a8632cf59b84b0c9a17f275547eb339` |
| 2. Copy | `srt/layers/attention/deepseek_v4_backend_hip_radix.py` | [Retained P7 backend](content/items/code/overlay/deepseek_v4_backend_hip_radix.py) | `58bf5fb00d2e0aedcb0ef7a38e5ec97c` |
| 2. Copy | `srt/models/deepseek_v4.py` | [Retained P7 model](content/items/code/overlay/deepseek_v4.py) | `259bb07e8fcb3af58c9963a36d0b14b4` |
| 2. Copy | `srt/layers/attention/p4_vsmla/driver.py` | [Retained P7 driver](content/items/code/overlay/p4_vsmla/driver.py) | `377257e66e9b27aaa5dc18c97b526450` |
| 2. Copy | `srt/layers/attention/p4_vsmla/__init__.py` | [P4 Handoff](../dsv41-sglang-p4-vllm-sparse-prefill/README.md) file, unchanged | `4bdff66dffbbf060628e1ae875c00cb1` |
| 2. Copy | `srt/layers/attention/p4_vsmla/sparse_mla_fp8_gluon.py` | P4 Handoff file, unchanged | `3cdda146f79c15d80e6d510eca945b73` |
| 2. Copy | `srt/layers/attention/p4_vsmla/sparse_mla_gluon.py` | P4 Handoff file, unchanged | `9d2cad75e8d81075954889c794f2c4f6` |
| 3. Patch | `srt/mem_cache/deepseek_v4_memory_pool.py` | [p6_vs_6be_deepseek_v4_memory_pool.diff](content/items/code/patches/p6_vs_6be_deepseek_v4_memory_pool.diff) | `91948ee9421bde567b604e6bdc619a5e` |
| 3. Patch | `srt/model_executor/pool_configurator.py` | [p6_vs_6be_pool_configurator.diff](content/items/code/patches/p6_vs_6be_pool_configurator.diff) | `8e5f5308bd82a426f0d2847bcb9ec93f` |
| 3. Patch | `kernels/ops/attention/fused_qk_norm_rope_store.py` | [p6_vs_6be_fused_qk_norm_rope_store.diff](content/items/code/patches/p6_vs_6be_fused_qk_norm_rope_store.diff) | `34c290823d9ebc7f8f072cf6398c70c9` |
| 3. Patch | `srt/mem_cache/memory_pool_host.py` | [p7_vs_6be_memory_pool_host.diff](content/items/code/patches/p7_vs_6be_memory_pool_host.diff) | `5e2b434bb7ac893281148949f03525f6` |

Apply each 6be-based diff to the file in its row, for example `patch srt/mem_cache/deepseek_v4_memory_pool.py < p6_vs_6be_deepseek_v4_memory_pool.diff`. The P4 Handoff's own `driver.py` (`7334741aa3ab75c1754484dadf94cf8b`) is replaced. The `memory_pool_host.py` change only adds logging under `SGLANG_P7_HICACHE_LOG=1`: the in-process container mounted it, and the serving stack did not.

The `p6_vs_p5_*` diffs record the P6 step against the private P5 overlay, and the `p7_vs_p6_*` diffs record the P7 step. Neither is an apply step: applied forward to the P4 Handoff files or the 6be0d75ae model, they do not rebuild the measured files, because the P5 step is missing. Reverse-applied to the retained files, `p7_vs_p6_*` and then `p6_vs_p5_*` give exactly the source's P6 backend `b74190102b36bd144c25550199a272f8` and driver `2adcafd4edf5f5e63d221c1813554470`, and its P5 backend `73e6a7cc273ad910ba3aa08730908785`, driver `8536d455db7f6216eb5ba3e8c75d9cee` and model `8e6ddcd7808fdf7f808d59a4fff7204e`. The model is unchanged from P6 to P7. The diffs separate the uniform-KV changes from the earlier P3, P4 and P5 code in the retained files.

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
