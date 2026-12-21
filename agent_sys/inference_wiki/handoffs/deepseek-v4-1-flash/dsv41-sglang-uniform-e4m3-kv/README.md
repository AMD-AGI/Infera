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

At the same memory fraction, the uniform 512-byte E4M3 KV layout increased usable D token capacity by 16.8% (non-speculative) and 17.6% (DSpark target). Graph Tool2 DSpark fixed batches measured 62.67→58.47 ms at ISL6900 C256 (two runs/arm) and 32.35→30.03 ms at ISL27000 C64 (one run/arm). Replay after in-place metadata rewrite matched the eager output bitwise; zero-length rows produced exact zeros. Independent sampled FP32-reference checks showed an additional relative Frobenius error of 0.007–0.009 over the V4 path and no NaNs; real generate/needle answers matched in four prompts, real acceptance 3.90 vs 3.98. Input saturation was not exercised.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Follow the retained P6/P7 overlay patches and the [P4 vendored driver source](../dsv41-sglang-p4-vllm-sparse-prefill/README.md). Apply matching uniform layout to both serving legs when testing transport, and enable `SGLANG_DSV4_VLLM_KV_LAYOUT=1` on the proper paired candidate. Run the recorded `op_test_p7.py` reference and graph-rewrite checks and a matched full-step run with the original D preset. Inspect effective token capacity and layout signature before serving.

## Limitations

No saturation stress, broad long-context quality or actual Mooncake transfer was established by the scoped graph tests. Low-occupancy and non-speculative steps can regress from CSR construction; the 27k timing is one arm each. The source explicitly did not establish a valid isolated E2E gain.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-p7.md](content/items/result/source-p7.md)
- [Retained source artifact: op-check.json](content/items/result/op-check.json)
- [Retained source artifact: op-test-p7.py](content/items/code/op-test-p7.py)
- [Retained source artifact: p6_vs_6be_deepseek_v4_memory_pool.diff](content/items/code/patches/p6_vs_6be_deepseek_v4_memory_pool.diff)
- [Retained source artifact: p6_vs_6be_fused_qk_norm_rope_store.diff](content/items/code/patches/p6_vs_6be_fused_qk_norm_rope_store.diff)
- [Retained source artifact: p6_vs_6be_pool_configurator.diff](content/items/code/patches/p6_vs_6be_pool_configurator.diff)
- [Retained source artifact: p6_vs_p5_backend.diff](content/items/code/patches/p6_vs_p5_backend.diff)
- [Retained source artifact: p6_vs_p5_driver.diff](content/items/code/patches/p6_vs_p5_driver.diff)
- [Retained source artifact: p6_vs_p5_model.diff](content/items/code/patches/p6_vs_p5_model.diff)
- [Retained source artifact: p7_vs_6be_memory_pool_host.diff](content/items/code/patches/p7_vs_6be_memory_pool_host.diff)
- [Retained source artifact: p7_vs_p6_deepseek_v4_backend_hip_radix.diff](content/items/code/patches/p7_vs_p6_deepseek_v4_backend_hip_radix.diff)
- [Retained source artifact: p7_vs_p6_driver.diff](content/items/code/patches/p7_vs_p6_driver.diff)
