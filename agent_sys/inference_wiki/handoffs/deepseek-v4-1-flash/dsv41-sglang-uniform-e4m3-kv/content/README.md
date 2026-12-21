# DeepSeek-V4.1 SGLang in-place uniform E4M3 decode KV

## Purpose

Use the tested uniform FP8 layout for real decode, target verify and DSpark draft graphs while measuring capacity and actual forward cost.

## Run and environment

2026-11-30, MI355X, SGLang 6be0d75ae, TP2 DPA2 EP2, memory fraction 0.85, DSpark block 5 and simulated acceptance 3.51 for timing. V4 incumbent has 584-byte rows; P7 uniform rows have 512 bytes.

## Results

At the same memory fraction, the uniform 512-byte E4M3 KV layout increased usable D token capacity by 16.8% (non-speculative) and 17.6% (DSpark target). Graph Tool2 DSpark fixed batches measured 62.67→58.47 ms at ISL6900 C256 (two runs/arm) and 32.35→30.03 ms at ISL27000 C64 (one run/arm). Replay after in-place metadata rewrite matched the eager output bitwise; zero-length rows produced exact zeros. Independent sampled FP32-reference checks showed an additional relative Frobenius error of 0.007–0.009 over the V4 path and no NaNs; real generate/needle answers matched in four prompts, real acceptance 3.90 vs 3.98. Input saturation was not exercised.

[Selected measured data](items/result/summary.json).

## Reproduction

Follow the retained P6/P7 overlay patches and the [P4 vendored driver source](../../dsv41-sglang-p4-vllm-sparse-prefill/README.md). Apply matching uniform layout to both serving legs when testing transport, and enable `SGLANG_DSV4_VLLM_KV_LAYOUT=1` on the proper paired candidate. Run the recorded `op_test_p7.py` reference and graph-rewrite checks and a matched full-step run with the original D preset. Inspect effective token capacity and layout signature before serving.

## Limitations

No saturation stress, broad long-context quality or actual Mooncake transfer was established by the scoped graph tests. Low-occupancy and non-speculative steps can regress from CSR construction; the 27k timing is one arm each. The source explicitly did not establish a valid isolated E2E gain.

[Source and publication manifest](../SOURCE.json).
