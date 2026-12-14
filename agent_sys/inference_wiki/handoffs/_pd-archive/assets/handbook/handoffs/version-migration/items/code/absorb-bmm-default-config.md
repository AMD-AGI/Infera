# ROCm absorb-BMM: let aiter choose the tile config

What: SGLang v0.5.21 passes a hand-built triton tile config (`_absorb_bmm_config`, used for M <= 256) to aiter's
`batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant` in `rocm_absorb_q_bmm`. On gfx950 the
config for M=256 (BLOCK_M 64, BLOCK_N 128, num_warps 4, num_stages 2, waves_per_eu 4) aborts triton's LLVM backend
(`Sequence.h:275 iota_range ... Assertion 'Begin <= End'`), killing one prefill rank during warm-up.

Why this fix: v0.5.19 passed no config (aiter default) and that call passed at every tested M (1..256, 2174) in a
one-process-per-case repro sweep with a cold triton cache. Returning None restores the v0.5.19 call at both call
sites. Which config field triggers the abort was not isolated. It is a workaround (no upstream PR; report as an
issue with the one-case repro).

How: read-only mount of the patched file on both legs, or bake into the image. A teammate re-cut it for v0.5.22
(`patch_mla_absorb_bmm_default_config.py`).
