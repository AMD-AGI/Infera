# DeepSeek-V4.1 vLLM MXFP4 dispatch: #72388 on #71277, a4w4 on target and DSpark draft MoE, #72389 not applied

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:aggregated` `layout:aggregated` `goal:max-tput` `stage:p` `stage:d` `bottleneck:communication` `method:precision` `main-kernel:moe`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Qualify the corrected #72388 native prefill and large-decode MXFP4 expert dispatch in the configuration its A/B/A measured: #72388 on #71277, a4w4 on target and DSpark draft MoE, #72389 not applied. The target-only production stack adds #72389.

## Run and environment

vLLM nightly 44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 with corrected #72388 head 2580a7e8f8 (on #71277), MI355X two GPUs DP2 TP1 aggregate, AITER A4W4 MoE on the target and DSpark draft MoE (#72389 not applied), DSpark two draft tokens, native acceptance, FP8 KV and FULL_DECODE_ONLY graphs.

[Recorded environment](content/items/env/environment.md).

## Results

The corrected #72388 branch (on #71277) was tested on two GPUs with A/B/A and real DSpark acceptance; the controls ran the image as shipped. Every arm set `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, which also runs the DSpark draft MoE in a4w4, and #72389 was not applied; by design, #72388's MXFP4 window also covers the draft E128 top-3 shape. Prefill random 16384/32 C32 throughput 77,162 / 90,017 / 76,851 total tok/s (+16.9% vs mean controls, drift −0.4%); decode C512 24,836 / 26,064 / 25,043 (+4.5%, drift +0.8%). Small C64 decode remained below the token gate and was within drift. All requests completed. Real GSM8K all 1319: .961/.964/.964, acceptance 2.554/2.547/2.560. The source reports 18 and 50 GPU unit tests passed.

The source flags draft-MoE FP4 activations, as used in every arm, as high-risk under the InferenceX draft-precision rule. The target-only production stack (#72388 + #72389 on P and D) keeps the draft MoE at its shipped a8w4 precision (BF16 dispatch). Its 1P1D deployment with the switch on in both prefill and decode scored 195/200 GSM8K and 32/32 needles at 16/64/128k, without a switch-off comparison. #72389's own A/B/A (draft MoE a4w4 versus a8w4, without #72388) found no measurable throughput, acceptance or accuracy change; its first-run −3.5% prefill did not reproduce in two repeats. The gains above transfer to the target-only stack only by that inference.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [vLLM #72388](https://github.com/vllm-project/vllm/pull/72388) with #71277. Run the recorded `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py` and combined MoE test suite. The measured aggregate A/B/A sets `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` in every arm, without #72389, and `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1` in the candidate; verify actual gathered row count and precision. For the target-only production stack, also apply #72389 and verify that the draft MoE runs a8w4. Repeat actual quality gates.

Independent target/draft guard [test evidence](content/items/result/source-target-guard.md) for #72389 reproduces the previous speculative-head regression in the base and passes all four targeted cases with #72389 applied. No separate throughput credit is assigned.

## Limitations

This is native aggregate serving evidence, not a matched 1P1D switch A/B. Prefill/decode switch separately on the current 1P1D stack has not been measured. The measured arms ran the DSpark draft MoE in a4w4 without #72389; deploy with #72389 and do not reuse the older numerically defective FP4 implementation.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72388.md](content/items/result/source-pr72388.md)
