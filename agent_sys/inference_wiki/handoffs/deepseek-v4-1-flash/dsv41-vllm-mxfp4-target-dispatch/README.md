# DeepSeek-V4.1 vLLM target-only MXFP4 dispatch

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:aggregated` `layout:aggregated` `goal:max-tput` `stage:p` `stage:d` `bottleneck:communication` `method:precision` `main-kernel:moe`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Qualify the native corrected prefill and large-decode expert dispatch path, preserving the distinct speculative target/draft formats.

## Run and environment

vLLM nightly 44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 with corrected #72388 head 2580a7e8f8 (on #71277), MI355X two GPUs DP2 TP1 aggregate, AITER A4W4 MoE, DSpark two draft tokens, native acceptance, FP8 KV and FULL_DECODE_ONLY graphs.

[Recorded environment](content/items/env/environment.md).

## Results

The corrected #72388 target-dispatch branch was tested on two GPUs with A/B/A and real DSpark acceptance. Prefill random 16384/32 C32 throughput 77,162 / 90,017 / 76,851 total tok/s (+16.9% vs mean controls, drift −0.4%); decode C512 24,836 / 26,064 / 25,043 (+4.5%, drift +0.8%). Small C64 decode remained below the token gate and was within drift. All requests completed. Real GSM8K all 1319: .961/.964/.964, acceptance 2.554/2.547/2.560. The source reports 18 and 50 GPU unit tests passed and separate 1P1D quality (195/200 GSM8K and 32/32 needles at 16/64/128k).

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [vLLM #72388](https://github.com/vllm-project/vllm/pull/72388) with #71277 and the target/draft boundary. Run the recorded `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py` and combined MoE test suite. Matched aggregate A/B/A uses `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1` and candidate `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1`; verify actual gathered row count and precision. Repeat actual quality gates.

Independent target/draft guard [test evidence](content/items/result/source-target-guard.md) for #72389 reproduces the previous speculative-head regression in the base and passes all four targeted cases with the corrected target-only path. No separate throughput credit is assigned.

## Limitations

This is native aggregate serving evidence, not a matched 1P1D switch A/B. Prefill/decode switch separately on the current 1P1D stack has not been measured. Preserve the target-only guard and do not reuse the older numerically defective FP4 implementation.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72388.md](content/items/result/source-pr72388.md)
