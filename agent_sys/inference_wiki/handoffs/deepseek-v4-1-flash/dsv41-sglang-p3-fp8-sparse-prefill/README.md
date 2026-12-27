# DeepSeek-V4.1 SGLang P3 FP8 sparse prefill

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:p` `bottleneck:kernel` `method:precision` `main-kernel:sparse-mla`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Replace OPUS BF16 sparse prefill dots with the recorded AITER FP8 path and check the actual prefill step.

## Run and environment

2026-11-29/30, SGLang 6be0d75ae, MI355X, P4D4, TP4 DPA4, prefill FP8 opt-in with clamped unit-scale E4M3 input conversion; inverse RoPE remains unchanged. All serving engines ran with `SGLANG_SIMULATE_ACC_LEN=3.51`, `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`; the GSM8K-200 pairs ran through the router on that stack under simulated acceptance 3.51, so they are not native-acceptance gates.

[Recorded environment](content/items/env/environment.md).

## Results

Random two-segment operation: OPUS 3.38 ms, P3 FP8 2.26 ms, P3 BF16 dots 2.82 ms; relative L2 against OPUS 3.8% / 0.28%. Separate same-job prefill traces reproduced ~70–73→48–51 ms sparse MLA per step, and about 21.5/22.7 ms lower prefill step. GSM8K-200 controls/candidates were 0.91/0.88 and 0.880/0.875. The source kept P3 after these same-job probes, judging GSM8K unchanged; it recorded no numeric GSM8K threshold, and the candidate scored lower in both pairs. End-to-end score comparisons −0.5% and +1.5% were within observed operating spread, so no serving throughput improvement was established.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use the retained P3 patch and original op comparison script with the recorded engine. Set `SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1` only for the candidate prefill arm. Run independent two-segment/SWA checks and capture prefill forward timings on matched requests. Record GSM8K and needle under the applicable current contract before serving claims.

## Limitations

The primary correctness evidence is the approximate FP8 operator check (relative L2 3.8% vs OPUS); the same-job GSM8K-200 probes had no recorded numeric threshold. No statistically established E2E score gain. Relative L2 error is not bit-identical equivalence. Downstream numerical quality and long-context inputs require their own checks.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: op-check.json](content/items/result/op-check.json)
- [Retained source artifact: p3-fp8.diff](content/items/code/p3-fp8.diff)
- [Retained source artifact: p3-vs-opus.py](content/items/code/p3-vs-opus.py)
- [Retained source artifact: source-notes.md](content/items/result/source-notes.md)
