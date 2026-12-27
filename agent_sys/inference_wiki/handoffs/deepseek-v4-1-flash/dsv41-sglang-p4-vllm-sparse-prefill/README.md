# DeepSeek-V4.1 SGLang P4 sparse-MLA port from vLLM

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:p` `bottleneck:kernel` `method:kernel-forge` `main-kernel:sparse-mla`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

Use the gfx950 AITER specialized per-tensor FP8 sparse prefill implementation in the SGLang backend.

## Run and environment

2026-11-30, MI355X, SGLang 6be0d75ae; vLLM source 7a62ca066 as reference, AITER 0.1.29 vendored kernel, Triton 3.8.0; fixed prefill ISL 16384/rank, TP2 DPA2 EP1 A4W4. The later GSM8K-200 ran through the router on a P2D2 serving stack whose engines all ran with `SGLANG_SIMULATE_ACC_LEN=3.51`, `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`; it is a simulated-acceptance probe, not a native-acceptance gate.

[Recorded environment](content/items/env/environment.md).

## Results

Tool2 prefill ISL 16384/rank, TP2 DPA2, EP1, no fused shared experts, A4W4: P3→P4 TTFT 371.5→350.1 ms (−5.8%); sparse attention 46.8→23.4 ms/forward, compared with 21.1 ms in the reference vLLM path. Independent rerun of the random two-segment case measured P3 2246 μs, P4 1158 μs; relative Frobenius 0.0413/0.0422 against FP32, no NaNs. Later real model GSM8K-200 measured 0.90 with the P4 path active and no fallback.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Apply the [P3 prerequisite](../dsv41-sglang-p3-fp8-sparse-prefill/README.md) and the recorded P4 diff; install the recorded AITER vendored helper package under `sglang/srt/layers/attention/p4_vsmla`. Use `SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1` as recorded in the port source. Verify the chosen kernel and no fallback, compare the independent FP32 test and matched Tool2 prefill, then run the source real-weight accuracy probe.

## Limitations

One timing point per original arm; independent operator rerun does not establish broad production coverage. FP8 approximation is retained. The initial verifier had not checked real model inputs; the later recorded GSM8K result is separate. No E2E gain is claimed.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-p4.md](content/items/result/source-p4.md)
- [Retained source artifact: op-check.md](content/items/result/op-check.md)
- [Retained source artifact: source-real-gate.md](content/items/result/source-real-gate.md)
- [Retained source artifact: p4-vs-p3.diff](content/items/code/p4-vs-p3.diff)
- [Retained source artifact: op-test-p4.py](content/items/code/op-test-p4.py)
- [Retained source artifact: driver.py](content/items/code/p4_vsmla/driver.py)
- [Retained source artifact: sparse_mla_fp8_gluon.py](content/items/code/p4_vsmla/sparse_mla_fp8_gluon.py)
- [Retained source artifact: sparse_mla_gluon.py](content/items/code/p4_vsmla/sparse_mla_gluon.py)
- [Retained source artifact: __init__.py](content/items/code/p4_vsmla/__init__.py)
