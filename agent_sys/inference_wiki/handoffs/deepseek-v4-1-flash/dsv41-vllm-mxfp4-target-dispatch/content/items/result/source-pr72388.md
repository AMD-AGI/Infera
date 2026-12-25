
**End-to-end serving.** DeepSeek-V4.1-Flash on 2 MI355X GPUs, image `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8`: `vllm serve` with DP2 / TP1, `--moe-backend aiter`, `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, DSpark speculative decoding (2 tokens), FP8 KV cache, `FULL_DECODE_ONLY` graphs, `--max-num-batched-tokens 32768`. The same 2 GPUs ran the image as shipped (A1), then this PR's files at the current head `2580a7e8f8` (which include #71277) with `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1` (B), then the image as shipped again (A2), each with a fresh server. B is compared with the mean of A1 and A2; A2 vs A1 is the drift over the run.

| workload (`vllm bench serve`, random, `--ignore-eos`) | total tok/s A1 / B / A2 | B vs mean A | A2 vs A1 |
|---|---|---|---|
| 16384 in / 32 out, 2048 prompts, concurrency 32 | 77,162 / 90,017 / 76,851 | +16.9% | −0.4% |
| 1024 in / 1024 out, 640 prompts, concurrency 64 | 7,783 / 7,696 / 7,687 | −0.5% | −1.2% |
| 1024 in / 1024 out, 2560 prompts, concurrency 512 | 24,836 / 26,064 / 25,043 | +4.5% | +0.8% |

- Prefill TTFT p50: 1,493 / 1,107 / 1,494 ms.
- The concurrency-64 decode run gathers about 192 tokens per step over both ranks, below the 512-token floor. It keeps the BF16 dispatch and serves as a control.
- All requests completed in every phase; none failed.

GSM8K (all 1319 test questions, concurrency 64): accuracy 0.961 / 0.964 / 0.964 (A1 / B / A2); DSpark acceptance length 2.554 / 2.547 / 2.560.

**Not measured yet: P/D with the switch on vs off.** Our 1P1D deployment of DeepSeek-V4.1-Flash runs with the switch on in both prefill and decode. There it scores 195/200 on GSM8K and 32/32 on needle-in-a-haystack at 16k, 64k and 128k tokens, but we have no P/D run with the switch off to compare against.

**Unit tests.** Image `infera-vllm-dsv41:9ce3c7f1602e-nc0e35334-m89994346-pf913e0e9` (vLLM 899943466f, AITER 0.1.30.post2), this branch at `2da8be31bd` mounted over it, one MI355X:

```
pytest -q --durations=6 tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py
7.72s call     tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py::test_dsv41_a4w4_experts_take_prequantized_rows[513-384-6]
7.54s call     tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py::test_dsv41_a4w4_experts_take_prequantized_rows[16384-384-6]
4.24s call     tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py::test_quantize_before_gather_matches_after[2048]
2.97s call     tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py::test_dsv41_a4w4_experts_take_prequantized_rows[16384-128-3]
2.46s call     tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py::test_dsv41_a4w4_experts_take_prequantized_rows[513-128-3]
18 passed, 6 warnings in 25.36s

pytest -q tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_dbo.py tests/kernels/moe/test_mori_mxfp8_dispatch.py
50 passed, 6 warnings in 26.52s
```
