**Numerics** (on the image's AITER, GLM-5.2 shapes: hidden 6144, 256 routed experts, topk 8 + 1 fused shared expert): for every M in 129–2048 and block_m 32 / 64 / 128, the MXFP4 activations AITER's stage 1 receives are byte-identical whether AITER quantizes the BF16 input itself (`fused_dynamic_mxfp4_quant_moe_sort`) or receives it pre-quantized (`per_1x32` + `mxfp4_moe_sort_fwd`), and so are the sorted scales of every real token row. They differ only in the filler of the padding rows below AITER's fused-quant cut-over (M <= 227 here), which belong to no token.

**Accuracy** (real acceptance; InferenceX `infx.bench eval` GSM8K, 1,319 questions, 5-shot, concurrency 64; acceptance-length gate, golden 2.99 for 3 draft tokens):

| | GSM8K strict / flexible | Acceptance length |
|---|---|---|
| switches off | 0.9719 / 0.9719 | 2.952 (pass) |
| #71277 + #71278 on | 0.9712 / 0.9712 | 2.933 (pass) |

(GSM8K standard error ±0.0047.)

**Long-context decode** (`vllm bench serve`, random, 104 requests × 65,536 in / 4,096 out at once, `--ignore-eos`; step time = per-request ITLs inside the window where all 104 requests decode; ~416 tokens dispatched per step):

| round | arms (GPUs 0–3 / 4–7) | step p50 / p90 (ms) | p50 change |
|---|---|---|---|
| 1 | off / #71277 + #71278 | 53.34 / 53.99 → 52.24 / 53.20 | −2.1% |
| 2 | #71277 + #71278 / off | 53.45 / 54.02 → 52.43 / 53.28 | −1.9% |
| 3 | #71277 / off | 53.56 / 54.17 → 51.88 / 52.51 | −3.1% |
| 4 | #71277 + #71278 / #71277 | 52.06 / 52.84 → 52.26 / 53.34 | +0.4% |

**1k/1k**, #71277 + #71278 vs off (`vllm bench serve`, random 1,024 / 1,024, `--ignore-eos`, 10 × concurrency prompts, both arms at once, 0 failed requests):

| concurrency | tokens dispatched / step | ITL p50 (ms), rounds 1 / 2 | output tok/s, rounds 1 / 2 |
|---|---|---|---|
| 16 | ~64 (below the window: unchanged path) | 29.85 → 29.97 / 29.68 → 29.78 | 594 → 598 / 589 → 585 |
| 64 | ~256 | 43.61 → 42.88 (−1.7%) / 43.89 → 42.67 (−2.8%) | 1536 → 1507 / 1539 → 1507 |
| 128 | ~512 | 53.91 → 51.88 (−3.8%) / 53.80 → 52.08 (−3.2%) | 2284 → 2333 / 2285 → 2316 |

At concurrency 64 the step time drops but output throughput does too in both rounds; with MTP on random prompts the tokens per step move with acceptance (the inputs to the experts are identical, see Numerics).

<details>
<summary>Server command (both arms)</summary>

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=<0|1> VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK=<0|1> \
vllm serve GLM-5.2-MXFP4 --trust-remote-code --data-parallel-size 4 --tensor-parallel-size 1 \
  --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
  --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
```
</details>
