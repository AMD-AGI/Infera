**Accuracy** (real acceptance; InferenceX `infx.bench eval` GSM8K, 1,319 questions, 5-shot, concurrency 64; acceptance-length gate, golden 2.99 for 3 draft tokens):

| | GSM8K strict / flexible | Acceptance length |
|---|---|---|
| switches off | 0.9704 / 0.9704 | 2.928 (pass) |
| #15 + #16 on | 0.9659 / 0.9659 | 2.935 (pass) |

(GSM8K standard error ±0.0047.)

**Long-context decode** (`vllm bench serve`, random, 104 requests × 65,536 in / 4,096 out at once, `--ignore-eos`; step time = per-request ITLs inside the window where all 104 requests decode; ~416 tokens dispatched per step, inside the 129–2048 window):

| round | arms (GPUs 0–3 / 4–7) | step p50 / p90 (ms) | p50 change |
|---|---|---|---|
| 1 | off / #15+#16 | 51.09 / 51.86 → 49.52 / 50.21 | −3.1% |
| 2 | #15+#16 / off | 51.15 / 51.97 → 49.23 / 49.80 | −3.8% |
| 3 | #15 / off | 51.02 / 52.05 → 49.97 / 50.69 | −2.1% |
| 4 | #15+#16 / #15 | 50.03 / 50.91 → 49.32 / 49.89 | −1.4% |

**1k/1k** (`vllm bench serve`, random 1,024 / 1,024, `--ignore-eos`, 10 × concurrency prompts, both arms at once, 0 failed requests; off → #15 + #16):

| concurrency | tokens dispatched / step | ITL p50 (ms), rounds 1 / 2 | output tok/s, rounds 1 / 2 |
|---|---|---|---|
| 16 | ~64 (below the window: unchanged path) | +0.7% / −0.8% | 604 → 617 / 615 → 600 |
| 64 | ~256 | 41.23 → 39.92 (−3.2%) / 40.88 → 39.82 (−2.6%) | +1.1% / +1.1% |
| 128 | ~512 | 52.00 → 49.86 (−4.1%) / 52.10 → 49.72 (−4.6%) | +3.2% / +2.5% |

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
