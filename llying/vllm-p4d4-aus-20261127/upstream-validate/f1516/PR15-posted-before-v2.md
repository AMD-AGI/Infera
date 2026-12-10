<!-- markdownlint-disable -->

### Motivation

With data parallelism and the naive all-gather / reduce-scatter MoE dispatch (no EP all2all kernels), every MoE layer all-gathers the BF16 hidden states of all DP ranks, and AITER's MXFP4 W4A4 fused MoE then quantizes the gathered rows to MXFP4 (per 1x32) itself. On MI355X DP decode this all-gather is on the critical path of every layer. The quantization is per row, so each rank can quantize its own rows before the gather and get the same bytes: the gather then moves K/2 + K/32 bytes per token instead of 2K (3,264 vs 12,288 B at K = 6144), and AITER skips re-quantizing pre-quantized input (the branch MoRI's FP4 dispatch already uses).

### Modifications

- `prepare_finalize/naive_dp_ep.py`: `MoEPrepareAndFinalizeNaiveDPEPModular.prepare` quantizes with AITER's per-1x32 quant (`shuffle=False`), gathers the packed FP4 values and e8m0 scales as BF16 views, and views them back. Only when `mxfp4_dispatch` is set, `128 < gathered tokens <= 2048`, the experts defer input quantization, the input is 2-D BF16, the hidden size is a multiple of 64, and there is no LoRA; otherwise the BF16 dispatch is unchanged. The decision uses only values every DP rank shares (summed DP chunk sizes, shapes), so all ranks take the same path.
- `modular_kernel.py`: `FusedMoEKernelModularImpl` sets `prepare_finalize.mxfp4_dispatch` only when the experts are `AiterExperts` (ROCm), so other MXFP4 experts keep receiving BF16.
- `experts/rocm_aiter_moe.py`: `use_mxfp4_dispatch` / `quantize_mxfp4_for_dispatch` helpers; `AiterExperts.workspace_shapes` sizes its output for the packed input width (as for MoRI).
- `_aiter_ops.py` / `envs.py`: `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH` (default off) and `rocm_aiter_ops.is_fused_moe_fp4_dispatch_enabled()` (AITER MoE on, gfx950).
- Tests: `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py`.

About 150 lines outside tests. Opt-in: validated only on GLM-5.2-MXFP4 on gfx950 so far (see Details).

### Result

- With the switch on, the naive DP dispatch to AITER's MXFP4 fused MoE all-gathers MXFP4 instead of BF16 in the 129–2048 token window; the experts receive the same bytes as when AITER quantizes the gathered BF16 rows itself (checked on the image's AITER, see Numerics).
- GLM-5.2-MXFP4 DP4 MTP3 on MI355X (vLLM nightly 1b7ddf0e): long-context decode step p50 −1.9% to −3.1% (three rounds, GPU halves swapped); 1k/1k ITL −3.2% to −3.8% and output throughput +1.4% to +2.1% at concurrency 128. GSM8K and the MTP acceptance-length gate unchanged.
- Outside the window, or with the switch off, nothing changes.

**Validation setup.** `vllm/vllm-openai-rocm:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84` (vLLM 1b7ddf0e, AITER 0.1.29.post1), whose copies of the changed files match this branch's base 8aaf746b; the PR arm bind-mounts this branch's vLLM files over the image, nothing else differs. Both arms run the same files and differ only in `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH`. GLM-5.2-MXFP4, `vllm serve` DP4 × TP1, MTP 3, fp8 KV cache, prefix caching, FULL_DECODE_ONLY (the model's default on ROCm), `VLLM_ROCM_USE_AITER=1`; one 8×MI355X node, one arm per GPU half at the same time, later rounds swap the halves.

**Numerics** (on the image's AITER, GLM-5.2 shapes: hidden 6144, 256 routed experts, topk 8 + 1 fused shared expert): for every M in 129–2048 and block_m 32 / 64 / 128, the MXFP4 activations AITER's stage 1 receives are byte-identical whether AITER quantizes the BF16 input itself (`fused_dynamic_mxfp4_quant_moe_sort`) or receives it pre-quantized (`per_1x32` + `mxfp4_moe_sort_fwd`), and so are the sorted scales of every real token row. They differ only in the filler of the padding rows below AITER's fused-quant cut-over (M <= 227 here), which belong to no token.

**Accuracy** (real acceptance; InferenceX `infx.bench eval` GSM8K, 1,319 questions, 5-shot, concurrency 64; acceptance-length gate, golden 2.99 for 3 draft tokens):

| | GSM8K strict / flexible | Acceptance length |
|---|---|---|
| switch off | 0.9719 / 0.9719 | 2.952 (pass) |
| switch on | 0.9712 / 0.9712 | 2.933 (pass) |

(GSM8K standard error ±0.0047.)

**Long-context decode** (`vllm bench serve`, random, 104 requests × 65,536 in / 4,096 out at once, `--ignore-eos`; step time = per-request ITLs inside the window where all 104 requests decode; ~416 tokens dispatched per step):

| round | arms (GPUs 0–3 / 4–7) | step p50 / p90 (ms) | p50 change |
|---|---|---|---|
| 1 | off / on | 53.34 / 53.99 → 52.24 / 53.20 | −2.1% |
| 2 | on / off | 53.45 / 54.02 → 52.43 / 53.28 | −1.9% |
| 3 | on / off | 53.56 / 54.17 → 51.88 / 52.51 | −3.1% |

**1k/1k**, off → on (`vllm bench serve`, random 1,024 / 1,024, `--ignore-eos`, 10 × concurrency prompts, both arms at once, 0 failed requests):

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
VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=<0|1> \
vllm serve GLM-5.2-MXFP4 --trust-remote-code --data-parallel-size 4 --tensor-parallel-size 1 \
  --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
  --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
```
</details>

**Unit tests.** `vllm/vllm-openai-rocm:nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91` with this branch's changes applied on top of its base e9316b5b, one MI355X:

```
python3 -m pytest -q -p no:cacheprovider -rf tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_dbo.py
50 passed, 20 warnings in 5.49s
```

The new file covers:
- the prepare path with a mocked collective and quantization (packed values and scales gathered, fallbacks for LoRA / small batches / non-AITER experts / switch off, the token window, the workspace width, the modular-kernel wiring);
- on gfx950, that the MXFP4 values the dispatch sends are byte-identical to the ones AITER's fused MoE computes from BF16 input (`fused_dynamic_mxfp4_quant_moe_sort`), for M = 160 / 256 / 512 and block_m 32 / 64 / 128, i.e. both sides of AITER's fused / split cut-over;
- on gfx950, that `rocm_aiter_fused_experts` gives the same output for BF16 input and for the pre-quantized values and scales (257 experts, top 9, hidden 6144, M = 160 / 256 / 512). AITER's MXFP4 fused MoE is not bit-reproducible (two BF16 runs differ by about one BF16 ulp, relative L2 about 1e-3, and so do BF16 vs pre-quantized), so the test bounds the difference by the BF16 run-to-run spread.

The file runs in the MI355 "FP4 and INT4 MoE Kernels" step. `pre-commit run --files <changed files>` passes.
---

### Details

- **Window.** AITER's fused MoE picks its kernels by the next power of two of the token count: up to 128 tokens it runs block_m 16 kernels that read BF16 and cannot take pre-quantized input; from 256 to 2048 it runs MXFP4-activation kernels that skip the quantization when the input is already MXFP4.
- **Why a switch.** Same bytes reach the experts, so accuracy is unaffected by construction, but the path has only been validated on GLM-5.2-MXFP4 (DP4, MI355X); it could become the default for AITER MXFP4 W4A4 after wider validation.
- **#69616.** That PR localizes the fused shared-expert ids on the gathered ids in this same `prepare`; whichever lands second keeps that call on the MXFP4 path too.

AI assistance (Claude) was used to write this change, its tests and this description, and to run the validation above.

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

🤖 Generated with [Claude Code](https://claude.com/claude-code)

