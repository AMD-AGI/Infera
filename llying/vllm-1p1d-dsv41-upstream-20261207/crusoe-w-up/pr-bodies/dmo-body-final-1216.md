<!-- markdownlint-disable -->

### Motivation

With data parallelism and no expert parallelism, the DeepSeek-V4.1 a4w4 AITER MoE on MI355X computes GEMM2 for all gathered tokens and only then reduce-scatters the result (the FP8 combine of #72385), so the combine sits on the critical path of every step. At a large decode batch it can be hidden behind GEMM2.

This PR is stacked on #72385 (FP8 combine) and contains its commits until that PR merges; the new work is the last 9 commits (`938ddf9691..7b5aab8276`). Searched open PRs for overlapping work ("MoE combine overlap GEMM2", "reduce-scatter overlap fused moe ROCm", "column block GEMM2 overlap"): none found.

### Modifications

- `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS` (0, 2 or 4; **default 0 = off**): number of output-column blocks. Needs `VLLM_MOE_AG_RS_FP8_COMBINE=1`; applies only to DeepSeek-V4.1 a4w4 experts with DP and without EP, LoRA, fused shared experts or a w2 bias. Unsupported layers log why and keep the stock path.
- `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_MIN_TOKENS` (default 1024, summed over DP ranks): smaller steps compute GEMM2 by blocks, copy the blocks back and take the stock combine.
- `AiterMxfp4Experts` (`rocm_aiter_moe.py`) rearranges the shuffled w2 and its scale once after loading so that each column block is contiguous, and runs GEMM2 per block through AITER's `_stage2_override` hook (used only when `_fused_moe_impl` accepts it, so older AITER keeps the stock path).
- `modular_kernel.py` asks the prepare/finalize for a column combine and hands it to the experts for one call; `naive_dp_ep.py` returns an `Fp8ColumnCombine` from the AG/RS all2all manager under the same conditions as its FP8 combine.
- `Fp8ColumnCombine` (`fp8_combine.py`) reuses `quantize_rows`/`dequant_sum` and the PyNccl all-to-all, so the result is bit-identical to `fp8_combine` of the whole tensor. No host sync, no allocation outside the caller's streams, CUDA-graph capturable.
- CI: new MI355 (2 GPU) step in `.buildkite/test_areas/kernels.yaml` for `tests/kernels/moe/test_decode_moe_combine_overlap.py`.

Trade-off (see Result): w2 is rearranged permanently, so with the switch on, steps below the threshold still pay for GEMM2 by blocks plus a copy. That is why the switch is off by default and is meant for large-batch decode deployments (e.g. the decode instance of a PD setup). Removing the permanent rearrangement needs an expert-stride (or column-range) argument in AITER's FlyDSL MXFP4 stage 2, which would make the below-threshold path free; not part of this PR.

### Result

- Large decode batch (720 concurrent requests, ~360 per rank, ~1080 tokens per rank per step, FULL CUDA graphs): **+2.3%** total throughput (A1/A2 drift −0.2%).
- Prefill-only steps (16k input, 1 output, concurrency 32): **+4.6%** (drift +0.6%).
- **Losses with the switch on**: decode at concurrency 64 (32 per rank, below the threshold): −3.8% (drift +0.7%); decode at concurrency 512 with continuous arrivals (mixed steps): −4.3% (drift +0.4%).
- Outputs: the column combine is bit-identical to #72385's FP8 combine (unit-tested, eager and CUDA graph replay). DSpark acceptance length unchanged (A1/B/A2: decode 1.975/1.960/1.978, decode512 1.977/1.970/1.973, dwave720 1.959/1.960/1.981).

Setup: MI355X, 2 GPUs, DeepSeek-V4.1-Flash, DP2 TP1, `vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (vLLM 0.35.0rc1.dev928+g44d15cc43, Python 3.14.10) with the branch's files mounted over the installed package. One A1 → B → A2 run per workload on the same GPUs (one server per phase, workloads in the order below); variability is shown as the A2 vs A1 drift. `VLLM_GPU_SYNC_CHECK=error` was not run.
- A = #72385 (938ddf9691) + #72389, `VLLM_MOE_AG_RS_FP8_COMBINE=1 VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024`
- B = this PR (1ce87287e1, same tree as 7b5aab8276) + #72389, same env + `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2`
- B − A = exactly `938ddf9691..1ce87287e1`. #72389 is in both so that the DSpark draft's MoE is not rearranged.

Unit tests (tests and the 11 changed `vllm/` files of 1ce87287e1, tree-identical to this PR's head 7b5aab8276, mounted over the same image; 4 GPUs visible). On the unmodified image both files fail at collection, as expected:

```
python3 -m pytest -q -rfEs tests/kernels/moe/test_decode_moe_combine_overlap.py tests/distributed/test_moe_fp8_combine.py
50 passed, 6 warnings in 78.01s (0:01:18)
```

<details>
<summary>Server and benchmark commands</summary>

Environment (both phases): `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True VLLM_USE_BREAKABLE_CUDAGRAPH=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536` plus the A or B variables above.

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash --language-model-only --tokenizer-mode deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
  --moe-backend aiter --gpu-memory-utilization 0.90 \
  --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' --block-size 128 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":2,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' \
  --max-model-len 262144 --tensor-parallel-size 1 --data-parallel-size 2 \
  --engram-config '{"cpu_offload":true}' --kv-cache-dtype fp8_e4m3 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --max-num-batched-tokens 32768 \
  --max-cudagraph-capture-size 2304 --max-num-seqs 512

# in order: prefill1, decode, decode512, dwave720
vllm bench serve --backend vllm --endpoint /v1/completions --dataset-name random --random-range-ratio 0 \
  --ignore-eos --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90 \
  --random-input-len IN --random-output-len OUT --num-prompts N --max-concurrency C --seed S
# prefill1:  IN=16384 OUT=1    N=1024 C=32  S=101
# decode:    IN=1024  OUT=1024 N=640  C=64  S=1
# decode512: IN=1024  OUT=1024 N=2560 C=512 S=1
# dwave720:  IN=1024  OUT=1024 N=720  C=720 S=102
```
</details>

<details>
<summary>Raw results (A1 / B / A2)</summary>

```
prefill1 (a1 / b / a2): total tok/s 115385.1 / 121032.3 / 116102.1 (B vs mean A +4.6%, A2 vs A1 +0.6%); output tok/s 7.0 / 7.4 / 7.1 (B vs mean A +4.6%, A2 vs A1 +0.6%); TTFT p50 ms 4501.2 / 4302.1 / 4491.6 (B vs mean A -4.3%, A2 vs A1 -0.2%); TTFT p90 ms 4587.9 / 4307.6 / 4497.9 (B vs mean A -5.2%, A2 vs A1 -2.0%); TPOT p50 ms 0.0 / 0.0 / 0.0 (B vs mean A n/a, A2 vs A1 n/a); ITL p50 ms 0.0 / 0.0 / 0.0 (B vs mean A n/a, A2 vs A1 n/a); ITL mean ms 0.0 / 0.0 / 0.0 (B vs mean A n/a, A2 vs A1 n/a); ITL p90 ms 0.0 / 0.0 / 0.0 (B vs mean A n/a, A2 vs A1 n/a); completed 1024/1024/1024; failed 0/0/0
decode (a1 / b / a2): total tok/s 7598.7 / 7337.9 / 7655.4 (B vs mean A -3.8%, A2 vs A1 +0.7%); output tok/s 3799.3 / 3668.9 / 3827.7 (B vs mean A -3.8%, A2 vs A1 +0.7%); TTFT p50 ms 131.9 / 137.7 / 129.2 (B vs mean A +5.5%, A2 vs A1 -2.1%); TTFT p90 ms 305.5 / 462.0 / 306.8 (B vs mean A +50.9%, A2 vs A1 +0.4%); TPOT p50 ms 15.9 / 16.3 / 15.7 (B vs mean A +3.2%, A2 vs A1 -1.2%); ITL p50 ms 26.4 / 27.0 / 26.4 (B vs mean A +2.3%, A2 vs A1 +0.0%); ITL mean ms 31.5 / 32.5 / 31.4 (B vs mean A +3.3%, A2 vs A1 -0.4%); ITL p90 ms 67.6 / 68.7 / 67.5 (B vs mean A +1.7%, A2 vs A1 -0.2%); completed 640/640/640; failed 0/0/0
decode512 (a1 / b / a2): total tok/s 24827.5 / 23816.7 / 24939.0 (B vs mean A -4.3%, A2 vs A1 +0.4%); output tok/s 12413.8 / 11908.3 / 12469.5 (B vs mean A -4.3%, A2 vs A1 +0.4%); TTFT p50 ms 287.4 / 335.6 / 283.6 (B vs mean A +17.6%, A2 vs A1 -1.4%); TTFT p90 ms 4156.9 / 3690.8 / 3791.5 (B vs mean A -7.1%, A2 vs A1 -8.8%); TPOT p50 ms 37.8 / 39.6 / 37.9 (B vs mean A +4.8%, A2 vs A1 +0.2%); ITL p50 ms 62.7 / 61.8 / 63.9 (B vs mean A -2.4%, A2 vs A1 +2.0%); ITL mean ms 75.2 / 78.6 / 74.9 (B vs mean A +4.8%, A2 vs A1 -0.4%); ITL p90 ms 109.5 / 121.1 / 108.0 (B vs mean A +11.3%, A2 vs A1 -1.4%); completed 2560/2560/2560; failed 0/0/0
dwave720 (a1 / b / a2): total tok/s 30647.8 / 31328.3 / 30600.7 (B vs mean A +2.3%, A2 vs A1 -0.2%); output tok/s 15323.9 / 15664.1 / 15300.4 (B vs mean A +2.3%, A2 vs A1 -0.2%); TTFT p50 ms 2774.7 / 1937.7 / 2746.5 (B vs mean A -29.8%, A2 vs A1 -1.0%); TTFT p90 ms 3549.8 / 3352.7 / 3508.5 (B vs mean A -5.0%, A2 vs A1 -1.2%); TPOT p50 ms 37.3 / 36.8 / 37.4 (B vs mean A -1.5%, A2 vs A1 +0.4%); ITL p50 ms 75.3 / 74.0 / 74.6 (B vs mean A -1.2%, A2 vs A1 -0.9%); ITL mean ms 73.0 / 72.1 / 73.7 (B vs mean A -1.8%, A2 vs A1 +1.0%); ITL p90 ms 76.5 / 75.0 / 79.6 (B vs mean A -3.9%, A2 vs A1 +4.0%); completed 720/720/720; failed 0/0/0
acceptance length a1: decode 1.975, decode512 1.977, dwave720 1.959
acceptance length b: decode 1.960, decode512 1.970, dwave720 1.960
acceptance length a2: decode 1.978, decode512 1.973, dwave720 1.981
```
</details>

---

### Details

Why the losses: at concurrency 64 the steps are below the threshold, and the switch-on path still computes GEMM2 by column blocks and copies them back, because the original w2 layout no longer exists; that copy and the per-block launches are the cost. At concurrency 512 the steps are above the threshold and overlapped, and it is still a net loss; the cause there is not isolated (the steps mix prefill and decode under continuous arrivals). The win measured so far is limited to a large pure-decode batch, which is why this is opt-in rather than automatic. A per-batch crossover measurement (pure decode at 64/128/256/360 requests per rank) has not been done yet.

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [ ] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [ ] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [ ] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [ ] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

AI assistance (Claude) was used for the code, the tests and this description.
