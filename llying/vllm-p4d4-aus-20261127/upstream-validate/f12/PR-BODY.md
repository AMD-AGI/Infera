<!-- markdownlint-disable -->

### Motivation

Follow-up to #61985 (MXFP4 DSA indexer K cache on ROCm), as suggested there: with `--attention-config '{"indexer_kv_dtype":"mxfp4"}'`, #61985 also gives the MTP draft layers of DeepSeek-V3.2 / GLM-5 DSA models the MXFP4 indexer cache. Some deployments need the draft to run at its shipped precision while the target saves indexer-cache memory (for example benchmark rules that allow target-model quantization but not changes to the draft). This adds an opt-in for that; the default keeps #61985's behaviour.

Depends on #61985; until it lands this PR's diff includes it — review only the last commit.

### Modifications

- `vllm/config/attention.py`: `AttentionConfig.draft_indexer_kv_dtype: Literal["auto", "fp8"] = "auto"`. "auto" follows `indexer_kv_dtype` (#61985's behaviour); "fp8" keeps the MTP draft layers' indexer cache at FP8 when the target layers use mxfp4.
- `vllm/models/deepseek_v32/amd/rocm.py`: `DeepseekV32ROCmIndexerCache` picks MXFP4 per layer via `_uses_mxfp4_indexer_cache`; a layer is a draft layer when the model being built is an MTP model or its index is past the target's decoder layers (`_is_mtp_draft_layer`). The layer's backend and indexer op already follow `k_cache.mxfp4`, so nothing else changes.
- `tests/v1/attention/test_rocm_draft_indexer_kv_dtype.py`: the draft-layer test and every combination of target mxfp4 on / off and the option.

About 30 lines outside tests.

### Result

- `--attention-config '{"indexer_kv_dtype":"mxfp4","draft_indexer_kv_dtype":"fp8"}'` keeps the draft's indexer cache at FP8 (GPU KV cache 3,189,376 tokens vs 3,207,616 with "auto": the draft layer's FP8 indexer cache is larger), with the target layers on MXFP4.
- GLM-5.2-MXFP4 DP4 MTP3 on MI355X: GSM8K unchanged (0.9697 both), MTP acceptance length 2.939 vs 2.931; decode step +0.9% / +1.7% from the larger draft indexer reads.
- Default ("auto") is unchanged.

**Setup.** `vllm/vllm-openai-rocm:nightly-f8d35134050854e7f3fabae9d16a070d98132e05` (vLLM f8d35134), whose copies of the changed files match #61985's base 0c1634b0, with #61985 and this commit bind-mounted over the image; both arms run the same files and differ only in `draft_indexer_kv_dtype`. GLM-5.2-MXFP4, `vllm serve` DP4 × TP1, MTP 3, fp8 KV cache, prefix caching, `--block-size 64`, `VLLM_ROCM_USE_AITER=1`; one 8×MI355X node, one arm per GPU half at the same time, the second round swaps the halves.

| | "auto" (follow target) | "fp8" (draft at FP8) |
|---|---|---|
| GPU KV cache size (both rounds) | 3,207,616 tokens | 3,189,376 tokens |
| GSM8K strict / flexible (1,319, 5-shot, InferenceX `infx.bench eval`) | 0.9697 / 0.9697 | 0.9697 / 0.9697 |
| MTP acceptance length (InferenceX AL gate, golden 2.99 for 3 draft tokens) | 2.931 (pass) | 2.939 (pass) |
| Decode step p50, round 1 / 2 (104 × 64K in / 4K out, `vllm bench serve`) | 50.30 / 50.08 ms | 50.76 / 50.92 ms |

<details>
<summary>Server command</summary>

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
vllm serve GLM-5.2-MXFP4 --trust-remote-code --data-parallel-size 4 --tensor-parallel-size 1 \
  --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
  --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --attention-config '{"indexer_kv_dtype":"mxfp4","draft_indexer_kv_dtype":"<auto|fp8>"}' \
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
```
</details>

**Unit tests.** Same image with the branch applied, one MI355X:

```
python3 -m pytest -q -rf tests/v1/attention/test_rocm_draft_indexer_kv_dtype.py tests/v1/attention/test_rocm_paged_mxfp4_indexer_plan.py tests/model_executor/layers/test_mla_short_prefill_indexer.py
89 passed, 61 skipped, 36 warnings in 59.95s
```

`pre-commit run --files <changed files>` passes; the new test runs in the V1 Attention jobs (it skips off ROCm).

---

### Details

- **Why an option rather than the default.** #61985 keeps the draft following the target; quantizing the draft's indexer cache is a valid trade-off for most deployments, so the default is unchanged.
- **Scope.** ROCm DSA models served by `vllm/models/deepseek_v32/amd` (DeepSeek-V3.2, GLM-5.x and their MTP drafts) with the MXFP4 indexer cache. Other platforms and models ignore the field.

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
