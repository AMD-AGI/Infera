<!-- markdownlint-disable -->

### Motivation

With AITER fused shared experts and `--enable-expert-parallel` under data parallelism, the naive DP/EP (all-gather / reduce-scatter) dispatch all-gathers the combined `topk_ids`, including the shared-expert columns that mark which EP rank computes each token's shared experts. Those marks refer to source-local row indices, so after the gather a token's shared experts run on every rank or on none. GLM-5.2-MXFP4 at DP4 + EP on MI355X produces garbage on current main (root cause in Details).

### Modifications

- `experts/rocm_aiter_moe.py`: `localize_fused_shared_expert_ids()` overwrites the shared-expert columns of the dispatched `topk_ids` with this rank's marks for the gathered rows. Every rank sees the same gathered order, so each token is assigned to exactly one rank (one in `ep_size` rows per rank, as before). The meta buffer is sized `max_num_batched_tokens * dp_size` rows for this gathered size; a larger dispatch asserts instead of silently keeping wrong marks.
- `prepare_finalize/naive_dp_ep.py`: calls it after the dispatch in `MoEPrepareAndFinalizeNaiveDPEPModular.prepare` and `MoEPrepareAndFinalizeNaiveDPEPMonolithic.prepare_routed`, on ROCm only. The monolithic `prepare` dispatches router logits and routes on the receiving rank, so it is already correct.
- `tests/kernels/moe/test_rocm_aiter_topk.py`: builds the gathered ids of 2 and 4 source ranks and checks that every token's shared experts are owned by exactly one rank.

### Result

- DP + EP + AITER fused shared experts + the AG/RS dispatch produce correct output again: on GLM-5.2-MXFP4 DP4 + EP, main fails every smoke check with garbage and its GSM8K run does not finish (runaway outputs); with this PR smoke passes 5/5 and GSM8K is 0.9682 with MTP acceptance 2.95.
- Same on DeepSeek-V3-0324 (FP8) DP8 + EP with fused shared experts on the latest nightly: main fails every smoke check and scores 0.0023 / 0.0000 on GSM8K; with this PR smoke passes 5/5 and GSM8K is 0.9386 / 0.9371 (flexible / strict).
- No change without EP, without fused shared experts, with other all2all backends, or on CUDA.

**Setup.** `vllm/vllm-openai-rocm:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84` (vLLM 1b7ddf0e), whose copies of the two changed files match this PR's base 8752b289; the PR arm bind-mounts this PR's two files over the image, nothing else differs. GLM-5.2-MXFP4, `vllm serve` DP4 × TP1 `--enable-expert-parallel`, MTP 3, fp8 KV cache, `VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1`; both servers log `AgRsAll2AllManager`. Main on GPUs 0–3 and the PR on GPUs 4–7 of one MI355X node.

**End to end.** Smoke = completion, chat, streamed chat, and a ~66K-token needle prompt sent twice (cold, then prefix-cache hit); accuracy = InferenceX `infx.bench eval` GSM8K (1,319 questions, 5-shot, concurrency 64) and its MTP acceptance-length gate (golden 2.99 for 3 draft tokens).

| | smoke | GSM8K strict / flexible | MTP acceptance length |
|---|---|---|---|
| main | 0/5 (garbage) | not finished in 90 min (runaway outputs) | — |
| main + this PR | 5/5 | 0.9682 / 0.9682 | 2.952 (pass) |

<details>
<summary>Outputs on main</summary>

```
completion          expected "Paris":       "ICKikoickets’\n\niko’\n\nOUGHOUGHOUGH”\n\nooooooooooooooooooooooooowy”\n\neling"
stream              expected "899":         "oman2022,202,00.0.00002.900 090,000022.49012022,0.9020200002000002,0"
long_prefix_cold    expected "CEDAR-4729":  "_prefsENDER_prefs_prefs_prefs_prefs*))_prefs_prefs_prefs_prefs_prefs_prefs…"
long_prefix_repeat  expected "CEDAR-4729":  "6666666666666666666666666666666966666666666666666666666666666666"
```
</details>

<details>
<summary>Server command (both arms)</summary>

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
vllm serve GLM-5.2-MXFP4 --trust-remote-code --data-parallel-size 4 --tensor-parallel-size 1 --enable-expert-parallel \
  --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
  --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
```
</details>

**Cross-model check: DeepSeek-V3-0324.** The latest ROCm nightly, `vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4`, whose copies of the two changed files match c0e35334 (md5-checked), vs the same image with this PR's commits applied on c0e35334 and the two files bind-mounted. DeepSeek-V3-0324 (FP8), `vllm serve` `--data-parallel-size 8 --tensor-parallel-size 1 --enable-expert-parallel`, `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1` (as in the vLLM recipe for DeepSeek-R1 on MI355X), `--max-model-len 16384 --gpu-memory-utilization 0.8`, `VLLM_ROCM_USE_AITER=1`, no MTP; both servers log `AgRsAll2AllManager` and fused shared experts. One arm after the other on the whole node.

| | smoke | GSM8K flexible / strict (`lm_eval` local-completions, 5-shot, 1,319 questions) |
|---|---|---|
| nightly | 0/5 (garbage) | 0.0023 / 0.0000 |
| nightly + this PR | 5/5 | 0.9386 / 0.9371 (±0.0067) |

**Unit tests.** Same image, one MI355X, one process per file, `python3 -m pytest -q -rf <file>`:

| file | main | main + this PR |
|---|---|---|
| `tests/kernels/moe/test_rocm_aiter_topk.py` | 2 failed, 106 passed in 7.77s (the new case) | 108 passed in 7.79s |
| `tests/model_executor/layers/test_fused_shared_expert.py` | 171 passed, 3 skipped in 58.42s | 171 passed, 3 skipped in 45.82s |
| `tests/kernels/moe/test_naive_dp_ep_dbo.py` | 10 passed in 0.35s | 10 passed in 0.36s |
| `tests/quantization/test_online_shared_expert_fusion.py` | 48 passed, 2 skipped in 173.17s | 48 passed, 2 skipped in 165.25s |

`ruff check` / `ruff format --check` (v0.17.2) pass on the changed files.

---

### Details

- **Root cause.** `init_aiter_topK_meta_data(is_EP=True)` fills the shared-expert columns of the meta buffer so that only
  rows with `row % ep_size == ep_rank` carry the real shared-expert ids and the rest a masked sentinel; with identical
  tokens on every rank (TP + EP) that computes each token's shared experts exactly once. The routers return views of
  that buffer, and under DP the naive dispatch all-gathers them: each gathered row keeps its source rank's mark for its
  source-local index, so a token whose source-local index matches its source rank is computed on all `ep_size` ranks
  (and summed `ep_size` times by the combine), and every other token on none. MoRI already rejects fused shared experts
  for this reason (`config.py`); the AG/RS path had no such check.
- **Why in shared code.** The marks are made by the shared AITER fused shared-expert meta buffer (`rocm_aiter_moe.py`) and broken by the shared naive DP dispatch (`naive_dp_ep.py`); model code takes no part. Every model that fuses shared experts on ROCm with DP + EP and the AG/RS dispatch is affected (e.g. DeepSeek V3/R1 and Kimi through `deepseek_v2.py`, GLM-5.x through `deepseek_v32/amd`), hence the check on a second model above.
- **Alternative.** Reject fused shared experts with the AG/RS backend under EP, as MoRI does. That keeps the output
  correct but loses the fusion (2.4 ms per decode step on this model).
- **Not a duplicate.** Searched open and merged PRs for `init_aiter_topK_meta_data`, `aiter_topK`, fused shared expert + EP / AITER and `naive_dp_ep`: none change how the gathered rows are marked. #64737 (merged) fixed fused shared-expert routing for gate-less MoE, a different bug; #67570 touches `expert_map_manager.py` for Qwen4Exp replicated MoE, not this marking.
- **CI.** The new case lives in `tests/kernels/moe/test_rocm_aiter_topk.py` (ROCm + AITER, run by AMD CI) and checks
  the marking directly, by building the gathered ids of 2 and 4 source ranks; the end-to-end check needs a multi-GPU
  DP + EP server, shown above.
- **Related.** #71277 (MXFP4 naive DP dispatch) changes the same `prepare`; whichever lands second keeps this localization on its path too.

AI assistance (Claude) was used to write this change, its test and this description, and to run the validation above.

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

