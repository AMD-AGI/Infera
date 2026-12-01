<!-- markdownlint-disable -->

## Overview

#48247 added the ROCm AITER custom all-gather / reduce-scatter for the DP group's MoE dispatch / combine, used only inside FULL CUDA graphs captured for uniform (decode) batches. Since Model Runner V1 was removed (#63373), its gate never holds, so the fast path is never captured and DP decode runs RCCL for these collectives. This restores the gate under Model Runner V2.

## Claims

- The AITER custom AG/RS is captured again into FULL graphs of uniform batches on ROCm DP groups (main model and speculative draft decode steps); mixed-batch / varlen FULL graphs keep NCCL/RCCL, as #48247 intended.
- GLM-5.2-MXFP4 DP4 with MTP on MI355X: decode step time −2.4% / −3.3% (two runs, GPU halves swapped) on a long-context decode batch; 1k/1k ITL −3% to −7% and output throughput +3% to +6% at concurrency 4–128. GSM8K and the MTP acceptance-length gate unchanged.
- No change on CUDA, in eager / PIECEWISE execution, or on non-DP groups.

## Validation

All on one 8×MI355X node, image `vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2`, whose copies of the three changed files match this PR's base (md5-checked); the PR arm bind-mounts this PR's versions of those files, nothing else differs. GLM-5.2-MXFP4, `vllm serve` with DP4 × TP1, MTP 3, fp8 KV cache, prefix caching (FULL_DECODE_ONLY, the model's default on ROCm); `VLLM_ROCM_USE_AITER=1`.

Both arms run side by side, one per half of the node (GPUs 0–3 / 4–7); the second round swaps the halves. Each arm logs `Using AITER custom AG/RS for group dp:0.` once with this PR and never without it.

**Accuracy** (real acceptance; InferenceX `infx.bench eval` GSM8K, full 1,319 questions, 5-shot, concurrency 64; InferenceX acceptance-length gate, golden 2.99 for 3 draft tokens):

| | GSM8K strict / flexible | Acceptance length (ratio to golden) |
|---|---|---|
| nightly | 0.9697 / 0.9697 | 2.916 (0.975, pass) |
| nightly + this PR | 0.9651 / 0.9651 | 2.939 (0.983, pass) |

(GSM8K standard error ±0.0047.)

**Long-context decode** (`vllm bench serve`, random, 104 requests × 65,536 in / 4,096 out at once, `--ignore-eos`; step time = per-request ITLs inside the window where all 104 requests are decoding, ~95K steps per arm):

| round | nightly p50 / p90 | nightly + this PR p50 / p90 | p50 change |
|---|---|---|---|
| 1 (PR on GPUs 4–7) | 53.31 / 53.99 ms | 52.05 / 52.83 ms | −2.4% |
| 2 (PR on GPUs 0–3) | 53.36 / 53.77 ms | 51.59 / 52.40 ms | −3.3% |

**1k/1k** (`vllm bench serve`, random 1,024 in / 1,024 out, `--ignore-eos`, 10 × concurrency prompts (64 at c4), both arms at once, round 2 placement, single runs; 0 failed requests):

| concurrency | TPOT p50 (ms) | ITL p50 (ms) | output tok/s |
|---|---|---|---|
| 4 | 18.22 → 18.96 | 24.07 → 23.09 (−4.1%) | 206 → 212 (+2.9%) |
| 16 | 26.46 → 26.00 | 29.67 → 28.32 (−4.6%) | 604 → 641 (+6.1%) |
| 32 | 34.22 → 30.53 | 35.65 → 34.16 (−4.2%) | 969 → 1029 (+6.2%) |
| 64 | 41.78 → 40.41 | 43.68 → 40.70 (−6.8%) | 1517 → 1614 (+6.4%) |
| 128 | 57.55 → 54.73 | 53.44 → 51.73 (−3.2%) | 2301 → 2370 (+3.0%) |

(nightly → nightly + this PR.) With MTP, TPOT also moves with acceptance on random prompts: at c4 the mean TPOT is 18.05 → 17.66 ms with acceptance 1.34 vs 1.31; ITL is the per-step time.

<details>
<summary>Server command (both arms; the PR arm adds three read-only bind mounts)</summary>

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
vllm serve GLM-5.2-MXFP4 --trust-remote-code --data-parallel-size 4 --tensor-parallel-size 1 \
  --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
  --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
```
</details>

**Unit tests** (in the same image):

`pytest tests/distributed/test_aiter_ag_rs_gate.py tests/v1/cudagraph/test_cudagraph_manager.py`:

| | passed | failed |
|---|---|---|
| nightly | 47 | 10: the 9 new cases, and `test_capture_default_model_state_clears_input_ids` |
| nightly + this PR | 56 | 1: `test_capture_default_model_state_clears_input_ids` |

`test_capture_default_model_state_clears_input_ids` fails the same way with and without this PR (`VllmConfig` cannot infer the device type in this test environment); it is not touched here. `ruff check` / `ruff format --check` (v0.17.2) pass on the changed files.

## Details

- **Root cause.** `CudaCommunicator._can_use_aiter_ag_rs` requires `forward_context.batch_descriptor.uniform`. Model Runner V1's `CudagraphDispatcher` set it for uniform decode batches. Model Runner V2 keeps uniformity in `BatchExecutionDescriptor.uniform_token_count` and captures FULL graphs with no batch descriptor in the forward context (only PIECEWISE gets one), and nothing in the tree sets `BatchDescriptor.uniform` any more. Since the collective is chosen once at capture (replay runs no Python), the fast path is never captured.
- **Fix.** The choice is a capture-time decision, so it is taken from what is being captured: `CudaGraphManager.capture` — the base of every V2 graph manager (model, speculators, microbatched/DBO captures, model-specific managers) — marks each FULL capture as uniform or not (`full_cudagraph_capture`, from the descriptor's `uniform_token_count`), and the gate reads that mark instead of `batch_descriptor.uniform`. Batch descriptors and graph keys are unchanged. A module global rather than a ContextVar, so DBO microbatch threads inside the capture see it.
- **Scope.** Same as #48247: ROCm, AITER custom all-reduce enabled (`VLLM_ROCM_USE_AITER_CUSTOM_AR`, default on), DP group of 2/4/8 ranks, equal tokens per rank, FULL graph of a uniform batch. FULL captures that do not go through `CudaGraphManager` stay on RCCL. All DP ranks capture the same descriptors, so they agree on the collective.
- **Alternative considered.** Setting `BatchDescriptor.uniform` in the forward context of every FULL capture: the model manager and five speculators build their own descriptors, so this needs many call sites and is easy to miss for new ones.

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
