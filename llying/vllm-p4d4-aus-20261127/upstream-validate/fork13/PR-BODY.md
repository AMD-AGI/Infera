<!-- markdownlint-disable -->

## Overview

#48247 added the ROCm AITER custom all-gather / reduce-scatter for the DP group's MoE dispatch / combine, used only inside FULL CUDA graphs captured for uniform (decode) batches. Since Model Runner V1 was removed (#63373), its gate never holds, so the fast path is never captured and DP decode runs RCCL for these collectives. This restores the gate under Model Runner V2.

## Claims

- The AITER custom AG/RS is captured again into FULL graphs of uniform batches on ROCm DP groups (main model and speculative draft decode steps); mixed-batch / varlen FULL graphs keep NCCL/RCCL, as #48247 intended.
- __PERF_CLAIM__
- No change on CUDA, in eager / PIECEWISE execution, or on non-DP groups.

## Validation

All on one 8×MI355X node, image `vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2`, whose copies of the three changed files match this PR's base (md5-checked); the PR arm bind-mounts this PR's versions of those files, nothing else differs. GLM-5.2-MXFP4, `vllm serve` with DP4 × TP1, MTP 3, fp8 KV cache, prefix caching (FULL_DECODE_ONLY, the model's default on ROCm); `VLLM_ROCM_USE_AITER=1`.

__VALIDATION_TABLES__

**Unit tests** (in the same image):

__UNIT__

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
