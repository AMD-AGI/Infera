<!-- markdownlint-disable -->

### Motivation

#48247 added the ROCm AITER custom all-gather / reduce-scatter for the DP group's MoE dispatch / combine, used only inside FULL CUDA graphs captured for uniform (decode) batches. Since Model Runner V1 was removed (#63373), its gate never holds, so the fast path is never captured and DP decode runs RCCL for these collectives.

Root cause: `CudaCommunicator._can_use_aiter_ag_rs` requires `forward_context.batch_descriptor.uniform`. Model Runner V1's `CudagraphDispatcher` set it for uniform decode batches. Model Runner V2 keeps uniformity in `BatchExecutionDescriptor.uniform_token_count` and captures FULL graphs with no batch descriptor in the forward context (only PIECEWISE gets one), and nothing in the tree sets `BatchDescriptor.uniform` any more. The collective is chosen once at capture (replay runs no Python), so the fast path is never captured.

### Modifications

- `vllm/forward_context.py`: `full_cudagraph_capture(uniform)` marks a FULL capture as uniform or not for its duration; `capturing_uniform_full_cudagraph()` reads the mark. A module global rather than a ContextVar, so DBO microbatch threads inside the capture see it.
- `vllm/v1/worker/gpu/cudagraph_utils.py`: `CudaGraphManager.capture`, the base of every V2 graph manager (model, speculators, microbatched/DBO captures, model-specific managers), wraps each FULL capture in it, with `uniform = desc.uniform_token_count is not None`.
- `vllm/distributed/device_communicators/cuda_communicator.py`: `_can_use_aiter_ag_rs` reads that mark instead of `batch_descriptor.uniform` (still FULL runtime mode only) and logs once when the AITER path is taken.
- Tests: on a real 2-GPU DP group (`tests/distributed/test_rocm_aiter_custom_ar.py`), the DP group's `all_gatherv` / `reduce_scatterv` take AITER's kernels only in the FULL capture of a uniform batch with equal per-rank sizes, and RCCL for a mixed-batch FULL graph, unequal sizes, PIECEWISE and eager, with exact results each time; on CPU, `CudaGraphManager.capture` marks uniform decode captures (with and without spec tokens) and not mixed ones, not the eager warmup, and clears the mark afterwards.

Batch descriptors and graph keys are unchanged. See Details for scope and the alternative considered.

### Result

- The AITER custom AG/RS is captured again into FULL graphs of uniform batches on ROCm DP groups (main model and speculative draft decode steps); mixed-batch / varlen FULL graphs keep NCCL/RCCL, as #48247 intended. Each PR server logs `Using AITER custom AG/RS for group dp:0.` once; the nightly never does.
- DeepSeek-V3-0324 (FP8) DP8 × TP1, the "8xMI355X (DPA+TP)" layout of its vLLM recipe: 1k/1k at concurrency 128, TPOT p50 −10.6% and output throughput +9.2% (two pairs of runs on two nodes); GSM8K unchanged.
- GLM-5.2-MXFP4 DP4 with MTP on MI355X: decode step time −2.4% / −3.3% (two runs, GPU halves swapped) on a long-context decode batch; 1k/1k ITL −3% to −7% and output throughput +3% to +6% at concurrency 4–128. GSM8K and the MTP acceptance-length gate unchanged.
- No change on CUDA, in eager / PIECEWISE execution, or on non-DP groups.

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

**Cross-model check: DeepSeek-V3-0324.** The latest ROCm nightly, `vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4`, whose copies of the three changed files match c0e35334 (md5-checked), vs the same image with this PR's commits applied on c0e35334 and the three files bind-mounted. DeepSeek-V3-0324 (FP8), `vllm serve` `--data-parallel-size 8 --tensor-parallel-size 1` (the recipe's "8xMI355X (DPA+TP)" layout; requests go straight to the engine's DP load balancing instead of the recipe's vllm-router), `--max-model-len 16384 --gpu-memory-utilization 0.8`, `VLLM_ROCM_USE_AITER=1`; the model's default CUDA graph mode. The arms run one after the other on the whole node, in the order nightly, PR (node 1) and PR, nightly (node 2). Every PR server logs `Using AITER custom AG/RS for group dp:0.` once; the nightly servers never do. Smoke (completion, chat, streamed chat, a long prompt twice) passes 5/5 on all four servers.

1k/1k (`vllm bench serve`, random 1,024 / 1,024, `--ignore-eos`, concurrency 128, 1,280 prompts after 256 warm-ups, seed 5678; 0 failed requests):

| node | arm | TPOT p50 / mean (ms) | ITL p50 (ms) | output tok/s |
|---|---|---|---|---|
| 1 | nightly | 30.96 / 30.59 | 29.49 | 3848 |
| 1 | nightly + this PR | 28.13 / 28.18 | 27.19 | 4170 |
| 2 | nightly + this PR | 27.51 / 28.05 | 27.04 | 4175 |
| 2 | nightly | 31.31 / 31.01 | 29.81 | 3792 |

TPOT p50 −9.1% (node 1) and −12.1% (node 2); the two runs of the same arm differ by 0.5–2.2%. TTFT p50 (2,328–3,158 ms) varies more between runs of the same arm than between arms and is not compared: this PR only changes FULL graphs of uniform (decode) batches.

GSM8K (`lm_eval` local-completions, 5-shot, 1,319 questions, concurrency 256): nightly 0.9439 / 0.9439, nightly + this PR 0.9469 / 0.9462 (flexible / strict, ±0.0063).

**Unit tests.** `vllm/vllm-openai-rocm:nightly-a7969e711d0c399ab6e652d833873969d54ad5e4` (main changed none of this PR's files between it and the PR's merge base `98228786`) with the test dependencies of `requirements/test/rocm.txt` installed under the image's constraints, as CI's `test-deps` stage does (ray 2.56.1, pytest 9.2.0). This PR's `vllm/` diff applied; one MI355X node, two GPUs.

`test_rocm_aiter_ag_rs_only_in_uniform_full_graphs` runs the DP group's collectives on two ranks under a real forward context and CUDA graph capture, changes the inputs after capture, replays, and checks the results and which kernels ran (`torch.profiler`): AITER's `allgather_vec` and `reduce_scatter_split_first_dim` and no RCCL kernel for the uniform FULL graph; RCCL and no AITER kernel for the mixed-batch FULL graph, unequal per-rank sizes, PIECEWISE and eager.

```
# this PR
python3 -m pytest -v -s -p no:cacheprovider -rf tests/distributed/test_rocm_aiter_custom_ar.py
7 passed, 8 warnings in 174.46s (0:02:54)

# this PR with cuda_communicator.py as on main (the old gate), the new test only
python3 -m pytest -v -s -p no:cacheprovider -rf tests/distributed/test_rocm_aiter_custom_ar.py -k only_in_uniform_full_graphs
AssertionError: ((<CUDAGraphMode.FULL: 2>, True, [8, 8]), ['ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<5120ul>) [clone .kd]', 'ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<5120ul>) [clone .kd]'])
1 failed, 6 deselected, 8 warnings in 31.12s

# main (unpatched image, main's copy of the file)
python3 -m pytest -v -s -p no:cacheprovider -rf tests/distributed/test_rocm_aiter_custom_ar.py
6 passed, 8 warnings in 140.25s (0:02:20)

# this PR, CPU
python3 -m pytest -v -s -p no:cacheprovider -rf tests/v1/cudagraph/test_cudagraph_manager.py
62 passed, 5 warnings in 31.19s
```

With main's gate, the uniform FULL graph captures RCCL (the regression this PR fixes); with this PR, AITER. The test waits 0.1 s before stopping the profiler: rocprofiler-sdk can deliver a kernel record after the kernel has finished and Kineto drops it once stopped (ROCm/rocm-systems#14378), which left a third to a half of the profiled windows empty without the wait; with it, all 56 windows were complete. The test runs in the MI300 / MI355 Distributed Features steps that already run this file; they now also depend on `vllm/forward_context.py`. `pre-commit run --files <changed files>` passes (at `0e5e6ad0`; the two later commits change only the test and pass `ruff check` / `ruff format --check` v0.17.2).

---

### Details

- **Scope.** Same as #48247: ROCm, AITER custom all-reduce enabled (`VLLM_ROCM_USE_AITER_CUSTOM_AR`, default on), DP group of 2/4/8 ranks, equal tokens per rank, FULL graph of a uniform batch. FULL captures that do not go through `CudaGraphManager` stay on RCCL. All DP ranks capture the same descriptors, so they agree on the collective.
- **Why in shared code.** The gate sits in the CUDA graph capture (`CudaGraphManager`) and the communicator, which model code never reaches, and #48247's fast path applied to every model; fixing it per model would leave the others on RCCL. Hence the cross-model check above on a second model and layout.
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

