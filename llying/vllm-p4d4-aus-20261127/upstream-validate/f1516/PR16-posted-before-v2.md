<!-- markdownlint-disable -->

### Motivation

Depends on #71277 (MXFP4 naive DP dispatch) and #71125 (AITER custom AG/RS in FULL graphs of uniform batches); until #71277 lands this PR's diff includes it — review only the last commit.

With the MXFP4 naive DP dispatch, each MoE layer gathers four tensors per step: the packed FP4 hidden states, their e8m0 scales, the topk ids and the topk weights. `CudaCommunicator.all_gatherv` sends a list of tensors in one of two ways:

- RCCL / NCCL: one `group_start()` / `group_end()` around the four gathers, i.e. a single grouped collective.
- AITER custom all-gather (ROCm DP decode in FULL graphs of uniform batches, the path #71125 restores): one `custom_all_gather` per tensor, i.e. four kernels, each with its own cross-GPU synchronization.

On the AITER path the four synchronizations per layer are on the decode critical path. Packing the four tensors into one buffer makes it one.

### Modifications

- `prepare_finalize/mxfp4_dispatch_pack.py` (new): a Triton kernel copies the four tensors into one uint8 row per token, and a second one splits the gathered buffer back into contiguous tensors. The copies are bit-exact. `mxfp4_dispatch_layout` returns None (fall back to four gathers) unless topk ids are int32, weights fp32 and the hidden size a multiple of 256.
- `prepare_finalize/naive_dp_ep.py`: on the MXFP4 dispatch path, pack, gather once, unpack; falls back to the four gathers when the layout or the all2all manager does not support it.
- `device_communicators/all2all.py`: `AgRsAll2AllManager.dispatch_packed` gathers one tensor of per-token rows (`all_gatherv` with the DP sizes).
- `_aiter_ops.py` / `envs.py`: `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK` (default off, needs `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH`).
- Tests: `tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py`.

About 330 lines outside tests, most of it the two copy kernels.

### Result

- One all-gather per MoE layer instead of four on the MXFP4 dispatch path; the experts receive bit-identical inputs (GPU round-trip test).
- With #71125 and #71277 (AITER custom AG in use): GLM-5.2-MXFP4 DP4 MTP3 on MI355X, long-context decode step p50 −1.2% / −1.1% (two rounds, GPU halves swapped).
- Without #71125 the gathers go through RCCL, which already groups them; there this PR changes nothing measurable (+0.4%, one round), so the switch is only useful together with #71125.
- With the switch off, or when the layout does not apply, the four-gather path runs unchanged.

**Validation setup.** `vllm/vllm-openai-rocm:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84` (vLLM 1b7ddf0e, AITER 0.1.29.post1), whose copies of the changed files match the base 8aaf746b, with #71125, #71277 and this PR's vLLM files bind-mounted over the image; both arms run the same files with `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1` and differ only in `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK`. Both arms log `Using AITER custom AG/RS for group dp:0.`. GLM-5.2-MXFP4, `vllm serve` DP4 × TP1, MTP 3, fp8 KV cache, prefix caching, FULL_DECODE_ONLY, `VLLM_ROCM_USE_AITER=1`; one 8×MI355X node, one arm per GPU half at the same time, the second round swaps the halves.

**Long-context decode** (`vllm bench serve`, random, 104 requests × 65,536 in / 4,096 out at once, `--ignore-eos`, 0 failed requests; step time = per-request ITLs inside the window where all 104 requests decode; ~416 tokens dispatched per step):

| round | arms (GPUs 0–3 / 4–7) | step p50 / p90 (ms), pack off → on | p50 change |
|---|---|---|---|
| 1 | off / on | 50.65 / 51.51 → 50.03 / 50.31 | −1.2% |
| 2 | on / off | 50.78 / 51.39 → 50.22 / 51.13 | −1.1% |

Without #71125 (same image, #71277 and this PR only): 52.06 / 52.84 → 52.26 / 53.34 (+0.4%).

<details>
<summary>Server command (both arms)</summary>

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 \
VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH_PACK=<0|1> \
vllm serve GLM-5.2-MXFP4 --trust-remote-code --data-parallel-size 4 --tensor-parallel-size 1 \
  --kv-cache-dtype fp8_e4m3 --enable-prefix-caching --block-size 64 --max-num-seqs 128 \
  --max-num-batched-tokens 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice
```
</details>

**Unit tests.** `vllm/vllm-openai-rocm:nightly-9bf3920799299413edbed2e23ad1f216dc5e0e91` with this branch's changes applied on top of its base e9316b5b, one MI355X:

```
python3 -m pytest -q -p no:cacheprovider -rf tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py tests/kernels/moe/test_naive_dp_ep_dbo.py
81 passed, 20 warnings in 7.14s
```

The new file covers the pack / unpack round trip on gfx950 (bit-exact over shapes and row counts), the layout's fallbacks, and the packed `prepare` matching the four-gather `prepare` byte for byte with a mocked collective. `pre-commit run --files <changed files>` passes.
---

### Details

- **Why a switch.** Inputs to the experts are bit-identical by construction, but the gain needs the AITER custom AG path (#71125), and the path is validated only on GLM-5.2-MXFP4 (DP4, MI355X).
- **#69616.** If it lands first, the packed path also needs its fused shared-expert id localization on the gathered ids.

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

