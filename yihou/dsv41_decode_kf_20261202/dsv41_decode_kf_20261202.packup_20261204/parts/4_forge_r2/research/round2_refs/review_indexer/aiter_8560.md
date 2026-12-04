## Summary

Adds `aiter.ops.opus.mqa_topk_bf16`, a gfx950 OPUS (HIP C++) op for the DSA lightning indexer in training. In one call it scores BF16 queries against BF16 keys and selects the exact top-k keys of every row, without writing the `[rows, keys]` score matrix. `mqa_logits_bf16` writes the same scores densely, for reference and debugging.

On MI355X at the GLM-5.3 indexer shape (17,408 rows × 69,632 keys, top-2048), the fused op takes 4.40 ms. Scoring densely with `mqa_logits_bf16` and then calling `top_k_per_row_prefill(stable=True)` takes 5.76 ms and needs a 4.85 GB logits buffer. A torch FP32 implementation takes 283 ms.

## Motivation

This is a Lumen requirement:

- [Lumen#37](https://github.com/ZhangDanyang-AMD/Lumen/issues/37), GLM-5.3, row "DSA score + TopK forward".
- The forward half of [Lumen#35](https://github.com/ZhangDanyang-AMD/Lumen/issues/35), the Kimi-K3.1 indexer.

Both ask for BF16 execution, checked against an FP32 reference. In Lumen's GLM-5.3 profile on MI350X (layer 7, a 69,344-token pack), the indexer spends 44.3 ms on scoring and 23.8 ms on top-k, mask and sparse-core input prep. A full-indexer layer runs 56 times a step.

AITER's existing `fp8_mqa_logits` family targets inference. It is FP8 only and writes dense logits; it has no fused top-2048.

## Usage

```python
from aiter.ops.opus.mqa_topk_bf16 import mqa_logits_bf16, mqa_topk_bf16, mqa_topk_bf16_config

# Once per shape bucket. The result is cached and reads no device data.
cfg = mqa_topk_bf16_config(q.device, max_rows=17408, max_keys=69632, topk=2048)
ws = cfg.workspace()  # optional; hold it and reuse it across layers

# q          [rows, 32, 128] bf16
# k          [keys, 128]     bf16   one key per token, shared by the 32 heads
# weights    [rows, 32]      fp32   any softmax / head scales folded in
# row_starts [rows]          int32  half-open window [row_starts[r], row_ends[r]) in key-row space,
# row_ends   [rows]          int32  e.g. [doc_start, pos + 1) for packed causal documents
indices, values = mqa_topk_bf16(
    q, k, weights, row_starts, row_ends, cfg=cfg, workspace=ws, return_values=True
)

logits = mqa_logits_bf16(q, k, weights, row_starts, row_ends, cfg=cfg)  # [rows, keys] fp32
```

Semantics:

- **Score.** `score[r, c] = sum_h weights[r, h] * relu(q[r, h] . k[c])`. The config's `relu=False` drops the relu. Products use BF16 MFMA with FP32 accumulation, and the 32 heads are summed in a fixed order.
- **Windows.** Windows are clamped to `[0, keys)`. Causality is never inferred from row order, so a context-parallel rank passes its local rows together with the gathered keys and global-position windows.
- **`indices`.** Shape `[rows, min(topk, keys)]`, int32, absolute key rows. A row with `n` keys in its window holds `min(n, W)` of them in ascending order, without duplicates, then `-1`. Rows with more than `W` keys keep the top `W` by (score desc, index asc), so ties go to the smallest index.
- **`values`.** Optional fp32: the selected scores, `-inf` at `-1`, with `-0` reported as `+0`.
- **Determinism.** Results are bitwise deterministic and bitwise equal to a stable sort of `mqa_logits_bf16`'s scores. NaN or Inf inputs are undefined.
- **Buffers and graph capture.** `indices`, `values`, `workspace` and `out` may be passed in. C++ never allocates and nothing reads device data on the host, so the call can be captured in a HIP graph (tested).

`mqa_topk_bf16_config` arguments:

| Argument | Meaning |
|---|---|
| `max_rows`, `max_keys` | Bounds on every call made with this config; `keys` must be below 2^24. |
| `topk` | 1 to 4096; default 2048. |
| `heads`, `head_dim` | Must be 32 and 128. |
| `relu` | Default `True`. |
| `low_memory` | Cuts the fallback scratch from one slice per CU to 32 slices. |

`cfg.workspace_bytes` is about 1.2 GB at the GLM shape and 544 MB at the Kimi-K3.1 shape. Most of it is the candidate pool, `rows × 3·topk × 8 B`.

## Changes

- **`aiter/ops/opus/mqa_topk_bf16.py`.** The public API: config, workspace, and the two ops. The launches take raw pointers behind `torch_compile_guard`.
- **`csrc/kernels/opus_mqa_logits/mqa_topk_bf16/`.** Laid out like `pa_mqa_logits_mxfp4/`. The fused op runs as a pipeline of kernels on the current stream:
  1. **sample** scores every 32nd key, with a fixed jitter.
  2. **tau** picks a per-row threshold from the samples: the sample of rank `e + 5√e + 8`, where `e` is the number of samples expected in the top-k. That leaves about 1.7·W candidates per row, five deviations clear of W on either side.
  3. **emit** scores every key and appends the pairs at or above tau to the row's pool, with one atomic per row per 64 keys.
  4. **select** runs an exact radix select on the pool held in registers, then writes the result in ascending order through a bitmap of the window.
  5. **fallback** densely rescores the rows the pool cannot finish (fewer than W or more than the pool's capacity) and selects them the same way. A bad threshold therefore costs only time, never exactness.
- **Kernel files.** `.h` holds the contract, the kargs (96 B) and the registry. `_common.cuh` and `_select.cuh` are arch-neutral. The `.cu` holds the host side and the tau/select kernels. `_gfx950.cu` is the registry TU, with the bodies in `_gfx950_scan.cuh` (logits, sample, emit) and `_gfx950_fallback.cuh`. `_pybind.cu` is the module entry.
- **Scoring design.**
  - `v_mfma_f32_16x16x32_bf16` with 4 rows × 4 heads as the 16 A rows, so one lane holds all 32 heads of one (row, key) and sums them in-lane.
  - An 8-wave workgroup handles 32 rows and shares K through a 4-slot LDS ring of 64-key stages, filled by `buffer_load … lds`. Each slot is its own `__shared__` array, so the compiler does not wait on in-flight copies before each `ds_read`.
  - Head blocks run in pairs, interleaved around the previous pair's heads.
  - Weights are broadcast with DPP `row_newbcast`. These are two inline-asm instructions, `v_fmac_f32_dpp` and `v_mul_f32_dpp`, as in the neighbouring mxfp4 kernel; without them the compiler emits a third VALU per head.
- **`csrc/include/rocm_ops.hpp`.** Adds `MQA_TOPK_BF16_PYBIND`.
- **`aiter/jit/optCompilerConfig.json`.** Adds `module_mqa_topk_bf16_opus`, built with `-fno-honor-nans` and no fast-math. The gfx950 TU also gets `-mllvm -enable-post-misched=1`.
- **`op_tests/test_mqa_topk_bf16_opus.py`.** The new test; see "Changed op tests" below.

## Performance (if applicable)

MI355X (gfx950), ROCm 7.2.3, torch 2.10. Inputs are randn, with a 512 MB buffer cleared between iterations; each figure is the median of 5. The windows are those of CP rank 0 with the zigzag split. "Useful" FLOPs count only in-window pairs (× 32 heads × 128 × 2).

| Hardware | Workload/configuration | Before | After | Change |
|----------|------------------------|--------|-------|--------|
| MI355X | GLM-5.3 indexer: one 69,632-token document, CP 4 → 17,408 rows × 69,632 keys, top-2048 (606M pairs) | `mqa_logits_bf16` + `top_k_per_row_prefill(stable=True)`: 5.76 ms, plus a 4.85 GB logits buffer | 4.40 ms (1.13 PFLOP/s useful) | 1.31× |
| MI355X | same | torch FP32 (per-head matmul, relu·w, mask, `topk`): 283 ms | 4.40 ms | 64× |
| MI355X | Kimi-K3.1 indexer (shape chosen here; Lumen#35 sets none): two 16,384-token documents, CP 4 → 8,192 × 32,768, top-2048 | dense + `top_k_per_row_prefill`: 1.02 ms; torch FP32: 64.5 ms | 0.64 ms | 1.6× / 100× |
| MI355X | GLM-5.3, packed documents 32K+16K+8K+8K+4K, CP 4 → 17,408 × 69,632 | – | 1.50 ms | – |

- Fused stage breakdown at the GLM shape: sample 0.21, tau 0.07, emit 3.8, select 0.33, fallback (empty list) 0.005 ms.
- Randn inputs send no rows to the fallback.
- `mqa_logits_bf16` alone takes 4.12 ms at the GLM shape.
- Lumen's MI350X profile shows 68.1 ms (44.3 + 23.8) for this step with its current implementation. That is different hardware and code and includes mask and core-input prep, so it is given only as context.
- Run-to-run spread is about ±0.1 ms.

Emit is about 60% MFMA-busy, and the GPU throttles to about 1.86 GHz on randn data. The epilogue needs 2 VALU per (head, key, row), a relu and an fma, and gfx950 has no packed FP32 max. On this part, 2 VALU per MFMA already costs about 11% of MFMA throughput.

## Testing

- [x] Unit tests added or updated
- [x] Performance benchmarks run
- [ ] Tested on MI250X
- [ ] Tested on MI300X

The op is gfx950 only; on other architectures `mqa_topk_bf16_config` raises. It was tested on MI355X; see "Validation and unverified scope".

## Documentation

- [x] Docstrings updated
- [ ] User guide updated
- [ ] Performance guide updated
- [ ] No documentation change is needed, with the reason stated below

The module docstring states the math, usage, layouts and output contract. The header comments state the caller's obligations.

## Dependencies

- [x] No new third-party dependencies added
- [ ] New dependencies are listed and justified below

## Breaking Changes

None. This is a new op, a new JIT module and a new pybind macro.

## PR Self-Review

### Reviewed revision

`19284daaa4c6d23e8d87dcef053877dde0a0fc45`

### Behavior and intent

The PR adds a BF16 indexer score + exact top-k for training on gfx950. It returns absolute key rows in ascending order, `-1`-padded, with smallest-index ties: the form the sparse MLA kernels take.

It does not change any existing op. It does not include indexer backward (Lumen#35's K3.1 backward), the indexer prep (projections, LayerNorm, GLM's RoPE), or the Lumen-side integration (CP all-gather of K, TopK caching, IndexShare).

### Validation and unverified scope

On MI355X, in container `rocm/pytorch:rocm7.2.3_ubuntu24.04_py3.12_pytorch_release_2.10.0`:

- **`python3 op_tests/test_mqa_topk_bf16_opus.py`**: all 312 cases and the HIP-graph capture test pass in about 25 s once the module is built. The matrix crosses:
  - document packs, including key counts not divisible by 16 and `keys < topk`;
  - CP 1 and 4, first and last rank;
  - topk 64, 2048 and 4096;
  - relu on and off;
  - inputs randn, duplicate keys and zero query rows (both of which force the fallback), negative weights, and random out-of-range or inverted windows.

  In every case, indices and values are bit for bit a stable sort of `mqa_logits_bf16`, and two calls are bitwise equal. `mqa_logits_bf16` is within 1e-5 of max |score| against FP32 torch. Recall against the FP32 top-k is ≥ 0.999997, and 1.0 in all but one case.
- **`python3 -m pytest op_tests/test_mqa_topk_bf16_opus.py`**: 15 passed, including the HIP-graph capture test (replay equals an eager call bit for bit, also after new inputs) and a check that the MXFP4 logits module's registry query still answers for itself when this module is imported first.
- **`python3 op_tests/test_mqa_topk_bf16_opus.py -d 69632 --cp 4 --cp-rank 0 -k 2048 --relu 1 -i randn --perf`**: the full check at the GLM shape (rows checked in chunks), plus timing.
- **`python3 op_tests/test_pa_mqa_logits_mxfp4_opus.py --modes semantics --checks rows -m v41-full`**: 11/11 PASS (this module shares `rocm_ops.hpp`).
- **Lint**: `black` and `ruff` are clean.

Unverified:

- MI350X;
- `torch.compile`;
- non-default streams (the graph test captures on a side stream, nothing more);
- hardware other than gfx950.

Known limits:

- 32 heads × 128 dims only.
- `topk ≤ 4096` and `keys < 2^24`.
- A row's window is one interval. Throughput assumes the 32 rows of a workgroup have similar windows, as consecutive causal rows do, because the workgroup walks the union of their windows.
- Inputs with large exact ties at the threshold, such as zero-padded query rows, take the slower fallback. For example, 4,096 rows × 16,384 keys took 2.6 ms.

### PR-specific question

Only gfx950 reaches the kernels: `mqa_topk_bf16_config` raises on any other architecture, checked on the config's own device, and the registry holds gfx950 instances only. `_check_inputs` admits only bf16 `q [rows, 32, 128]` and `k [keys, 128]`, fp32 `weights [rows, 32]`, int32 windows and contiguous tensors on the config's device, within the config's `max_rows` / `max_keys`. `1 <= topk <= 4096` and `1 <= keys < 2^24` are checked in Python and again in the C++ launch, which also rejects a workspace smaller than the call needs; the Python wrapper requires it to be a contiguous uint8 tensor.

### Changed op tests

`op_tests/test_mqa_topk_bf16_opus.py` is new. It covers the op's output contract, `mqa_logits_bf16` against FP32 torch, the fused top-k bit for bit against a stable sort of the dense logits plus its recall against FP32, HIP-graph capture and replay, and (pytest) coexistence with the MXFP4 logits module's registry. Every option takes a list and the run is their cartesian product; `--perf` also times both ops. No other test covers this op.
