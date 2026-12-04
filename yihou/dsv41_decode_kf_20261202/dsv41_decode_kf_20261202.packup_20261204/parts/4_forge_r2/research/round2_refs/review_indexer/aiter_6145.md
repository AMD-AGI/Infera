## Summary

**FlyDSL row-group FP4 paged MQA logits** (`aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py`)

- A wave scores a group of one sequence's query rows off each key load. The existing `pa_mqa_logits_fp4` kernel reads every key once per row.
- `flydsl_pa_mqa_logits_fp4` now routes `kv_block_size` 8 and 64 to it. Its signature is unchanged.
  - On this path `cta_info`, `block_k`, `num_warps` and `parallel_unit_num` do not apply.
  - A given `out` is left as it was past each row's bound (no -inf fill).
- Page 64 keeps the existing preshuffled cache layout and its writers.
- Page 8 (DeepSeek-V4.1's indexer page size) has its own layout (`pack_kv_cache`). A candidate layer's kept 8-row blocks are its block table, so no gather is needed.
- Work is shared out by each sequence's real length inside the kernel: a static split, or a length-balanced share when that walks shorter.
  - There is no separate schedule launch.
  - The grid depends on batch and `max_seq_len` only, so CUDA graphs keep it.
- Keys and scales are read through 64-bit addresses, so pools can exceed 4 GiB.
- Sequences are handled in runtime chunks of 64, so one build per shape serves any batch.
- `compute_varctx_schedule` moves to `pa_mqa_logits_fp4_common.py`; it is still importable from `pa_mqa_logits_fp4`.

**`rope_rotate_activation` (fp4): `round_rope`**

- When set, the RoPE-rotated values are rounded to the input dtype before the FP4 quant. This matches a model whose RoPE writes its output back in that dtype (DeepSeek-V4.1's index query).
- Default off; existing behaviour is unchanged.
- Covered by a bit-exact test: `op_tests/test_dsv4_rotate_quant.py --round-rope`.

## Performance (MI355X, cold: 1 GiB read before each timed call, kernel only)

All numbers are the speedup of the new kernel (old time / new time).

**vs the original FlyDSL `pa_mqa_logits_fp4`** (its schedule prebuilt, i.e. its best case):

| shape | speedup |
|---|---|
| page 64, B = 64, max 100K keys, H 64 next_n 1 | 1.07–2.6x |
| page 64, same, H 64 next_n 2 | 1.25–2.4x |
| page 64, same, H 32 next_n 6 | 1.37–3.0x |
| page 64, B = 1–16, ≤ 8192 row-steps (where dispatch used to keep the old kernel) | 1.25–2.9x |
| page 8, V4.1 full layers, T = 6–768, 200K context | 1.46–3.4x |

**vs aiter Triton `paged_mxfp4_mqa_logits`:**

| shape | speedup |
|---|---|
| page 8 full layers | 1.08–1.56x |
| page 8 reindex (ATOM's candidate table vs the Triton gather path) | 1.03–1.44x |
| page 64 | 1.1–2.0x on most shapes, at or near parity on the rest |

On page 64 the comparison is to the faster of Triton's static and dynamic schedules, and the dynamic schedule is built outside the timing.

## Test plan

- [x] `python op_tests/test_flydsl_pa_mqa_logits_fp4.py` (page 64) and `--kv_block_size 8`: PASS (cos 1.0, past-bound columns untouched)
- [x] Standalone correctness sweep against the official FP4 reference: ~40 cases.
  - Covers page 8/64, next_n 1/2/6, H 32/64, `row_ends`, bf16/f32 weights, random page permutations, uneven lengths up to 100K, and batch up to 200.
  - Result: all pass.
- [x] `ruff` / `black` clean on the changed Python files
- [ ] `python op_tests/test_dsv4_rotate_quant.py --round-rope`
- [ ] CI

