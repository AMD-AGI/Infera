## Summary

Three shape-picked launch forms of the **stable** (deterministic) decode top-k on **gfx950**. Each returns the same selection, index for index, as the form it replaces; only the speed changes. No new environment variables: the forms are defaults chosen by arch, k and plane width.

1. `radix_topk_one_block`: the streaming-row index sort starts at **4096 keys a row on gfx950** (8192 for 1024 < k <= 2048) instead of 32768; the sort is never built for k > 2048, so k=4096 rows in 8193..20000 take the one-block kernel with the ordered re-scan. This is the stable emit that sorts the selected indices instead of re-scanning the row in order.
2. `topk_decode_gate`: stable planes **8193..20000 columns** wide (up to 128 rows) go to the FlyDSL one-block kernel, which now takes that sort, instead of the one-workgroup kernel. Planes of 8192 columns and below keep the one-workgroup kernel.
3. `topk_per_row_decode` (split kernel), stable, on planes wider than 65536: at **k <= 1024** a long row splits into **32768-key parts** (65536 before). At **k <= 512** it splits into **as many parts as the free CUs allow** (3 at 65..85 rows on 256 CUs) instead of the power of two below that.

## Motivation

DeepSeek-V4.1 on MI355X (DEP8 decode, DSpark K=5, so 6 rows per sequence) runs 9 stable top-k calls per decode step on every rank:

- 3 x top-512 over the whole compressed row (packed, 524288-column plane; layers 2/8/14);
- 1 x top-2048 block pick over block maxima (packed, 131072-column plane; layer 20);
- 5 x top-512 over 16384 candidate columns (layers 20/24/28/32/36).

The rows per step are the widest rank's sequences x 6. At c512 that is about 24 to 288, and about half of the steps have 128 rows or fewer.

The current forms leave time on all three call types:

- The 16384-column calls are under the 20000-column one-workgroup gate up to 128 rows.
- The one-block kernel re-scans rows shorter than 32768 keys to keep their order.
- At 66..128 rows, 65536-key parts give most long rows only 1 or 2 parts.

The coderfeli/plugin_poc DEP8 recipe (PR #129, commit 158b4b5, by BinDing) turns these on with environment switches:

- `AITER_TOPK_STABLE_INDEX_SORT_MIN_ROW_LEN=4096`
- `AITER_TOPK_DECODE_SHORT_ONE_BLOCK=1`
- `AITER_TOPK_DECODE_STABLE_PART_ELEMENTS=32768`
- `AITER_TOPK_DECODE_ANY_PARTS=1`

This PR ports them as defaults picked by shape, scoped to where they measured faster. The recipe also sets two switches that are **not** ported, because they are slower on these shapes:

- `AITER_TOPK_DECODE_MIN_PARTS=4`: up to 1.6x slower at 66..126 rows.
- `AITER_TOPK_DECODE_WIDE_MAX_ROWS=192` / `STABLE_MAX_ROWS`: up to 2x slower when the 524288-column plane splits past 128 rows. The 1M-column whole-row top-k those switches targeted is gone from V4.1 decode since ROCm/ATOM#3838.

**Relation to ROCm/ATOM#3838 (merged).** That PR moved the layer-20 top-512 from a 1M-column whole row to 16384 candidate columns, and widened the block-maxima grid. This PR speeds up the top-k kernels that the post-#3838 indexer calls. The two are independent and compose: no ATOM change is needed.

## Changes

- `aiter/ops/flydsl/kernels/topk/radix_topk_one_block.py`: adds `_STABLE_INDEX_SORT_MIN_ROW_LEN_BY_ARCH = {"gfx950": 4096}`. Other arches keep 32768, and gfx1250 still sorts every streaming row.
- `aiter/ops/topk_decode_gate.py`: the first gfx950 stable gate changes from `(0, 20_000, 128)` to `(0, 8_192, 128)`.
- `aiter/ops/flydsl/kernels/topk/topk_per_row_decode.py`:
  - `_part_elements` and `topk_per_row_decode_parts` take the arch.
  - gfx950, stable, k <= 1024: parts of 32768, and planes up to 65536 wide stay whole.
  - gfx950, stable, k <= 512: any part count up to `_MAX_PARTS`. The kernel already accepts any count, because a row promotes to `min(num_parts, option)`.
- `op_tests/test_topk_per_row.py`: new regression `flydsl-decode-stable-launch-forms` (see below).

Kernel names do not change: only gfx950 defaults change, and the FlyDSL cache keys on the source. gfx942, gfx1250 and the unstable path are untouched.

## Performance

Microbenchmarks ran on one MI355X GPU (gfx950, 256 CUs), ROCm 7.2, FlyDSL 0.5.3. Each call ran inside a CUDA graph (10 calls per graph, 20 replays, median). The data is float32 N(0,1). Times are per call, before → after, averaged over 3 seeds.

DeepSeek-V4.1 DEP8 decode indexer shapes. Row lengths come from a context mix of median 100K tokens (lognormal, 4K..600K), 6 rows per sequence:

| Call | Shape | Rows | Before (us) | After (us) | Change |
|---|---|---|---|---|---|
| whole-row top-512, packed | 524288-col plane, ctx/2 keys | 24..102 | 31.9-39.1 | 27.6-34.9 | -4.0 .. -7.2 |
| | | 114..288 | 39.1-67.7 | 37.8-66.3 | -0.8 .. -1.5 |
| block pick top-2048, packed | 131072-col plane, ctx/8 keys | 6..288 | 17.5-37.2 | 14.6-30.9 | -2.8 .. -9.7 |
| candidate top-512 | 16384 cols | 6..288 | 16.6-23.1 | 11.8-17.5 | -2.4 .. -5.6 |

Weighted by the c512 row mix, this saves about **38 us per decode step per rank**.

Wider sweeps, after vs before. Mixed lengths are uniform in [1, W].

| Sweep | Cells | Result |
|---|---|---|
| Stable planes 8193..20000 cols, k 512..4096, 1..128 rows, full or mixed lengths | 288 | k <= 2048: 0.66-0.98x. k=4096: 0.90-1.05x (16384 cols with mixed lengths +0.7 us) |
| Stable split gates, planes 32768..1048576 cols, k 512..4096, gate rows, full or mixed lengths | 608 | mean 0.93x; 233 cells more than 3% faster; 3 cells 3-6% slower (largest +1.6 us: 100000 cols, k=1024, 2 mixed rows) |
| Prefill, stable (`top_k_per_row_prefill`, and V4.1 packed prefill rows through `top_k_per_row_decode`) | 14 | rows of 4K..32K keys -15 .. -36%; others within +-3% |

End to end: DeepSeek-V4.1-Flash DEP8 on 8x MI355X. The image is `rocm/atom-dev:nightly_202611251520-perf` as baked (A) and the same image with this commit (B), every other setting identical. The workload is AgentX agentic-coding, 900 s profiling after the standard warmup, with a fresh server for every round.

| Concurrency | Rounds (A / B) | Total throughput per GPU, tok/s: A → B | Interactivity p90, tok/s/user: A → B | Interactivity p50 | TPOT p90 (ms) |
|---|---|---|---|---|---|
| 512 | 3 / 3 | 304,331 → 304,978 (**+0.21%**); rounds A 304,005 / 304,875 / 304,113, B 305,149 / 304,512 / 305,274 | 142.4 → 142.5 (+0.1%) | 165.2 → 165.7 | 7.02 → 7.02 |
| 384 | 1 / 1 | 248,878 → 249,860 (+0.39%) | 162.1 → 164.3 (+1.4%) | 200.1 → 202.2 | 6.17 → 6.09 |

- The c512 rounds ran A, B, B, A, then A, B, A. Two arm-A rounds were discarded and rerun. In both, the server start hit a host page-migration stall: KFD queue evictions of more than 1000 s before ready, a host memory state unrelated to this change. The arms differ by well under one round-to-round spread (A 0.29%, B 0.25%), but the lowest B round is above the A mean. This fits the microbenchmark estimate of about 0.1% (about 50 us of a ~20 ms step).
- Accuracy, arm B: GSM8K 5-shot, 1319 questions, real speculative acceptance (no fixed acceptance length), **0.9333**. The acceptance rate in the perf rounds is identical between arms (0.5019).

## Testing

- [x] Unit tests added or updated
- [x] Performance benchmarks run
- [ ] Tested on MI250X
- [ ] Tested on MI300X

Validation and unverified scope:

- **Bit-exactness.** On every microbenchmark shape above, plus a tie-heavy rerun (64 distinct values) of the V4.1 shapes, the output indices are byte-identical (sha256) to main. Sampled rows also match an exact reference: value descending, ties to the smaller index, indices ascending.
- **New regression `flydsl-decode-stable-launch-forms`** (gfx950 only, 222 cases):
  - data: randn, 64-value ties, and all-equal;
  - row lengths at 1, k-1, k, k+1, 4095/4096/4097, 8191/8192/8193, 32767/32768/32769, 65536 and 98305;
  - planes 8192..20000: checks the gate's answer, and checks that the one-block output equals both the exact reference and the one-workgroup output;
  - planes 65536..1048576: checks that the split output equals both the exact reference and the one-block output.
- **Full test file.** `python3 op_tests/test_topk_per_row.py` (the CI default) passes with this change (rc 0, 287/287 all_close).
- **Not covered.** gfx942 and gfx1250 are unchanged by construction and were not rerun. The `max_row_len` adaptive band at 20000 columns (gfx950, stable, k 512..2048) was fitted against the one-workgroup kernel and is left as is. Callers that pass `max_row_len` there keep the adaptive kernel.

## Documentation

- [x] No documentation change is needed: the measured reasons are in the code comments next to each default.

## Dependencies

- [x] No new third-party dependencies added

## Breaking Changes

None. The selection and its order are unchanged.

## Changed op tests

`op_tests/test_topk_per_row.py` adds `test_flydsl_decode_stable_launch_forms` (regression `flydsl-decode-stable-launch-forms`). It pins the three gfx950 stable launch forms to the exact stable selection and to the form each replaces, on tie-heavy data and at the crossover lengths. The existing gate and split tests check routing and agreement with `torch.topk`, but not index-for-index equality across forms on ties.

Ported from coderfeli/plugin_poc PR #129 (158b4b5), author BinDing.

🤖 Generated with [Claude Code](https://claude.com/claude-code)


