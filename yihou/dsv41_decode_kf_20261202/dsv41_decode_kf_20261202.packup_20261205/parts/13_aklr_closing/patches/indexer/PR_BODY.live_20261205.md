## Why

DeepSeek-V4.1-Flash's low-ratio indexer layers (ratio 1, page-8 index-K pool, 8 layers) run SGLang's
`low_ratio_index_topk_hip_decode` at every DSpark verify step: FP4 row-group logits, then a top-k, along one of
three branches. The candidate-source layer reads its `[rows, context]` logits plane three times (logits,
`select_candidate_blocks_hip` for 2048 candidate blocks, `topk_transform_paged_hip` for the top 512). The plain
layers score and select over the whole context. The candidate-consumer layers score only the published candidate
blocks. This PR routes all three branches to one op each: the logits kernel and the selections from a KernelForge
campaign (`dsv41_indexer_decode`, HEAD 607d64c), assembled into AKLR kernels as listed under "What is Forge's and
what is not".

On the source layer the block maxima come out of the logits launch itself. The top 512 of a row always lie in
its 2048 best blocks: each top-512 key's block maximum is at least the 512th logit, so at most 512 blocks plus
the forced newest one rank above any block holding none. The second level therefore only reads the 16384
gathered candidate positions, not the whole context.

## Since d37381b (head 9626d36): serving coverage on 0.5.23, round-3 Forge not carried

Tags: [log] read from a server log or a validation log, [code] read in SGLang 0.5.23 (`297e54fd`) source.

**1. Source and plain schemas moved to `table_columns` 16452 (they served nothing).** A c320 run on MI355X in the
0.5.23 image (2P1D, decode TP4 DP-attention 4 EP4, DSpark block 5, all five DSv4.1 PRs merged, `AKLR_TRACE=all`)
traced on the decode server [log]:

| contract | served | not served |
|---|---|---|
| `dsv4_indexer_reindex_verify@1.0` | rows 12-240 (17 graph sizes) | rows 264-1536: no_workload (not in the schema) |
| `dsv4_indexer_plain_verify@1.0` | none | every row 12-1536: no_workload, Points carry `table_columns=16452` |
| `dsv4_indexer_source_verify@1.0` | none | same |

Why 16452, not 16388 [code]: the row-group decode workspace is built by
`prepare_fp4_rowgroup_decode_workspace(page_table, ..., table_columns=rowgroup_table_columns(context_len, ratio, 64))`
and `pad_page_table` widens it to `max(_guarded_pages(page_columns, 64) + 4, table_columns)`, where `page_columns`
is the indexer page table's own width. That table is SGLang's 256-token page table expanded to 64-slot pages
(`expand_index_page_table`, 4 a page at ratio 1), and its rows span `req_to_token`'s row: `context_len` plus
`get_req_to_token_extra_context_len()` (4 + draft tokens, raised to the decode reserve + `page_size - 1` on pages
larger than 1). The server traced `page_columns=16392` [log] (4098 pages of 256 tokens, so a headroom of 257-512
tokens). So at `context_len` 1048576 (derived from the model config; the kit passes no `--context-length`):
`rowgroup_table_columns(1048576, 1, 64)` = 16388, but `_guarded_pages(16392, 64) + 4` = 16448 + 4 = 16452 wins.
`max_total_tokens` / `--mem-fraction-static` do not enter the width; `--context-length`, the page size and the
draft-token count do. For a `context_len` that is a multiple of 4096 with a headroom of 1-4096 tokens the width is
`context_len / 64 + 68`.

The two schemas are regenerated at 16452 (same kernel sources, same 21 workloads, `n_pages` 16452), committed
unmeasured; the 16388 ones are removed (no DSpark server at the default context launches that width). The
`table_columns` axis description states the rule; no other contract change. `any_size` was not chosen: the
kernel's plan, the logits plane (`table_columns * 64` wide) and the block-maxima stride are sized from it
(`_plan_for` caches per width), and AKLR's dispatch would then hand any width to a kernel benched at one.

**2. Validation of the previous head on GPU** (not of this head) [log]: `aklr validate --validators audit,bench`
on MI355X in the 0.5.23 image with the stack's aiter, on a merge of #510-#514 at `c5d8d2ae` over main `43c6b8b4`:

| schema (previous head) | accuracy | speedup over SGLang |
|---|---|---|
| source @ 16388 (`95942120`) | 21/21 passed | 3.38-7.38x |
| plain @ 16388 (`86fc02c8`) | 21/21 passed | 1.72-6.00x |
| reindex (`4078538e`, unchanged here) | 21/21 passed | 1.23-1.48x |

The measured fields are not committed: `audit` rejects hand-copied measurements (`perf_edited`); validation in
CI writes them. The 16388 numbers were taken at the old width; at 16452 nothing is measured.

**3. Round 3 of the Forge campaign (`dsv41_indexer_decode` 607d64c -> 7a52496, Forge's 1.34/1.41x) is not carried.**
All seven round-3 commits change only the selection of Forge's chain: text patches over the image's SGLang top-k v2
HIP sources (`topk_v2.cuh`, `topk_impl.cuh`: a relative-key tie round, a two-table epilogue, a sampled-threshold
long-row select, a register-resident wide block top-k), built with SGLang's `load_jit`, in
`candidate_blocks_hip.py` and Forge's `indexer_decode.py`. The row-group logits kernel and the Triton glue are
unchanged in round 3. The kernels in this PR do not use SGLang's top-k v2 (they call aiter's
`top_k_per_row_decode`, see "What is Forge's"), so round 3 has no counterpart to apply. Carrying it would mean
vendoring SGLang's top-k v2 sources as HIP code beside the FlyDSL kernel, which a `flydsl` schema does not declare
(`.py` sources, `requires` flydsl / triton / aiter). Left open for review; no Forge number applies to this PR.

**4. Still unverified on GPU (this head):** the 16452 schemas (accuracy, speed, the compile at the new width:
a 1052928-wide logits plane, 131616 block maxima into aiter's top-k); that the source and plain ops serve on a
server (`result=served` at `table_columns=16452`); the end-to-end A/B with the indexer ops on and off. Rows 264-1536
(graph sizes 44-256) stay without a workload; at c320 the decode ran at most 40 requests a rank in 97% of steps
[log].

**CPU checks at 9626d36** (Python 3.12, torch 2.15.0+cpu): `python -m aklr export check` rc=0;
`aklr validate --base upstream/main --validators audit` on the three schemas: passed, findings 0;
`pytest tests`: 1659 passed, 376 skipped, 34 failed, the same 34 `FAILED` lines as the base;
`pre-commit run --files <changed files>`: all hooks passed.

## Scope

- **Op package `aklr/plugins/sglang/layers/dsv4_low_ratio_indexer/`** (renamed from `dsv4_indexer_source/` in
  the first revision), three contracts:
  - `dsv4_indexer_source_verify@1.0` (unchanged in meaning): the candidate-source branch. Outputs `page_indices` /
    `raw_indices` (top 512, -1 padded) and the candidate blocks it publishes (`candidate_ids` [rows, 2048],
    `candidate_lens`).
  - `dsv4_indexer_plain_verify@1.0` (new): the plain branch, taken by the layers that neither publish nor read
    candidates, and by every layer while the rows fit the candidate cap. Same inputs as the source op, outputs
    `page_indices` / `raw_indices`.
  - `dsv4_indexer_reindex_verify@1.0` (new): the consumer branch on a page-8 pool. Inputs are the published
    `CandidatePage8Table` (`cand_ids`, `cand_pages` = each block's 8-slot pool page, `cand_lens`), the rows'
    page table and lengths. Each compact column is scored, the top 512 are taken, and each is mapped to its key
    and slot. A key at or past `seq_lens` is dropped, as SGLang's `_map_compact_selection_kernel` does.
    `n_pages` and `page_columns` are `any_size`.
- **References** (float32 logits from the decoded e2m1 values and E8M0 scales; stable-sort top-k). `check` takes
  each row's selections as a set: valid entries first, distinct, below the bound, as many as the reference's,
  and each one a candidate (new). A selection may rank below the cut only within float32 summation order
  (2^-14 of the row's largest |logit|). Slots must be page * 64 + key % 64.
- **Baselines**: SGLang 0.5.23's own calls:
  - Source and plain: `aiter_fp4_paged_mqa_logits` on a `FP4RowgroupDecodeWorkspace` over the guarded table,
    then `select_candidate_blocks_hip` (source only) and `topk_transform_paged_hip`.
  - Consumer: `topk_within_candidate_blocks_page8` on a `CandidateBlocks` carrying its page-8 table.
- **Route** on `sglang.srt.layers.attention.dsv4.low_ratio_backend_hip.low_ratio_index_topk_hip_decode`,
  `versions=("0.5.23",)`. It serves only a target verify whose rows are `speculative_num_draft_tokens` a request,
  on a page-8 pool with 64-slot table pages, outside the identity case. It picks the branch as SGLang does
  (`two_level`, `low_ratio_decode_rows_fit_candidate_span`):
  - consumer → reindex op on `backend.candidate_masks.page8`;
  - source → source op, then publishes `CandidateBlocks` with SGLang's `with_candidate_page8_table`;
  - otherwise → plain op (on the source layer it sets `candidate_masks = None` as SGLang does).

  The source and plain ops also need the row-group decode workspace of one row a row. The route asks
  `fallback_reason` with stand-ins before computing the query. Everything else falls back.
- **Three FlyDSL schemas**, 32 heads, top 512, 21 workloads each (`n_rows = 6 x B`, B = 1-8, 10-32 by 2, 40: SGLang
  0.5.23's speculative decode graph sizes up to 40). Committed unmeasured:
  - `dsv4_indexer_source_verify_n_heads32_table_columns16452_topk512_topk_blocks2048/fa1395da` (16388 /
    `95942120` before 9626d36)
  - `dsv4_indexer_plain_verify_n_heads32_table_columns16452_topk512/782fb2cc` (16388 / `86fc02c8` before)
  - `dsv4_indexer_reindex_verify_n_heads32_topk512_topk_blocks2048/4078538e` (bench at `page_columns` 2048,
    `n_pages` 16388; both any_size)
- **Kernels** (`requires`: flydsl >=0.4.0, triton >=3.8, aiter >=0.1.21). No kernel imports SGLang:
  - source, 5 launches: row bounds (Triton); row-group logits that also write block maxima and the selection's
    lengths (FlyDSL); aiter top-2048 of the block maxima; gather of the kept blocks (Triton); aiter top-512 of
    the compact row, then a map back to keys and slots (Triton).
  - plain, 4 launches: row bounds; row-group logits; aiter top-512 straight into `raw_indices`; slots (Triton,
    new `_position_slots_kernel`).
  - reindex, 3 launches: row-group logits with each row its own sequence and its candidate pages as its table;
    aiter top-512; the map to keys and slots (Triton, the source's map with one row a sequence).
- `tests/plugins/sglang/cases.py`: small Points for the plain and reindex contracts (the source one was already
  there).

## What is Forge's and what is not

The first revision quoted Forge's 1.27-1.75x as "same 607d64c code". That was wrong. Forge measured its own
chain, as SGLang 1.0.0.dev20261201 calls it, with SGLang's JIT top-k v2. None of the chains in this PR is that
chain. Only `aklr validate` can say what these kernels gain; no Forge number applies to them.

| part | relation to Forge 607d64c |
|---|---|
| `rowgroup.py` (row-group logits, block maxima, `uniform_rows`, plans) | Forge's `aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py` with 3 imports changed (vendored helpers); otherwise the same file |
| `common.py`, `dpp.py`, `launch.py` | aiter helpers at ROCm/aiter@581579ab5, vendored |
| `_gather_candidate_blocks_kernel`, `_map_compact_selection_kernel` | from Forge's `candidate_blocks_hip.py`, trimmed: WHOLE_BLOCKS / RAW_ONLY / SORT branches removed, the page table read at a sequence's first row (a `ROWS_PER_SEQ` constexpr; the reindex kernel passes 1, i.e. each row's own) |
| `_row_lens_kernel`, `_position_slots_kernel` | new, not in Forge |
| both top-k passes (all three kernels) | neither Forge's nor SGLang's: aiter's `top_k_per_row_decode` (Forge left SGLang's top-k v2 unchanged; the first revision imported it) |
| plan settings in `kernel.py` | the source kernel's `static_work` / `out_nt` rules follow Forge's `rowgroup_paged_mqa_logits` with `block_max`. The plain kernel's static split follows Forge's rule for one M tile a sequence. The reindex kernel's (static except one-row waves) follows Forge's rule for 8-slot single-page tables |
| grouping | all three kernels always launch the source and plain logits with 6 uniform rows a sequence. Forge, like SGLang, groups a request's rows only from 4 requests (`_ROWGROUP_MIN_GROUPED_SEQS`) |
| Forge pieces not carried | the plain/page-8 "whole rows" shortcut when the table has at most 2048 blocks (SGLang 0.5.23's table width is fixed for the server's life, 16452 columns here, so it does not occur), and the slot-page top-k write on the consumer layer |

## Tradeoffs

- **aiter's decode top-k instead of SGLang's v2**: aiter is an allowed `Library`; SGLang is not. AKLR has no
  language that puts a HIP top-k beside a FlyDSL kernel in one schema. aiter's call dispatches by width and rows
  between FlyDSL and HIP kernels (`_FLYDSL_TOPK_DECODE_GATES`). Not measured on these shapes against SGLang's v2.
  Forge's analysis put selection (top-k v2 + Triton glue) at 54% of the chain's kernel time, so the choice of
  top-k matters for the result; `aklr validate` measures it. Read from aiter 285579b6 source (the 0.5.23 image's
  aiter), not run:
  - the signature `top_k_per_row_decode(logits, next_n, seqLens, indices, numRows, stride0, stride1, k)`;
  - `next_n = 1` makes `seqLens[r]` row r's bound;
  - rows shorter than k pad with -1.

  The `>=0.1.21` floor is the repository's usual aiter floor; it was not checked to contain this call with `k`.
- **Context length**: the source and plain schemas fix `table_columns` = 16452, the width a DSpark decode server
  launches at the default context 1048576 (see "Since d37381b"; the first revision's 16388 was
  `rowgroup_table_columns(context, 1, 64)` alone, which the page-table width overrides). The decode launch scripts checked in our e2e kit (`s3_pd_lib8.sh` of the v200c2 and v200mp runs)
  set no `--context-length`, and the first revision recorded `context_len=1048576` from our decode server's log. With another `--context-length` the width differs: no schema matches and the
  layer runs on SGLang (no wrong result, no gain). A schema for another width comes from the same generator with
  `--table-columns N` (not in this PR). `table_columns` is not `any_size`: the logits kernel is compiled per
  width.
- The route publishes the candidate blocks with SGLang's page-8 table launch outside the op, as the original
  branch does; neither side of the bench includes it. The consumer op reads that table, so the source layer's
  page-8 table launch is outside every op here.
- The source and plain baselines build their `FP4RowgroupDecodeWorkspace` in the call (one `arange` launch). The
  reindex kernel builds its `query_start_loc` in the call (one `arange` launch). SGLang builds both once a step.
- Rows of a request past the graph's real batch (CUDA graph padding) carry SGLang's clamped lengths. The source
  and plain ops compute them from the last row's length, so their (discarded) selections may differ from SGLang's.
- The reindex contract's input distribution makes every candidate key reachable (`seq_lens = 64 * page_columns`),
  so the drop of keys past `seq_lens` is in the contract and the reference but not exercised by validation.

## Verification

**Environment**: head `d37381b04444`, base `61fb0fce43f8`. CPU only, no GPU run: Python 3.12, torch 2.15.0+cpu,
triton 3.9.0 (CPU interpreter only), pydantic 2.13.4, ruff 0.15.12. Target image
`lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
(SGLang 0.5.23 at `297e54fd`); nothing has run there yet.
**Gate overrides**: none.

### Contracts

```text
$ python -m aklr export check
rc=0
$ python -m aklr validate --base upstream/main --validators audit
audit: checking 3 schemas ... passed, findings: 0
```

Workloads: DeepSeek-V4.1-Flash's DSpark verify (block size 5, six rows a request) at 1 to 40 requests a rank, the
decode graph sizes SGLang 0.5.23 captures with speculative decoding; source/plain table width from the default
context. Not from an `AKLR_EXPORT` run: none has been made with this route.

### Declarations

| contract | reference states | baseline calls | upstream @ commit |
|---|---|---|---|
| `dsv4_indexer_source_verify@1.0` | float32 `logit[r, t] = sum_h w[r, h] relu(q[r, h] . k[t])` (e2m1 times `2^(e - 127)` per 32 dims); top-k and candidate blocks by stable sort, newest block forced; `check` up to float32 summation order at the cut | `aiter_fp4_paged_mqa_logits(..., FP4RowgroupDecodeWorkspace, page8=True)`, `select_candidate_blocks_hip`, `topk_transform_paged_hip` | SGLang 0.5.23 @ `297e54fd` |
| `dsv4_indexer_plain_verify@1.0` | the same logits; top-k by stable sort | `aiter_fp4_paged_mqa_logits(...)`, `topk_transform_paged_hip` | same |
| `dsv4_indexer_reindex_verify@1.0` | the same logits on the compact columns (keys read from the 8-slot pages `cand_pages`), top-k, map to key `cand_ids[c // 8] * 8 + c % 8` and slot, keys past `seq_lens` dropped | `topk_within_candidate_blocks_page8(..., CandidateBlocks(..., page8=CandidatePage8Table(...)))` | same |

### Kernels

| contract | schema | measured | accuracy (bound) | bench verdict: against | ratio | speedup over SGLang (written back) |
|---|---|---|---|---|---|---|
| `dsv4_indexer_source_verify@1.0` | `.../fa1395da` (FlyDSL), 6-240 rows | not run (16388: see Since) | not run | SGLang | - | - |
| `dsv4_indexer_plain_verify@1.0` | `.../782fb2cc` (FlyDSL), 6-240 rows | not run (16388: see Since) | not run | SGLang | - | - |
| `dsv4_indexer_reindex_verify@1.0` | `.../4078538e` (FlyDSL), 6-240 rows | on GPU at d37381b (see Since) | 21/21 passed | SGLang | 1.23-1.48x | - (not written back) |

Evidence so far, CPU only, none of it `aklr validate`:

- References at small points:
  - The plain and source references select the same keys and slots on the same inputs.
  - The reindex reference's logits, with keys decoded through the 8-slot path, match a float64 per-key loop
    that decodes them through the 64-slot path to 2.3e-6 relative.
  - Each `check` passes its own outputs and a reordered row. It fails a below-cut key (plain, reindex) and a
    non-candidate key (reindex).
- The Triton glue in the Triton 3.9 CPU interpreter, on the references' logits with a torch top-k standing in for
  aiter's: `_row_lens_kernel` equals the reference's bounds. `_position_slots_kernel` (plain) and
  `_map_compact_selection_kernel` with one row a sequence (reindex) pass the references' `check`.
- From the first revision, unchanged here: `rowgroup.py` compiles for gfx950 under FlyDSL 0.4.0 `COMPILE_ONLY=1`
  with the source schema's settings. The reference's pool / query-scale decode equals the module's packers bit
  for bit. The plain and reindex plan settings were not compile-checked.

### End to end

Not run. The bar for a new route is 2% end to end. One measurement, from a different setup: a kernel profile of
our decode server on SGLang 1.0 nightly at 32 requests a rank and 128K context. There, all indexer logits plus all
indexer top-k, over every indexer layer, were 2.0% of a step's kernel time (logits 1.4%, top-k 0.6%). By that
arithmetic, even removing all of it would be about 2% of kernel time. The 2% bar is therefore unlikely for this
route, even with all 8 layers covered as now. With the source layer alone it was out of reach. This is not
measured on 0.5.23.

### Code

`pytest tests` (CPU): 1659 passed, 376 skipped, 34 failed. The base fails the same 34 in this environment
(identical `FAILED` lists; e.g. `tests/core/runtime/test_builder.py`, `test_dispatch.py` any_size cases,
`tests/plugins/vllm/test_kimi_k3_kda_prefill.py`). The three contracts' cases (`-k dsv4_indexer`): 6 passed,
10 skipped (no flydsl / no scalar or column-major input). `pre-commit run --files <changed files>`: all hooks
passed (ruff check, ruff format, tests layout and scope). CI's `aiter-test`, `sglang-test`, `vllm-test`: not run
(needs `ci:gpu`).

## Not run

- `aklr validate` on MI355X in the 0.5.23 image, all three schemas:
  ```bash
  python -m aklr validate --base origin/main --validators audit,bench --num-trials 3 \
    aklr/plugins/sglang/layers/dsv4_low_ratio_indexer/impls/flydsl/
  ```
- Any GPU run of the kernels. This includes:
  - aiter's `top_k_per_row_decode` on these widths (131104-block maxima, 16384-wide compact rows, 1048832-wide
    plain rows) and its -1 padding;
  - the plain and reindex plans' compiles;
  - graph capture.
- `pytest tests/plugins/sglang` in the image (`test_hook.py` checks the route's target and parameters against
  SGLang 0.5.23).
- The route in a server: `AKLR_SGLANG_PLUGIN=1 AKLR_TRACE=all`, then
  `grep 'dsv4_indexer_.*_verify.*result=served'`. Run it on the same decode configuration as the end-to-end A/B
  (`SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 SGLANG_HIP_DSV41_INDEX_K_PAGE8=1`, DSpark block size 5). Then the A/B with
  `AKLR_DISABLE=dsv4_indexer_source_verify@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0`
  vs on, the measurements written back, and GSM8K.
- Whether SGLang's verify rows hold what the source and plain contracts state (consecutive lengths, one
  page-table row a request) was read from the code, not checked on a server.
- TP2, DP attention, other DSpark block sizes, other context lengths: not measured.

## Risk

Affects: DeepSeek-V4.1-Flash on SGLang 0.5.23 with AKLR on. Every low-ratio indexer layer of every DSpark target
verify at 1-40 requests a rank on a page-8 pool, at the default context, once the schemas are measured and
qualify.

If wrong:
- wrong sparse-attention indices on the served layers;
- wrong candidate blocks for the consumer layers (degraded answers, which GSM8K would show);
- a failed launch at graph capture.

Undo: `AKLR_DISABLE=` with the contract ids, or revert. No schema or measurement version changes.

