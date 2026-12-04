# Forge round-2 change map: every changed file -> its upstream home (2026-12-04, read-only research)

Scope: the five round-2 Forge engine series (indexer 607d64c, mHC 9c51a1a, MoE 97b6aa9, GEMM 950c607, smla 7c59eef) as
rebuilt in `forge/ab_overlay5/root_r2/src/<engine>/` (COMMIT files say "blob chain OK"). Paths: `K` =
`yihou/dsv41_decode_kf_20261202`, `P` = `K/dsv41_decode_kf_20261202.packup_20261204/parts/4_forge_r2/patches`,
`B` = `K/forge/kit/stage/engine_<op>` (round-2 base copies), `R` = `K/forge/ab_overlay5/root_r2/src/<engine>`,
`S` = `K/research/sgl5d5/python` (sglang 5d521f0d2a export), `O` = `K/forge/ab_overlay5`.
Upstream refs used: aiter base 581579ab5 (2026-11-07), aiter 826369e9a (2026-12-03, the round2_refs ref), aiter main
95ee0ed96 (2026-12-04T08:23Z); sglang base 5d521f0d2a (2026-12-01), sglang main 9e29fd260 (2026-12-04T09:04Z)
(`gh api repos/<repo>/commits/<ref>`, run 2026-12-04).
Note: the rebuilt checkouts have no `CHANGED_FILES.txt`; the changed set below = `diff -rq B R` (run 2026-12-04) and
equals the union of `diff --git` headers over `P/patches/<engine>/*.patch` (grep, same day).

## 0. Summary

| op | changed files (owner) | caller/entry code with no upstream home | drop-in? |
|---|---|---|---|
| MoE experts | 4 aiter (fused_moe.py + 3 FlyDSL kernel modules) | none (entry diff is docstring only) | YES: same `aiter.fused_moe.fused_moe` signature; new DSv4.1-EP4 route is internal to aiter |
| mHC boundary | 1 sglang (`mhc_boundary_hip.py`) | ~340 lines of K2 Triton kernel + launch logic in the Forge entry `mhc_decode.py` | YES at the two public sglang functions (signatures unchanged), but the K2 kernel must first move into `mhc_boundary_hip.py` and both functions must switch to it (as `O/_ov_mhc.py` does) |
| Dense MXFP8 GEMM | 2 aiter (Triton host + kernel) | per-(N,K,M) dispatch table (ring / ragged / row configs) in the Forge entry `gemm_decode.py` | YES at sglang `aiter_mxfp8_blockscaled_linear` (same signature, `O/_ov_gemm.py:10-17`) with the table carried by the route; alternatively inside aiter's group32 path (option, UNVERIFIED) |
| Sparse MLA decode | 2 aiter (host `pa_decode_sparse` + gluon kernel) | per-row-count `_SPLIT_PLAN` / `_ROW_CROSS` / `_UNIFORM_ROWS` + 6 new kwargs in the Forge entry | NOT drop-in at the aiter function: `pa_decode_sparse` gained 6 new kwargs that the caller must pass; drop-in only at sglang `hip_flash_mla.aiter_sparse_decode_fwd` (same signature) with the table in the route |
| DSA indexer | 2 sglang + 1 aiter FlyDSL | chain rewiring in the Forge entry (block_max / candidate_lens / identity, top-k within candidates) | NOT drop-in at any single kernel function: new kwargs on 2 sglang public functions + a changed call sequence; drop-in only at sglang `low_ratio_index_topk_hip_decode` (overlay route, `O/_ov_indexer.py:11-30`), which reads sglang private internals |

No changed file belongs to the FlyDSL repo: every `aiter/ops/flydsl/kernels/*.py` file here is an aiter-owned file (base
blobs equal `gh api repos/ROCm/aiter/contents/<path>?ref=581579ab...`, table 1). ROCm/FlyDSL main `kernels/` has no
MoE-2stage / mqa_logits / mxfp4_gemm2 module (tree listing grep, 2026-12-04). FlyDSL is a dependency only: aiter base pins
`flydsl==0.4.2` (`K/prep/aiter_src/setup.py:27`), aiter main pins `flydsl==0.5.5` (`setup.py:27` at 95ee0ed96). Whether the
Forge FlyDSL kernels compile on 0.5.5 is UNVERIFIED.

## 1. Per changed file

Diff size = `diff -u B/<f> R/<f>` added / removed lines (whole round 2 incl. the squashed round-1 best in patch 0001).
Base blob = `git hash-object B/<f>`; it equals the upstream blob at the pinned base for every file below (`gh api
.../contents/<path>?ref=<base> --jq .sha`), so each base copy is verified identical to upstream at the pinned commit.
Upstream drift = changed lines in `diff -u <base> <upstream main>` (aiter main 95ee0ed96 / sglang main 9e29fd260).

| # | engine | file (as in checkout) | owner | upstream path | diff (+/-), lines after | upstream main changed since base? | commits on main since base (path, committer date >= base) |
|---|---|---|---|---|---|---|---|
| 1 | indexer | `aiter/ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py` | aiter | same | +473 / -62, 2155 | yes: 24 drift lines; unchanged at 826369e9a (blob 4e953cc both) | `49ebe18b7a` 12-04 "[Perf] Compute relu as maximum in the FP4 MQA row-group logits kernel (Hyperloom) (#9104)", merged 2026-12-04T06:54Z |
| 2 | indexer | `sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py` | sglang | `python/sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py` | +197 / -8, 1369 | yes: 107 drift lines (adds `aiter_has_opus_mqa_logits`, `opus_*` prefill helpers at main lines 534-651) | `1473692910` 12-02 "[Perf] [AMD] dsv41: OPUS MXFP4 MQA logits for the low-ratio prefill indexer (#52769)" |
| 3 | indexer | `sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py` | sglang | `python/sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py` | +320 / -32, 957 | no (blob 8f16f38 at base and main) | - |
| 4 | indexer | `indexer_decode.py` (Forge entry) | none (Forge harness) | - (logic belongs in sglang `srt/layers/attention/dsv4/low_ratio_backend_hip.py:426-480`) | +60 / -3, 149 | n/a | - |
| 5 | mHC | `sglang/kernels/ops/layernorm/mhc_boundary_hip.py` | sglang | `python/sglang/kernels/ops/layernorm/mhc_boundary_hip.py` | +1783 / -126, 2542 | no (blob bdef622 at base and main) | - |
| 6 | mHC | `mhc_decode.py` (Forge entry) | none (Forge harness) | - (K2 kernel belongs in `mhc_boundary_hip.py`) | +387 / -10, 462 | n/a | - |
| 7 | MoE | `aiter/fused_moe.py` | aiter | same | +398 / -19, 7133 | yes, heavily: 4955 drift lines; main file is 5152 lines vs 6700 at base (moev2 restructuring); blob 6629dc6 equal at 826369e9a and 95ee0ed96 | 36 commits, newest `a31d36da43` 12-03 (#7139), `5b0e22a3ff` 12-03 "[FlyDSL] [CI] Moev2 pr2 (#8912)", `163947e790` 12-02 (#6247), `ca7cfa1c3b` 11-18 "Public two-stage fused_moe API ... (#7135)", `02fd412014` 11-16 "... V4.1-Flash rows (#7820)" (full list: `gh api "repos/ROCm/aiter/commits?path=aiter/fused_moe.py&since=2026-11-07T15:33:00Z"`) |
| 8 | MoE | `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py` | aiter | same | +951 / -35, 6147 | yes: 130 drift lines | `5b0e22a3ff` 12-03 (#8912); `81e98d7a3a` 11-30 MXFP4 weights past 4 GiB (#8297); `3486e43ba2` 11-30 stage-2 fp8 route-out scale tile_n=128 (#7949); `31bd852b75` 11-30 stage-1 LDS-DMA wait (#8550); `ca6bc0f851` 11-10 FlyDSL pin v0.5.0 (#7600) |
| 9 | MoE | `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage.py` | aiter | same | +29 / -0, 175 | yes: 3 drift lines | `9c9fb96e02` 11-26 (#8600); `e48c06d899` 11-25 (#8565) |
| 10 | MoE | `aiter/ops/flydsl/kernels/mxfp4_gemm2.py` | aiter | same | +144 / -0, 1059 | yes: 4 drift lines | `81e98d7a3a` 11-30 (#8297) |
| 11 | MoE | `moe_decode.py` (Forge entry) | none | - | +5 / -4 (docstring only, `diff B R`) | n/a | - |
| 12 | GEMM | `aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py` | aiter | same | +95 / -0, 726 | yes: 34 drift lines | `7332685e00` 11-24 "Add gemm_a16w32 ... (#7770)" |
| 13 | GEMM | `aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py` | aiter | same | +415 / -7, 1169 | yes: 37 drift lines | `7332685e00` 11-24 (#7770) |
| 14 | GEMM | `gemm_decode.py` (Forge entry) | none | - (dispatch belongs in sglang `kernels/ops/gemm/mxfp8_aiter_gfx95.py` or an AKLR route) | +142 / -2, 206 | n/a | - |
| 15 | smla | `aiter/ops/triton/attention/pa_decode_sparse.py` | aiter | same | +216 / -7, 1846 | no (blob 1208c79 at base, 826369e9a, main) | 0 |
| 16 | smla | `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py` | aiter | same | +1065 / -354, 3657 | yes: 96 drift lines | `c66cfc3fff` 11-23 "sparse_mla: Do not recompile per positions offset or cache row on gfx950 (#8175)"; `8c2471aff5` 11-23 gfx942 fp8 (#6199); `8e96f31c6f` 11-16 gfx942 fnuz (#7510) |
| 17 | smla | `sparse_mla_decode.py` (Forge entry) | none | - (logic belongs in sglang `srt/layers/attention/hip_flash_mla.py:52-140`) | +57 / -3, 140 | n/a | - |

Editable but unchanged in round 2 (identical bytes B vs R): aiter `.../mqa_logits/pa_mqa_logits_fp4.py`, sglang
`.../layernorm/rmsnorm_fake_quant_amd_gfx95.py`, sglang `.../attention/sparse_decode_reduce_hip.py`.

Caveat on the "commits since" column: it filters by committer date >= base date on main's history; the blob comparison
(drift lines) is the authoritative changed/unchanged signal.

### 1a. Upstream overlap found
- aiter #9104 (merged 12-04T06:54Z, title tagged "Hyperloom") replaces `_relu2` (x + |x| with the 1/2 folded into the
  head weight) by `_relu` = `maximumf(x, 0)` in `pa_mqa_logits_fp4_rowgroup.py` (upstream diff base->main, lines
  ~273-286, ~1047, ~1157). Our round-2 file has the same rename (`_relu2` removed, `_relu` at `R/.../pa_mqa_logits_fp4_rowgroup.py:284`).
  So part of file 1 is already upstream; whether #9104 came from this Forge campaign, and whether our `_relu` body is
  textually identical, is UNVERIFIED (not diffed function-by-function).

## 2. Public signature changes (AST comparison of module-level `def`s, B vs R)

| file | function (R line) | new parameters | effect on drop-in |
|---|---|---|---|
| pa_mqa_logits_fp4_rowgroup.py | `flydsl_pa_mqa_logits_fp4_rowgroup` (:1980) | `uniform_rows, block_max_out, cand_ident_out, cand_lens` | called only from sglang `fp4_indexer_hip.py` (internal) |
| fp4_indexer_hip.py | `aiter_fp4_paged_mqa_logits` (:697) | `block_max, candidate_lens` | sglang caller `S/sglang/srt/layers/attention/dsv4/low_ratio_backend_hip.py:426` must pass them to get the fusion; also `rowgroup_paged_mqa_logits` (:509) `+uniform_rows, block_max, candidate_lens` |
| candidate_blocks_hip.py | `select_candidate_blocks_hip` (:402) | `block_scores, identity, block_lens` | caller `low_ratio_backend_hip.py:458` must pass them; `topk_compact_candidate_rows` (:859) `+slot_pages` |
| mhc_boundary_hip.py | `_hc_boundary_partials` (:2269, private) | `ysq, pm_line, ysq_tiled` | public `hc_boundary_fused_deferred` (:2475) and `rmsnorm_with_sinkhorn` (:409) signatures UNCHANGED; but R's `hc_boundary_fused_deferred` still calls `_hc_boundary_partials` without the new args (`R/.../mhc_boundary_hip.py:2518-2528`): the new path is only reached via the entry (`R/mhc_decode.py:421-423`) |
| fused_moe.py | `fused_moe` (:1146) | none | 12 new private helpers (`_is_dsv41_ep_a8w4` :2674, `_dsv41_decode_route` :4412 called in `get_2stage_cfgs` at :5137, `_dsv41_sort_zero` :2868, ...): dispatch is internal |
| mixed_moe_gemm_2stage_common.py | `compile_mixed_moe_gemm1_common` (:112) | `pad_gx_xcd, clamp_gy_local, pad_min_tokens, a_scale_by_token`; new `compile_dsv41_sort_zero` (:5637) | internal to aiter |
| mxfp4_gemm2.py | new `mxfp4_moe_gemm2_bpol` (:1020) | - | called from R `fused_moe.py:3901-3903` |
| gemm_afp8wfp8.py (host) | new `gemm_afp8wfp8_ring` (:635), `gemm_afp8wfp8_ragged_ring` (:690) | - | `gemm_afp8wfp8` signature unchanged; the new kernels are selected by the entry's table (`R/gemm_decode.py:193-206`) |
| gemm_afp8wfp8.py (kernel) | `_gemm_afp8wfp8_kernel` (:44) `+CNT_STRIDE`; new ring / ragged ring kernels (:837, :1010) | - | internal |
| pa_decode_sparse.py | `pa_decode_sparse` (:90) | `gfx950_block_m, gfx950_split_long_last, gfx950_fold, gfx950_xcd_remap, gfx950_row_cross, gfx950_uniform_rows` | defaults keep old behaviour UNVERIFIED (not read); the speedup needs the caller to pass the per-T plan (`R/sparse_mla_decode.py:119-136`) |
| sparse_mla.py (gluon) | `_sparse_mla` (:2583) `+cnt_ptr, FOLD*, ROW_CROSS, RC_*, UNI_*`; new `_fold_merge*`, `_rc_merge` | - | internal |

## 3. Hook points and what each op needs (sglang caller sites from `S`, routes from `O`)

- MoE: production call `AiterRunnerCore.run` -> `from aiter.fused_moe import fused_moe` per call
  (`S/sglang/srt/layers/moe/moe_runner/aiter.py:204`, per `O/_ov_moe.py:13-23`). Signature unchanged -> drop-in by
  shipping the 4 aiter files (aiter PR) or an AKLR op on `aiter.fused_moe.fused_moe`. Blockers: (a) aiter main rewrote
  `fused_moe.py` (4955 drift lines) -> rebase is not a mechanical apply [degree UNVERIFIED]; (b) R's DSv4.1 EP route has
  no row bound (`_is_dsv41_ep_a8w4`, per `O/_ov_moe.py:30-33`), so an upstream version must bound it to measured rows or
  be validated at all rows; (c) AKLR `dsv4_moe_experts_route` declines EP (`K/research/aklr_report.md:35-38`).
- mHC: callers `S/sglang/srt/models/deepseek_common/amd/deepseek_v4_fused_mhc.py:35,492` and
  `.../deepseek_v4_gfx95_dense.py:138,169,175`. No sglang model-code change needed if the two public functions take
  over the new path internally (the overlay patches exactly these two, `O/_ov_mhc.py:9-14,130-132`); the shared state
  rides in the coefficients object (`_ov_mhc.py` `_Coef`). Work: move `R/mhc_decode.py:89-461` (K2 kernel + flags) into
  `mhc_boundary_hip.py`. Upstream file unchanged on sglang main -> clean base. AKLR today hooks only
  `_hc_boundary_partials` (`K/research/aklr_submit/sglang_need.md:34-37`).
- GEMM: sglang today calls aiter `gemm_a8w8_blockscale` from `aiter_mxfp8_blockscaled_linear`
  (`S/sglang/kernels/ops/gemm/mxfp8_aiter_gfx95.py:35-62`); aiter routes group32 operands to `gemm_afp8wfp8`
  (`K/prep/aiter_src/aiter/ops/gemm_op_a8w8.py:1088-1099`, `.../gemm_a8w8_blockscale_group32.py:65`) - whether the
  production D call takes that branch is second-hand (`O/_ov_gemm.py:15-17`). Drop-in at the sglang function (same
  signature) with the entry's table; or put the table inside aiter (`gemm_afp8wfp8` config=None / group32) so no
  sglang change is needed - option, UNVERIFIED.
- smla: caller `S/sglang/srt/layers/attention/hip_flash_mla.py:129` passes `skip_reduce=True` and no gfx950 kwargs.
  Either an sglang change there (pass the plan) or an aiter-internal default plan keyed on (n, heads) - option,
  UNVERIFIED. Existing AKLR route `dsv4_decode_route` on that target is pinned 0.5.23 and its contract excludes the
  extra-cache calls we measure (`sglang_need.md` table row smla).
- indexer: the fusion changes the call sequence at `S/sglang/srt/layers/attention/dsv4/low_ratio_backend_hip.py:426-480`
  (logits launch writes block maxima / identity candidates; selection consumes them; source layer above 2048 blocks uses
  `topk_within_candidate_blocks_hip` instead of `topk_transform_paged_hip`, `R/indexer_decode.py:82-104,106-146`).
  This needs an sglang caller change (or an AKLR route on `low_ratio_index_topk_hip_decode` that re-implements the
  chain, as `O/_ov_indexer.py:119-219` does, reading private sglang state). Upstream `fp4_indexer_hip.py` moved
  (+107 lines, #52769) -> rebase needed; `candidate_blocks_hip.py` unchanged.

## 4. Not mapped / open
- `P/patches/dsv41_indexer_decode.r2a_gitdata_1725` (abandoned first indexer run, 1 patch, same 4 files) not mapped
  separately.
- Per-commit speedups are in `K/dsv41_decode_kf_20261202.packup_20261204/parts/4_forge_r2/results/all_remeasures_r2.csv`
  (not read here).
- sglang `research/sgl5d5` is a partial export (5030 files); caller line numbers come from it; base-blob equality to
  upstream was checked only for the 3 changed sglang kernel files.
- Whether the Forge patches still apply onto upstream main (rather than the pinned base) was not tried (no clone/apply
  done: read-only task).
