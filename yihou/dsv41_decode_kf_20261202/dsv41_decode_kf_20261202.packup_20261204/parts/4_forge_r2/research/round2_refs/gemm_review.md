# Adversarial review of gemm_refs.md (2026-12-03)

Method: aiter blobless clone `src_gemm/aiter` (`git show <rev>:<path>`, ancestry via `merge-base --is-ancestor`), tables
re-extracted from git into `review_gemm/{g32,mx}_{581579ab,HEAD}.csv` and recomputed, PR bodies via `gh pr view`
(`review_gemm/pr*.json`, `aklr*.json`), AKLR #296 file list via `gh api .../pulls/296/files` (`review_gemm/aklr296_files.txt`),
AKLR clone 7ce3f94, sgl5d5 source, rocm-libraries via `gh api contents?ref=ef6dff3d`. [I] = inference.

Incident (scope): one scratch file was written outside round2_refs: `/tmp/claude-gop581.py` (copy of aiter
581579ab `aiter/ops/gemm_op_a8w8.py`, read-only content). Not deleted (rule: no deletes outside yihou paths).

## Header claims
- CONFIRMED: `_gemm_afp8wfp8_kernel` at `_triton_kernels/gemm/basic/gemm_afp8wfp8.py:44` (581579ab) / `:48` (main);
  main = 826369e9a, 2026-12-03T10:14Z; 679 commits after 581579ab; diff on the two Triton files 8+/76-; no gfx950
  `gemm_afp8wfp8*` config file changed 581579ab..main (19 files in `gemm_afp8wfp8_a32_w32x32/` at both).
- Context the doc omits (first-hand, `gemm_op_a8w8.py` 581579ab :1347-1358,:1393-1396): the group32 CSV row only
  selects libtype; a `triton` hit and a miss both call `_blockscale_triton`, whose tile comes from the JSON
  `GEMM-AFP8WFP8_A32_W32X32-N=..-K=..` (exists for all 5 of our N,K). So the g32 `us` column times the production path,
  provided the JSONs did not change after the tuner ran [I].

## Per reference
1. FlyDSL mxpsh/bmm route — CONFIRMED with 3 corrections.
   - Confirmed: dispatch `run_gemm_a8w8_mxfp8_gfx950` at `mxscale_preshuffle_kernels.py:572` (main; :461 at 581579ab, so
     present in ours); file sizes 2036 / 1305 lines (main); SGLang env default False `environ.py:2301`; route
     `mxfp8_aiter_gfx95.py:20-59`; kit line `prep/GEMM_TUNE_LIST.v2.md:24`; `aiter.ops.flydsl.batched_gemm_a8w8` exists at
     581579ab (the env gate's probe). All 30 table cells re-computed from git match exactly (g32_581 vs mxpsh_581);
     kernel names at M96/224/240 match (wo_b M224/240 `mxpsh_96x256x128_..._sk4`).
   - WRONG: "our M values in this table are the same at 581579ab and main". 5 rows differ at M<=256:
     wqkv_a M240 11.01 -> 10.21 us, M256 11.38 -> 10.89; gate_up M224 16.82 -> 16.08, M256 18.80 -> 18.13; wo_b M224
     26.13 -> 25.40 (new `_x1_`/`_x8_` XCD variants from #8975).
   - WRONG: "needs ... shuffled scales". At 581579ab `_gemm_mxscale_bpreshuffle` takes "scales raw (as quantized)"
     (`gemm_op_a8w8.py:1242-1250`) and SGLang keeps "the scales compact row-major", shuffling only W
     (`fp8_hip.py:66-71`). Side effect the doc misses: with the env on, `weight_scale_mx_flydsl = None` (`fp8_hip.py:72`),
     so the in-tree FlyDSL path for M>=2048 is disabled on that layer (matters only if the env is set on the P engine).
   - WRONG (minor): tuned M list. Table has M = 1,2,4,8,16,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256 for all
     5 shapes in both g32 and mxpsh. M=6/12/24/30 are not "heuristic fallback [ND]": mxpsh looks up the padded-M row
     (`find_padded_m_row`, `gemm_op_common.py:13-23`, two getPaddedM granularities), and the g32 path ignores the tile.
   - Unverifiable: tuner timing conditions (warm/cold B) of both CSVs; still [ND].
2. aiter #8975 / #8582 4-wave — numbers CONFIRMED, applicability claim needs a first-hand fix.
   - Confirmed: merge commits 22c18880b (12-03) / 2dfb2a2af (11-26), neither ancestor of 581579ab; `compile_mxfp8_gemm_4w`
     at `mxfp8_gemm_4wave.py:880`, 1572 lines; backend file exists (626 lines); `_w32` in-kernel read with op_sel;
     #8975 table (+20.1/+8.2/+12.4% at M=16384) and "M <= 512: 30 rows +2.6% to +7.9%" quoted correctly; #8582 -11%..-22%
     (graph, 8 cold copies, N6144 K8192, M 2048-32768) correct; N%256, K%256, K>=512 hold for all 5 shapes.
   - Correction: the doc's starvation point is [I]; the first-hand fact is that on main the tuner picked 4-wave for our 5
     shapes only at M >= 800 (76 of 350 rows); 0 of the M<=256 rows. The "30 rows at M<=512" are not 4-wave rows at our M.
     Also #8582's launch plan runs a remainder of R <= cus/2 tiles as 128x128 / 128x256 sub-tiles, not only 256x256.
3. aiter #8607 decode split-K — CONFIRMED (d86af2d84, 11-30, not in 581579ab; `:79` compile, `:67` row_config, header 1-22,
   KS_CHOICES (1,2,3,4,6), -28.1/-19.3/-10.4/-18.3/-8.7% quoted correctly, graph, ABAB, 8 rotated sets, median of 30,
   whole chain only). Precision: this file is the 65-128 row split-K tier only (`supported()` = 65..128); the 1-64 one-launch
   tier is a different kernel. W scales `shuffle_scale_a16w4` order: confirmed.
4. AKLR #255 — CONFIRMED (merged 11-22; per-m tables 1.23-2.00 / 1.17-1.91 / 1.08-1.79, wo_b 1.26 at m 210/224; baseline
   aiter a0c4b69 v0.1.29; hsaco JSON sources = codeobjects.py + kernel.py; 128x128 f32 W scale, 16x16 W shuffle). Minor:
   split-K for m >= 14 is stated in the PR for the q_a/kv kernels only, not all three.
5. AKLR kernel-optimization-book small_m.md — CONFIRMED (599 lines; split-K +17-19% vs -40/-16% at line 94; 246 -> 264 WGs
   +50% at line ~100; cold-B rule lines 42-46). "(bf16)" scope label not verified. B sizes arithmetic correct [I classification].
6. AKLR wo_a MXFP8 Triton — CONFIRMED (17 workloads n_tokens 5..60, all passed, min/median/max 1.556/1.579/1.939 from the
   impl JSON; #429 merged 12-01).
7. Lower relevance:
   - AKLR #296 — PARTLY WRONG. Confirmed open, head 4486b23c, 31 `deepseekv41_mxfp8_linear` definitions with
     `sources: []` (no kernels). But `n2304_k5120` is not our down (N5120 K2304), and neither down (n5120_k2304) nor
     gate_up (n4608_k5120) is in the set; only wo_b, wq_b, wqkv_a (+ x_scale fp8 variants for n32768_k1280, n1792_k5120) match.
   - hipBLASLt VEC32_UE8M0 at rocm-libraries@ef6dff3d `hipblaslt.h:455` and aiter `gradlib.py:36` — CONFIRMED.
   - aiter #8296 — CONFIRMED (1ff8c8f61, 11-20, not in 581579ab; our N,K gains only at M >= 288, avg +3.7..+10.6%, max
     +16.9%). Minor: "+33% avg decode" fits N640 (+33.2) and 5120x1024 (+34.5) but 5120x320 at M 1-256 is +16.9%.
   - SGLang smallm HIP — CONFIRMED (115 lines, 1x128 act quant, 128x128 W scale, max M 32 via SHAPES; none of our N,K).
   - AKLR #426 — CONFIRMED in substance (PR table 1.052-2.398x; doc's 1.03 is the demoted m=1 point).
