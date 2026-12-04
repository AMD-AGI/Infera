# MoE round 3 steering: dsv41_moe_experts_decode (moe), A8W4 routed experts, EP4 96 of 384 local, top-6, H5120 I2304, gfx950
Written 2026-12-04. Start = round-2 HEAD 97b6aa9. Score = sealed workset (21 cases, captured real AgentX routing), vs the
ORIGINAL production incumbent, gate 30 dB. [INF] = inference/arithmetic, not measured. Path keys (under yihou/dsv41_decode_kf_20261202/):
FX = research/round3_refs/r2_forge_results/runs/dsv41_moe_experts_decode/engine/forge_experiments; AN = FX/analysis/8edb015b8ca9f900bf8ab50b546e068cd3b4dea3/generation-001;
RM = dsv41_decode_kf_20261202.packup_20261204/parts/4_forge_r2/results/remeasure_final; OV = forge/ab_overlay5; OVQ = forge/ab_overlay5q.
Row map: R = 4 DP x 6 verify rows x B = 24B (OV/_ov_moe.py:77-78). Bin S = R24-R480 (B1-20), bin M = R528-R960 (B22-40).

## 1. Goal and where the time is now
- Goal: decode TPOT at running/rank 1-40. E2E c320 all overlays on D (lead, 12-04, k5q182 vs k5a182): D step median -9.1% (1-20),
  -11.1% (21-40), -0.4% (41-64). tool3 leave-one-out at B32, step ms (lead): mhc 0.73, smla 0.71, gemm 0.56, indexer 0.22, moe 0.19, topk 0.12.
  MoE experts = 35.9% of the production step at B32 L128k (forge/RESULT.md:150). The router top-k is a separate overlay, not this op.
- Round-2 sealed result vs original: S 1.1555x (min 1.1159), M 1.1399x (min 1.1153), all SNR >= 42.0 dB (RM/FINAL.log:3,
  RM/dsv41_moe_experts_decode_97b6aa9d0f.json). Per case: R24 44.2->28.5 us (1.55x); R48-R960 1.12-1.18x; R720 213.3->189.3 (1.127x).
- THE GAP (real vs uniform routing). Incumbent, forge/RESULT.md:53-77 (v3-233 MoE run v4, bytes = touched x 18.80 MB, % of 8 TB/s):
  uniform 71-79% (B1 60%), real 49-61% (B1 27%). This confirms the lead's numbers. At 97b6aa9 the whole call reaches 53-70% on real routing
  (B1 41%, R480 58%, R720 53%, R960 62%) [INF: touched from AN/evidence/routing_stats.md x 18.80 MB / RM cand_us].
- Real routing is sparse and skewed (AN/evidence/routing_stats.md): 5-44 of 96 experts touched; local pairs 48-1450 (R960 has 949, not 1440);
  mean rows/expert 4.9-33.7, max 12-290; 49-85% of the 32/64-row M-block slots are pad. Untouched experts are already skipped (RESULT.md:77).
- Per-stage at 8edb015 (AN/report.md cross-case table): prologue 4.4-7.9 us; stage 1 5.0-6.2 TB/s; stage 2 4.9-5.6 TB/s; bytes ~once
  (s1 1.01-1.10 x w1, s2 1.02-1.15 x w2); MFMA busy <= 30% (never compute bound); floor/wall 67-86%, R24 50%.
  Fit: stage 1 = 2.16 us x touched + 0.5-0.7 us x extra M-block (AN/evidence/extra_block_cost.md, r2 0.995); stage 2 = 1.21 us/expert
  + 0.25/extra block vs a 1.06 us roof. The loss is per-expert rate and extra-block cost, not bytes.
- Ceiling arithmetic [INF]: 2x vs original at R480 needs 90 us = 7.9 TB/s on 714 MB; at R960 95.8 us = 8.6 TB/s: >= 2x on this op alone
  is not reachable by bandwidth (bytes cannot shrink inside the op). At 6.4 TB/s whole-call: R480 ~1.62x, R960 ~1.48x vs original.
  Forge's own model at 8edb015: ~1.16x geomean left (52% stage 1, 36% stage 2, 12% prologue; AN/evidence/headroom_table.md).

## 2. Round 2: kept / failed (FX/optimization_history.md, FX/experience.jsonl; score = mean case speedup vs round-1 best)
KEPT
- it1 1.012: one prologue kernel replaces three helper launches (sort+zero+quant).
- it2 1.019: per-M-block stage-1 w1 cache policy (bpol) on t32x128 rows R168-R480; s1 re-read 1.115 -> 1.022 x w1 at R168.
- it4 1.041 / it7 1.056: single prologue launch for all 21 rows (dsv41_sort_zero_quant).
- it9 1.092: uniform w1 descriptor `_bru2` (b_nt bit 12, expert id in SGPR): removes 160 waterfall loops/body on t64x256;
  R960 wall -6.6 us, R576 -2.8; plus dispatch moves (R528 -> t32 bpol bucket 512, R48 t32x64 kw2, R168 padded grid) (AN/report.md E1).
- it10 1.094: 3-stage w1 register ring `_b3` on t64x256 (324 VGPR, 1 WG/CU): only -0.5/-0.6 us wall (E2).
- it11 1.095: stage-2 per-M-block w2 cache policy `_s2bpol1` via an editable composition wrapper of the image gemm2_a4w4_port;
  s2 re-read 1.227 -> 1.154 x w2 at R480, -3.5 us wall (E3).
- it17 1.098 (HEAD 97b6aa9): stack of it13 (per-row-gated `fast_head` prologue sort: ballot+ctpop local id, LDS atomic counts) and it15
  (stage-1 pair mode on G3 R240-R528: 64-row compute tile over the 32-row sort); neither alone cleared the bar.
FAILED (all correct; REVERT_PERF = below the noise-adjusted `required` bar in FX/events.jsonl, even when the mean was higher)
- it3 small-R tile geometry R24/R48 (1.015). it5 stage-1 pair transpose G3 (1.045 < bar). it6 deeper t64 B pipeline (1.048 < bar).
- it8 stage-1 round 4 (1.078 < 1.079 bar; folded into it9). it12 fold sort+quant+zero into stage 1 (1.087): lost, as KB few_tokens E10
  predicted for wide stage 1 (N=4608) (research/round2_refs/moe_review.md row 7). it13/it14 fast_head alone (1.068/1.067).
- it16 stack 12+15 (1.098 < bar). it18 stage-2 run-major tile order: R168 -1.08%, R240 -1.13%, R288 -0.52%, ~+0.14% mean (1.0986 < bar).
- it19 (budget cut, noisy GPUs 6/7 at 100%): R24 t32x32 N-tile -> SNR 6.1 dB (gate/up interleave pairing, untested claim);
  exact vmcnt(4) on kw2 R24 +0.25 us; R720 on t64x256 b3+bru2 +4 us (FX/lessons/iter_019.md).
- Not recommended by Forge: more stage-1 cache-policy variants (bytes ~once); t32 bucket-down at R720/768/960 before D1 (lost 3-9%);
  bru2 on R720 or plain t32x128 (lost); s2bpol on bm64 spart rows without an XCD fix (lost 1-3 us) (AN/report.md "Not recommended").

## 3. Ranked directions for the real-routing gap
1. Expert-granular stage 1 (Forge D1): a WG owns (expert, N-tile) and loops K-outer / M-inner over C of that expert's M-blocks, so a hot
   expert streams w1 once at one rate. Evidence: extra M-block costs 0.5-0.7 us each; max 290 rows/expert = 5-9 blocks; predicted stage 1
   R480 94->80 us, R720 118->91, R960 108->93 (AN/report.md D1). it15 pair mode (C=2, G3 only) is in HEAD; extend to G4 (t64 rows at
   1 WG/CU, 5.4-5.5 TB/s vs 6.1-6.2 for t32) and C>2 for hot experts. KB caution: two blocks/WG lost 8.5% when the grid halved; keep the grid
   >= ~1400 tiles (R >= 240) (KB moe/grouped_sorted_tokens.md section 4 E12, cited in AN/report.md).
2. Expert-load-aware schedule (persistent grid / work queue) [INF from skew + fit]: order WGs largest-expert-first (LPT) over touched experts
   only, split the hottest experts across WGs by M-chunk with B reuse inside each chunk, light experts packed. Targets the tail where few hot
   experts finish last; R720 (max 290 rows, floor/wall 67%, model 1.37x) is the first test row. Verify per-XCD, whole-call wall A/B only.
3. Stage-1 -> stage-2 overlap per expert: start an expert's GEMM2 CTAs when its GEMM1 rows are done (per-expert done counters, early GEMM2
   CTAs as aiter #8623 MegaMoEV2; research/round2_refs/moe_refs.md row 1) so the w2 stream fills stage-1's tail. Evidence: amd-kernels #12
   EP8 phase analysis, 87-94% of HBM inside GEMM loops vs 71-77% whole call, loss = idle HBM at arrival/tail/first tile (moe_refs.md row 4).
   NOT spare-WG w2 warming: KB E28 negative (+7.6 vs -2.6 us at 8 tokens; FX/orchestration/iter_020/draft_plan.md).
4. Stage 2 expert-aligned XCD deal (Forge D2a): give each XCD whole experts' M-block runs; target s2 <= 1.03 x w2 (R480 1.154, R960 1.145,
   R240 1.144). Then B reuse in stage 2 (two bm32 blocks of one expert per WG; 1.21 vs 1.06 us/expert). it18 measured -0.3..-1.1% on R168-R288.
5. Prologue (<= 1-4.4 us, R >= 336): single-WG sort is the critical path; fuse sentinel/expert-id stores; price by whole-call A/B (AN D4).
   Fusing sort/quant INTO stage 1 already lost twice (it12, KB E10): do not retry.
6. R24 (B1, 5 experts, 360 stage-1 WGs at 3.9 TB/s): in-block split-K or narrower stage-2 N (bn64 at R24-R96: KB section 3 E4 +0.84-0.96%);
   any N tile < 64 must keep gate/up interleave pairs together (it19 SNR 6.1 dB).
Report achieved TB/s on touched-expert bytes per case with every candidate; judge by whole-call wall, not per-kernel sums (AN E1).

## 4. INTEGRATION CONTRACT (how the lead's overlay loads your HEAD; break it and the e2e A/B cannot run)
- Entry = checkout-root `moe_decode.py`. It must keep: module-level `_install_checkout_modules(names)` that raises if any name is already
  in sys.modules, defines its MetaPathFinder class INSIDE the entry module (the overlay removes finders with `type(f).__module__ ==
  "_kfov_moe"`, OV/_ov_moe.py load_entry), inserts it at sys.meta_path[0], imports each name and checks it resolved under the checkout;
  then `from aiter.fused_moe import fused_moe` at module level, and
  `entry(hidden, w1, w2, topk_weight, topk_ids, expert_mask, w1_scale, w2_scale) -> bf16 [R, 5120]`.
- The overlay (OVQ/sitecustomize.py:283-285: `_check_commit(op)`; `_ENTRY["moe"] = sh.load_entry(_entry_path("moe"))`) loads the image's
  modules first, hides them, execs the entry, then restores the image and keeps the checkout copies beside it. It requires:
  (a) `entry_module.fused_moe is checkout aiter.fused_moe.fused_moe`; (b) checkout aiter/fused_moe.py keeps `fused_moe_` decorated with
  aiter's torch_compile_guard so the closure var `func` is named `fused_moe_` with the checkout's globals (_raw_body; else load fails);
  (c) kernel modules are imported LAZILY by name at call/compile time (the overlay swaps the four sys.modules entries only during a covered
  call, class _Swap); compile caches live per module object.
- Production call (OV/_ov_moe.py docstring, classify): keywords only, `expert_mask` int32 [384], Silu, per_1x32, w1/w2 scales,
  moe_sorting_dispatch_policy=2, swiglu_limit=10.0, gate_mode interleave, quant_dtype_a fp8, and `output=` (None or bf16 [R,5120]; never
  exercised by the workset: keep it working). w1 fp4x2 [96,4608,2560], w2 fp4x2 [96,5120,1152], is_shuffled (aiter shuffle_weight_a16w4 /
  shuffle_scale_a16w4): no weight re-layout, no preprocessing outside the call. Capture-safe: no host sync on device data; graph replay = eager.
- Editable modules (EDITABLE["moe"], OVQ/sitecustomize.py:76-77; engine/EDITABLE_SOURCES.json): aiter.ops.flydsl.kernels.
  {mixed_moe_gemm_2stage_common, mixed_moe_gemm_2stage, mxfp4_gemm2}, aiter.fused_moe. Prefer staying inside these four. A NEW module
  must be (1) listed in EDITABLE_SOURCES.json, (2) in the entry's `_install_checkout_modules` list, (3) reported to the lead (it is hardcoded
  in _ov_moe.EDITABLE and sitecustomize EDITABLE; the isolation check raises on any unlisted module file under the checkout), and (4)
  disjoint from other ops' modules: mhc sglang.kernels.ops.layernorm.{rmsnorm_fake_quant_amd_gfx95, mhc_boundary_hip}; indexer
  aiter.ops.flydsl.kernels.mqa_logits.*, sglang.kernels.ops.attention.dsv4.{fp4_indexer_hip, candidate_blocks_hip}; smla
  aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla, aiter.ops.triton.attention.pa_decode_sparse,
  sglang.kernels.ops.attention.sparse_decode_reduce_hip; gemm aiter.ops.triton.(_triton_kernels.)gemm.basic.gemm_afp8wfp8.
- No build steps outside the checkout: FlyDSL JIT only; no .so into site-packages, no files in HOME, no env writes in the entry.
- FlyDSL JIT cache: the disk cache keys on kernel name + manager key, not on helper-module edits (OVQ/sitecustomize.py:400-403). Every changed
  kernel needs a distinct name/cache tag (round-2 pattern: bnt_tag/module_name/cache_tag suffixes `_bru2`, `_b3`, `_pair`, `_s2bpol1`; a
  version arg for compile_dsv41_sort_zero). The overlay sets FLYDSL_RUNTIME_CACHE_DIR=$KFOV_FLYDSL_CACHE_DIR (default /cache/flydsl_kfov5);
  Forge used an isolated runtime cache (logs/forge.log:7-8). Clear the cache before trusting a result.

## 5. Do not regress (fallbacks stay on the ORIGINAL path)
- Covered rows = R in {24B : B in 1..8,10,...,32,40} (_ov_moe MEASURED_B); everything else runs the image (hit moe_orig_<reason>).
- Draft MoE R = 20B (32 local of 128 experts, top-3) and prefill R = 4 x 16384 are NOT covered (OV/HITS_EXPECTED.md:25-26: moe_R{24B}
  240 hits = 6 x 40 layers; moe_orig_rows 89/329/409 = prefill + 9 draft). Keep `_is_dsv41_ep_a8w4` dispatch valid for any covered R; do not
  change behaviour for shapes outside the W1/W2 shapes above.
- Every case >= 1.0x vs original, SNR >= 30 dB, no NaN, graph replay matches eager; stage 2 stays atomic unless replaced deterministically.
