# AKLR submission plan for the DSv4.1 decode Forge ops (synthesis, 2026-12-04, read-only)

Inputs (same directory): `aklr_process.md` (AP), `change_map.md` (CM), `sglang_need.md` (SN). Other cites:
`K` = `yihou/dsv41_decode_kf_20261202`; `FR` = `K/forge/RESULT.md`. Every effort figure below is an estimate
(UNVERIFIED); every other claim carries a cite. No git writes, PRs, pushes, deletes or node use were made.

## 0. Bottom line

- No op can be submitted to AKLR today such that it serves on our target (SGLang 1.0.0.dev20261201 nightly, aiter
  581579ab, D = TP4 DPA4 EP4). Common blockers: CI knows only SGLang 0.5.23 and every DSv4 route is pinned to it
  (AP sec.4, B1); a baseline must bind in the 0.5.23 CI image (AP B2, Muse Spark revert #464); aiter-provider ops need
  `aiter.plugin`, absent in 581579ab (AP B6); exact-Point dispatch (AP B9); our gh account `dorado269` is read-only on
  AMD-AGI/AKLR (AP B11).
- All 5 ops clear AKLR's per-kernel bar (>= 1.05x vs baseline, AP sec.0.1) in our own Forge re-measure (FR "Round 2
  final": mHC 1.784/1.756x, smla 1.448/1.534x, indexer 1.224/1.316x, MoE 1.156/1.140x, GEMM 1.145/1.166x, bins S/M).
  That re-measure used the Forge harness against the production incumbent, not `aklr validate` against an AKLR
  `baseline.py`; whether the AKLR numbers match is UNVERIFIED.
- No sglang change is needed to hook any of the 6 call sites (SN "Answer"); every op needs a new or extended AKLR
  route (SN sec.2). sglang PRs are optional (to ship kernel edits that live in sglang source), not required.
- The e2e bar for a route is >= 2% with `AKLR_DISABLE` off vs on (AP sec.0.1). Our only AKLR e2e on 1.0 (3 admitted
  routes) was -0.3% TPOT p50, single run (AP sec.6.2, `K/aklr_e2e/RESULT.md:9,20`). The overlay5q e2e (all 6 ops, not
  via AKLR) was +2.5% tok/s/GPU and +14.4% interactivity p50 vs native, single run (FR "v3-182").

## 1. Per op: can it be submitted, how, what blocks it

| op | code owner of the kernel edits (CM sec.1) | AKLR hook target on 1.0 (SN sec.2) | AKLR route today | submission kind needed (AP sec.0) | op-specific blockers |
|---|---|---|---|---|---|
| mHC boundary (9c51a1a) | sglang `mhc_boundary_hip.py` (+1783/-126; upstream unchanged since base, CM row 5) | `hc_boundary_fused_deferred` + `rmsnorm_with_sinkhorn` | AKLR hooks only `_hc_boundary_partials` (0.5.23-pinned, `models/deepseek_v4_hc_boundary/api.py:51`, AP sec.4) | code PR: new op(s) + 2 routes + kernels + e2e | ~340 lines of the K2 kernel live in the Forge entry `mhc_decode.py:89-461` and round-2 `hc_boundary_fused_deferred` does not call the new path (`:2518-2528`) (CM sec.2/3); 2 routes share a coefficient object, fit with AKLR's op contract UNVERIFIED (SN row mhc); kernel ABI forbids cross-call state (audit SA0, AP sec.1.1) - the `_Coef` hand-off may violate it, UNVERIFIED |
| sparse MLA decode (7c59eef) | aiter `pa_decode_sparse.py` (+216/-7, upstream unchanged) + gluon `sparse_mla.py` (+1065/-354, 96 drift lines) (CM rows 15-16) | `hip_flash_mla.aiter_sparse_decode_fwd` | `dsv4_decode_route` exists, pinned 0.5.23, contract 64 heads / no extra cache / 17<=n<=64 - does not cover our calls (SN row smla); also needs V4 fp8 pool (AP B4) | extend the existing route (one route per target, `test_hook.py:31-33`) = "handles more cases" -> e2e >= 2% (AP B3) | `pa_decode_sparse` gained 6 `gfx950_*` kwargs and the speedup needs the per-row plan (`_SPLIT_PLAN`) from the Forge entry (CM sec.2); plan covers rows <= 120 only (FR round-2 tool3 note); KV layout of D (V4 vs V41) UNVERIFIED (SN sec.4) |
| DSA indexer (607d64c) | sglang `fp4_indexer_hip.py` (+197/-8; upstream +107, #52769), `candidate_blocks_hip.py` (+320/-32, unchanged); aiter FlyDSL `pa_mqa_logits_fp4_rowgroup.py` (+473/-62; part already in aiter #9104) (CM rows 1-3, sec.1a) | `low_ratio_index_topk_hip_decode` / `_extend` | not hooked (SN row indexer) | code PR: new op + route + e2e | changes the call sequence at `low_ratio_backend_hip.py:426-480` (CM sec.3); the route must read private sglang state (`_indexer_inputs`, `backend.candidate_masks`) (SN row indexer); aiter-side kernel needs `aiter.plugin` if routed as a provider op (AP B6) |
| routed MoE (97b6aa9) | aiter `fused_moe.py` (+398/-19) + 3 FlyDSL modules (CM rows 7-10) | `aiter.fused_moe.fused_moe` or extend `AiterRunnerCore.run` route | `dsv4_moe_experts_route` declines every EP call (AP B5) | code PR (route extended to EP) + e2e; or aiter-provider kernel (needs `aiter.plugin`) | aiter main rewrote `fused_moe.py` (4955 drift lines, moev2) -> real rebase (CM row 7); DSv4.1-EP route has no row bound (CM sec.3); op-name collision seen in the overlay may recur, UNVERIFIED (SN row moe) |
| dense MXFP8 GEMM (950c607) | aiter Triton `gemm_afp8wfp8.py` host +95 / kernel +415/-7 (CM rows 12-13) | `mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear` | not hooked (`wo_a` route is a different function and fell back every call, SN row gemm) | code PR: new op + route + e2e; or aiter-provider op (needs `aiter.plugin`) | per-(N,K,M) dispatch table is in the Forge entry `gemm_decode.py:193-206` (CM sec.2); whether production D takes aiter's group32 branch is second-hand (CM sec.3) |
| aiter-main topk (`topk_gating_kernel_opt_vwave`) | already in aiter main (FR: 317 -> 203 us/step at B32 under aiter main 826369e9a); the kernel predates aiter #8258/#7338, which edit it (`gh pr diff 8258/7338 --repo ROCm/aiter`, grep `opt_vwave`); which PR made gfx950 select it is UNVERIFIED | package attr `aiter.topk_gating` (`topk.py:1670`) | not hooked; `deepseek_v4_router` judged not portable on 1.0 (SN row topk) | either an aiter bump in the image (no AKLR PR) or a new AKLR op+route whose kernel is the aiter-main kernel + e2e | rebinding also hits `aiter.ops.topk.topk_gating` (SN row topk); 0.5.23 CI baseline must bind (AP B2) |

Kernel-only PRs (lowest bar, no e2e; AP sec.2.A, sec.6.1) are possible only into an existing contract/scenario; of
ours, only MoE (existing `fused_moe` contract with `has_expert_mask`, AP B5) and possibly the indexer logits
(`fp8_paged_mqa_logits` provider contract; our kernel is fp4 rowgroup - contract fit UNVERIFIED) are candidates. Such
a PR would serve on 0.5.23 images only; on our nightly it still needs route admission (AP B1/B3) and `aiter.plugin`
(AP B6).

## 2. Upstream PRs needed (one per fix)

None of these is required for an AKLR route (AKLR carries the kernels itself, SN "Answer"); they are needed only if
the kernels are to ship in the libraries. Base for each = upstream main, not our pinned base (CM drift column).

### 2a. aiter PRs (ROCm/aiter)
| # | PR | files (CM row) | evidence of gain | rebase risk (CM) |
|---|---|---|---|---|
| A1 | sparse MLA gfx950 decode plan: 6 `gfx950_*` kwargs on `pa_decode_sparse` + gluon fold/row-cross kernels | rows 15-16 | 1.448x / 1.534x (FR round 2) | low for host file (unchanged), medium for gluon (96 drift lines, #8175 etc.) |
| A2 | Triton MXFP8 ring / ragged-ring GEMM (`gemm_afp8wfp8_ring`, `_ragged_ring`, `CNT_STRIDE`) | rows 12-13 | 1.145x / 1.166x | low-medium (34/37 drift lines, #7770) |
| A3 | FlyDSL MoE DSv4.1 EP4 a8w4 decode route + `mxfp4_moe_gemm2_bpol` + sort-zero | rows 7-10 | 1.156x / 1.140x | high (`fused_moe.py` moev2 rewrite, 36 commits) |
| A4 | FlyDSL fp4 rowgroup MQA logits: block-max / candidate-identity outputs, `uniform_rows` | row 1 | indexer total 1.224x / 1.316x (whole chain, not this file alone) | low (24 drift lines); `_relu` part already merged in #9104 - drop it from the PR |
| A5 | (topk) none: already on aiter main | - | 317 -> 203 us (FR) | - |
| A6 | (dependency) `aiter.plugin` presence in the image's aiter: not a PR by us; needs the image to move past 581579ab (AP B6) | - | - | - |

A3 and A4 change FlyDSL code compiled against aiter base's `flydsl==0.4.2`; aiter main pins `0.5.5`; compiling on 0.5.5
is UNVERIFIED (CM sec.0).

### 2b. sglang PRs (sgl-project/sglang)
| # | PR | files | evidence | needed for |
|---|---|---|---|---|
| S1 | mHC K2 fused boundary: move the K2 kernel from `mhc_decode.py:89-461` into `mhc_boundary_hip.py` and switch `hc_boundary_fused_deferred` / `rmsnorm_with_sinkhorn` to it | CM rows 5-6 | 1.784x / 1.756x (FR) | optional (AKLR could carry it, SN row mhc) |
| S2 | DSv4 indexer decode fusion: new kwargs on `aiter_fp4_paged_mqa_logits` / `select_candidate_blocks_hip`, top-k within candidates, caller change at `low_ratio_backend_hip.py:426-480` | CM rows 2-4 | 1.224x / 1.316x | optional for AKLR; required if the fusion is to run without an AKLR route touching private state (CM sec.3); depends on A4 |
| S3 | sparse MLA: pass the gfx950 plan at `hip_flash_mla.py:129` | CM row 17 | with A1 | only if A1 does not pick a default plan internally (option UNVERIFIED, CM sec.3) |
| S4 | GEMM: dispatch table in `mxfp8_aiter_gfx95.py` | CM row 14 | with A2 | only if the table is not put inside aiter (option UNVERIFIED) |

### 2c. AKLR PRs (AMD-AGI/AKLR, from a fork; AP B11)
| # | PR | kind | bar |
|---|---|---|---|
| K0 | version policy: admit `1.0.0.dev20261201` (or a range) on the DSv4 routes whose 1.0 call sites are unchanged | code (route versions) | e2e >= 2% (AP sec.6.2); maintainer acceptance of a nightly-only build UNVERIFIED (AP B1) |
| K1-K5 | one new/extended op+route per Forge op (mHC, smla, indexer, MoE, GEMM), 1.0-only versions, baseline vendored or plain torch (AP B2, kda_backend_hip / forward_mla_rocm precedent), Points from an `AKLR_EXPORT=1` run of our D (AP sec.1.2) | code + kernel | per kernel >= 1.05x with `--base origin/main`; route e2e >= 2% |
| K6 | topk route on `aiter.topk_gating` (only if no image aiter bump) | code + kernel | same |

## 3. Ordered plan (efforts = UNVERIFIED estimates, engineer-days excluding node wait)

0. Decisions from the user (sec.4) - blocks everything below.
1. Settle facts that change the plan, no PR yet (~1 d, 1 node-hour):
   a. which KV layout D runs (one pool log line, SN sec.4);
   b. FlyDSL / Triton versions in our image (AP B10);
   c. whether `forge_task publish` writes to `aklr/plugins/sglang` (code read, AP sec.2.A.2);
   d. ask AKLR code owners (issue) whether a `1.0.0.dev*`-only route on our image is acceptable (AP B1).
2. `AKLR_EXPORT=1` run of our D at c320 bins 0-40 to get the exact Point lists (AP sec.1.2, B9) (~0.5 d + 1 run).
3. mHC first (largest per-op gain, sglang file unchanged upstream, no aiter dependency): S1 refactor (~2 d), then K1
   op + 2 routes with vendored baseline (~3 d), `aklr validate --base origin/main` on MI355X (~0.5 d), e2e A/B
   `AKLR_DISABLE` off/on with replicate (~1 d + node). Risk: the 2% e2e bar for one op alone (overlay5q all-6 was +2.5%
   tok/s, FR).
4. smla: A1 aiter PR (~2 d incl. rebase on gluon drift) and K2 extension of `dsv4_decode_route` (~3 d). Coverage only
   rows <= 120 (FR) - check against the bin 0-40 Points from step 2.
5. Indexer: A4 (~1.5 d) -> S2 (~3 d, rebase on #52769) -> K3 route (~3 d; private-state coupling, SN row indexer).
6. GEMM: A2 (~1.5 d) and K5 route with the table (~2 d).
7. MoE: A3 rebase onto moev2 (~4-6 d, highest risk) and K4 EP route (~3 d).
8. topk: ask for an image aiter bump (no work by us) or K6 (~2 d).
9. One combined e2e A/B on our PD stack for the PR bodies (#469 format, AP sec.3) (~1 d + node).
Steps 4-8 can run in parallel after step 3 proves the route pattern. Total sequential ~25-30 d (UNVERIFIED).

## 4. Open questions for the user

1. Target of "submit to AKLR": served on our SGLang 1.0 nightly image (needs K0 + nightly-only routes, maintainer
   acceptance unknown, AP B1), or kernels landed on AKLR main for the 0.5.23 CI image (does not serve on our D)?
2. Who provides PR write/label access: fork PRs from `dorado269` need a maintainer to add `ci:gpu` (AP B11). Which
   AKLR contact (CODEOWNERS list, AP sec.3) should we approach first?
3. Do you want the aiter (A1-A4) and sglang (S1-S4) PRs at all, or AKLR-only (sglang PRs are optional, SN "Answer")?
4. The 2% e2e bar is per PR's ops. Submit one PR per op (each must clear 2% alone) or one bundled DSv4.1-decode PR
   (#469-style, AP sec.3)? Per-op e2e gains are not measured; only the all-6 overlay (+2.5% tok/s, FR) is.
5. MoE: accept the rebase onto aiter's moev2 `fused_moe.py` (highest effort, lowest gain 1.14-1.16x), or drop it?
6. Should step 1d (ask maintainers about 1.0 nightly routes) go out before any code work?
