# Part 4: KernelForge round 2 (DSv4.1-Flash decode, MI355X, SGLang 1.0 nightly)

## What
Second round of five parallel KernelForge (Hyperloom/AKLR KB) campaigns on the D-engine decode ops of
DeepSeek-V4.1-Flash, each campaign starting from its round-1 best commit (round-1 = part 3) and steered with a per-op
research brief (incl. deepseek-ai/DeepSelect for the indexer). Plus the end-of-round measurements:
sealed independent re-measures of every new commit, the final re-measure of each campaign HEAD, an offline tool3
decode-step A/B with the three best ops overlaid (overlay4), and the valid redo of the A-vs-C kernel profile
(C = upstream aiter main drop-in).

Ops (one Forge workset each, GPU per campaign): dense MXFP8 GEMM (`dsv41_mxfp8_gemm_decode`), sparse MLA
(`dsv41_sparse_mla_decode`), mHC boundary + norm chain (`dsv41_mhc_boundary_decode`), routed MoE experts
(`dsv41_moe_experts_decode`), DSA indexer logits + top-k (`dsv41_indexer_decode`).

## When / where
- 2026-12-03 ~12:12Z user ordered round 2 (refs as input, tool3 for quick A/B); briefs ready 12:33Z.
- Repo: infera branch dev/yihou/dsv41 HEAD 02a3ff5f880bb4be0e228e682e2f9b6a4557637a (= kit KIT_VERSION; workspace itself untracked).
- Node: crusoe `crsuse2-m2m-v3-233`, Spur job 380625 (request r-1203122342-f542), granted 14:42Z, released ~23:50Z.
- Campaigns: GEMM/smla/mHC started 15:04Z; MoE 15:38Z; indexer 15:48Z, restarted 17:18-17:21Z (git-data fix, notes.md N3).
  8 h budget each; GEMM/smla/mHC FORGE_EXIT rc=0 (22:52-23:09Z); MoE/indexer stopped at 23:13-23:14Z by exit_stop.
- End-of-round on the same node: final re-measures 23:15-23:20Z; A-vs-C profile redo 23:14-23:22Z; tool3 A/B 23:22-23:46Z;
  node clean 23:47:20Z.

## Result vs the bar
Bar (mission): >= 2x per op inside the shape range (bins S = B 1..20, M = B 21..40 per D rank); re-measure verdicts
`>= 2.0x TARGET`, `[1.5, 2.0) E2E-CANDIDATE`, `< 1.5x PACK-ONLY`. Decode step target -30%.

Final sealed re-measure of each campaign HEAD, cumulative vs the production incumbent (results/final_remeasure_r2.csv):

| op | HEAD | bin S | bin M | min case S / M | verdict |
|---|---|---|---|---|---|
| mHC boundary | 9c51a1a | 1.784x | 1.756x | 1.640 / 1.694 | E2E-CANDIDATE both bins |
| sparse MLA | 7c59eef | 1.448x | 1.534x | 1.248 / 1.478 | M E2E-CANDIDATE, S PACK-ONLY |
| indexer | 607d64c | 1.224x | 1.316x | 1.035 / 1.097 | PACK-ONLY |
| MXFP8 GEMM | 950c607 | 1.145x | 1.166x | 1.001 / 0.997 | PACK-ONLY |
| MoE experts | 97b6aa9 | 1.156x | 1.140x | 1.116 / 1.115 | PACK-ONLY |

No op reached 2x. All re-measures report `correctness True`. Best-by-bin commits from the per-commit re-measures
(results/all_remeasures_r2.csv): mHC M-best e1e5921 (1.749 M) / S-best d472ea3 (1.781 S, in that table).

tool3 offline decode-step A/B (L128k, OSL 256, accept 3.51 simulated; A = production, X = overlay4 =
mHC e1e5921 + smla 7c59eef + GEMM 950c607), step p50 (results/t3_r2_ab/ab_table_abr2.md):

| B/rank | A ms | X ms | delta | runs (A/X) |
|---|---|---|---|---|
| 8 | 21.143 | 20.099 | -4.94% | 1/1 |
| 32 | 33.315 | 31.797 | -4.56% | 1/2 (A repeat rc=137) |
| 40 | 37.074 | 35.329 | -4.71% | 1/1 |

Overlay hit dumps show `smla_n48` hits only at B8; at B32/B40 the smla overlay was not hit in the rank sample
(overlay4's smla plan covers <= 120 rows per mission log), so B32/B40 deltas are mHC + GEMM only.

A-vs-C kernel profile redo (valid: C imported aiter main 39x, image 0x), B32 L128k, single pair
(results/a_vs_c_families_r2.md): only clear family change `moe_router_topk` 316.8 -> 203.4 us/step (-113 us);
`moe_experts` +89 us, `collective` +263 us (source unknown); total kernel busy A 32430.8 vs C 32617.2 us/step.

Step -30% target: not reached by round 2 (tool3 -4.6..-4.9% with three ops). Later integration of all 5 ops + topk
(overlay5) is part 5 and the c320 e2e is part 6, not here.

## Navigate
- `patches/` KEY ASSET: per-engine `git format-patch` series + bundles + base-tree table (`patches/PATCHES.md`).
- `REPRODUCE.md` ordered steps; `scripts/` verbatim copies; `results/` numbers; `research/round2_refs/` briefs + refs notes;
  `notes.md` gotchas/incidents; `LARGE_FILES.md`; `ASSETS.md` (where everything lives, single-copy flags).
- Sources: mission.md log lines 2026-12-03 12:12Z..23:50Z; coordination/team-polls.md (copy: `../../spec/team-polls.md`) 14:57Z..22:13Z.
