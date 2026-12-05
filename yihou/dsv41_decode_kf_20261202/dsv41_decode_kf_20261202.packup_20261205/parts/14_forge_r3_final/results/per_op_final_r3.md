# Forge round 3 - final per-op table (sealed re-measure)

Sources (all copied in this part):
- final re-measure: `nfs_forge_status_r3/remeasure_final/FINAL.log` (2026-12-04 19:59-20:01Z, one GPU per op, v3-194)
- in-run re-measures: `nfs_forge_status_r3/remeasure/REMEASURE.log` + `<op>_<sha10>.json`
- Forge search state at end: `nfs_forge_status_r3/STATUS.md` (20:01:21Z)
- HEAD commits: `final_r3_20261204/patches/<op>/LOG.txt`; base commit/tree: `final_r3_20261204/README.md`
- round-2 numbers: previous kit `../../../dsv41_decode_kf_20261202.packup_20261204/parts/4_forge_r2/README.md` lines 32-36

"vs production" = cumulative speedup vs the original incumbent kernels of SGLang 1.0 nightly (5d521f0d2a, aiter 581579ab),
on the sealed workset, bins S and M (mean over the bin's cases). "vs r2" = this table's number / the round-2 final number
(arithmetic on the two cited numbers; not a separate measurement).

| op | r3 HEAD (final) | S vs production | M vs production | min case S / M | noise | r2 final S / M (HEAD) | vs r2 S / M | label (re-measure script) | KEEP commits in r3 | 2x |
|---|---|---|---|---|---|---|---|---|---|---|
| mHC boundary | 3391e7d (iter-30) | 2.0432 | 2.0309 | 1.8713 / 1.9769 | 1.049 | 1.784 / 1.756 (9c51a1a) | 1.145 / 1.157 | TARGET>=2x | 21 | REACHED (both bins) |
| sparse MLA | 5385992 (iter-15) | 1.5223 | 1.652 | 1.3268 / 1.5997 | 1.1108 | 1.448 / 1.534 (7c59eef) | 1.051 / 1.077 | E2E-CANDIDATE>=1.5x | 7 | no |
| DSA indexer | 7a52496 (iter-8) | 1.3409 | 1.4068 | 1.1089 / 1.1838 | 1.267 | 1.224 / 1.316 (607d64c) | 1.096 / 1.069 | PACK-ONLY<1.5x | 7 | no |
| dense MXFP8 GEMM | 02f7f9d (iter-29) | 1.1693 | 1.1821 | 1.0034 / 0.9956 | 1.3847 | 1.145 / 1.166 (950c607) | 1.021 / 1.014 | PACK-ONLY<1.5x | 6 | no |
| routed MoE | 43cfc93 (iter-1) | 1.1522 | 1.147 | 1.1208 / 1.1357 | 1.0699 | 1.156 / 1.140 (97b6aa9) | 0.997 / 1.006 | PACK-ONLY<1.5x | 1 | no |

Notes on the numbers (read, not interpreted):
- GEMM bin M has a min case below 1.0 (0.9956) at the final HEAD.
- MoE vs r2 is within the re-measure noise column (forge2 20:04Z called it "noise", mission.md line 230).
- The in-run re-measure of the same HEADs differs slightly from the final one, e.g. mHC 3391e7d in-run S 2.0467 / M 2.0385
  (REMEASURE.log 19:50Z) vs final 2.0432 / 2.0309; GEMM 02f7f9d in-run 1.1724 / 1.1781 vs final 1.1693 / 1.1821.
- r3-start re-measures (= round-2 finals re-applied on the r3 base): mHC 9046a06 1.7822 / 1.7485, smla c6cbc1b 1.4495 / 1.5389,
  GEMM fad269a 1.1399 / 1.1665, MoE e6b6156 1.1597 / 1.1397, indexer b766364 1.2202 / 1.3161 (REMEASURE.log).

## Forge's own search state at the end (STATUS.md 20:01:21Z)
| op | phase at end | rounds / KEEP | Forge best mean_case_speedup vs r3 start (search score) | anchor |
|---|---|---|---|---|
| mHC | FORGE_EXIT rc=0 19:37:53Z | 30 / 21 | 1.1508 | PASS gate 28.402 dB |
| GEMM | FORGE_EXIT rc=0 19:19:35Z | 32 / 6 | 1.0161 | PASS gate 45.0 dB |
| smla | FORGE_EXIT rc=0 19:31:05Z | 15 / 7 | 1.0520 | PASS gate 25.0 dB |
| MoE | stopped by r3_end.sh 19:56:01Z (budget not exhausted; started 16:06:36Z) | 16 / 1 | 1.0391 | PASS gate 30.0 dB |
| indexer | stopped by r3_end.sh 19:57:01Z (budget not exhausted; started 16:08:43Z) | 8 / 7 | 1.0808 | PASS-UNANCHORED gate 20.0 dB |
