# Part 21: why AKLR does not serve our smla, and an accuracy fault in round-3 smla (2026-12-08, CPU only)

**Time:** 2026-12-08 ~15:10-15:22Z (forge2, CPU only; no GPU run). **Status:** finding OPEN; fixes not applied.

## Purpose
Part 20 showed that forcing AKLR to serve our smla (dsv4_sparse_decode@1.0, PR #512 head 061ebd0e3) closes 1.66 of the 2.23 ms
bin 21-40 D-step gap (AKLR-on 30.11 vs full Forge overlay 27.88 ms, same node v3-027). This part asks why AKLR's validate demotes
those Points. Full analysis: `smla_aklr_gap.md` (verbatim copy of research/q20261208/smla_aklr_gap.md).

## Result (first-hand evidence as stated in smla_aklr_gap.md)
1. **Rows 180/192/240 fail accuracy because the kernel is wrong, not the tolerance.** They are exactly `_MX_QK_ROWS`, the
   round-3 scaled-e4m3 Q.K path (commit f0b8c6136, "Not run on a GPU"). Validate (rid 6, 2026-12-05, GPU) measured output SQNR
   4.6-5.1 dB vs the 25 dB contract floor. A CPU emulation of the intended arithmetic on AKLR's input distributions gives ~36 dB
   (`scripts/mx_qk_emulate.py` -> `results/emu_out.txt`). Several fault models land at 3-10 dB (`scripts/mx_qk_faults.py` ->
   `results/faults_out.txt`); the actual fault is NOT localized.
2. **The overlay carries the same code.** `results/overlay_vs_aklr_sparse_mla.diff`: overlay smla 5385992 equals the AKLR port
   apart from imports, and also routes rows 180/192/240 to MX_QK.
3. **Where part 20's gain came from.** Verify rows = 6 x running; rows 6-60 occur only at running <= 10 (bin 1-20), which forcing
   left unchanged (20.97 vs 20.97 ms). In bin 21-40 the only newly served rows are 180/192/240. So the 1.66 ms comes from the
   failing MX_QK rows, not from rows 6-60.
4. **Uncovered page size 256.** About half of the D smla call Points in aln6 have extra_page_size 256; no schema exists for it,
   so all are no_workload. Candidate for the 0.57 ms residual; not measured.

## Impact on earlier results (read with this caveat)
Results that serve smla rows 180/192/240 with round-3 heads include a kernel that fails accuracy on validate inputs, and their
e2e output correctness is unverified because D runs SGLANG_SIMULATE_ACC_LEN=3.51 (accept simulated):
- 0.5.23-image full Forge overlay arms alk11/alk12 (packup_20261205 part 12) and alk14 (part 20); forced arm afs13/afo13 (part 20).
- Round-3 tool3 A/B and LOO at B32/B40 (rows 192/240; packup_20261206 part 16). B8 (48 rows) is not affected.
- Not checked file by file: the nightly-image e2e with round-2 heads (packup_20261204 part 6) predates f0b8c6136 and should not
  include MX_QK.

## Fix options and GPU checks (from smla_aklr_gap.md)
F1 empty `_MX_QK_ROWS` (rows 180-240 take the path that passes validate; same in the overlay) and re-measure; F2 localize and fix
MX_QK; a page-size-256 schema. GPU checks M1 (row 180 validate with MX off), M2 (K exponent 127 to isolate the scale path), M3 (Q
chunk ablation), M4 (real-accept / real-KV correctness of the overlay at 180-240), M5 (per-op timing at rows 6-60 on a real-trace
workset), M7 (call counts per page size). None run yet; awaiting the user's go.

## Reproduce (CPU)
`python3 scripts/mx_qk_emulate.py` and `python3 scripts/mx_qk_faults.py` (stdlib/numpy-style CPU emulation; see each script header
for inputs). Validate evidence: packup_20261205 parts/13_aklr_closing validate/all.pr.20261205-045223 (rid 6).
Ledger: finding `smla-r3-mxqk-accuracy-20261208` (status open, first_hand).

## Addendum 2026-12-09: root cause found (see part 22)
The MX_QK fault is localized and fixed per-op on GPU: MX_QK writes its raw K bytes and per-32 scales to LDS only under
`fmt.EXACT`, which required `USE_BUFFER_LOAD`; KV pools > 2 GiB take the 64-bit gather, so MX_QK read unwritten LDS (round 3
used small pools). Fix c02_exact64 (2 lines in sparse_mla.py): 5 dB -> 36 dB on full pools, MX on stays faster than F1 by 4-5%.
AKLR's formal validate of PR / F1 / fix has not run yet. Details: `../22_smla_mxqk_fix/README.md`.
