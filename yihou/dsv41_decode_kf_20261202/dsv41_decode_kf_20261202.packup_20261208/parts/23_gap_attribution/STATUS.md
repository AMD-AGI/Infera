# Part 23: AKLR-on vs Forge gap attribution (IN PROGRESS, snapshot 2026-12-09)

## Purpose
User request 2026-12-09: attribute at least 90% of the D-step gap between AKLR-on and the full Forge overlay to named
components. Known numbers (part 20, `../20_aklr_force_dispatch/RESULT.md`; crusoe v3-027, c320, single runs): bin 21-40 median
D step on 30.11 / forces 28.45 / overlay 27.88 ms; gap 2.23 ms, forced smla closes 1.66 ms (74%), 0.57 ms not attributed.
Part 21/22 caveat: the forced smla rows 180/192/240 ran the MX_QK kernel that is wrong on > 2 GiB pools.

## Status
- The kit is under adversarial review. No GPU run yet. Everything here is CPU-side design, tools and dry runs.
- `aklr_gap_20261209/` is a verbatim copy (rsync, `diff -r` identical at copy time) of
  `yihou/dsv41_decode_kf_20261202/aklr_gap_20261209/` (DESIGN.md, kit_force_v3/, tools/) as of 2026-12-09. The source dir is
  still changing; this copy will go stale.

## Plan (not yet run)
- Crusoe, one node, rid 15. Pre-step: the validate3 run of part 22 (`../22_smla_mxqk_fix/scripts/validate3_prestep/`:
  `aklr validate --validators audit,bench` of the two dsv4_sparse_decode schemas in the PR 061ebd0e3 / F1 / mxfix trees).
- Arms: on -> forces -> overlay (overlay6_0523_idx4, i.e. with the c02_exact64 fix; manifest sha256
  5fbeaa24bccb48f9fb42e0359d88cd23de33cbb5718043478d22bc68ea349a70). Each arm = the part-20 arm + one D per-kernel profile
  window (calibprof json-tool, window mode) taken while the D ranks run 21-40 requests (DESIGN.md: open at 22-34, relax to
  21-40). Optional forces_p256 arm only if the overlay profile shows a different kernel for page-size-256 calls.
- Analysis: `tools/gap_attrib.py` (kernel -> op family -> component, per-component us/iteration, on/forces/overlay diffs with
  residual lines); unit tests `tools/test_gap_attrib.py`; CPU dry run `tools/dry_gap.sh`.

## Files
- `aklr_gap_20261209/DESIGN.md`: method, arms, analyzer, evidence marks ([F]/[S]/[I]).
- `aklr_gap_20261209/kit_force_v3/`: node kit (copy of part 20's kit_force_v2 plus gap changes: `gap_pass.sh`, `wait_gap.sh`,
  `validate_*.sh`, `val_in_ctr.sh`, `calib/`, `pd/`, `overlays_0523/`).
- `aklr_gap_20261209/tools/`: analyzer, tests, dry run.

## Gaps
- `kit_force_v3/RUNPLAN.md` points to `../RUNPLAN.md` (aklr_gap_20261209/RUNPLAN.md), which does not exist in the source dir
  at copy time; the run plan lives in DESIGN.md section(s) and this STATUS.
- No results; to be added as a later part or an update of this one after the crusoe run.
