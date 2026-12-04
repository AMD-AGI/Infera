# Notes - KB handoffs part

## Incident: disk-full truncation during the fix pass (2026-12-04, ~09:2x-09:4xZ)
- Observation (REVIEW.md re-review 1, `diff -rq` vs each sealed v0): the /home/yihou quota filled while fixers
  rewrote files in place with `open('w')`; the rewrites left 0-byte files.
  | handoff | files | 0-byte | 0-byte with non-empty v0 |
  |---|---|---|---|
  | kf-campaign | 218 | 164 | 161 |
  | bench-tool | 202 | 37 | 37 |
  | calibprof | 65 | 29 | 29 |
  | gemm | 142 | 0 | - (v1 already sealed) |
  | worksets | 114 | 0 | - (not edited) |
- Blast radius: measured per file against the sealed v0 copies (differential, not reasoned). Sealed store versions
  were not affected (v0 was the restore source). Other files on /home/yihou in the same window: not measured here.
- Restore: `cp -a <store v0>/content/. <handoff>/content/`, then fixes re-applied with temp-file + rename (wf
  woiai0we4). Re-review 2: no 0-byte file with a non-empty v0 copy remains; the 3 remaining 0-byte files in
  kf-campaign (`forge_r1_patches/.../LOG.txt`) were empty in v0.
- Disk context (mission.md ~10:00Z): /home/yihou at 100%; assets_backup moved to /var/tmp/yihou (user OK);
  at this packup `df` shows 76% (25 G free).

## Desensitization
- Re-review 1 token grep found host names / job ids / yihou NFS and node paths / a teammate name and fork URL in all
  five v0 handoffs (v0 hit counts: kf-campaign 191, bench-tool 94, calibprof 88; worksets 105 at re-review 1).
- v1: paths became required variables (`OWNER_TAG`, `NODE_SCRATCH`, `NFS_ROOT`, `HOME_REPO`, `FORK_URL`, `REMOTE`, via
  `${VAR:?}`); the reference dir renamed `dsv41_ref_repro` in bench-tool and calibprof.
- v2 kf-campaign: last 7 teammate-name hits stripped (README, spec/mission.md, 2 e2e launch scripts, 1 diff).
- v2 worksets: `routing.pt` (391,589 B, sha256 1c6a1330...4d47d, pickle with one node-local path) removed;
  `routing.pt.REFERENCE.md` records sha256 and copies (v0/v1 store, NFS capture dir).
- Final: 0 token hits across the 5 current content dirs (binary included), checked at this packup.

## Known open points inside the handoffs (declared in their READMEs / summary.json gaps)
- None is cold-reproducible off crusoe: GPU steps need yihou-owned NFS chains / client venv / launch chain.
- kf-campaign: round-2 base trees need sealed worksets that exist only in NFS `forge_results.tgz`; `kit_t3.tgz` not in
  commit 626535bab (sha256-checked when present).
- bench-tool: step-table regenerator reconstructed; 4 of 17 rows off by 0.01 ms (fixer report, not re-verified).
- worksets: status `open`; sealed worksets not shipped (pre-seal copies); GEMM/mHC anchor failures overridden
  without a measured cause.
- gemm: reduction scripts for ab/sweep/vs_before tables and `tri_runs/` lost.

## Observations, not acted on
- `astk remote status`: local KB clone ahead 1 (beda409, a draft kf-task commit) / behind 14. Not part of PRs #16-#20.
- Builder leftovers outside handoffs: `/tmp/yihou_g2_files.txt`, `/tmp/yihou_dq.txt` (left for the user).
