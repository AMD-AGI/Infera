# Part 7 - KB handoffs (2026-12-04, after the 12-04 08:00Z packup)

Incremental part. Everything before 2026-12-04 ~08:00Z (the experiments these handoffs describe) is in the previous kit
`../../../dsv41_decode_kf_20261202.packup_20261204/` (slim subset committed in infera 626535bab, branch dev/yihou/dsv41).
This part covers only packaging that work as 5 agent_sys handoffs, their review, the disk-full truncation incident and
restore, desensitization, sealing, backup to the knowledge repo and the release PRs.

Status: DONE on our side (5 handoffs sealed, staged, release PRs open). Pending: review/merge of the 5 PRs by KB
maintainers (state OPEN, 0 reviews, 0 comments, no CI checks at 2026-12-04 ~15:50Z). See STATUS.md.

## Result (first-hand: store manifests, `gh pr view`, staging META.astk.json, local diffs)

| handoff (KB name) | kind | final seal | digest (sha256, tree.v1) | files | release PR |
|---|---|---|---|---|---|
| dsv41-decode-kf-campaign | kernel_campaign_result | v2 09:55:13Z | 052dc80b...c331b | 218 | [#16](https://github.com/dorado269/infera_knowledge/pull/16) |
| dsv41-decode-bench-tool-nightly | decode_bench_tool | v1 09:51:31Z | ed6a611d...87929 | 202 | [#17](https://github.com/dorado269/infera_knowledge/pull/17) |
| dsv41-calibprof-c320-decode | calibprof_server_profile | v1 09:52:21Z | b1dc6ef0...fe8f5d0 | 67 | [#18](https://github.com/dorado269/infera_knowledge/pull/18) |
| dsv41-gemm-retune-nightly | gemm_tuned_configs | v1 09:41:59Z | 47f5d014...c692d | 142 | [#19](https://github.com/dorado269/infera_knowledge/pull/19) |
| dsv41-decode-worksets-kfcap | operator_workset | v2 09:57:42Z | 9401c45e...ce7fc | 114 | [#20](https://github.com/dorado269/infera_knowledge/pull/20) |

Full digests: `results/store_seals/*/v*/manifest.yaml`. Every seal (v0, v1, v2) has `result: true` from its kind's
validator(s) (`results/store_seals/*/v*/validation.yaml`; calibprof has two validators, the others one).
- Each staging `META.astk.json` (`results/prs/staging_META.*.json`) names the latest local store version as `source`
  and carries the same digest as that version's manifest (checked 5/5).
- Working `kb_handoffs_20261204/<name>/content` == latest store version content (`diff -rq` empty, 5/5).
- Token grep over the 5 current content dirs (`crsuse2|v3-NNN|smci355|n06-33|/shared_nfs/yihou|/mnt/m2m_nobackup/yihou|
  /home/yihou|jiejing|llying`, binary included): 0 hits.
- Content per handoff headlines (from the staging summaries; numbers verified against the previous kit in REVIEW.md):
  kf-campaign best mHC 1.78x, smla 1.53x, indexer 1.32x, GEMM 1.17x, MoE 1.16x, c320 e2e interactivity +14.4%;
  bench-tool parity vs D log -1.6..-3.8% at B32; calibprof VERIFY 33.5 ms/step, MoE 33.9%, collectives 20.3%;
  gemm-retune rejected (tool3 A/B -0.05..-0.47%, B40 +1.0%); worksets 5 ops from real-traffic capture.

## Timeline (UTC, 2026-12-04; mission.md + REVIEW.md + store timestamps)

- ~08:00 user: pack up -> handoffs/task -> KB PR. Workflow wye30ciuy builds 5 handoffs into `kb_handoffs_20261204/`.
- 09:08-09:10 v0 sealed for all 5.
- Adversarial review (REVIEW.md part 1): defects per handoff (non-portable commands, missing regen scripts,
  internal host/path/teammate names, status mismatch).
- Fix pass: /home/yihou quota filled; in-place `open('w')` rewrites left 0-byte files (INCIDENT, see notes.md).
  gemm v1 sealed 09:41:59 before/independent of the truncation.
- Re-review 1: 3 handoffs truncated (kf-campaign 161, bench-tool 37, calibprof 29 files emptied vs v0).
- Restore from v0 + atomic (temp-file + rename) rewrite rerun (workflow woiai0we4); v1 sealed 09:51-09:52 for the
  other four.
- Re-review 2: 4/5 pass; kf-campaign had 7 `llying` (teammate name) hits -> v2 09:55:13 (5 files renamed/stripped,
  `patches/kf-campaign_v1_to_v2.desensitize.diff`); worksets v2 09:57:42 drops `routing.pt` (pickle embedding a
  node-local path, unreadable by the KB secret scan) for `routing.pt.REFERENCE.md` (sha256 + where the copies are).
- 09:56-09:58 `astk remote backup` (-> `yihou/draft`) and promote (-> `yihou/staging/handoffs/<name>`); 09:59:27-10:00:25
  release PRs #16-#20 (`release/yihou-handoff-<name>` -> main, 1 commit each, additions only).

## Layout
- `results/REVIEW.md` - adversarial review + re-review 1 (incident table) + re-review 2 (copy of kb_handoffs_20261204/REVIEW.md).
- `results/store_seals/handoff.<kind>.<id>/v*/{manifest,validation}.yaml`, `kind.txt` - every seal record.
- `results/handoff_readmes/<name>/{README.md,summary.json}` - final README + summary of each handoff (copied from the
  working content dir, == latest seal). Worksets also `routing.pt.REFERENCE.md`.
- `results/prs/pr16..20.json` (gh pr view, incl. body), `staging_META.<name>.json` (KB staging metadata).
- `patches/` - v1->v2 diffs (kf-campaign desensitize, worksets routing.pt removal).
- `scripts/kb_backup.yihou.sh` - the last backup invocation that survived on disk (worksets only; see REPRODUCE.md).
- REPRODUCE.md, notes.md, ASSETS.md, LARGE_FILES.md, STATUS.md.
