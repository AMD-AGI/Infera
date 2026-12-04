# VERIFY_REPORT - packup 20261204b (cold-read against experiment-result-packup checklist)

Verified 2026-12-04 ~15:59-16:06Z by a fresh subagent that did not build the kit. Scope: work after 2026-12-04 ~08:00Z;
earlier work is linked to `../dsv41_decode_kf_20261202.packup_20261204/` (exists; checked).

## Verdict (first pass): PASS with 8 fixable defects (all fixed below; see Re-verify)

| # | checklist item | result | finding / exact fix |
|---|---|---|---|
| 1 | Time (absolute UTC, range, per-run stamps) | PASS | README covers 08:00Z-15:56Z; run ids/stamps kept |
| 2 | Purpose + spec copied, bars restated, result vs bars | PASS | `spec/mission.md`, `spec/team-polls.md` sha256 equal to originals at 16:05Z; bars table in README |
| 3 | Env hardware | PASS (gap declared) | driver/firmware/RDMA not captured for v3-194/136/221; stated in environment.md |
| 4 | Env software (image digest, SHAs) | PASS | 0.5.23 digest, stack, AKLR/PR heads, hyperloom/aklr SHAs |
| 5a | Scripts referenced exist | FAIL -> fixed | part 9 REPRODUCE `run_ab.sh` lives at `scripts/kit/pd/run_ab.sh` (path fixed); part 10 REPRODUCE `forge_cmd.txt` only under `results/nfs_forge_status_r3/live/<op>/state/logs/` (path fixed); part 10 REPRODUCE C needs NFS `round3/ab_table.py`, `round2/kit_t3.tgz`, `round3/aiter_main_826369e9a_topk.tar` - none in the kit -> copied into `parts/10_forge_r3/scripts/t3ab_inputs/` (sha256 equal to NFS) + README there; part 8 REPRODUCE `kit/...` had no anchor -> now points to `../9_aklr_node_validation/scripts/kit/` |
| 5b | Statements match the code | FAIL -> fixed | part 8 REPRODUCE said validate "writes the measured schemas back (`measured_writeback.diff`)"; every copied `measured_writeback.{stat,diff}` is 0 bytes and `pd/chain_env.sh` says validate does not edit the checkout (schemas are in `validation-report/schemas`, mounted via `AKLR_MEASURED_DIR`). Text corrected |
| 6 | Patches with what/why/how | PASS | parts 8/9/10 `patches/` + README/REVIEW; part 11 `patches/` empty by design |
| 7 | External deps by abs path | PASS | model, NFS run dirs, `/var/tmp/yihou/*` originals marked as external/originals |
| 8 | Secrets: names only | PASS | regex scan (sk-ant, ghp_, github_pat_, gho_, AKIA, private key, xox, hf_, bearer/authorization/x-api-key, KEY/TOKEN/SECRET/PASSWORD=value): 0 hits |
| 9 | notes.md what/why/how/context | PASS | top-level + every part |
| 10 | Results machine-readable, tied to bars | PASS | validate reports, REMEASURE.log, per-op tables |
| 11a | No file > 4 MB, no log > 1 MB | PASS | largest: 2,785,280 B tar (after fix), 1,641,145 B diff; no log > 1 MB |
| 11b | Running work clearly marked + STATUS.md | PASS | README status IN PROGRESS, running table, STATUS.md in all 5 parts |
| 12 | Cross-part consistency | FAIL -> fixed | (a) lease ends disagreed (v3-194 20:54Z vs 21:15:33Z "not reconciled"; v3-221 23:16:25Z vs 23:10Z). Pool ledger `/home/yihou/machine-pool/ledger.json` (read 16:00Z): 383145 start 09:15:57Z, 11.99 h, expected_end 21:10:57Z; 383883 start 15:16:35Z, 8.0 h, expected_end 23:12:51Z; 20:54Z = request lease. Updated README, environment.md, parts 9/10/11. (b) part 7 STATUS pointed to "parts 5/6 of this packup" for round 3/AKLR -> parts 10 and 8/9 |
| 13 | Dangling scratch pointers | PASS | every `/tmp/yihou_*`, `/var/tmp/yihou/*` mention is either an "original at" pointer with an in-kit copy, or a listed leftover; no REPRODUCE step depends on scratch-only content except the live AKLR mirror/clones, which are rebuildable from `parts/8_*/patches` |
| 14 | Single-copy assets listed | PASS | ASSETS.md top + parts; topk tar moved from SINGLE to 2 copies by this pass |

## Re-verify (after fixes, 16:05Z)
- All fixes applied inside this kit only (atomic temp+rename writes; no deletes; no `*.tmp` left).
- Referenced scripts: `scripts/kit/{merge_all,stage_src,launch,node_prep,combined,validate_op,validate_all,val_in_ctr,status,env}.sh`,
  `scripts/kit/pd/{run_ab,go_cru_aklr,chain_env}.sh`, `kit_r3/{CHECKLIST.md,launch_all.sh,status.sh,tests/*,round3/r3_*.sh,node/kit.env}`,
  `kit_r3/round3/r3_t3ab.sh`, `kit_r3/wrapup/ctr_pack.sh`, `t3ab_inputs/*`, `7_kb_handoffs/scripts/kb_backup.yihou.sh`: all exist.
- Size: no file > 4 MB; 2 files > 1 MB (tar, diff), neither a log. Kit 2,248 files, 32 MB.
- Secret scan re-run on changed files: 0 hits.
- Live status re-checked 16:01Z (NFS, read-only): no `all.r3.off-on.md` yet; Forge r3 no new re-measure after 15:41Z, MoE/indexer
  still WAIT_DATA, no `t3ab_*`/`final_*`. Added as a "Re-check 16:01Z" line in README.
- Result: PASS.

## Remaining gaps (not fixable by copying; recorded, not resolved)
- Host driver / firmware / RDMA for v3-194, v3-136, v3-221 not captured.
- Task-package paths used for the 12-04 KB seals not recorded (part 7 REPRODUCE).
- Exact 09:2xZ Forge r3 launch command line not recorded (part 10).
- flydsl version in the AKLR container (0.4.0 pip list vs 0.5.0 report header) not reconciled.
- Pending results: AKLR c320 A/B off/on + per-op serving proof (v3-221), Forge r3 final pack + tool3 A/B (v3-194).
- SINGLE-copy: this kit itself (untracked), v3-221 node-local results until synced, Forge r3 engine repos on v3-194,
  indexer capture chains (NFS 53 GB), KB superseded seals (local store), v3-136 measured schemas (NFS), assets backup
  on `/var/tmp/yihou` (local disk).
