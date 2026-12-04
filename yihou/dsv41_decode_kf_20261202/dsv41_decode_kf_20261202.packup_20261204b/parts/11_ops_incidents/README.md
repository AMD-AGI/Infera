# Part 11 - Ops and incidents, 2026-12-04 (~08:00Z onwards)

Incremental part of `dsv41_decode_kf_20261202.packup_20261204b`. Everything before ~08:00Z 12-04 is in the previous kit
`../../../dsv41_decode_kf_20261202.packup_20261204/` (committed slim in infera 626535bab, branch dev/yihou/dsv41;
full copy on crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/packup_backup_20261204/`).
State recorded as of 2026-12-04 ~15:50Z. Two nodes are STILL RUNNING -> see `STATUS.md`.

This part is operational (disk, deletes, backups, machine pool, node timeline). It has no performance result.

## 1. /home/yihou quota-full incident (~09:15-10:40Z)

| time (UTC) | observation (first-hand source) |
|---|---|
| ~09:00 | NFS-only large assets (2.9 GB, 267 files) pulled into the worktree `W/assets_backup_20261204/` in the background (leader text 09:02Z). User 08:53Z had asked for backups "on this host under /data/yihou". |
| 09:17-09:44 | KB handoff fix workflow `wgzvdzaqs` rewrote handoff files in place (`open('w')`) while the quota filled -> 0-byte files: kf-campaign 161, bench-tool 37, calibprof 29 (non-empty in sealed v0); gemm and worksets unaffected (`results/kb_handoffs_REVIEW_20261204.md` lines 135-181). |
| by 09:39 | `W/assets_backup_20261204` and `W/forge/kit_r3/local_test/nfs_mirror` no longer exist (ls 09:41Z). mission.md: assets moved to `/var/tmp/yihou/dsv41_decode_kf_assets_backup_20261204` "(sizes verified) and deleted from home with user OK, nfs_mirror deleted (user OK)". |
| 09:43 | `df -B1M /home/yihou`: 102400 total, 99365 used, 3035 free (98%). |
| 09:44 | restore workflow `woiai0we4` (restore from sealed `store/<id>/v0/content`, temp-file + rename writes) + read-only garbage-survey agent launched. |
| 09:54 | 161 kf-campaign files restored byte-identical to v0 (sha256, O_DIRECT read); Re-review 2: "Truncation incident: resolved; no handoff has a 0-byte file whose v0 copy is non-empty". |
| 10:00 | 5 handoffs promoted -> release PRs dorado269/infera_knowledge #16-#20 (mission.md). |
| 10:16 | garbage report written: `/var/tmp/yihou/garbage_report_20261204.md` (copy in `results/`). Quota 100G / 98G used / 3.0G avail; this task's workspace is 3.1G of 98G; largest consumers glm52.pd 35G, other dsv41 ~11G, .cache 11G, muse 9.5G. |
| 10:36 | user: execute the delete list, review list and script 3 times first, run immediately. |
| 10:37-10:40 | 3 review passes, then `bash /var/tmp/yihou/del_20261204.sh` rc=0; all 9 paths gone; df 99% / 1.5G free (still). |
| 15:48 | `df -h /home/yihou`: 100G / 76G used / 25G avail (76%). What freed ~23 GB between 10:40 and 15:48 is NOT known to this part (not measured). |

## 2. Approved delete (script + list + 3 review passes)

- Script `scripts/del_20261204.sh` (copy; original `/var/tmp/yihou/del_20261204.sh`): 9 literal `rm -r` lines, `set -u`,
  no variables. DO NOT RUN the copy - the targets are already gone.
- List `results/del_list_20261204.txt` (original `/var/tmp/yihou/del_list_20261204.txt`), sizes at pass 1:
  calibprof/repo 613M, ab_overlay5/ref/aiter_main_826369e9a 272M, forge/kit/local_test/nfs_mirror 243M,
  ab_overlay5/ref/aiter_img_581579ab 233M, forge/kit/local_test/preflight 206M, research/round2_refs 136M,
  research/aklr_clone 103M, aklr_e2e/src_5d5 96M, measure/calibprof/stage 93M (~2.0 GB).
- Review passes (verbatim commands + outputs: `results/delete_review_passes_20261204.transcript.txt`):
  1. exists / size / path contains `yihou` / under W: all 9 OK.
  2. references: counts in kit_r3 + ab_overlay6 + kb_handoffs store were 9/10/4/6/19/14/0/2/9; the follow-up grep of
     kit_r3 + ab_overlay6 only (excluding local_test) showed one hit, a comment in `ab_overlay6/build_topk_main.sh:9`
     ("e.g. an NFS copy of ab_overlay5/ref/aiter_main..."). The kb_handoffs store hits were not listed in the transcript.
     Live-process cwd/fd scan: no hit.
  3. second copies: NFS refs/round2_refs 136M, refs/aiter_main 963M at 826369e9ab3f, refs/aklr_clone 103M, calib_profiler
     present; calibprof repo HEAD ae7c95f4aa on origin/diag/rocm72-capture-node-map-v35. Script vs list: `diff` MATCHES,
     0 `$` in the script, 0 rm lines without `yihou`.
- Post-check today (this part, 15:48Z): all 9 list paths absent.
- Kept by decision (garbage report "KEEP"/"ASK"): aklr_e2e/aklr_src 146M, forge/src, prep/aiter_src, research/sgl5d5,
  forge/img_src, research/round3_refs, the previous packup, measure/results/t3.

## 3. Backups

| backup | location | content | verification |
|---|---|---|---|
| assets backup | `/var/tmp/yihou/dsv41_decode_kf_assets_backup_20261204` (local disk of this host, not NFS quota) | 2.9G, 267 files: NFS `forge_status_campaigns/final_20261203` 36M, `forge_status_consolidated/final_r2_20261203` 28M, `node_v3200_final/calib_traces` 291M, `dsv41_vllm_pd_20261119/runs/s16-{k5a182,k5x182,k5q182}-*` (6 run dirs) 2.6G | 12-04 move: "sizes verified" (mission). This part: sha256 + size manifests `results/assets_backup_20261204.{sha256,sizes.tsv}` (267 lines each). Not re-compared against NFS today. |
| NFS packup backup | crusoe `/shared_nfs/yihou/dsv41_decode_kf/packup_backup_20261204/dsv41_decode_kf_20261202.packup_20261204/` | 101M, 3612 files (dir mtime 12-04T07:37-07:41 node clock) | file lists `results/packup_20261204_{local,nfs}.files.txt`: local 3614 vs NFS 3612; the 2 local-only files are `GIT_SLIM.md`, `GIT_SLIM_FILES.txt` (written for the slim commit). Content hashes NOT compared. |

Observation: the user asked for `/data/yihou`; the backup is under `/var/tmp/yihou`. `df /data` reports the same
filesystem as `/` (`/dev/nvme4n1p2`, 7.0T, 96% used, 305G free at 15:48Z).

## 4. Machine-pool policy changes on 12-04 (verbatim sources in `results/pool_and_user_messages_20261204.md`)

1. oai vs agentx QOS limit (pool, 10:16Z): oai request r-1204180557-e919 job 383343 pended `AssocMaxJobsLimit` - "The
   oai QOS allows one running job per user, and job 383145 on v3-194 holds it". It was released 10:18Z and re-filed as
   agentx r-1204181706-7d07. (The crusoe cluster file already records agentx = 1 submitted job per user, 12 h cap.)
2. Burn-only rule (pool, 13:51Z, repeated 14:18, 15:03, 15:18, 15:40Z): "Burn whose only purpose is to clear the idle
   counter is not covered by the exemption: burn is allowed only alongside real work." Pool will report burn-only
   holds to the user and ask for release.
3. Idle auto-release (daemon, existing rule, enforced today): 15 min all-idle -> idle-warning, 30 min -> cancel. Fired
   idle-warnings: v3-136 13:50Z and 15:02Z, v3-221 15:40Z (`results/pool_events_dsv41_20261204.log`); v3-136 was
   released 15:06Z by the lead before auto-cancel (team-polls 15:04Z). Util-scan excuses are time-boxed.
4. One crusoe node at a time (user 15:27:50Z): "当前这些任务没问题，这一批任务结束以后，同一时间只允许用一台crusoe机器，
   crusoe机器可以和openai dccs的机器一起使用". Saved as memory `crusoe-one-node-at-a-time` (copy in `results/`;
   it paraphrases "dccs" as "DCPT"). The machine-pool skill files were NOT changed today (mtimes 11-19..11-23).

## 5. Node timeline 12-04 (UTC; pool events are logged in CST = UTC+8)

| node | job / request / kind | granted | released / state | use and incidents |
|---|---|---|---|---|
| v3-182 | 382005 / r-1204093707-ceb6 / oai 8h | 01:48Z | released 07:00Z (cleaned by forge2) | overlay5 tool3 r5 A/B + LOO; c320 e2e X (overlay inactive, invalid), A, X2 (active). Idle gaps GPU0-3 02:09-03:09 sightings; all-idle ~05:30-05:41 (dbg2 quoting bug); pool startup queries 04:08, 04:48, 05:40Z. |
| v3-194 | 383145 / r-1204165418-94dd / oai 12h | 09:18Z (daemon stopped a foreign container `g668d_brain_380834` at 09:16Z) | RUNNING; request lease to 20:54Z, wall 21:15Z | Forge round 3 (5 campaigns). Util-scan avg 25-50% 14:24-15:48Z, status ok. In progress. |
| (none) | 383343 / r-1204180557-e919 / oai 10h | never | released 10:18Z | pended AssocMaxJobsLimit (oai 1 running job/user) -> re-filed as agentx |
| v3-218 | 383368 / r-1204181706-7d07 / agentx 10h | 13:01Z | bad-node 13:04Z, excluded, job cancelled | docker broken: `/var/lib/containerd` content store missing (pull "mkdir ... no such file", run rc 125 "blob not found"). Nothing changed on node (aklr-node). |
| v3-136 | 383698 / r-1204181706-7d07 / agentx 10h | 13:31Z | released 15:06Z | AKLR prep + 4-op validate + native smoke. Incidents: burn+validate died ~13:37-13:38 (fastokens missing), idle-warning 13:50Z, burn-only 14:18Z, A/B alf2 P0/P1 died 14:45Z (cause corrected 15:11Z: broken env-prefix block ran the 11-11 image), idle 14:46-15:05, idle-warning 15:02Z, pool refused more excuse. |
| v3-221 | 383883 / r-1204231049-2b9d / agentx 8h | 15:18Z | RUNNING (8 h wall; pool ledger: Slurm start 15:16:35Z -> ~23:16Z, expected_end 23:12:51Z) | 5-op validate PASSED 15:22Z; idle 15:23-15:41Z (stale tag nax1); idle-warning 15:40Z; excuse to 16:01:37Z ("c320 PD containers p0/p1/d0 up, engines loading"); util-scan avg 0.0 at 15:48Z (streak 4, low-excused). AKLR c320 A/B in progress. |

## Files
`README.md` (this), `REPRODUCE.md` (how to re-verify / resume), `STATUS.md`, `notes.md`, `ASSETS.md`, `LARGE_FILES.md`,
`scripts/del_20261204.sh`, `results/*` (see ASSETS.md). `patches/` is empty (no code change in this part).
