# Assets (where each lives; SINGLE = only one copy known)

| asset | original location | copy in this part | copies / single-copy flag |
|---|---|---|---|
| garbage report | /var/tmp/yihou/garbage_report_20261204.md (local disk a16-19) | results/garbage_report_20261204.md | 2 (orig + here) |
| delete list | /var/tmp/yihou/del_list_20261204.txt | results/del_list_20261204.txt | 2 |
| delete script | /var/tmp/yihou/del_20261204.sh | scripts/del_20261204.sh (record; do not run) | 2 |
| delete review transcript | leader jsonl 10:37-10:42Z | results/delete_review_passes_20261204.transcript.txt (also stray /tmp/yihou_pk11_del_review.txt) | extracted |
| KB handoff REVIEW (truncation incident) | W/kb_handoffs_20261204/REVIEW.md | results/kb_handoffs_REVIEW_20261204.md | 2 |
| sealed handoff v0/v1 stores | W/kb_handoffs_20261204/store/ | not copied | released via dorado269/infera_knowledge PRs #16-#20; local store SINGLE on /home quota |
| assets backup (2.9G, 267 files) | /var/tmp/yihou/dsv41_decode_kf_assets_backup_20261204 | manifests only (results/assets_backup_20261204.{sha256,sizes.tsv}) | 2 (NFS originals under /shared_nfs/yihou/{dsv41_decode_kf,dsv41_vllm_pd_20261119}/... + local); local disk is not backed up |
| previous packup full | W/dsv41_decode_kf_20261202.packup_20261204 (3614 files) | file list results/packup_20261204_local.files.txt | 3: local, NFS packup_backup_20261204 (3612; lacks GIT_SLIM*), slim git 626535bab |
| pool events (dsv41, 12-04) | /home/yihou/machine-pool/events.log | results/pool_events_dsv41_20261204.log | extracted |
| util-scan snapshot 15:48Z | /home/yihou/machine-pool/util-scan.json (overwritten every 8 min) | results/pool_util-scan_snapshot_20261204T1548Z.json | SINGLE snapshot (original is live) |
| pool + user messages | leader jsonl | results/pool_and_user_messages_20261204.md (node IPs masked) | extracted |
| memory crusoe-one-node-at-a-time | ~/.claude/projects/-home-yihou-dev-git-16-19-infera/memory/crusoe-one-node-at-a-time.md | results/memory_crusoe-one-node-at-a-time.md | 2 |
| narrative | W/mission.md lines 187-216, W/coordination/team-polls.md lines 66-79 | not copied (cited) | in worktree |

W = /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202.
Secrets: none copied. Names only: pool `.safe_api_key` exists in /home/yihou/machine-pool (not read, not copied).
