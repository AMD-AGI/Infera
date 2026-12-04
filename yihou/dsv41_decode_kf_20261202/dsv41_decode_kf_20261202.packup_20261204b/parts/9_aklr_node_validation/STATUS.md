# STATUS - part 9 (as of 2026-12-04 15:52Z)

## Running
| what | where | started | state at 15:52Z |
| --- | --- | --- | --- |
| combined pass `smoke ab`, runid 3 (lead relaunch) | crusoe v3-221 (crsuse2-m2m-v3-221), Spur job 383883, lease end 23:16:25Z (pool ledger: Slurm start 15:16:35Z + 8.0 h; pool `expected_end` 23:12:51Z) | 15:41:11Z | smoke nax3 OK 15:45:58Z; A/B arm off (alf3) engines up since 15:50:10Z; arm on (aln3) after it |
| Forge round 3 (other part, not this one) | v3-194, job 383145, Slurm wall ~21:15Z (pool ledger start 09:15:57Z + 11.99 h; pool `expected_end` 21:10:57Z; request lease 20:54Z per mission.md) | node granted 09:20Z | see the Forge part of this packup |

Each arm = engine boot (~5 min on nax3) + AgentX c320 FAST 1200 s + teardown; arm on runs after arm off (no time measured yet
for a full arm on this image).

## Where the results will land
- A/B report (compare.py table + D decode-step bins + AKLR_TRACE per-contract served/fallback):
  node `/mnt/m2m_nobackup/yihou/aklr_node/results/pd/all.r3.off-on.md`, synced by `sync_results` to
  NFS `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-221/pd/all.r3.off-on.md`.
- If the on arm served non-PR (main) schemas on D, combined.sh runs arm main (alm3) and writes `all.r3.3way.md` next to it.
- Run dirs: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-{alf3,aln3}-2p1d4-stickyp2-mr1024-m085d084` (engines, s3.log,
  aklr_trace_*.txt) and `...-c320/bench/` (inferencex_result.json, client.log).
- Pass log: node `results/combined.log` (-> NFS results/crsuse2-m2m-v3-221/combined.log).

## To update this part later (copy only)
1. `R=~/.claude/skills/machine-pool/scripts/spur_remote.sh; $R 'cd /shared_nfs/yihou/aklr_node_20261204 && tar cf - results/crsuse2-m2m-v3-221' | tar xf - -C results/nfs_results/`
   (if the job still runs and NFS is not yet synced, use the node: `spur exec 383883 -- bash -c "... tar czf - results | base64 -w0"`
   between markers, as done for results/node_live_v3-221; plain `tar cf -` through spur exec arrived corrupted).
2. Copy small files of the alf3/aln3 run dirs (files <= 1 MB; list larger ones in LARGE_FILES.md), as for results/pd_run_dirs.
3. Fill README "Key facts" with the off/on table (tok/s/GPU, TPOT/ITL p50/p90, D step bins 1-20/21-40) and the AKLR_TRACE
   served points per contract; flip the status line.

## Pending / open
- c320 A/B off vs on (r3): no result yet.
- Per-op serving proof (AKLR_TRACE on D, arm on): pending with the A/B. In the failed v3-136 r2 arms the trace summary printed
  a hook line "...TargetVerifyExecutor._forward_prepared_verify, ...DeepseekV4ForCausalLM.__init__, outside their version
  policy" (results/nfs_results/results/crsuse2-m2m-v3-136/pd/all.r2.off-on.md); those engines died at startup, so whether
  this line affects serving on the 0.5.23 image is not known from this evidence.
- Round-3 Forge bests into the AKLR branches: not started (merge_all.sh "Round-3 swap" procedure).
- AKLR PRs #510-#514 remain drafts; GPU-validated on the 0.5.23 image (above) but not e2e-proven.
