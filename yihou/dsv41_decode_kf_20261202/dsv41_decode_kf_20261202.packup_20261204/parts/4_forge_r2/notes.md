# Notes: gotchas, incidents, wrong turns (round 2)

Sources: coordination/team-polls.md (copy: `../../spec/team-polls.md`) (14:57Z..22:13Z), mission.md (12:12Z..23:50Z), r2_end.log, exit_stop.log, redo.log.
Format: what / why / how / context. Mechanisms marked [FH] are first-hand in those logs; others are as recorded there.

## N1 Replaced script under a running bash ("Stale file handle"), 15:28Z incident
- What: the first A-vs-C profile script died ~15:03Z; GPUs 4-7 idle ~24 min; burn had expired at 15:22 (1800 s).
- Why: the kit was re-staged to NFS `forge_kit` (launch_all.sh stage at 15:01/15:07Z) while bash was reading the same
  file; bash reads scripts lazily. `ctr_role.sh` was also overwritten at 15:03/15:07Z while campaigns ran it.
- How: run node scripts from a node-local copy (`cp ... $F/ && bash $F/...`); `exit_stop.sh` stops each campaign
  container at FORGE_EXIT so bash never executes a fragment of the new ctr_role.sh. Burn extended to 9 h.
- Context: same rule as the 12-03 memory "Never replace a running script".

## N2 Arm C silently ran the image aiter (first A-vs-C profile INVALID), 15:47Z
- What: `t3_abc_20261203/r2_profile` (copied to `results/r2_profile_first_invalid/`) arm C fell back to the image aiter.
- Why: the in-container copy from `$F` into `/cache` failed (`$F` not mounted in the tool3 container) and PYTHONPATH
  fell back to the image path; nothing checked it (NFS `node/yihou_r2_t3prof.sh` = the version that ran: copy inside
  the container + only a WARN).
- How: copy on the host via a root container into `CACHE_DIR`; `ab_seq_v2.sh` refuses arm C without
  `/cache/aiter_main` and marks a run INVALID if C imported the image aiter or A imported aiter main
  (`kit_round2/r2_node_t3prof.sh` = fixed version, 15:47Z). Redo (`r2_cprof_redo.sh`) at 23:14Z: C main=39 image=0 -> VALID.
- Context: the round-1 A/B/C timings (abc2 on job 379261) had 71 aiter_main imports and are valid (part 3/5 scope).
- Observation: `abprof2_b32_2_C/versions.json` still shows `aiter_file /sgl-workspace/aiter/...`; the import counts in
  runtime.log are the validity criterion used. Why versions.json differs: not investigated [open].

## N3 Indexer: Forge lanes timed out on `git diff` (engine tracked 53 GB of chain data), 17:14-17:21Z
- What: indexer iter-1 produced 0/3 candidates; one lane died on `git diff timed out after 300 s`.
- Why: Forge lanes are full `cp -a` copies of the engine; the engine repo tracked the captured indexer chains (data/idx).
- How: new run dir with `data/idx` as a symlink to node-local `$F/kfcap` (`scripts/nfs_node/yihou_idxfix.sh`;
  git timing probes `yihou_idxgit*.sh`), old run dir kept as `dsv41_indexer_decode.r2a_gitdata_1725` (its 1-patch series is in patches/),
  c-indexer restarted 17:18:41Z; brief re-posted 17:34Z (`yihou_idxbrief_1735.sh`). First indexer KEEP e07b5bd 18:22Z.

## N4 GEMM and mHC anchors FAIL; accepted as round-1 overrides
- What: STATUS.md: GEMM anchor `FAIL gate 45.0 S:0.9005/M:0.8287`, mHC `FAIL gate 28.402 S:0.8172/M:0.8759`.
- Why (as recorded in round 1, 05:45Z): the workset is faster than tool2's per-op in-model time; kernels were verified
  at kernel level; the leader accepted the miss. Round 2 re-applied it: `yihou_r2fix.sh` seals with the round-1 gate
  and writes `ANCHOR_FAIL.overridden_r2` + `ANCHOR_OVERRIDE`.
- Context: per-op speedups are workset numbers; their in-model share is only bounded by the tool3 A/B.

## N5 Hung rocprofv3 preflight children
- What: Forge preflight `timeout 90 rocprofv3 ... -- python -c ...`: timeout signals rocprofv3, its python child stays in
  futex_wait (16:34Z indexer). How: `reap_rocprof.sh` kills python children of rocprofv3 older than 15 min (log
  `results/nfs_forge_status_consolidated/reap_rocprof.log`).

## N6 MoE re-measure noise floor is high
- MoE/GEMM re-measure `noise` 1.34-1.53 vs mHC/smla/indexer 1.02-1.39 (all_remeasures_r2.csv). MoE uses sealed gate
  30 dB (atomic stage-2 non-determinism, round 1 09:50Z). Treat MoE/GEMM increments of a few % as within noise.

## N7 Forge search score != claim
- STATUS.md "best mean_case_speedup" (e.g. mHC 1.143) is Forge's in-campaign score vs the round-2 start commit; the
  claim is only the independent sealed re-measure (cumulative vs production). Do not mix the two columns.

## N8 overlay4 coverage
- smla overlay hit only at B8 (`smla_n48`: 228); at B32/B40 the rank-0 sample shows no smla hits; mission: overlay4 smla
  plan covers rows <= 120. So B32/B40 A/B = mHC + GEMM. mHC in overlay4 = e1e5921 (M-best), not HEAD 9c51a1a
  (`yihou_ov4b.sh` compared their entry() code at 23:17Z; its output is not preserved [GAP]).

## N9 A/B run ababr2_b32_4_A rc=137
- Observed: started 23:46:12Z; `r2_clean.sh` killed the runner pids at 23:46:12Z (node/r2_clean.log). The timestamps
  coincide; B32 A therefore has n=1 in this table.

## N10 Idle / slow-start sightings
- 14:57Z: 15 min after grant only burn on GPUs 6-7, no campaign (pool deadline 15:04Z). 22:13Z: smla no Forge event
  since 21:21Z (not intervened; ended 22:52Z FORGE_EXIT rc=0).

## N11 A-vs-C: collective +263 us in C
- Single pair; source unknown. Measurement that would answer it: repeat A/C pairs (n>=3) and compare per-kernel
  collective names/counts in the 4 rank traces (`results/r2_profile_redo/*/profile/*.trace.json.gz`).
