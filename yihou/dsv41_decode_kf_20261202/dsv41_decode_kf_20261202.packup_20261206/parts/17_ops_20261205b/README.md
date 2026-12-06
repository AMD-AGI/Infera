# Part 17 - ops record 2026-12-05 ~10:30Z -> 2026-12-06 ~11:50Z (releases, openai lease, packup commit, approved delete)

Continues packup_20261205 `parts/15_ops_incidents_20261205/` (record up to 12-05 ~11:30Z). Record only; no new analysis.
Sources: `mission.md` lines 254-261 (copy of 257-261 in `results/mission_lines_257_261.md`), pool events
(`results/pool_events_openai_20261205_06.txt` from `/home/yihou/machine-pool/events.log`, times in CST = UTC+8;
`results/pool_outbox_20261205T1030Z_20261206.jsonl.txt` from `outbox.jsonl`, UTC), request file
`/home/yihou/machine-pool/requests/r-1205114453-5ed9.json`, `/var/tmp/yihou/del_20261206.sh` (copy in `scripts/`).

## Node / request timeline (UTC)
| time | node / job / request | event | source |
|---|---|---|---|
| 12-05 10:38:26Z | crusoe v3-158 / 385614 / r-1205114453-2d0e | clean done, results on crusoe NFS `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-158/` | mission.md 10:38:26Z |
| 12-05 10:39:26Z | same | pool `released` (after idle-warning 10:36:19Z, idle 16 min); also in packup_20261205 part 15 | outbox |
| 12-05 03:44:53Z | openai r-1205114453-5ed9 (batch, purpose "dsv41 round-3 Forge kernels: in-process tool3 A/B") | request created | request JSON |
| 12-05 06:52Z | job 37626 on n02-29 | failed pool verification 3x (docker_free 69G) -> cancelled, node excluded 24 h; job 37659 submitted 06:53Z (6.9 h) | events.log 14:52-14:53 CST |
| 12-05 11:24:46Z | r-...-5ed9 | lease extended (1st) | request JSON `extended` |
| 12-05 11:57:00Z | job 37659 on n04-29 | pool `cleared-foreign`: stopped one foreign GPU container on the node before verification | outbox |
| 12-05 11:58:33Z | job 37659 n04-29 | `granted` + `fulfilled` (gpus=8, max_vram_used 0%) | outbox |
| 12-05 12:05Z -> 17:31Z | n04-29 | round-3 tool3 A/B and LOO (part 16); idle 12:55-16:57Z and 17:31-18:42Z (part 16 notes T4) | part 16 |
| 12-05 16:57:00Z | r-...-5ed9 | lease extended (2nd), `until` 18:45Z ("Extended to 02:45 CST", mission.md 16:57:05Z) | request JSON |
| 12-05 18:42:36Z | job 37659 | `released` (cancelling, desired=0); mission.md 18:42:08Z: container stopped, node data NOT deleted (needs user OK) | outbox; mission.md |
| 12-06 10:24:23Z | n04-29 | held again by the standing request t-1022132125-b0bf (lent to another dsv41 session, notify infera-dsv41-0a), not by this task | outbox |
After 12-05 18:42Z this task holds no node (pool requests file + outbox; no newer grant notifying this session's id).

## Packup commit
- 12-05 11:59:21Z: packup_20261205 (parts 12-15 + `research/q20261205`) committed slim as infera `cd9439778` on branch
  `dev/yihou/dsv41` (4254 files) and pushed (mission.md 11:59:21Z; `git show --stat cd9439778`: 4254 files changed).
  The accidental 254 MB flydsl042 copy in part 12 stayed untracked (an rm was denied at the time).

## Approved scratch delete (user, 2026-12-06)
User decision 12-06: delete the 5 scratch items created by our agents on 12-05; leave the openai node data
(mission.md 12-06T11:47:03Z). Script `/var/tmp/yihou/del_20261206.sh` (verbatim in `scripts/del_20261206.sh`): `set -euo
pipefail`, literal paths only, no variables:
1. `.../dsv41_decode_kf_20261202.packup_20261205/parts/12_forge_overlay_e2e_0523/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042` (`rm -rf --`; the accidental partial flydsl 0.4.2 copy, 254 MB / 175 files per packup_20261205 GIT_SLIM.md)
2. `/dev/shm/yihou_decode_lines.txt` 3. `/dev/shm/yihou_decode_lines2.txt` 4. `/tmp/yihou_p12_big.txt` 5. `/tmp/yihou_dummy_ignore` (`rm -f --`)
Per mission.md: checked 3 times before running; the flydsl042 delete needed an `rmdir` of one empty directory left by an
NFS race. Pack-time check (12-06): all 5 paths absent. That copy was never in git, so `cd9439778` is unaffected.
Kept on purpose: openai n04-29 `/data/yihou` model copy (476G) and `dsv41_decode_kf_t3` (part 16 notes).

## Research docs of 12-05 (`research/q20261205/`, committed in cd9439778; unchanged since, byte-identical to the
packup_20261205 copy `research_q20261205/`)
Each doc ends with a "Verifier corrections" section that overrides the body where they conflict:
| doc | body topic | verifier corrections (verbatim gist) |
|---|---|---|
| `aklr_vs_forge_gap.md` (l.176) | why AKLR on (aln6) trails the Forge overlay (alk12) in bin 21-40 | "~0.5 ms smla coverage" attribution NOT supported (smla share unknown, likely small); "-0.8..-1.0 ms from preshuffle" NOT isolated (unknown until an arm runs with `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`); alk11/alk12 is not a noise pair, only 2 valid pairs (~0.1 ms); the A-B-C decomposition 3.48-1.32-0.66 = 1.50 ms and the 0.63 ms batch-composition term stand |
| `gemm_to_aklr.md` (l.196) | bringing the Forge GEMM into AKLR given #515 preshuffle default | the 204 "mxscale bpreshuffle untuned" lines are all N1280 K5120 (confirmed); the "51 M x 4 ranks" split and "draft rows" are inferences; "no measurement of ours vs aiter-preshuffled" is supported by search, not proven |
| `indexer_topk_contribution.md` (l.182) | indexer / top-k share of the step | "every other op saved more" is wrong for the indexer (MoE LOO 0.189 < indexer 0.222 ms; holds only for top-k); aln3 vs aln5 agree within ~0.2% only in bins 1-20 / 21-40 (overall 0.36%, 41-64 0.43%, TPOT p90 1.8%); same-heads for that pair rests on mission.md text only |
The round-3 LOO that `indexer_topk_contribution.md` section 7 asked for is part 16 (indexer 0.174 ms, top-k 0.145 ms at
B32 L128k, 3 reps).

## Next work items recorded at 12-06 11:47Z (mission.md; not part of this packup)
Workflow wf_c08365cf-a9b: this packup; KB PR updates #16-#20 (progress timeline + AKLR knowledge); GEMM preshuffle bench
prep (CPU).

## Unknown / not recorded
- Exact LOO r3n launch command (part 16 REPRODUCE section 2 gives the equivalent).
- Whether the stopped containers `yihou-dsv41-t3r3o` / `-t3r3l` still exist on n04-29, and the current state of
  `/data/yihou` there (not checked; no node access by this packup).
- Who extended the lease at 11:24:46Z (before the grant) is not in the pool events.
