# Part 15 - ops record 2026-12-04 15:56Z -> 2026-12-05 ~11:30Z (pool, idle incidents, releases, cleanup, rules)

Continues `../../../dsv41_decode_kf_20261202.packup_20261204b/parts/11_ops_incidents/` (record up to 12-04 15:56Z).
Record only; no new analysis. Sources: pool outbox/ledger (`/home/yihou/machine-pool/outbox.jsonl`, `ledger.json`; extract
in `results/pool_events_20261204T1550Z_20261205.txt`), `mission.md` lines 218-256, `coordination/team-polls.md` lines 80-91,
`forge_status_r3/r3_end.log` (copy in part 14), user-rule memories named below.

## Node timeline (UTC)
| node / job / request | role | granted | end | how it ended |
|---|---|---|---|---|
| crusoe v3-221 / 383883 / r-1204231049-2b9d (agentx) | AKLR c320 A/B rid 3 (off/on/main) | 12-04 15:18:07Z | released 12-04 18:19:46Z | "Node cleaned + released" (mission.md 18:20Z) |
| crusoe v3-194 / 383145 / r-1204165418-94dd (oai) | Forge round 3 | 12-04 09:18:17Z | released 12-04 20:03:51Z | r3_end.sh: containers stopped, node-local delete, `R3_CLEAN_DONE` 20:02:08Z ("containers: 0 yihou; GPU use: 0 x8") |
| crusoe v3-158 / 385614 / r-1205114453-2d0e (agentx, 8 h) | AKLR visit (validate, export+probe, rid 5/6 A/B) + overlay arms nax10/alk11/alk12 | 12-05 03:47:56Z | released 12-05 10:39:26Z | "v3-158 CLEAN 10:38Z (results -> NFS results/crsuse2-m2m-v3-158/)" (mission.md 10:38:26Z); pool idle-warning 10:36:19Z (idle 16 min, max GPU 0%) |
| openai / 37626 -> 37659 / r-1205114453-5ed9 (batch) | round-3 tool3 A/B (forge2, part 14 sec. 5) | 37626 ran on smci355-ccs-aus-n02-29 from 06:48Z but failed pool verification 3x (`docker_free=69G`) | cancelled 06:52:59Z, node excluded 24 h; 37659 (6.9 h) submitted 06:53:01Z, PENDING at packup | not granted; nothing ran |
After 10:39Z 12-05 no crusoe node is held (pool ledger).

## Idle / incident records
| time (UTC) | node | what (as recorded) | source |
|---|---|---|---|
| 12-04 09:36Z -> 16:05Z | v3-194 | Forge r3 MoE + indexer in WAIT_DATA 6.5 h: `r3_node_prep.sh` not run by forge2 (also briefs + rocprof reaper). Kit fixed | team-polls.md 80-90; part 14 sec. 6 |
| 12-04 15:40:13Z | v3-221 | pool idle-warning, idle 18 min (before the A/B started 15:50Z) | outbox.jsonl (also in 04b part 11 window) |
| 12-05 03:53Z -> 04:01Z | v3-158 | validate rc=0 03:53Z; arm aln4 stopped "model incomplete" (copy done 24 s later); idle until lead relaunched rid 5 at 04:01Z | team-polls.md line 91 |
| 12-05 07:41Z | v3-158 | gpu-burn on all 8 GPUs (second time; first v3-136 14:36Z 12-04) -> rule "burn GPUs 6,7 only" restated | memory `gpu-burn-only-gpus-6-7.md` |
| 12-05 07:51Z, 08:45Z | v3-158 | overlay arms alk9 and alk7 died at D startup; aklr-node did not report. Cause: `_ov_topk.py` fallback passed 9 args to image aiter topk_gating; fixed 08:51Z | mission.md 08:51:19Z, 08:52:11Z |
| 12-05 ~08:51Z | v3-158 | pool refused lease extension (overlay rerun planned for a new node, then alk11/alk12 fitted in the remaining lease) | mission.md 08:51:19Z |
| 12-05 ~10:20Z -> 10:39Z | v3-158 | pool idle-warning at 10:36:19Z (idle 16 min) after the last arm (`after_alk11` done 10:27:50Z); released 10:39:26Z after sync + clean | outbox.jsonl; NFS results/crsuse2-m2m-v3-158/after_alk11.log |
| 12-05 06:52Z | openai n02-29 | pool verification failed 3x (docker_free 69G) -> job cancelled, node excluded 24 h | outbox.jsonl |

## Rules in force (user)
- **Crusoe one node at a time** (user 12-04 ~15:20Z, effective after the 12-04 batch): at most ONE crusoe node; openai
  DCPT nodes may run alongside. On 12-05 only v3-158 was held on crusoe, plus the openai request (memory
  `crusoe-one-node-at-a-time.md`).
- **gpu-burn only GPUs 6,7**, never all 8, not even for a minute (user rule, restated 12-05 after 07:41Z; memory
  `gpu-burn-only-gpus-6-7.md`). Kit `burn.sh` uses 6,7.
- Clean disk garbage after each round; delete only inside yihou dirs; kill by PID/PGID (root CLAUDE.md). r3_end.sh logged
  its node-local delete list (`dsv41_llying_repro r3_end_383145.out r3_end_383145.sh` remained) and removed only the two
  exited `yihou-gpu-stress-*` containers it had stopped.

## Unknown / not recorded
- Who released v3-221 and v3-194 (lead vs teammate) is not in the pool events (they show only "request released").
- No record found of a node-local cleanup log for v3-221 beyond mission.md 18:20Z, or for v3-158 beyond mission.md 10:38:26Z.
